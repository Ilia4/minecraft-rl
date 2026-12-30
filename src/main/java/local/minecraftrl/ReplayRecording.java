package local.minecraftrl;

import com.google.gson.JsonObject;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.zip.CRC32;
import java.util.zip.Deflater;
import java.util.zip.DeflaterOutputStream;

final class ReplayRecording {
    static final int MAGIC = 0x524c5231; // RLR1
    static final int FRAME = 1, REWARDS = 2, RESET = 3;
    private static final int BLOCK_FRAMES = 32;
    private static final int MAX_RAW_BLOCK = 512 * 1024;
    private final Path file;
    private final Path part;
    private final ReplaySnapshot snapshot;
    private final JsonObject metadata;
    private final long maxBytes;
    private final ArrayBlockingQueue<Chunk> queue = new ArrayBlockingQueue<>(8);
    private final CompletableFuture<Path> finished = new CompletableFuture<>();
    private ByteArrayOutputStream bytes = new ByteArrayOutputStream(16 * 1024);
    private DataOutputStream data = new DataOutputStream(bytes);
    private int frames;
    private int firstFrame;
    private int blockFrames;
    private volatile boolean closing;
    private volatile Throwable failure;
    private boolean keep;

    private record Chunk(byte[] data, int firstFrame, int frames) {}

    ReplayRecording(Path root, String experiment, int generation, String episode, ReplaySnapshot snapshot,
                    JsonObject metadata, long maxBytes) {
        Path folder = root.resolve(experiment).resolve("generation_%04d".formatted(generation));
        file = folder.resolve(episode + "-" + UUID.randomUUID().toString().substring(0, 8) + ".rlreplay");
        part = file.resolveSibling(file.getFileName() + ".part");
        this.snapshot = snapshot;
        this.metadata = metadata;
        this.maxBytes = maxBytes;
        Thread.ofVirtual().name("minecraft-rl-replay-writer").start(this::write);
    }

    ReplaySnapshot snapshot() { return snapshot; }

    int frames() { return frames; }

    void check() {
        if (failure != null) throw new IllegalStateException("Recording failed: " + failure.getMessage(), failure);
    }

    void frame(boolean reset, FrameWriter writer) {
        check();
        try {
            data.writeByte(reset ? RESET : FRAME);
            writer.write(data);
            frames++;
            blockFrames++;
            if (blockFrames >= BLOCK_FRAMES || bytes.size() >= MAX_RAW_BLOCK) flushBlock();
        } catch (IOException e) {
            throw new IllegalStateException("Could not encode replay frame", e);
        }
    }

    void annotate(String json) {
        check();
        try {
            data.writeByte(REWARDS);
            text(data, json);
            if (bytes.size() >= MAX_RAW_BLOCK) flushBlock();
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    CompletableFuture<Path> stop(boolean save) {
        if (!closing) {
            try {
                if (failure == null) flushBlock();
            } catch (RuntimeException e) {
                failure = e;
            }
            keep = save;
            closing = true;
        }
        return finished;
    }

    private void flushBlock() {
        if (bytes.size() == 0) return;
        if (!queue.offer(new Chunk(bytes.toByteArray(), firstFrame, blockFrames))) {
            failure = new IOException("Replay disk queue is full; only complete blocks can be recovered");
            check();
        }
        firstFrame += blockFrames;
        blockFrames = 0;
        bytes = new ByteArrayOutputStream(16 * 1024);
        data = new DataOutputStream(bytes);
    }

    private void write() {
        try {
            Files.createDirectories(part.getParent());
            metadata.addProperty("snapshot", snapshot.save(part.getParent().getParent().resolve("worlds")));
            try (var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(part)))) {
                out.writeInt(MAGIC);
                byte[] header = metadata.toString().getBytes(StandardCharsets.UTF_8);
                out.writeInt(header.length);
                out.write(header);
                out.flush();
                long size = 8L + header.length;
                while (!closing || !queue.isEmpty()) {
                    Chunk chunk = queue.poll(50, java.util.concurrent.TimeUnit.MILLISECONDS);
                    if (chunk == null) continue;
                    byte[] packed = compress(chunk.data);
                    if (size + 24 + packed.length > maxBytes) throw new IOException("Replay byte limit exceeded");
                    var crc = new CRC32();
                    crc.update(chunk.data);
                    out.writeInt(chunk.firstFrame);
                    out.writeInt(chunk.frames);
                    out.writeInt(chunk.data.length);
                    out.writeInt(packed.length);
                    out.writeInt((int) crc.getValue());
                    out.write(packed);
                    out.flush();
                    size += 20 + packed.length;
                }
                if (failure != null) throw new IOException(failure.getMessage(), failure);
                out.writeInt(-1);
            }
            if (keep) Files.move(part, file, StandardCopyOption.ATOMIC_MOVE);
            else Files.deleteIfExists(part);
            finished.complete(keep ? file : null);
        } catch (Exception e) {
            failure = e;
            finished.completeExceptionally(e);
        }
    }

    private static byte[] compress(byte[] bytes) throws IOException {
        var buffer = new ByteArrayOutputStream();
        var deflate = new Deflater(Deflater.BEST_SPEED);
        try {
            try (var out = new DeflaterOutputStream(buffer, deflate)) { out.write(bytes); }
            return buffer.toByteArray();
        } finally {
            deflate.end();
        }
    }

    static void text(DataOutputStream out, String text) throws IOException {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        out.writeInt(bytes.length);
        out.write(bytes);
    }

    @FunctionalInterface interface FrameWriter { void write(DataOutputStream out) throws IOException; }
}
