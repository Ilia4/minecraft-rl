package local.minecraftrl;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.zip.CRC32;
import java.util.zip.GZIPInputStream;
import java.util.zip.InflaterInputStream;
import net.minecraft.core.BlockPos;
import net.minecraft.world.phys.Vec3;

final class ReplayReader implements AutoCloseable {
    record Actor(int id, int skin, int age, Vec3 position, Vec3 velocity,
                 float yaw, float pitch, float head, float body,
                 float walkPosition, float walkSpeed, int flags, int reason) {}
    record Change(long pos, int state) {}
    record Frame(long tick, long time, float rain, float thunder, boolean reset,
                 List<Change> changes, List<Actor> actors) {}
    private record Chunk(int first, int count, int raw, int packed, int crc, long offset) {}
    private final RandomAccessFile file;
    private final List<Chunk> chunks = new ArrayList<>();
    private final int[] roster;
    private Chunk cached;
    private List<Frame> decoded = List.of();
    final JsonObject metadata;
    final ReplaySnapshot snapshot;
    final int frames;
    final boolean complete;

    ReplayReader(Path path) throws IOException {
        file = new RandomAccessFile(path.toFile(), "r");
        try {
            if (file.readInt() != ReplayRecording.MAGIC) throw new IOException("Not an RLR1 replay");
            int header = file.readInt();
            if (header < 1 || header > 1_048_576) throw new IOException("Invalid RLR1 header");
            byte[] json = new byte[header];
            file.readFully(json);
            metadata = JsonParser.parseString(new String(json, StandardCharsets.UTF_8)).getAsJsonObject();
            if (!"26.3".equals(metadata.get("minecraft").getAsString())) throw new IOException("Replay requires Minecraft 26.3");
            var ids = metadata.getAsJsonArray("agent_ids");
            if (ids.isEmpty() || ids.size() > 50) throw new IOException("Invalid replay roster");
            roster = new int[ids.size()];
            for (int i = 0; i < roster.length; i++) roster[i] = ids.get(i).getAsInt();
            snapshot = readSnapshot(path, metadata);
            int count = 0;
            boolean footer = false;
            boolean recovery = path.getFileName().toString().endsWith(".part");
            while (file.length() - file.getFilePointer() >= 4) {
                int first = file.readInt();
                if (first == -1) {
                    footer = file.getFilePointer() == file.length();
                    break;
                }
                if (file.length() - file.getFilePointer() < 16) break;
                int size = file.readInt(), raw = file.readInt(), packed = file.readInt(), crc = file.readInt();
                long offset = file.getFilePointer();
                if (first != count || size < 0 || size > 32 || raw < 1 || raw > 26_000_000
                        || packed < 1 || packed > 26_000_000 || offset + packed > file.length()) break;
                var chunk = new Chunk(first, size, raw, packed, crc, offset);
                if (recovery) {
                    try { decode(chunk); } catch (IOException e) { break; }
                }
                if (size > 0) chunks.add(chunk);
                count += size;
                file.seek(offset + packed);
            }
            if (count < 1 || (!footer && !recovery)) throw new IOException("Replay is incomplete or empty");
            frames = count;
            complete = footer;
        } catch (Exception e) {
            file.close();
            throw new IOException("Unable to open " + path + ": " + e.getMessage(), e);
        }
    }

    Frame frame(int index) throws IOException {
        if (index < 0 || index >= frames) throw new IndexOutOfBoundsException(index);
        if (cached == null || index < cached.first || index >= cached.first + cached.count) {
            int low = 0, high = chunks.size();
            while (low < high) {
                int mid = (low + high) >>> 1;
                var chunk = chunks.get(mid);
                if (index >= chunk.first + chunk.count) low = mid + 1;
                else high = mid;
            }
            var chunk = chunks.get(low);
            decoded = decode(chunk);
            cached = chunk;
        }
        return decoded.get(index - cached.first);
    }

    private List<Frame> decode(Chunk chunk) throws IOException {
        file.seek(chunk.offset);
        byte[] packed = new byte[chunk.packed];
        file.readFully(packed);
        byte[] bytes;
        try (var input = new InflaterInputStream(new ByteArrayInputStream(packed))) {
            bytes = input.readNBytes(chunk.raw + 1);
        }
        var crc = new CRC32();
        crc.update(bytes);
        if (bytes.length != chunk.raw || (int) crc.getValue() != chunk.crc) throw new IOException("Replay CRC mismatch");
        var result = new ArrayList<Frame>(chunk.count);
        try (var input = new DataInputStream(new ByteArrayInputStream(bytes))) {
            while (input.available() > 0) {
                int kind = input.readUnsignedByte();
                if (kind == ReplayRecording.REWARDS) {
                    int size = input.readInt();
                    if (size < 0 || size > input.available()) throw new IOException("Invalid reward annotation");
                    input.skipNBytes(size);
                    continue;
                }
                if (kind != ReplayRecording.FRAME && kind != ReplayRecording.RESET) throw new IOException("Invalid replay record");
                long tick = input.readLong();
                input.readLong(); // world game tick, independent of population time
                long time = input.readLong();
                float rain = input.readFloat(), thunder = input.readFloat();
                int changes = input.readInt();
                if (changes < 0 || changes > input.available() / 12) throw new IOException("Invalid block delta count");
                var deltas = new ArrayList<Change>(changes);
                for (int i = 0; i < changes; i++) deltas.add(new Change(input.readLong(), input.readInt()));
                var actors = new ArrayList<Actor>(roster.length);
                for (int expected : roster) {
                    int id = input.readInt(), skin = input.readUnsignedByte(), age = input.readInt();
                    if (id != expected || skin >= 50) throw new IOException("Invalid replay actor");
                    var position = new Vec3(input.readDouble(), input.readDouble(), input.readDouble());
                    var velocity = new Vec3(input.readDouble(), input.readDouble(), input.readDouble());
                    float yaw = input.readFloat(), pitch = input.readFloat(), head = input.readFloat(), body = input.readFloat();
                    float walkPosition = input.readFloat(), walkSpeed = input.readFloat();
                    int flags = input.readUnsignedByte();
                    input.skipNBytes(10); // action bits, yaw, pitch, slot
                    int reason = input.readUnsignedByte();
                    input.skipNBytes(input.readUnsignedByte());
                    actors.add(new Actor(id, skin, age, position, velocity, yaw, pitch, head, body,
                            walkPosition, walkSpeed, flags, reason));
                }
                result.add(new Frame(tick, time, rain, thunder, kind == ReplayRecording.RESET, deltas, actors));
            }
        }
        if (result.size() != chunk.count) throw new IOException("Invalid replay block frame count");
        return result;
    }

    private static ReplaySnapshot readSnapshot(Path path, JsonObject metadata) throws Exception {
        String name = metadata.get("snapshot").getAsString();
        if (!name.matches("[0-9a-f]{64}\\.world\\.gz")) throw new IOException("Invalid snapshot key");
        var snapshot = path.toAbsolutePath().getParent().getParent().resolve("worlds").resolve(name);
        var hash = MessageDigest.getInstance("SHA-256");
        try (var input = new DataInputStream(new DigestInputStream(
                new GZIPInputStream(Files.newInputStream(snapshot)), hash))) {
            var min = BlockPos.of(input.readLong());
            var max = BlockPos.of(input.readLong());
            long count = (max.getX() - (long) min.getX() + 1) * (max.getY() - (long) min.getY() + 1)
                    * (max.getZ() - (long) min.getZ() + 1);
            if (count < 1 || count > 2_000_000
                    || !min.equals(ReplaySnapshot.point(metadata.getAsJsonArray("snapshot_min")))
                    || !max.equals(ReplaySnapshot.point(metadata.getAsJsonArray("snapshot_max")))) {
                throw new IOException("Invalid snapshot volume");
            }
            int[] states = new int[(int) count];
            for (int i = 0; i < states.length; i++) states[i] = input.readInt();
            if (input.read() != -1 || !name.startsWith(HexFormat.of().formatHex(hash.digest()))) {
                throw new IOException("Snapshot checksum mismatch");
            }
            return new ReplaySnapshot(min, max, states);
        }
    }

    @Override public void close() throws IOException { file.close(); }
}
