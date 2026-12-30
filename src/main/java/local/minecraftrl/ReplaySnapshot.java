package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.zip.GZIPOutputStream;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.phys.Vec3;

record ReplaySnapshot(BlockPos min, BlockPos max, int[] blocks) {
    static JsonObject generatedBounds(JsonObject request, CustomCourse course, ServerLevel level) {
        var area = course.bounds().orElseThrow();
        var result = request.deepCopy();
        if (!request.has("min") && !request.has("max")) {
            result.add("min", json(new BlockPos(area.minX() - 3, Math.max(level.getMinY(), course.fallY() - 2),
                    area.minZ() - 3)));
            result.add("max", json(new BlockPos(area.maxX() + 3, Math.min(level.getMaxY(), area.maxY() + 6),
                    area.maxZ() + 3)));
        } else {
            var min = point(request.getAsJsonArray("min"));
            var max = point(request.getAsJsonArray("max"));
            if (min.getX() > area.minX() || min.getY() > area.minY() || min.getZ() > area.minZ()
                    || max.getX() < area.maxX() || max.getY() < area.maxY() || max.getZ() < area.maxZ()) {
                throw new IllegalArgumentException("Replay bounds must contain the entire generated map");
            }
        }
        return result;
    }

    static ReplaySnapshot capture(ServerLevel level, Vec3 start, Vec3 goal, JsonObject request, boolean loadGapChunks) {
        BlockPos a = BlockPos.containing(start), b = BlockPos.containing(goal);
        BlockPos min = new BlockPos(Math.min(a.getX(), b.getX()) - 8,
                Math.max(level.getMinY(), Math.min(a.getY(), b.getY()) - 10), Math.min(a.getZ(), b.getZ()) - 8);
        BlockPos max = new BlockPos(Math.max(a.getX(), b.getX()) + 8,
                Math.min(level.getMaxY(), Math.max(a.getY(), b.getY()) + 8), Math.max(a.getZ(), b.getZ()) + 8);
        if (request.has("min") || request.has("max")) {
            min = point(request.getAsJsonArray("min"));
            max = point(request.getAsJsonArray("max"));
        }
        long x = max.getX() - (long) min.getX() + 1;
        long y = max.getY() - (long) min.getY() + 1;
        long z = max.getZ() - (long) min.getZ() + 1;
        if (x < 1 || y < 1 || z < 1 || x > 1024 || y > 512 || z > 1024
                || x * y * z > 2_000_000 || level.isOutsideBuildHeight(min) || level.isOutsideBuildHeight(max)) {
            throw new IllegalArgumentException("Invalid snapshot bounds (maximum 2,000,000 blocks)");
        }
        var blocks = new int[(int) (x * y * z)];
        var pos = new BlockPos.MutableBlockPos();
        for (int cx = min.getX() >> 4; cx <= max.getX() >> 4; cx++) {
            for (int cz = min.getZ() >> 4; cz <= max.getZ() >> 4; cz++) {
                var chunk = loadGapChunks ? level.getChunk(cx, cz) : level.getChunkSource().getChunkNow(cx, cz);
                if (chunk == null) throw new IllegalArgumentException("Load custom snapshot chunk " + cx + ", " + cz
                        + " by approaching it or adjusting the replay bounds");
                for (int bx = Math.max(min.getX(), cx << 4); bx <= Math.min(max.getX(), (cx << 4) + 15); bx++) {
                    for (int bz = Math.max(min.getZ(), cz << 4); bz <= Math.min(max.getZ(), (cz << 4) + 15); bz++) {
                        int index = (int) (((bx - min.getX()) * z + bz - min.getZ()) * y);
                        for (int by = min.getY(); by <= max.getY(); by++) {
                            blocks[index++] = Block.getId(chunk.getBlockState(pos.set(bx, by, bz)));
                        }
                    }
                }
            }
        }
        return new ReplaySnapshot(min, max, blocks);
    }

    static BlockPos point(JsonArray values) {
        if (values == null || values.size() != 3) throw new IllegalArgumentException("Expected 3 integer coordinates");
        int[] abc = new int[3];
        for (int i = 0; i < 3; i++) {
            double value = Protocol.number(values.get(i), "coordinate", -29_999_984, 29_999_984);
            if (value != Math.rint(value)) throw new IllegalArgumentException("Bounds must be integers");
            abc[i] = (int) value;
        }
        return new BlockPos(abc[0], abc[1], abc[2]);
    }

    static JsonArray json(BlockPos pos) {
        var result = new JsonArray();
        result.add(pos.getX());
        result.add(pos.getY());
        result.add(pos.getZ());
        return result;
    }

    boolean contains(BlockPos pos) {
        return pos.getX() >= min.getX() && pos.getX() <= max.getX()
                && pos.getY() >= min.getY() && pos.getY() <= max.getY()
                && pos.getZ() >= min.getZ() && pos.getZ() <= max.getZ();
    }

    int state(BlockPos pos) {
        int height = max.getY() - min.getY() + 1;
        int depth = max.getZ() - min.getZ() + 1;
        return blocks[((pos.getX() - min.getX()) * depth + pos.getZ() - min.getZ()) * height
                + pos.getY() - min.getY()];
    }

    String save(Path directory) throws IOException {
        Files.createDirectories(directory);
        Path temporary = Files.createTempFile(directory, "snapshot-", ".tmp");
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (var out = new DataOutputStream(new java.security.DigestOutputStream(
                    new GZIPOutputStream(Files.newOutputStream(temporary)), digest))) {
                out.writeLong(min.asLong());
                out.writeLong(max.asLong());
                for (int state : blocks) out.writeInt(state);
            }
            String name = HexFormat.of().formatHex(digest.digest()) + ".world.gz";
            Path file = directory.resolve(name);
            if (!Files.exists(file)) Files.move(temporary, file, java.nio.file.StandardCopyOption.ATOMIC_MOVE);
            return name;
        } catch (NoSuchAlgorithmException e) {
            throw new IOException(e);
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    void apply(ServerLevel level) {
        var pos = new BlockPos.MutableBlockPos();
        int i = 0;
        for (int x = min.getX(); x <= max.getX(); x++) {
            for (int z = min.getZ(); z <= max.getZ(); z++) {
                var chunk = level.getChunk(x >> 4, z >> 4);
                for (int y = min.getY(); y <= max.getY(); y++) {
                    pos.set(x, y, z);
                    var state = Block.stateById(blocks[i++]);
                    if (chunk.getBlockState(pos) != state) level.setBlock(pos, state, Block.UPDATE_CLIENTS);
                }
            }
        }
    }
}
