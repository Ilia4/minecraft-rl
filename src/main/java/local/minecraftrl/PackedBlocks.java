package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Map;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.AirBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.phys.shapes.CollisionContext;

/** Reuse context-independent windows only within a single server-side snapshot. */
final class PackedBlocks {
    static final class Volume {
        private final int[] cells;
        private String encoded;

        Volume(int[] cells) {
            this.cells = cells;
        }

        String base64() {
            if (encoded == null) {
                var bytes = ByteBuffer.allocate(cells.length * Integer.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                bytes.asIntBuffer().put(cells);
                encoded = Base64.getEncoder().encodeToString(bytes.array());
            }
            return encoded;
        }

        JsonObject legacy(Settings settings) {
            var palette = new JsonArray();
            var indices = new JsonArray();
            var seen = new HashMap<Integer, Integer>();
            for (int cell : cells) {
                Integer slot = seen.get(cell);
                if (slot == null) {
                    int id = cell >>> 3;
                    var entry = new JsonArray();
                    entry.add(id);
                    entry.add(BuiltInRegistries.BLOCK.getKey(BuiltInRegistries.BLOCK.byId(id)).toString());
                    entry.add(cell & 7);
                    slot = palette.size();
                    seen.put(cell, slot);
                    palette.add(entry);
                }
                indices.add(slot);
            }
            var result = new JsonObject();
            result.add("shape", shape(settings));
            result.add("palette", palette);
            result.add("indices", indices);
            return result;
        }
    }

    private final ServerLevel level;
    private final Settings settings;
    private final Map<BlockPos, Volume> shared = new HashMap<>();
    private final Map<BlockState, Integer> staticCells = new IdentityHashMap<>();

    PackedBlocks(ServerLevel level, Settings settings) {
        this.level = level;
        this.settings = settings;
    }

    Volume capture(VirtualPlayer player) {
        BlockPos center = player.blockPosition();
        Volume existing = shared.get(center);
        if (existing != null) return existing;
        int sx = settings.sx(), sy = settings.sy(), sz = settings.sz();
        int originX = center.getX() - sx / 2;
        int originY = center.getY() - sy / 2;
        int originZ = center.getZ() - sz / 2;
        int firstX = originX >> 4, firstZ = originZ >> 4;
        int chunkWidth = ((originX + sx - 1) >> 4) - firstX + 1;
        int chunkDepth = ((originZ + sz - 1) >> 4) - firstZ + 1;
        var chunks = new LevelChunk[chunkWidth * chunkDepth];
        for (int x = 0; x < chunkWidth; x++) {
            for (int z = 0; z < chunkDepth; z++) {
                chunks[x * chunkDepth + z] = level.getChunkSource().getChunkNow(firstX + x, firstZ + z);
            }
        }
        var cells = new int[sx * sy * sz];
        var pos = new BlockPos.MutableBlockPos();
        var context = CollisionContext.of(player);
        boolean shareable = true;
        int index = 0;
        for (int x = originX; x < originX + sx; x++) {
            int row = ((x >> 4) - firstX) * chunkDepth - firstZ;
            for (int y = originY; y < originY + sy; y++) {
                for (int z = originZ; z < originZ + sz; z++) {
                    pos.set(x, y, z);
                    var chunk = chunks[row + (z >> 4)];
                    var state = chunk == null ? Blocks.VOID_AIR.defaultBlockState() : chunk.getBlockState(pos);
                    Class<?> type = state.getBlock().getClass();
                    if (type == Block.class || type == AirBlock.class) {
                        Integer packed = staticCells.get(state);
                        if (packed == null) {
                            packed = pack(state, pos, context);
                            staticCells.put(state, packed);
                        }
                        cells[index++] = packed;
                    } else {
                        shareable = false;
                        cells[index++] = pack(state, pos, context);
                    }
                }
            }
        }
        var volume = new Volume(cells);
        if (shareable) shared.put(center, volume);
        return volume;
    }

    private int pack(BlockState state, BlockPos pos, CollisionContext context) {
        return (BuiltInRegistries.BLOCK.getId(state.getBlock()) << 3)
                | Observation.flags(state, level, pos, context);
    }

    static JsonArray shape(Settings settings) {
        var shape = new JsonArray();
        shape.add(settings.sx());
        shape.add(settings.sy());
        shape.add(settings.sz());
        return shape;
    }
}
