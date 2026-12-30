package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.BitSet;
import java.util.HashMap;
import java.util.Map;
import net.minecraft.world.entity.player.Player;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.shapes.CollisionContext;

final class Observation {
    private Observation() {}

    static JsonObject capture(Player player, Settings settings, long tick, CustomCourse course, BitSet visited,
                              GeneratedCourse generated) {
        JsonObject result = captureState(player, tick, course, visited, generated);
        result.add("blocks", blocks(player, settings));
        return result;
    }

    static JsonObject captureState(Player player, long tick, CustomCourse course, BitSet visited,
                                   GeneratedCourse generated) {
        JsonObject result = new JsonObject();
        JsonObject state = new JsonObject();
        state.add("position", Protocol.vector(player.position()));
        state.add("velocity", Protocol.vector(player.getDeltaMovement()));
        state.addProperty("yaw", player.getYRot());
        state.addProperty("pitch", player.getXRot());
        state.addProperty("on_ground", player.onGround());
        state.addProperty("sprinting", player.isSprinting());
        state.addProperty("sneaking", player.isCrouching());
        state.addProperty("horizontal_collision", player.horizontalCollision);
        state.addProperty("vertical_collision", player.verticalCollision);
        state.addProperty("health", player.getHealth());
        state.addProperty("max_health", player.getMaxHealth());
        state.addProperty("food", player.getFoodData().getFoodLevel());
        state.addProperty("fall_distance", player.fallDistance);
        state.addProperty("alive", player.isAlive());
        state.addProperty("tick", tick);
        state.addProperty("world_tick", player.level().getGameTime());
        state.addProperty("slot", player.getInventory().getSelectedSlot());
        result.add("player", state);
        if (player.onGround() && player.mainSupportingBlockPos.isPresent()) {
            var pos = player.mainSupportingBlockPos.get();
            var block = observedBlock(player.level(), pos);
            if (!block.isAir()) {
                var support = new JsonArray(5);
                support.add(pos.getX());
                support.add(pos.getY());
                support.add(pos.getZ());
                support.add(BuiltInRegistries.BLOCK.getId(block.getBlock()));
                if (generated != null) support.add(generated.platformId(pos, block.getBlock()));
                result.add("support", support);
            }
        }
        if (course != null) {
            var delta = course.goal().subtract(player.position());
            var navigation = new JsonObject();
            navigation.add("goal_delta", Protocol.vector(delta));
            navigation.addProperty("distance", delta.length());
            double bearing = delta.x == 0 && delta.z == 0 ? 0
                    : Mth.wrapDegrees(Math.toDegrees(Math.atan2(-delta.x, delta.z)) - player.getYRot());
            navigation.addProperty("bearing", bearing);
            var checkpoints = new JsonArray();
            for (int i = 0; i < course.checkpoints().size(); i++) checkpoints.add(visited.get(i));
            navigation.add("checkpoints", checkpoints);
            result.add("navigation", navigation);
        }
        return result;
    }

    static JsonObject blocks(Player player, Settings settings) {
        BlockPos center = player.blockPosition();
        var level = player.level();
        var palette = new JsonArray();
        var indices = new JsonArray();
        Map<Long, Integer> seen = new HashMap<>();
        var shape = new JsonArray();
        shape.add(settings.sx());
        shape.add(settings.sy());
        shape.add(settings.sz());
        int hx = settings.sx() / 2;
        int hy = settings.sy() / 2;
        int hz = settings.sz() / 2;
        var pos = new BlockPos.MutableBlockPos();
        var context = CollisionContext.of(player);
        for (int x = -hx; x <= hx; x++) {
            for (int y = -hy; y <= hy; y++) {
                for (int z = -hz; z <= hz; z++) {
                    pos.setWithOffset(center, x, y, z);
                    var state = observedBlock(level, pos);
                    int id = BuiltInRegistries.BLOCK.getId(state.getBlock());
                    int flags = flags(state, level, pos, context);
                    long key = ((long) id << 3) | flags;
                    int index = seen.computeIfAbsent(key, ignored -> {
                        JsonArray entry = new JsonArray();
                        entry.add(id);
                        entry.add(BuiltInRegistries.BLOCK.getKey(state.getBlock()).toString());
                        entry.add(flags);
                        palette.add(entry);
                        return palette.size() - 1;
                    });
                    indices.add(index);
                }
            }
        }
        JsonObject result = new JsonObject();
        result.add("shape", shape);
        result.add("palette", palette);
        result.add("indices", indices);
        return result;
    }

    private static BlockState observedBlock(Level level, BlockPos pos) {
        if (level instanceof ServerLevel serverLevel) {
            var chunk = serverLevel.getChunkSource().getChunkNow(pos.getX() >> 4, pos.getZ() >> 4);
            return chunk == null ? Blocks.VOID_AIR.defaultBlockState() : chunk.getBlockState(pos);
        }
        return level.getBlockState(pos);
    }

    static int flags(BlockState state, Level level, BlockPos pos, CollisionContext context) {
        return (state.getCollisionShape(level, pos, context).isEmpty() ? 0 : 1)
                | (state.isAir() ? 2 : 0) | (state.getFluidState().isEmpty() ? 0 : 4);
    }
}
