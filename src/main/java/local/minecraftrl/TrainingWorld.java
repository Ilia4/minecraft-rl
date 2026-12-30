package local.minecraftrl;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.WeakHashMap;
import local.minecraftrl.mixin.LivingEntityAccessor;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.world.entity.player.Player;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.phys.Vec3;

final class TrainingWorld {
    static final String SAVE_ID = "parkour-rl";
    private static final Map<IntegratedServer, Map<BlockPos, BlockState>> PLATFORMS =
            Collections.synchronizedMap(new WeakHashMap<>());
    private boolean opened;

    void maybeOpen(Minecraft minecraft) {
        if (opened || !Boolean.getBoolean("minecraft.rl.testWorld")
                || !(minecraft.gui.screen() instanceof TitleScreen title)) {
            return;
        }
        opened = true;
        minecraft.options.pauseOnLostFocus = false;
        var flows = minecraft.createWorldOpenFlows();
        if (minecraft.getLevelSource().levelExists(SAVE_ID)) {
            flows.openWorld(SAVE_ID, () -> minecraft.gui.setScreen(title));
        } else {
            var settings = new LevelSettings(SAVE_ID, GameType.ADVENTURE,
                    LevelSettings.DifficultySettings.DEFAULT, false, WorldDataConfiguration.DEFAULT);
            long seed = Long.getLong("minecraft.rl.worldSeed", 2026L);
            flows.createFreshLevel(SAVE_ID, settings, new WorldOptions(seed, false, false),
                    WorldPresets::createNormalWorldDimensions, title);
        }
    }

    static IntegratedServer eligible(Minecraft minecraft) {
        var server = minecraft.getSingleplayerServer();
        var connection = minecraft.getConnection();
        if (server == null || server.isPublished() || minecraft.player == null || minecraft.level == null
                || connection == null) {
            return null;
        }
        return server;
    }

    static boolean isGapWorld(IntegratedServer server, Level level) {
        return level.dimension().equals(Level.OVERWORLD)
                && server.getWorldPath(LevelResource.ROOT).normalize().getFileName().toString().equals(SAVE_ID);
    }

    static void reset(IntegratedServer server, UUID playerId, Settings.Course course, CustomCourse custom, CurriculumSpawn spawn) {
        ServerPlayer player = server.getPlayerList().getPlayer(playerId);
        if (server.isPublished() || player == null) {
            throw new IllegalStateException("Training player left the private world");
        }
        var level = player.level();
        if (custom == null) {
            if (!isGapWorld(server, level)) throw new IllegalStateException("Open the parkour-rl overworld for gap mode");
            build(server, level, course);
        } else {
            custom.validateMarkers(level);
            if (spawn != null) spawn.validate(level, custom);
        }
        if (!player.isAlive()) {
            player = server.getPlayerList().respawn(player, false, Entity.RemovalReason.KILLED);
        }
        restore(player);
        player.getFoodData().setFoodLevel(20);
        player.getFoodData().setSaturation(5);
        player.removeAllEffects();
        player.clearFire();
        player.setRemainingFireTicks(0);
        player.stopRiding();
        if (custom != null) {
            player.getAbilities().flying = false;
            player.onUpdateAbilities();
        }
        Vec3 start = custom == null ? course.start() : custom.start();
        float yaw = custom == null ? course.yaw() : custom.yaw();
        float pitch = custom == null ? 0 : custom.pitch();
        if (spawn != null) {
            start = spawn.position();
            yaw = spawn.yaw();
            pitch = spawn.pitch();
        }
        if (player.level() == level) {
            player.connection.teleport(start.x, start.y, start.z, yaw, pitch);
        } else {
            player.teleportTo(level, start.x, start.y, start.z, java.util.Set.of(), yaw, pitch, true);
        }
    }

    static void restore(net.minecraft.world.entity.player.Player player) {
        player.setDeltaMovement(Vec3.ZERO);
        player.setSwimming(false);
        player.setHealth(player.getMaxHealth());
        player.fallDistance = 0;
        player.setSprinting(false);
        player.setShiftKeyDown(false);
        player.setJumping(false);
        player.setPose(Pose.STANDING);
        player.stopUsingItem();
        player.getInventory().setSelectedSlot(0);
        ((LivingEntityAccessor) player).rlSetJumpDelay(0);
        player.setOnGround(true);
        player.horizontalCollision = false;
        player.verticalCollision = false;
        player.verticalCollisionBelow = false;
    }

    static boolean landedOnFinish(Player player, Settings.Course course) {
        return player.onGround() && player.mainSupportingBlockPos
                .filter(course::isFinishBlock)
                .filter(pos -> player.level().getBlockState(pos).is(Blocks.EMERALD_BLOCK))
                .isPresent();
    }

    static void build(IntegratedServer server, net.minecraft.server.level.ServerLevel level,
                              Settings.Course course) {
        if (level.isOutsideBuildHeight(course.origin().below(6))
                || level.isOutsideBuildHeight(course.origin().above(2))) {
            throw new IllegalArgumentException("Course outside build height");
        }
        Map<BlockPos, BlockState> previous = PLATFORMS.getOrDefault(server, Map.of());
        Map<BlockPos, BlockState> floor = new LinkedHashMap<>();
        for (int forward = -3; forward <= course.lastFinishRow(); forward++) {
            for (int side = -Settings.Course.HALF_WIDTH; side <= Settings.Course.HALF_WIDTH; side++) {
                BlockPos pos = course.floor(forward, side);
                boolean gap = forward > 0 && forward < course.firstFinishRow();
                if (gap) {
                    for (int depth = 0; depth <= 6; depth++) {
                        requireAir(level, pos.below(depth), previous);
                    }
                } else {
                    BlockState desired = (forward <= 0 ? Blocks.LAPIS_BLOCK : Blocks.EMERALD_BLOCK)
                            .defaultBlockState();
                    var state = level.getBlockState(pos);
                    if (!state.isAir() && state != desired && state != previous.get(pos)) {
                        throw new IllegalArgumentException("Course overlaps a block at " + pos.toShortString());
                    }
                    floor.put(pos, desired);
                }
                requireAir(level, pos.above(), previous);
                requireAir(level, pos.above(2), previous);
            }
        }
        previous.forEach((pos, expected) -> {
            if (!floor.containsKey(pos) && level.getBlockState(pos) == expected) {
                level.setBlockAndUpdate(pos, Blocks.AIR.defaultBlockState());
            }
        });
        floor.forEach((pos, block) -> {
            if (level.getBlockState(pos) != block) {
                level.setBlockAndUpdate(pos, block);
            }
        });
        PLATFORMS.put(server, floor);
    }

    private static void requireAir(net.minecraft.server.level.ServerLevel level, BlockPos pos,
                                   Map<BlockPos, BlockState> previous) {
        BlockState state = level.getBlockState(pos);
        if (!state.isAir() && state != previous.get(pos)) {
            throw new IllegalArgumentException("Course needs empty space at " + pos.toShortString());
        }
    }
}
