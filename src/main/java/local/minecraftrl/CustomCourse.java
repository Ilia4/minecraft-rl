package local.minecraftrl;

import com.google.gson.JsonParser;
import com.mojang.serialization.Codec;
import com.mojang.serialization.JsonOps;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.phys.Vec3;

record CustomCourse(String dimension, BlockPos origin, BlockPos finish, List<BlockPos> checkpoints,
                    float yaw, float pitch, int fallY, Optional<BoundingBox> bounds) {
    private static final int MAX_CHECKPOINTS = 256;
    private static final int MAX_AREA_BLOCKS = 262_144;
    private static final Codec<CustomCourse> CODEC = RecordCodecBuilder.create(instance -> instance.group(
            Codec.STRING.fieldOf("dimension").forGetter(CustomCourse::dimension),
            BlockPos.CODEC.fieldOf("start").forGetter(CustomCourse::origin),
            BlockPos.CODEC.fieldOf("finish").forGetter(CustomCourse::finish),
            BlockPos.CODEC.listOf(0, MAX_CHECKPOINTS).fieldOf("checkpoints").forGetter(CustomCourse::checkpoints),
            Codec.floatRange(-180, 180).fieldOf("yaw").forGetter(CustomCourse::yaw),
            Codec.floatRange(-90, 90).fieldOf("pitch").forGetter(CustomCourse::pitch),
            Codec.INT.fieldOf("fall_y").forGetter(CustomCourse::fallY),
            BoundingBox.CODEC.optionalFieldOf("bounds").forGetter(CustomCourse::bounds)
    ).apply(instance, CustomCourse::new));

    CustomCourse {
        checkpoints = List.copyOf(checkpoints);
    }

    static CustomCourse scan(ServerLevel level, BlockPos a, BlockPos b, float yaw, float pitch, Integer fallY) {
        BlockPos min = new BlockPos(Math.min(a.getX(), b.getX()), Math.min(a.getY(), b.getY()), Math.min(a.getZ(), b.getZ()));
        BlockPos max = new BlockPos(Math.max(a.getX(), b.getX()), Math.max(a.getY(), b.getY()), Math.max(a.getZ(), b.getZ()));
        checkPosition(level, min);
        checkPosition(level, max);
        long volume = (max.getX() - min.getX() + 1L) * (max.getY() - min.getY() + 1L) * (max.getZ() - min.getZ() + 1L);
        int firstX = min.getX() >> 4;
        int firstZ = min.getZ() >> 4;
        int lastX = max.getX() >> 4;
        int lastZ = max.getZ() >> 4;
        if (volume > MAX_AREA_BLOCKS || (lastX - firstX + 1L) * (lastZ - firstZ + 1L) > 64) {
            throw new IllegalArgumentException("Search area exceeds 262144 blocks or 64 chunks");
        }
        for (int x = firstX; x <= lastX; x++) {
            for (int z = firstZ; z <= lastZ; z++) {
                if (level.getChunkSource().getChunkNow(x, z) == null) {
                    throw new IllegalArgumentException("Search area includes an unloaded chunk at " + x + ", " + z);
                }
            }
        }
        BlockPos start = null;
        var finishes = new ArrayList<BlockPos>();
        var checkpoints = new ArrayList<BlockPos>();
        for (BlockPos pos : BlockPos.betweenClosed(min, max)) {
            var state = level.getBlockState(pos);
            if (state.is(Blocks.LAPIS_BLOCK)) {
                if (start != null) throw new IllegalArgumentException("Expected exactly one lapis start block");
                start = pos.immutable();
            } else if (state.is(Blocks.EMERALD_BLOCK)) {
                finishes.add(pos.immutable());
            } else if (state.is(Blocks.GOLD_BLOCK)) {
                if (checkpoints.size() == MAX_CHECKPOINTS) {
                    throw new IllegalArgumentException("Maximum of 256 gold checkpoints");
                }
                checkpoints.add(pos.immutable());
            }
        }
        if (start == null || finishes.isEmpty()) {
            throw new IllegalArgumentException("Expected one lapis start block and at least one emerald finish block");
        }
        var center = BoundingBox.encapsulatingPositions(finishes).orElseThrow().getCenter();
        var finish = finishes.stream().min(Comparator.comparingDouble(center::distSqr)).orElseThrow();
        int threshold = fallY == null ? min.getY() - 3 : fallY;
        var course = new CustomCourse(dimension(level), start, finish, checkpoints, yaw, pitch, threshold,
                Optional.of(BoundingBox.fromCorners(min, max)));
        course.validateMarkers(level);
        return course;
    }

    void validateMarkers(ServerLevel level) {
        if (!dimension.equals(dimension(level))) {
            throw new IllegalArgumentException("Open the registered dimension " + dimension);
        }
        checkPosition(level, origin);
        checkPosition(level, origin.above(2));
        checkPosition(level, finish);
        if (bounds.isPresent() && (!bounds.get().isInside(origin) || !bounds.get().isInside(finish))) {
            throw new IllegalArgumentException("Start and finish must be inside the registered course bounds");
        }
        if (!level.getBlockState(origin).is(Blocks.LAPIS_BLOCK)) {
            throw new IllegalArgumentException("Registered lapis start block is missing at " + origin.toShortString());
        }
        if (!level.getBlockState(finish).is(Blocks.EMERALD_BLOCK)) {
            throw new IllegalArgumentException("Registered emerald finish block is missing at " + finish.toShortString());
        }
        if (!level.getBlockState(origin.above()).isAir() || !level.getBlockState(origin.above(2)).isAir()) {
            throw new IllegalArgumentException("Leave two air blocks above the lapis start");
        }
        if (fallY > Math.min(origin.getY(), finish.getY()) + 1) {
            throw new IllegalArgumentException("fall_y must be at or below both marker surfaces");
        }
    }

    boolean landedOnFinish(Player player) {
        return player.onGround() && player.mainSupportingBlockPos.filter(pos -> isFinishSupport(player, pos)).isPresent();
    }

    private boolean isFinishSupport(Player player, BlockPos support) {
        var level = player.level();
        if (!level.getBlockState(support).is(Blocks.EMERALD_BLOCK)) return false;
        if (bounds.isPresent()) return bounds.get().isInside(support);
        if (support.equals(finish)) return true;

        // Old registrations stored the finish anchor but omitted the original scan bounds.
        boolean[] connected = {false};
        BlockPos.breadthFirstTraversal(support, MAX_AREA_BLOCKS, MAX_AREA_BLOCKS,
                (pos, next) -> {
                    for (Direction side : Direction.values()) next.accept(pos.relative(side));
                }, pos -> {
                    if (!level.hasChunkAt(pos) || !level.getBlockState(pos).is(Blocks.EMERALD_BLOCK)) {
                        return BlockPos.TraversalNodeStatus.SKIP;
                    }
                    if (pos.equals(finish)) {
                        connected[0] = true;
                        return BlockPos.TraversalNodeStatus.STOP;
                    }
                    return BlockPos.TraversalNodeStatus.ACCEPT;
                });
        return connected[0];
    }

    private static void checkPosition(ServerLevel level, BlockPos pos) {
        if (Math.abs((long) pos.getX()) >= 30_000_000 || Math.abs((long) pos.getZ()) >= 30_000_000
                || level.isOutsideBuildHeight(pos) || !level.getWorldBorder().isWithinBounds(pos)) {
            throw new IllegalArgumentException("Coordinates outside the world: " + pos.toShortString());
        }
    }

    static String dimension(net.minecraft.world.level.Level level) {
        return level.dimension().identifier().toString();
    }

    Vec3 start() {
        return Vec3.atBottomCenterOf(origin.above());
    }

    Vec3 goal() {
        return Vec3.atBottomCenterOf(finish.above());
    }

    static CustomCourse load(MinecraftServer server) {
        Path path = path(server);
        if (!Files.isRegularFile(path)) {
            throw new IllegalArgumentException("Custom course is not registered. Use /rl setup <from> <to> [fall_y]");
        }
        try {
            if (Files.size(path) > 65536) throw new IOException("File too large");
            try (var reader = Files.newBufferedReader(path)) {
                return CODEC.parse(JsonOps.INSTANCE, JsonParser.parseReader(reader)).getOrThrow();
            }
        } catch (IOException | RuntimeException e) {
            throw new IllegalArgumentException("Could not read the custom course. Register it again with /rl setup", e);
        }
    }

    void save(MinecraftServer server) throws IOException {
        Path path = path(server);
        Path temporary = Files.createTempFile(path.getParent(), "minecraft-rl-course-", ".tmp");
        try {
            Files.writeString(temporary, CODEC.encodeStart(JsonOps.INSTANCE, this).getOrThrow().toString());
            Files.move(temporary, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    private static Path path(MinecraftServer server) {
        return server.getWorldPath(LevelResource.ROOT).resolve("minecraft-rl-course.json");
    }
}
