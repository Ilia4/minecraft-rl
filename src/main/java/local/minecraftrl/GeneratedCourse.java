package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SplittableRandom;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.TicketType;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.phys.Vec3;

record GeneratedCourse(CustomCourse course, JsonObject metadata, List<Action> proof,
                       Map<BlockPos, PlatformBlock> platformBlocks, boolean wideFinish) {
    private static final int PLACEMENT_FLAGS = Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE;
    private static final int CHUNK_MARGIN = 4;
    private static final Direction[] HEADINGS = {Direction.EAST, Direction.SOUTH, Direction.WEST, Direction.NORTH};
    private static final Action IDLE = action(false, false, 0);
    private static final Action RUN = action(true, false, 0);
    private static final Action JUMP = action(true, true, 0);
    private static final int MAX_ATTEMPTS = 24;
    private static final int ROUTE_ATTEMPTS = 5;
    // Strategies tried by the V9.1 diagonal proof: sprint jumps for longer gaps,
    // walking jumps for short single-block gaps, with three air-control cutoffs.
    private record MoveMode(boolean sprint, double stopDistance) {}
    private static final MoveMode[] PROOF_MODES = {
            new MoveMode(true, 0.60), new MoveMode(true, 0.30), new MoveMode(true, 0.0),
            new MoveMode(false, 0.60), new MoveMode(false, 0.30), new MoveMode(false, 0.0)
    };

    private record PlatformBlock(int index, Block block) {}

    int platformId(BlockPos support, Block block) {
        var entry = platformBlocks.get(support);
        return entry != null && entry.block == block ? entry.index : -1;
    }

    boolean landedOnFinish(Player player) {
        return wideFinish ? course.landedOnFinish(player) : isFinish(course, player);
    }

    private static boolean isFinish(CustomCourse course, Player player) {
        if (!course.landedOnFinish(player)) return false;
        var support = player.mainSupportingBlockPos.orElseThrow();
        var finish = course.finish();
        return support.getY() == finish.getY() && Math.abs(support.getX() - finish.getX()) <= 1
                && Math.abs(support.getZ() - finish.getZ()) <= 1;
    }

    record Options(long seed, String difficulty, int count, int minSize, int maxSize,
                   int minGap, int maxGap, int minRise, int maxRise, double turns,
                   JsonObject layout, float startYaw, double diagonalFraction, int attempt) {
        boolean v2() {
            return layout != null;
        }

        static Options parse(JsonObject request) {
            long seed;
            try {
                seed = Long.parseLong(Protocol.string(request, "seed"));
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("seed must be a signed 64-bit integer", e);
            }
            if (request.has("layout")) {
                return parseLayout(request, seed);
            }
            String difficulty = request.has("difficulty") ? Protocol.string(request, "difficulty") : "medium";
            int[] p = switch (difficulty) {
                case "easy" -> new int[] {4, 6, 1, 2, 0, 0, 15};
                case "medium" -> new int[] {2, 4, 1, 3, -1, 1, 35};
                case "hard" -> new int[] {1, 2, 2, 3, -2, 1, 60};
                default -> throw new IllegalArgumentException("difficulty must be easy, medium or hard");
            };
            int count = Protocol.integer(request, "platforms", 10, 2, 32);
            int minSize = Protocol.integer(request, "min_size", p[0], 1, 9);
            int maxSize = Protocol.integer(request, "max_size", p[1], 1, 9);
            int minGap = Protocol.integer(request, "min_gap", p[2], 1, 3);
            int maxGap = Protocol.integer(request, "max_gap", p[3], 1, 3);
            int minRise = Protocol.integer(request, "min_height_delta", p[4], -2, 1);
            int maxRise = Protocol.integer(request, "max_height_delta", p[5], -2, 1);
            double turns = Protocol.number(request, "turn_probability", p[6] / 100.0, 0, 1);
            if (minSize > maxSize || minGap > maxGap || minRise > maxRise) {
                throw new IllegalArgumentException("Minimum generation parameters must not exceed maxima");
            }
            return new Options(seed, difficulty, count, minSize, maxSize, minGap, maxGap, minRise, maxRise,
                    turns, null, 0f, 0.0, 0);
        }

        private static Options parseLayout(JsonObject request, long seed) {
            if (!(request.get("layout") instanceof JsonObject layout)) {
                throw new IllegalArgumentException("layout must be an object");
            }
            String difficulty = request.has("difficulty") ? Protocol.string(request, "difficulty") : "easy";
            int[] p = switch (difficulty) {
                case "easy" -> new int[] {3, 4, 1, 1, 0, 0, 15};
                case "medium" -> new int[] {2, 2, 2, 2, 0, 0, 50};
                case "hard" -> new int[] {1, 1, 1, 2, 0, 0, 60};
                case "advanced" -> new int[] {2, 3, 1, 2, -1, 1, 80};
                default -> throw new IllegalArgumentException("difficulty must be easy, medium, hard or advanced");
            };
            int count = Protocol.integer(request, "platforms", 8, 2, 32);
            int minSize = Protocol.integer(request, "min_size", p[0], 1, 9);
            int maxSize = Protocol.integer(request, "max_size", p[1], 1, 9);
            int minGap = Protocol.integer(request, "min_gap", p[2], 1, 3);
            int maxGap = Protocol.integer(request, "max_gap", p[3], 1, 3);
            int minRise = Protocol.integer(request, "min_height_delta", p[4], -2, 1);
            int maxRise = Protocol.integer(request, "max_height_delta", p[5], -2, 1);
            double turns = Protocol.number(request, "turn_probability", p[6] / 100.0, 0, 1);
            if (minSize > maxSize || minGap > maxGap || minRise > maxRise) {
                throw new IllegalArgumentException("Minimum generation parameters must not exceed maxima");
            }
            double diagonalFraction = Protocol.number(request, "diagonal_fraction", 0.8, 0, 1);
            double startYaw = Protocol.number(request, "start_yaw", 0.0, -1_000_000, 1_000_000);
            int attempt = Protocol.integer(request, "generation_attempt", 0, 0, 1_000_000);
            if (!(layout.get("platforms") instanceof JsonArray platforms) || platforms.size() != count) {
                throw new IllegalArgumentException("layout.platforms must contain platform_count entries");
            }
            if (!(layout.get("task_yaws") instanceof JsonArray yaws) || yaws.size() != count - 1) {
                throw new IllegalArgumentException("layout.task_yaws must contain platform_count - 1 entries");
            }
            return new Options(seed, difficulty, count, minSize, maxSize, minGap, maxGap, minRise, maxRise,
                    turns, layout, (float) startYaw, diagonalFraction, attempt);
        }

        JsonObject json() {
            var result = new JsonObject();
            result.addProperty("seed", seed);
            result.addProperty("difficulty", difficulty);
            result.addProperty("platform_count", count);
            result.addProperty("min_size", minSize);
            result.addProperty("max_size", maxSize);
            result.addProperty("min_gap", minGap);
            result.addProperty("max_gap", maxGap);
            result.addProperty("min_height_delta", minRise);
            result.addProperty("max_height_delta", maxRise);
            result.addProperty("turn_probability", turns);
            if (v2()) {
                result.addProperty("diagonal_fraction", diagonalFraction);
                result.addProperty("start_yaw", startYaw);
                result.addProperty("generation_attempt", attempt);
            }
            return result;
        }
    }

    private record Platform(int x, int y, int z, int size) {
        int maxX() { return x + size - 1; }
        int maxZ() { return z + size - 1; }

        BoundingBox box() { return new BoundingBox(x, y, z, maxX(), y, maxZ()); }

        BlockPos center() { return new BlockPos(x + size / 2, y, z + size / 2); }

        boolean overlaps(Platform other) {
            return x <= other.maxX() && maxX() >= other.x && z <= other.maxZ() && maxZ() >= other.z;
        }

        boolean supports(VirtualPlayer player) {
            return player.onGround() && player.mainSupportingBlockPos.filter(box()::isInside).isPresent();
        }

        double edge(Direction direction) {
            return switch (direction) {
                case EAST -> maxX() + 1;
                case WEST -> -x;
                case SOUTH -> maxZ() + 1;
                case NORTH -> -z;
                default -> throw new IllegalArgumentException("Horizontal direction required");
            };
        }
    }

    static final class Arena {
        // Loading only and distinct from vanilla tickets. Route chunks are not saved as force-loaded.
        private static final TicketType LOAD = new TicketType(0, 2 | 32);
        private Map<BlockPos, BlockState> owned;
        private Set<ChunkPos> retained = Set.of();

        GeneratedCourse replace(ServerLevel level, Options options) {
            long started = System.nanoTime();
            var removed = new LinkedHashMap<BlockPos, BlockState>();
            var touched = new LinkedHashMap<BlockPos, BlockState>();
            var loaded = new HashSet<>(retained);
            var random = new SplittableRandom(options.seed());
            boolean committed = false;
            try {
                if (owned == null) owned = readOwnership(level);
                for (var entry : owned.entrySet()) {
                    var pos = entry.getKey();
                    load(level, loaded, Set.of(new ChunkPos(pos.getX() >> 4, pos.getZ() >> 4)));
                    if (level.getBlockState(entry.getKey()).equals(entry.getValue())) {
                        level.setBlock(entry.getKey(), Blocks.AIR.defaultBlockState(), PLACEMENT_FLAGS);
                        removed.put(entry.getKey(), entry.getValue());
                    }
                }
                if (options.v2()) {
                    var plan = new ExplicitPlanner(level, options, touched, loaded);
                    var result = plan.build();
                    if (result == null) {
                        throw new IllegalArgumentException(
                                "No physically verified route for the provided layout; shorten gaps or widen platforms");
                    }
                    var keep = chunks(result.course.bounds().orElseThrow(), CHUNK_MARGIN);
                    load(level, loaded, keep);
                    saveOwnership(level, touched);
                    owned = Map.copyOf(touched);
                    retained = keep;
                    result.metadata.addProperty("generation_ms", (System.nanoTime() - started) / 1e6);
                    committed = true;
                    return result;
                }
                for (int attempt = 0; attempt < ROUTE_ATTEMPTS; attempt++) {
                    var plan = new Planner(level, options, random.split(), touched, loaded);
                    var result = plan.build();
                    if (result != null) {
                        var keep = chunks(result.course.bounds().orElseThrow(), CHUNK_MARGIN);
                        load(level, loaded, keep);
                        saveOwnership(level, touched);
                        owned = Map.copyOf(touched);
                        retained = keep;
                        result.metadata.addProperty("generation_ms", (System.nanoTime() - started) / 1e6);
                        committed = true;
                        return result;
                    }
                    clear(level, touched);
                }
                throw new IllegalArgumentException("No physically verified route for these parameters; shorten gaps, lower rises or widen platforms");
            } catch (IOException e) {
                throw new IllegalStateException("Could not read or save generated block ownership", e);
            } finally {
                if (!committed) {
                    clear(level, touched);
                    removed.forEach((pos, state) -> {
                        if (level.getBlockState(pos).isAir()) level.setBlock(pos, state, PLACEMENT_FLAGS);
                    });
                }
                for (ChunkPos chunk : loaded) {
                    if (!retained.contains(chunk)) level.getChunkSource().removeTicketWithRadius(LOAD, chunk, 0);
                }
            }
        }

        private static Path ledger(ServerLevel level) {
            var name = HexFormat.of().formatHex(CustomCourse.dimension(level).getBytes(StandardCharsets.UTF_8));
            return level.getServer().getWorldPath(LevelResource.ROOT).resolve("minecraft-rl-generated-" + name + ".json");
        }

        private static Map<BlockPos, BlockState> readOwnership(ServerLevel level) throws IOException {
            Path file = ledger(level);
            if (!Files.exists(file)) return Map.of();
            if (Files.size(file) > 160_000) throw new IOException("Generated ownership file is too large");
            try (var reader = Files.newBufferedReader(file)) {
                var result = new LinkedHashMap<BlockPos, BlockState>();
                for (var item : JsonParser.parseReader(reader).getAsJsonArray()) {
                    var row = item.getAsJsonArray();
                    if (row.size() != 2 || result.size() >= 32 * 82) throw new IOException("Invalid ownership row");
                    var pos = ReplaySnapshot.point(row.get(0).getAsJsonArray());
                    var state = switch (row.get(1).getAsString()) {
                        case "start" -> Blocks.LAPIS_BLOCK.defaultBlockState();
                        case "finish" -> Blocks.EMERALD_BLOCK.defaultBlockState();
                        case "floor" -> Blocks.SMOOTH_STONE.defaultBlockState();
                        case "barrier" -> Blocks.POLISHED_DEEPSLATE.defaultBlockState();
                        default -> throw new IOException("Invalid generated block type");
                    };
                    if (Math.abs(pos.getX() - 64) > 400 || Math.abs(pos.getZ() - 64) > 400
                            || level.isOutsideBuildHeight(pos) || result.put(pos, state) != null) {
                        throw new IOException("Invalid generated block position");
                    }
                }
                return result;
            } catch (RuntimeException e) {
                throw new IOException("Invalid generated ownership file", e);
            }
        }

        private static void saveOwnership(ServerLevel level, Map<BlockPos, BlockState> blocks) throws IOException {
            var items = new JsonArray();
            blocks.forEach((pos, state) -> {
                var row = new JsonArray();
                row.add(ReplaySnapshot.json(pos));
                row.add(state.is(Blocks.LAPIS_BLOCK) ? "start" : state.is(Blocks.EMERALD_BLOCK) ? "finish"
                        : state.is(Blocks.POLISHED_DEEPSLATE) ? "barrier" : "floor");
                items.add(row);
            });
            Path file = ledger(level);
            Path temp = Files.createTempFile(file.getParent(), "minecraft-rl-generated-", ".tmp");
            try {
                Files.writeString(temp, items.toString());
                Files.move(temp, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } finally {
                Files.deleteIfExists(temp);
            }
        }

        private static Set<ChunkPos> chunks(BoundingBox box, int margin) {
            var result = new HashSet<ChunkPos>();
            for (int x = (box.minX() - margin) >> 4; x <= (box.maxX() + margin) >> 4; x++) {
                for (int z = (box.minZ() - margin) >> 4; z <= (box.maxZ() + margin) >> 4; z++) {
                    result.add(new ChunkPos(x, z));
                }
            }
            return result;
        }

        private static void load(ServerLevel level, Set<ChunkPos> loaded, Set<ChunkPos> needed) {
            for (var chunk : needed) {
                if (loaded.add(chunk)) {
                    level.getChunkSource().addTicketWithRadius(LOAD, chunk, 0);
                    level.getChunk(chunk.x(), chunk.z());
                }
            }
        }

        private static void clear(ServerLevel level, Map<BlockPos, BlockState> placed) {
            placed.forEach((pos, state) -> {
                if (level.getBlockState(pos).equals(state)) level.setBlock(pos, Blocks.AIR.defaultBlockState(), PLACEMENT_FLAGS);
            });
            placed.clear();
        }
    }

    private static final class Planner {
        private final ServerLevel level;
        private final Options options;
        private final SplittableRandom random;
        private final Map<BlockPos, BlockState> placed;
        private final Set<ChunkPos> loaded;
        private final List<Platform> platforms = new ArrayList<>();
        private final List<BlockPos> obstacles = new ArrayList<>();
        private final List<Action> proof = new ArrayList<>();
        private VirtualPlayer player;
        private Direction heading;
        private float startYaw;

        Planner(ServerLevel level, Options options, SplittableRandom random, Map<BlockPos, BlockState> placed,
                Set<ChunkPos> loaded) {
            this.level = level;
            this.options = options;
            this.random = random;
            this.placed = placed;
            this.loaded = loaded;
        }

        GeneratedCourse build() {
            int size = choose(options.minSize, options.maxSize);
            int baseY = Math.min(250, level.getMaxY() - 24);
            var first = new Platform(64 - size / 2, baseY, 64 - size / 2, size);
            heading = HEADINGS[random.nextInt(HEADINGS.length)];
            startYaw = heading.toYRot();
            platforms.add(first);
            place(first, true, false);
            player = fromStart();
            // After a reset the first idle tick starts applying gravity, then Minecraft finds its support.
            advance(proof, IDLE);
            advance(proof, IDLE);
            if (!first.supports(player)) return null;
            for (int index = 1; index < options.count; index++) {
                boolean last = index == options.count - 1;
                if (!extend(last)) return null;
            }
            var finish = platforms.getLast().center();
            var bounds = BoundingBox.encapsulatingBoxes(platforms.stream().map(Platform::box).toList()).orElseThrow();
            int floor = bounds.minY() - 4;
            long snapshotVolume = (bounds.getXSpan() + 6L) * (bounds.getYSpan() + 13L) * (bounds.getZSpan() + 6L);
            if (snapshotVolume > 2_000_000) return null;
            var course = new CustomCourse(CustomCourse.dimension(level), first.center(), finish, List.of(),
                    Mth.wrapDegrees(startYaw), 0, floor, Optional.of(bounds));
            course.validateMarkers(level);
            if (!verify(course)) return null;
            if (options.difficulty.equals("hard")) {
                addObstacles(course);
                for (BlockPos obstacle : obstacles) bounds = BoundingBox.encapsulating(bounds, new BoundingBox(obstacle));
                course = new CustomCourse(course.dimension(), course.origin(), course.finish(), course.checkpoints(),
                        course.yaw(), course.pitch(), course.fallY(), Optional.of(bounds));
            }
            return new GeneratedCourse(course, metadata(course, bounds), List.copyOf(proof), indexPlatformBlocks(), false);
        }

        private Map<BlockPos, PlatformBlock> indexPlatformBlocks() {
            var result = new HashMap<BlockPos, PlatformBlock>();
            for (int i = 0; i < platforms.size(); i++) {
                var platform = platforms.get(i);
                for (BlockPos pos : BlockPos.betweenClosed(platform.x, platform.y, platform.z,
                        platform.maxX(), platform.y, platform.maxZ())) {
                    result.put(pos.immutable(), new PlatformBlock(i, placed.get(pos).getBlock()));
                }
                for (BlockPos pos : obstacles) {
                    if (platform.box().isInside(pos.below())) {
                        result.put(pos, new PlatformBlock(i, placed.get(pos).getBlock()));
                    }
                }
            }
            return Map.copyOf(result);
        }

        private boolean verify(CustomCourse course) {
            var check = fromStart();
            for (int index = 0; index < proof.size(); index++) {
                check.advance(proof.get(index), true);
                if (!check.isAlive() || check.getY() < course.fallY()
                        || isFinish(course, check) != (index == proof.size() - 1)) return false;
            }
            return true;
        }

        private void addObstacles(CustomCourse course) {
            var barrier = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
            for (int i = 1; i < platforms.size() - 1 && obstacles.size() < 3; i++) {
                var platform = platforms.get(i);
                if (platform.size < 2) continue;
                var pos = new BlockPos(random.nextBoolean() ? platform.x : platform.maxX(), platform.y + 1,
                        random.nextBoolean() ? platform.z : platform.maxZ());
                if (!level.getBlockState(pos).isAir() || !level.setBlock(pos, barrier, PLACEMENT_FLAGS)) continue;
                placed.put(pos, barrier);
                if (verify(course)) {
                    obstacles.add(pos);
                } else {
                    level.setBlock(pos, Blocks.AIR.defaultBlockState(), PLACEMENT_FLAGS);
                    placed.remove(pos);
                }
            }
        }

        private boolean extend(boolean last) {
            var from = platforms.getLast();
            for (int attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
                Direction next = platforms.size() == 1 || random.nextDouble() >= options.turns ? heading
                        : random.nextBoolean() ? heading.getClockWise() : heading.getCounterClockWise();
                int gap = choose(options.minGap, options.maxGap);
                int size = last ? 3 : choose(options.minSize, options.maxSize);
                int height = from.y + choose(options.minRise, options.maxRise);
                var target = nextPlatform(from, next, gap, size, height);
                if (platforms.stream().anyMatch(target::overlaps)) continue;
                var sweep = BoundingBox.encapsulating(from.box(), target.box());
                ensureClear(sweep);
                var candidate = place(target, false, last);
                var moves = jump(from, target, next, last);
                if (moves != null) {
                    proof.addAll(moves);
                    platforms.add(target);
                    heading = next;
                    return true;
                }
                candidate.keySet().forEach(placed::remove);
                Arena.clear(level, candidate);
                player = fromStart();
                for (Action move : proof) player.advance(move, true);
            }
            return false;
        }

        private Platform nextPlatform(Platform from, Direction next, int gap, int size, int height) {
            int x = Mth.floor(player.getX()) - size / 2;
            int z = Mth.floor(player.getZ()) - size / 2;
            return switch (next) {
                case EAST -> new Platform(from.maxX() + gap + 1, height, z, size);
                case WEST -> new Platform(from.x - gap - size, height, z, size);
                case SOUTH -> new Platform(x, height, from.maxZ() + gap + 1, size);
                case NORTH -> new Platform(x, height, from.z - gap - size, size);
                default -> throw new IllegalArgumentException("Horizontal direction required");
            };
        }

        private void ensureClear(BoundingBox sweep) {
            Arena.load(level, loaded, Arena.chunks(sweep, 1));
            var min = new BlockPos(sweep.minX() - 1, sweep.minY() - 1, sweep.minZ() - 1);
            var max = new BlockPos(sweep.maxX() + 1, sweep.maxY() + 4, sweep.maxZ() + 1);
            if (level.isOutsideBuildHeight(min) || level.isOutsideBuildHeight(max)
                    || !level.getWorldBorder().isWithinBounds(min) || !level.getWorldBorder().isWithinBounds(max)) {
                throw new IllegalArgumentException("Generated course exceeds world boundaries");
            }
            for (BlockPos pos : BlockPos.betweenClosed(min, max)) {
                if (!placed.containsKey(pos) && !level.getBlockState(pos).isAir()) {
                    throw new IllegalArgumentException("Generated arena is obstructed at " + pos.toShortString());
                }
            }
        }

        private Map<BlockPos, BlockState> place(Platform platform, boolean start, boolean finish) {
            ensureClear(platform.box());
            var blocks = new LinkedHashMap<BlockPos, BlockState>();
            var floor = finish ? Blocks.EMERALD_BLOCK : Blocks.SMOOTH_STONE;
            BlockPos center = platform.center();
            for (BlockPos pos : BlockPos.betweenClosed(platform.x, platform.y, platform.z,
                    platform.maxX(), platform.y, platform.maxZ())) {
                var state = start && pos.equals(center) ? Blocks.LAPIS_BLOCK.defaultBlockState() : floor.defaultBlockState();
                var key = pos.immutable();
                if (!level.setBlock(key, state, PLACEMENT_FLAGS)) throw new IllegalStateException("Could not place " + key);
                blocks.put(key, state);
                placed.put(key, state);
            }
            return blocks;
        }

        private List<Action> jump(Platform from, Platform target, Direction direction, boolean last) {
            var steps = new ArrayList<Action>();
            int turn = Math.round(Mth.wrapDegrees(direction.toYRot() - player.getYRot()));
            while (turn != 0) {
                int rotate = Math.clamp(turn, -30, 30);
                advance(steps, action(false, false, rotate));
                if (!from.supports(player)) return null;
                turn -= rotate;
            }
            for (int i = 0; i < 30 && from.edge(direction) - along(direction) > .27; i++) {
                advance(steps, RUN);
                if (!from.supports(player)) return null;
            }
            advance(steps, JUMP);
            for (int i = 0; i < 24 && !player.onGround() && player.getY() >= target.y - 2; i++) {
                advance(steps, target.edge(direction) - along(direction) > .60 ? RUN : IDLE);
            }
            if (!target.supports(player)) return null;
            if (!last) {
                for (int i = 0; i < 9; i++) {
                    advance(steps, IDLE);
                    if (!target.supports(player)) return null;
                }
            }
            return steps;
        }

        private void advance(List<Action> steps, Action action) {
            player.advance(action, true);
            steps.add(action);
        }

        private double along(Direction direction) {
            return player.getX() * direction.getStepX() + player.getZ() * direction.getStepZ();
        }

        private VirtualPlayer fromStart() {
            return new VirtualPlayer(level, 0, Vec3.atBottomCenterOf(platforms.getFirst().center().above()),
                    Mth.wrapDegrees(startYaw), 0);
        }

        private int choose(int min, int max) {
            return random.nextInt(min, max + 1);
        }

        private JsonObject metadata(CustomCourse course, BoundingBox box) {
            var result = options.json();
            result.addProperty("generator_version", 1);
            result.add("start", ReplaySnapshot.json(course.origin()));
            result.add("finish", ReplaySnapshot.json(course.finish()));
            result.add("min", ReplaySnapshot.json(new BlockPos(box.minX(), box.minY(), box.minZ())));
            result.add("max", ReplaySnapshot.json(new BlockPos(box.maxX(), box.maxY(), box.maxZ())));
            result.addProperty("yaw", course.yaw());
            result.addProperty("fall_y", course.fallY());
            result.addProperty("verified_ticks", proof.size());
            var geometry = new JsonArray();
            for (var platform : platforms) {
                var item = new JsonObject();
                item.add("min", ReplaySnapshot.json(new BlockPos(platform.x, platform.y, platform.z)));
                item.addProperty("size", platform.size);
                geometry.add(item);
            }
            result.add("platforms", geometry);
            if (!obstacles.isEmpty()) {
                var barriers = new JsonArray();
                obstacles.forEach(pos -> barriers.add(ReplaySnapshot.json(pos)));
                result.add("obstacles", barriers);
            }
            return result;
        }
    }

    /**
     * V9.1 explicit-layout planner: places the layout produced by the Python
     * diagonal generator, verifies the complete route and every local task
     * with the real VirtualPlayer using only controls available in the policy
     * action space (yaw increments of 0/±10/±30 degrees per tick, forward,
     * sprint, jump and idle).
     */
    private static final class ExplicitPlanner {
        private final ServerLevel level;
        private final Options options;
        private final Map<BlockPos, BlockState> placed;
        private final Set<ChunkPos> loaded;
        private final List<Platform> platforms = new ArrayList<>();
        private final List<Float> taskYaws = new ArrayList<>();
        private final List<Action> proof = new ArrayList<>();
        private VirtualPlayer player;
        private final float startYaw;

        ExplicitPlanner(ServerLevel level, Options options, Map<BlockPos, BlockState> placed, Set<ChunkPos> loaded) {
            this.level = level;
            this.options = options;
            this.placed = placed;
            this.loaded = loaded;
            this.startYaw = options.startYaw();
        }

        GeneratedCourse build() {
            var layout = options.layout();
            var specs = layout.getAsJsonArray("platforms");
            var yaws = layout.getAsJsonArray("task_yaws");
            if (specs == null || yaws == null) return null;
            for (var element : specs) {
                if (!(element instanceof JsonObject row)) return null;
                int x = Protocol.integer(row, "x", 0, -30_000_000, 30_000_000);
                int y = Protocol.integer(row, "y", 0, level.getMinY(), level.getMaxY());
                int z = Protocol.integer(row, "z", 0, -30_000_000, 30_000_000);
                int size = Protocol.integer(row, "size", 1, 1, 9);
                if (level.isOutsideBuildHeight(y)) return null;
                platforms.add(new Platform(x, y, z, size));
            }
            for (var element : yaws) {
                taskYaws.add((float) Protocol.number(element, "task_yaw", -1_000_000, 1_000_000));
            }
            if (platforms.size() != options.count() || taskYaws.size() != platforms.size() - 1) return null;
            for (int i = 0; i < platforms.size(); i++) {
                for (int j = 0; j < i; j++) {
                    if (!separated(platforms.get(j), platforms.get(i))) return null;
                }
            }
            var first = platforms.getFirst();
            ensureClear(first.box());
            place(first, true, false);
            resetPlayer(proof);
            advance(proof, IDLE);
            advance(proof, IDLE);
            if (!first.supports(player)) return null;
            for (int index = 1; index < platforms.size(); index++) {
                var from = platforms.get(index - 1);
                var target = platforms.get(index);
                ensureClear(BoundingBox.encapsulating(from.box(), target.box()));
                place(target, false, index == platforms.size() - 1);
                var moves = jump(from, target, index == platforms.size() - 1);
                if (moves == null) return null;
                proof.addAll(moves);
            }
            var bounds = BoundingBox.encapsulatingBoxes(platforms.stream().map(Platform::box).toList()).orElseThrow();
            int floor = bounds.minY() - 4;
            long snapshotVolume = (bounds.getXSpan() + 6L) * (bounds.getYSpan() + 13L) * (bounds.getZSpan() + 6L);
            if (snapshotVolume > 2_000_000) return null;
            var course = new CustomCourse(CustomCourse.dimension(level), first.center(), platforms.getLast().center(),
                    List.of(), Mth.wrapDegrees(startYaw), 0, floor, Optional.of(bounds));
            course.validateMarkers(level);
            if (!verify(course)) return null;
            for (int index = 0; index + 1 < platforms.size(); index++) {
                if (!verifyLocal(platforms.get(index), platforms.get(index + 1), taskYaws.get(index))) return null;
            }
            return new GeneratedCourse(course, metadata(course, bounds), List.copyOf(proof),
                    indexPlatformBlocks(), true);
        }

        private static boolean separated(Platform a, Platform b) {
            int sepX = Math.max(b.x - (a.x + a.size), a.x - (b.x + b.size));
            int sepZ = Math.max(b.z - (a.z + a.size), a.z - (b.z + b.size));
            return Math.max(sepX, sepZ) >= 1;
        }

        private void resetPlayer(List<Action> actions) {
            player = new VirtualPlayer(level, 0, Vec3.atBottomCenterOf(platforms.getFirst().center().above()),
                    Mth.wrapDegrees(startYaw), 0);
            for (Action move : actions) player.advance(move, true);
        }

        private void advance(List<Action> steps, Action action) {
            player.advance(action, true);
            steps.add(action);
        }

        private List<Action> jump(Platform from, Platform target, boolean last) {
            var prefix = List.copyOf(proof);
            for (MoveMode mode : PROOF_MODES) {
                resetPlayer(prefix);
                var steps = jumpAttempt(from, target, mode, last);
                if (steps != null) return steps;
            }
            resetPlayer(prefix);
            return null;
        }

        private List<Action> jumpAttempt(Platform from, Platform target, MoveMode mode, boolean last) {
            var steps = new ArrayList<Action>();
            double tx = target.x + target.size / 2.0;
            double tz = target.z + target.size / 2.0;
            double desiredYaw = Math.toDegrees(Math.atan2(-(tx - player.getX()), tz - player.getZ()));
            if (!turnTowards(steps, desiredYaw, from)) return null;
            double yawRad = Math.toRadians(player.getYRot());
            double ux = -Math.sin(yawRad), uz = Math.cos(yawRad);
            Action run = actionMove(true, mode.sprint(), false, 0);
            Action leap = actionMove(true, mode.sprint(), true, 0);
            for (int i = 0; i < 40 && exitDistance(from, player.getX(), player.getZ(), ux, uz) > 0.27; i++) {
                advance(steps, run);
                if (!from.supports(player)) return null;
            }
            if (!from.supports(player)) return null;
            advance(steps, leap);
            for (int i = 0; i < 24 && !player.onGround() && player.getY() >= target.y - 2.0; i++) {
                double remaining = (tx - player.getX()) * ux + (tz - player.getZ()) * uz;
                advance(steps, remaining > mode.stopDistance() ? run : IDLE);
            }
            if (!player.isAlive() || !player.onGround() || !target.supports(player)) return null;
            if (!last) {
                for (int i = 0; i < 9; i++) {
                    advance(steps, IDLE);
                    if (!target.supports(player)) return null;
                }
            }
            return steps;
        }

        private boolean turnTowards(List<Action> steps, double desiredYaw, Platform from) {
            double turn = Mth.wrapDegrees(desiredYaw - player.getYRot());
            int remaining = (int) Math.round(turn / 10.0) * 10;
            for (int guard = 0; remaining != 0 && guard < 40; guard++) {
                int rotate;
                if (remaining >= 30) rotate = 30;
                else if (remaining <= -30) rotate = -30;
                else if (remaining > 0) rotate = 10;
                else rotate = -10;
                advance(steps, action(false, false, rotate));
                remaining -= rotate;
                if (!from.supports(player)) return false;
            }
            return remaining == 0 && Math.abs(Mth.wrapDegrees(desiredYaw - player.getYRot())) <= 6.0;
        }

        private static double exitDistance(Platform platform, double x, double z, double ux, double uz) {
            double tx = Double.POSITIVE_INFINITY, tz = Double.POSITIVE_INFINITY;
            if (ux > 1e-9) tx = (platform.x + platform.size - x) / ux;
            else if (ux < -1e-9) tx = (platform.x - x) / ux;
            if (uz > 1e-9) tz = (platform.z + platform.size - z) / uz;
            else if (uz < -1e-9) tz = (platform.z - z) / uz;
            return Math.min(tx, tz);
        }

        private boolean verify(CustomCourse course) {
            var check = new VirtualPlayer(level, 0, Vec3.atBottomCenterOf(platforms.getFirst().center().above()),
                    Mth.wrapDegrees(startYaw), 0);
            for (Action move : proof) {
                check.advance(move, true);
                if (!check.isAlive() || check.getY() < course.fallY()) return false;
            }
            return platforms.getLast().supports(check);
        }

        private boolean verifyLocal(Platform from, Platform target, float yaw) {
            for (MoveMode mode : PROOF_MODES) {
                player = new VirtualPlayer(level, 0, Vec3.atBottomCenterOf(from.center().above()),
                        Mth.wrapDegrees(yaw), 0);
                var setup = new ArrayList<Action>();
                setup.add(IDLE);
                setup.add(IDLE);
                for (Action move : setup) player.advance(move, true);
                if (!from.supports(player)) continue;
                if (jumpAttempt(from, target, mode, true) != null) return true;
            }
            return false;
        }

        private void ensureClear(BoundingBox sweep) {
            Arena.load(level, loaded, Arena.chunks(sweep, 1));
            var min = new BlockPos(sweep.minX() - 1, sweep.minY() - 1, sweep.minZ() - 1);
            var max = new BlockPos(sweep.maxX() + 1, sweep.maxY() + 4, sweep.maxZ() + 1);
            if (level.isOutsideBuildHeight(min) || level.isOutsideBuildHeight(max)
                    || !level.getWorldBorder().isWithinBounds(min) || !level.getWorldBorder().isWithinBounds(max)) {
                throw new IllegalArgumentException("Generated course exceeds world boundaries");
            }
            for (BlockPos pos : BlockPos.betweenClosed(min, max)) {
                if (!placed.containsKey(pos) && !level.getBlockState(pos).isAir()) {
                    throw new IllegalArgumentException("Generated arena is obstructed at " + pos.toShortString());
                }
            }
        }

        private void place(Platform platform, boolean start, boolean finish) {
            ensureClear(platform.box());
            var floor = finish ? Blocks.EMERALD_BLOCK : Blocks.SMOOTH_STONE;
            BlockPos center = platform.center();
            for (BlockPos pos : BlockPos.betweenClosed(platform.x, platform.y, platform.z,
                    platform.maxX(), platform.y, platform.maxZ())) {
                var state = start && pos.equals(center) ? Blocks.LAPIS_BLOCK.defaultBlockState() : floor.defaultBlockState();
                var key = pos.immutable();
                if (!level.setBlock(key, state, PLACEMENT_FLAGS)) throw new IllegalStateException("Could not place " + key);
                placed.put(key, state);
            }
        }

        private Map<BlockPos, PlatformBlock> indexPlatformBlocks() {
            var result = new HashMap<BlockPos, PlatformBlock>();
            for (int i = 0; i < platforms.size(); i++) {
                var platform = platforms.get(i);
                for (BlockPos pos : BlockPos.betweenClosed(platform.x, platform.y, platform.z,
                        platform.maxX(), platform.y, platform.maxZ())) {
                    var key = pos.immutable();
                    result.put(key, new PlatformBlock(i, placed.get(key).getBlock()));
                }
            }
            return Map.copyOf(result);
        }

        private JsonObject metadata(CustomCourse course, BoundingBox box) {
            var result = options.json();
            result.addProperty("generator_version", 2);
            result.add("start", ReplaySnapshot.json(course.origin()));
            result.add("finish", ReplaySnapshot.json(course.finish()));
            result.add("min", ReplaySnapshot.json(new BlockPos(box.minX(), box.minY(), box.minZ())));
            result.add("max", ReplaySnapshot.json(new BlockPos(box.maxX(), box.maxY(), box.maxZ())));
            result.addProperty("yaw", course.yaw());
            result.addProperty("fall_y", course.fallY());
            result.addProperty("verified_ticks", proof.size());
            var geometry = new JsonArray();
            for (var platform : platforms) {
                var item = new JsonObject();
                item.add("min", ReplaySnapshot.json(new BlockPos(platform.x, platform.y, platform.z)));
                item.addProperty("size", platform.size);
                geometry.add(item);
            }
            result.add("platforms", geometry);
            var transitions = new JsonArray();
            for (int i = 0; i + 1 < platforms.size(); i++) {
                var from = platforms.get(i);
                var to = platforms.get(i + 1);
                var item = new JsonObject();
                item.addProperty("index", i);
                item.addProperty("from", i);
                item.addProperty("to", i + 1);
                int sx = Integer.signum(Double.compare(to.x + to.size / 2.0, from.x + from.size / 2.0));
                int sz = Integer.signum(Double.compare(to.z + to.size / 2.0, from.z + from.size / 2.0));
                int sepX = Math.max(to.x - (from.x + from.size), from.x - (to.x + to.size));
                int sepZ = Math.max(to.z - (from.z + from.size), from.z - (to.z + to.size));
                // Diagonal only when both horizontal axes have a real empty gap.
                boolean diagonal = sepX > 0 && sepZ > 0;
                int rise = to.y - from.y;
                String direction;
                double dirYaw;
                String skill;
                if (diagonal) {
                    skill = "diagonal_jump";
                    if (sx > 0 && sz > 0) { direction = "SE"; dirYaw = -45.0; }
                    else if (sx < 0 && sz > 0) { direction = "SW"; dirYaw = 45.0; }
                    else if (sx < 0 && sz < 0) { direction = "NW"; dirYaw = 135.0; }
                    else { direction = "NE"; dirYaw = -135.0; }
                } else {
                    skill = rise > 0 ? "jump_up" : rise < 0 ? "jump_down" : "straight_jump";
                    if (sepX > 0) {
                        if (sx > 0) { direction = "E"; dirYaw = -90.0; }
                        else { direction = "W"; dirYaw = 90.0; }
                    } else if (sz > 0) { direction = "S"; dirYaw = 0.0; }
                    else { direction = "N"; dirYaw = 180.0; }
                }
                item.addProperty("diagonal", diagonal);
                item.addProperty("direction", direction);
                item.addProperty("yaw", dirYaw);
                item.addProperty("task_yaw", taskYaws.get(i));
                item.addProperty("skill", skill);
                item.addProperty("gap_x", Math.max(0, sepX));
                item.addProperty("gap_z", Math.max(0, sepZ));
                item.addProperty("rise", rise);
                var start = new JsonArray();
                start.add(from.x + from.size / 2 + 0.5);
                start.add(from.y + 1.0);
                start.add(from.z + from.size / 2 + 0.5);
                item.add("start", start);
                var targets = new JsonArray();
                for (int x = to.x; x < to.x + to.size; x++) {
                    for (int z = to.z; z < to.z + to.size; z++) {
                        var block = new JsonArray();
                        block.add(x);
                        block.add(to.y);
                        block.add(z);
                        targets.add(block);
                    }
                }
                item.add("targets", targets);
                transitions.add(item);
            }
            result.add("transitions", transitions);
            return result;
        }
    }

    private static Action action(boolean forward, boolean jump, float yaw) {
        return new Action(forward, false, false, false, jump, forward, false, false, false, yaw, 0, -1);
    }

    private static Action actionMove(boolean forward, boolean sprint, boolean jump, float yaw) {
        return new Action(forward, false, false, false, jump, sprint, false, false, false, yaw, 0, -1);
    }
}
