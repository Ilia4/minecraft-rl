package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.BitSet;
import java.util.Objects;
import java.util.WeakHashMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import local.minecraftrl.LocalSocket.Request;
import local.minecraftrl.LocalSocket.Session;
import local.minecraftrl.mixin.PlayerAccessor;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.DeathScreen;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;

public final class Bridge {
    private static final long TIMEOUT = 15_000_000_000L;
    private final TrainingWorld world = new TrainingWorld();
    private final PopulationDisplay populationDisplay = new PopulationDisplay();
    private volatile Population population;
    private Settings settings = Settings.DEFAULT;
    private CustomCourse customCourse;
    private GeneratedCourse generatedCourse;
    private final WeakHashMap<ServerLevel, GeneratedCourse.Arena> arenas = new WeakHashMap<>();
    private final BitSet visited = new BitSet();
    private Session session;
    private IntegratedServer server;
    private String dimension;
    private Step step;
    private Reset reset;
    private Generation generation;
    private boolean armed;
    private boolean paused;
    private boolean episode;
    private int steps;
    private long tick;
    private long teleports;
    private String seed;

    private static final class Step {
        final Request request;
        final Action action;
        final int requestedTicks;
        final long deadline = System.nanoTime() + TIMEOUT;
        final JsonArray checkpoints = new JsonArray();
        int ticks;

        Step(Request request, Action action, int requestedTicks) {
            this.request = request;
            this.action = action;
            this.requestedTicks = requestedTicks;
        }
    }

    private record Reset(Request request, JsonObject terminal, CompletableFuture<Void> task,
                         long beforeTeleport, long deadline) {}

    private record Generation(Request request, CompletableFuture<GeneratedCourse> task) {}

    public void beforeTick(Minecraft minecraft) {
        world.maybeOpen(minecraft);
        Session current = LocalSocket.CONTROLLER.get();
        if (session != current || (session != null && session.closed)) {
            release(minecraft);
            closePopulation();
            session = current;
            server = null;
            dimension = null;
            settings = Settings.DEFAULT;
            customCourse = null;
            generatedCourse = null;
            visited.clear();
            step = null;
            reset = null;
            generation = null;
            armed = false;
            paused = false;
            episode = false;
            seed = null;
        }
        if (session == null || session.closed) {
            populationDisplay.update(minecraft, null);
            return;
        }
        var eligible = TrainingWorld.eligible(minecraft);
        String currentDimension = eligible == null ? null : CustomCourse.dimension(minecraft.level);
        boolean resettingDimension = reset != null && customCourse != null
                && server == minecraft.getSingleplayerServer() && !server.isPublished();
        if (!resettingDimension && (server != eligible || !Objects.equals(dimension, currentDimension))) {
            closePopulation();
            if (armed) {
                failPending(minecraft, "world_changed", "Private training world is no longer available");
            }
            if (server != eligible) {
                settings = Settings.DEFAULT;
                customCourse = null;
                generatedCourse = null;
                visited.clear();
            }
            server = eligible;
            dimension = currentDimension;
            armed = false;
            episode = false;
            paused = false;
        }
        populationDisplay.update(minecraft, population == null ? null : population.view);
        if (generation != null) {
            finishGeneration();
            return;
        }
        Request request = session.request.getAndSet(null);
        if (request == null) {
            return;
        }
        try {
            handle(minecraft, request);
        } catch (IllegalArgumentException | IllegalStateException e) {
            session.send(Protocol.error(request.id(), "bad_request", e.getMessage()));
        } catch (RuntimeException e) {
            RlMod.LOG.error("Minecraft RL request failed", e);
            session.send(Protocol.error(request.id(), "internal_error", "See Minecraft log"));
        }
    }

    private void handle(Minecraft minecraft, Request request) {
        JsonObject reply = Protocol.ok(request.id());
        JsonObject data = request.data();
        if (request.command().equals("ping")) {
            reply.addProperty("protocol", 1);
            reply.addProperty("minecraft", "26.3");
            reply.addProperty("world_ready", server != null && minecraft.getConnection().hasClientLoaded()
                    && minecraft.gui.screen() == null && !minecraft.isPaused());
            session.send(reply);
            return;
        }
        if (server == null) {
            throw new IllegalStateException("Open a private singleplayer world");
        }
        if (reset != null) {
            session.send(Protocol.error(request.id(), "busy", "Automatic episode reset is underway"));
            return;
        }
        if (request.command().equals("generate_map")) {
            startGeneration(minecraft, request);
            return;
        }
        if (request.command().equals("get_map_metadata") || request.command().equals("generated_proof")) {
            if (generatedCourse == null) throw new IllegalStateException("Generate a map first");
            if (request.command().equals("generated_proof")) {
                if (!Boolean.getBoolean("minecraft.rl.generatorProof")) {
                    throw new IllegalStateException("Generator proof is available only in the test profile");
                }
                var proof = new JsonArray();
                boolean diagonalV2 = generatedCourse.metadata().has("generator_version")
                        && generatedCourse.metadata().get("generator_version").getAsInt() >= 2;
                for (Action move : generatedCourse.proof()) {
                    var action = new JsonArray();
                    action.add(move.forward());
                    action.add(move.jump());
                    action.add(move.yaw());
                    if (diagonalV2) action.add(move.sprint());
                    proof.add(action);
                }
                reply.add("actions", proof);
            } else {
                reply.add("map", generatedCourse.metadata());
            }
            session.send(reply);
            return;
        }
        if (!request.command().equals("configure")) {
            if (settings.generated() && generatedCourse == null) throw new IllegalStateException("Generate a map first");
            requireCourse(minecraft, customCourse);
        }
        if (java.util.Set.of("set_spawn", "clear_spawn", "course_blocks").contains(request.command())) {
            if (!settings.custom()) throw new IllegalArgumentException("Requires mode=custom");
            var controller = session;
            var course = customCourse;
            var level = server.getLevel(minecraft.level.dimension());
            server.execute(() -> {
                if (controller.closed) return;
                try {
                    switch (request.command()) {
                        case "clear_spawn" -> controller.spawn = null;
                        case "set_spawn" -> controller.spawn = CurriculumSpawn.parse(data, level, course);
                        case "course_blocks" -> {
                            reply.add("blocks", CurriculumSpawn.blocks(level, course));
                            var palette = new JsonObject();
                            for (var block : net.minecraft.core.registries.BuiltInRegistries.BLOCK) {
                                var registry = net.minecraft.core.registries.BuiltInRegistries.BLOCK;
                                palette.addProperty(Integer.toString(registry.getId(block)), registry.getKey(block).toString());
                            }
                            reply.add("block_names", palette);
                        }
                    }
                    if (controller.population != null && !request.command().equals("course_blocks")) {
                        controller.population.clearOverrides();
                    }
                    controller.send(reply);
                } catch (RuntimeException e) {
                    controller.send(Protocol.error(request.id(), "course_error", e.getMessage()));
                }
            });
            return;
        }
        if (request.command().startsWith("population_")) {
            if (request.command().equals("population_create") && population == null) {
                var level = server.getLevel(minecraft.level.dimension());
                if (level == null) throw new IllegalStateException("Training dimension unavailable");
                armed = false;
                episode = false;
                population = new Population(server, session, level, settings, customCourse, generatedCourse,
                        minecraft.player.getUUID());
                session.population = population;
            }
            if (population == null) throw new IllegalStateException("Create a population first");
            population.submit(request);
            return;
        }
        if (population != null) throw new IllegalStateException("Close the population connection before single-player RPCs");
        switch (request.command()) {
            case "get_state" -> {
                reply.add("observation", capture(minecraft));
                reply.addProperty("episode_active", episode);
            }
            case "configure" -> {
                Settings next = settings.update(data);
                CustomCourse selected = next.custom() ? CustomCourse.load(server)
                        : next.generated() && generatedCourse != null ? generatedCourse.course() : null;
                if (!next.generated() || selected != null) requireCourse(minecraft, selected);
                if (!next.course().equals(settings.course()) || !Objects.equals(selected, customCourse)) {
                    episode = false;
                    visited.clear();
                }
                session.spawn = null;
                settings = next;
                customCourse = selected;
                if (!next.generated()) generatedCourse = null;
                armed = true;
                reply.add("settings", settings.json(customCourse));
            }
            case "pause" -> {
                armed = true;
                paused = true;
            }
            case "resume" -> {
                paused = false;
            }
            case "reset" -> {
                String requestedSeed = data.has("seed") ? Protocol.string(data, "seed") : null;
                if (requestedSeed != null) {
                    Long.parseLong(requestedSeed);
                }
                seed = requestedSeed;
                armed = true;
                startReset(minecraft, request, null);
                return;
            }
            case "step" -> {
                if (paused || !episode || (minecraft.player.isAlive()
                        && (minecraft.gui.screen() != null || minecraft.isPaused()
                        || !minecraft.getConnection().hasClientLoaded()))) {
                    throw new IllegalStateException("Step requires a reset, resume and an open play screen");
                }
                if (!(data.get("action") instanceof JsonObject action)) {
                    throw new IllegalArgumentException("action must be an object");
                }
                step = new Step(request, Action.parse(action),
                        Protocol.integer(data, "ticks", settings.ticks(), 1, 120));
                steps++;
                return;
            }
            default -> throw new IllegalArgumentException("Unknown command " + request.command());
        }
        session.send(reply);
    }

    private void startGeneration(Minecraft minecraft, Request request) {
        if (!settings.generated()) throw new IllegalStateException("Configure mode=generated before generate_map");
        if (step != null) throw new IllegalStateException("Finish the current step before generating a map");
        var options = GeneratedCourse.Options.parse(request.data());
        var activeServer = server;
        var level = activeServer.getLevel(minecraft.level.dimension());
        var ownerId = minecraft.player.getUUID();
        var current = population;
        var controlling = session;
        if (level == null) throw new IllegalStateException("Training dimension unavailable");
        var task = activeServer.submit(() -> {
            var owner = activeServer.getPlayerList().getPlayer(ownerId);
            if (controlling.closed || activeServer.isPublished() || owner == null || owner.level() != level) {
                throw new IllegalStateException("Private training world unavailable");
            }
            if (current != null) current.requireGeneratedSwitch();
            GeneratedCourse.Arena arena;
            synchronized (arenas) {
                arena = arenas.computeIfAbsent(level, key -> new GeneratedCourse.Arena());
            }
            var map = arena.replace(level, options);
            if (current != null) current.switchGenerated(map);
            var start = map.course().start();
            owner.connection.teleport(start.x, start.y, start.z, map.course().yaw(), map.course().pitch());
            return map;
        });
        generation = new Generation(request, task);
    }

    private void finishGeneration() {
        var pending = generation;
        if (!pending.task.isDone()) return;
        generation = null;
        try {
            var map = pending.task.join();
            if (server == null || !settings.generated() || !map.course().dimension().equals(dimension)) {
                throw new IllegalStateException("Training world changed during generation");
            }
            generatedCourse = map;
            customCourse = map.course();
            episode = false;
            visited.clear();
            var reply = Protocol.ok(pending.request.id());
            reply.add("map", map.metadata());
            reply.add("settings", settings.json(customCourse));
            session.send(reply);
        } catch (CompletionException | IllegalStateException e) {
            var cause = e instanceof CompletionException ? e.getCause() : e;
            if (!(cause instanceof IllegalArgumentException || cause instanceof IllegalStateException)) {
                RlMod.LOG.error("Minecraft RL map generation failed", cause);
            }
            session.send(Protocol.error(pending.request.id(), "generation_failed", cause.getMessage()));
        }
    }

    private void closePopulation() {
        var old = population;
        population = null;
        if (session != null) session.population = null;
        if (old != null) old.stop();
    }

    public void populationWorldTick(IntegratedServer instance) {
        var current = population;
        if (current != null) current.worldTick(instance);
    }

    public Iterable<net.minecraft.world.entity.Entity> populationRenderEntities(
            net.minecraft.client.multiplayer.ClientLevel level, Iterable<net.minecraft.world.entity.Entity> vanilla) {
        return populationDisplay.forRendering(level, vanilla);
    }

    public void replayBlockChanged(net.minecraft.server.level.ServerLevel level, BlockPos pos) {
        var current = population;
        if (current != null && level.getServer().isSameThread()) current.recordBlock(level, pos);
    }

    private void requireCourse(Minecraft minecraft, CustomCourse selected) {
        if (selected == null) {
            if (!TrainingWorld.isGapWorld(server, minecraft.level)) {
                throw new IllegalArgumentException("Open the parkour-rl overworld for gap mode, or configure mode=custom");
            }
        } else if (!selected.dimension().equals(CustomCourse.dimension(minecraft.level))) {
            throw new IllegalArgumentException("Open the registered dimension " + selected.dimension());
        }
    }

    public boolean ownsInput() {
        return armed && session != null && !session.closed
                && (settings.stepped() || paused || step != null || reset != null);
    }

    public Boolean key(KeyMapping mapping) {
        if (!ownsInput()) {
            return null;
        }
        var options = Minecraft.getInstance().options;
        if (step != null) {
            return step.action.pressed(options, mapping);
        }
        if (mapping == options.keyUp || mapping == options.keyDown || mapping == options.keyLeft
                || mapping == options.keyRight || mapping == options.keyJump || mapping == options.keySprint
                || mapping == options.keyShift || mapping == options.keyAttack || mapping == options.keyUse) {
            return false;
        }
        return null;
    }

    public boolean beforePlayerTick(LocalPlayer player) {
        Minecraft minecraft = Minecraft.getInstance();
        if (player != minecraft.player || !ownsInput()) {
            return false;
        }
        if (step == null || reset != null) {
            return true;
        }
        if (customCourse != null) {
            ((PlayerAccessor) player).rlSetJumpTriggerTime(0);
        }
        Action action = step.action;
        if (step.ticks == 0) {
            player.setYRot(Mth.wrapDegrees(player.getYRot() + action.yaw()));
            player.setXRot(Mth.clamp(player.getXRot() + action.pitch(), -90, 90));
            if (action.slot() >= 0) {
                player.getInventory().setSelectedSlot(action.slot());
            }
        }
        var controls = (GameControls) minecraft;
        if (action.attack() || action.use()) {
            controls.rlPick(1);
            if (action.attack() && step.ticks == 0 && !player.isUsingItem()) {
                controls.rlStartAttack();
            }
            if (action.use() && !player.isUsingItem() && controls.rlUseDelay() == 0) {
                controls.rlUseItem();
            }
        }
        if (action.attack()) {
            controls.rlContinueAttack(!player.isUsingItem());
        }
        return false;
    }

    public void afterPlayerTick(LocalPlayer player) {
        var minecraft = Minecraft.getInstance();
        if (player != minecraft.player || minecraft.getConnection() == null
                || !minecraft.getConnection().hasClientLoaded()) {
            return;
        }
        tick++;
        if (step != null) {
            step.ticks++;
        }
    }

    public void teleportReceived() {
        teleports++;
    }

    public void afterTick(Minecraft minecraft) {
        if (session == null || session.closed || server == null) {
            return;
        }
        try {
            if (reset != null) {
                finishReset(minecraft);
            } else if (step != null) {
                finishStep(minecraft);
            } else if (generation == null && episode && !settings.stepped() && !paused
                    && terminalEvent(minecraft.player) != null) {
                startReset(minecraft, null, null);
            }
        } catch (CompletionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof IllegalArgumentException || cause instanceof IllegalStateException) {
                failPending(minecraft, "reset_failed", cause.getMessage());
            } else {
                RlMod.LOG.error("Minecraft RL reset failed", e);
                failPending(minecraft, "internal_error", "See Minecraft log");
            }
        } catch (RuntimeException e) {
            RlMod.LOG.error("Minecraft RL tick failed", e);
            failPending(minecraft, "internal_error", "See Minecraft log");
        }
    }

    private void finishStep(Minecraft minecraft) {
        if (System.nanoTime() > step.deadline) {
            failPending(minecraft, "step_timeout", "Player ticks stopped during step");
            return;
        }
        LocalPlayer player = minecraft.player;
        if (step.ticks == 0 && player.isAlive()) {
            return;
        }
        visitCheckpoint(player);
        String event = terminalEvent(player);
        if (event == null && step.ticks == step.requestedTicks && steps >= settings.maxSteps()) {
            event = "step_limit";
        }
        if (event == null && step.ticks < step.requestedTicks) {
            return;
        }
        Request request = step.request;
        JsonObject reply = Protocol.ok(request.id());
        reply.add("observation", capture(minecraft));
        reply.addProperty("ticks", step.ticks);
        reply.addProperty("steps", steps);
        JsonArray events = new JsonArray();
        if (!step.checkpoints.isEmpty()) {
            events.add("checkpoint");
            reply.add("new_checkpoints", step.checkpoints);
        }
        if (event != null) {
            events.add(event);
        }
        reply.add("events", events);
        reply.addProperty("terminated", event != null && !event.equals("step_limit"));
        reply.addProperty("truncated", "step_limit".equals(event));
        release(minecraft);
        step = null;
        if (event == null) {
            session.send(reply);
        } else {
            startReset(minecraft, request, reply);
        }
    }

    private String terminalEvent(LocalPlayer player) {
        var course = settings.course();
        if (!player.isAlive()) {
            return "death";
        }
        if (player.getY() < (customCourse == null ? course.start().y - 4 : customCourse.fallY())) {
            return "fall";
        }
        boolean finish = generatedCourse != null ? generatedCourse.landedOnFinish(player)
                : customCourse == null ? TrainingWorld.landedOnFinish(player, course) : customCourse.landedOnFinish(player);
        if (finish) {
            return "goal";
        }
        return null;
    }

    private void visitCheckpoint(LocalPlayer player) {
        if (customCourse == null || !player.isAlive() || !player.onGround() || player.mainSupportingBlockPos.isEmpty()) {
            return;
        }
        var support = player.mainSupportingBlockPos.get();
        int index = customCourse.checkpoints().indexOf(support);
        if (index >= 0 && !visited.get(index)
                && player.level().getBlockState(support).is(net.minecraft.world.level.block.Blocks.GOLD_BLOCK)) {
            visited.set(index);
            step.checkpoints.add(index);
        }
    }

    private void startReset(Minecraft minecraft, Request request, JsonObject terminal) {
        episode = false;
        var activeServer = server;
        var playerId = minecraft.player.getUUID();
        var course = settings.course();
        var custom = customCourse;
        var controlling = session;
        var task = activeServer.submit(() -> {
            if (!controlling.closed) {
                TrainingWorld.reset(activeServer, playerId, course, custom, controlling.spawn);
            }
        });
        reset = new Reset(request, terminal, task, teleports, System.nanoTime() + TIMEOUT);
    }

    private void finishReset(Minecraft minecraft) {
        if (System.nanoTime() > reset.deadline) {
            failPending(minecraft, "reset_timeout", "Server reset or chunk synchronization timed out");
            return;
        }
        if (!reset.task.isDone()) {
            return;
        }
        reset.task.join();
        LocalPlayer player = minecraft.player;
        var course = settings.course();
        var start = session.spawn != null ? session.spawn.position()
                : customCourse == null ? course.start() : customCourse.start();
        var origin = customCourse == null ? course.origin() : customCourse.origin();
        if (teleports <= reset.beforeTeleport || player == null || !player.isAlive()
                || player.position().distanceToSqr(start) > 0.000001
                || !player.level().hasChunkAt(BlockPos.containing(start))
                || (session.spawn == null && player.level().getBlockState(origin).isAir())
                || (customCourse != null && !customCourse.dimension().equals(CustomCourse.dimension(player.level())))) {
            return;
        }
        TrainingWorld.restore(player);
        ((EpisodeControls) player).rlResetInput();
        player.getFoodData().setFoodLevel(20);
        if (minecraft.gui.screen() instanceof DeathScreen) {
            minecraft.gui.setScreen(null);
        }
        steps = 0;
        visited.clear();
        episode = true;
        JsonObject reply = reset.terminal;
        if (reply == null && reset.request != null) {
            reply = Protocol.ok(reset.request.id());
            reply.add("observation", capture(minecraft));
            reply.add("settings", settings.json(customCourse));
            if (seed != null) {
                reply.addProperty("seed", seed);
            }
        } else if (reply != null) {
            reply.add("reset_observation", capture(minecraft));
        }
        reset = null;
        if (reply != null) {
            session.send(reply);
        }
    }

    private JsonObject capture(Minecraft minecraft) {
        return Observation.capture(minecraft.player, settings, tick, customCourse, visited, generatedCourse);
    }

    private void release(Minecraft minecraft) {
        if (step == null || minecraft.player == null || minecraft.gameMode == null) {
            return;
        }
        if (step.action.attack()) {
            minecraft.gameMode.stopDestroyBlock();
        }
        if (step.action.use() && minecraft.player.isUsingItem()) {
            minecraft.gameMode.releaseUsingItem(minecraft.player);
        }
    }

    private void failPending(Minecraft minecraft, String code, String message) {
        Request request = reset != null ? reset.request : step != null ? step.request : null;
        if (request != null) {
            session.send(Protocol.error(request.id(), code, message));
        }
        release(minecraft);
        reset = null;
        step = null;
        episode = false;
    }
}
