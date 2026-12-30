package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.UUID;
import java.nio.file.Path;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Block;
import local.minecraftrl.LocalSocket.Request;
import local.minecraftrl.LocalSocket.Session;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.phys.Vec3;

final class Population {
    record Marker(int id, Vec3 position, float yaw, float pitch, boolean sneaking, String reason) {}
    record View(List<Marker> markers, Integer follow) {}

    private static final class Agent {
        VirtualPlayer player;
        Vec3 initialPosition;
        final BitSet visited = new BitSet();
        int ticks;
        int steps;
        String reason;
        JsonObject terminalState;
        PackedBlocks.Volume terminalBlocks;
        JsonObject terminalLegacyBlocks;
    }

    private static final class Batch {
        final Request request;
        final LinkedHashMap<Integer, Action> actions;
        final int requestedTicks;
        final long queueNanos;
        final boolean compact;
        final boolean profile;
        long physicsNanos;
        long observationNanos;
        final long deadline = System.nanoTime() + 15_000_000_000L;
        final LinkedHashMap<Integer, JsonArray> checkpoints = new LinkedHashMap<>();
        final LinkedHashMap<Integer, Integer> advanced = new LinkedHashMap<>();
        final HashSet<Integer> ended = new HashSet<>();
        int ticks;

        Batch(Request request, LinkedHashMap<Integer, Action> actions, int requestedTicks,
              long queueNanos, boolean compact, boolean profile) {
            this.request = request;
            this.actions = actions;
            this.requestedTicks = requestedTicks;
            this.queueNanos = queueNanos;
            this.compact = compact;
            this.profile = profile;
        }
    }

    private final IntegratedServer server;
    private final Session session;
    private final ServerLevel level;
    private final Settings settings;
    private CustomCourse course;
    private GeneratedCourse generated;
    private final UUID ownerId;
    private final LinkedHashMap<Integer, Agent> agents = new LinkedHashMap<>();
    private final java.util.Map<Integer, CurriculumSpawn> spawns = new LinkedHashMap<>();
    private Vec3 start;
    private float yaw;
    private float pitch;
    private int nextId;
    private long populationTicks;
    private boolean prepared;
    private boolean visualize;
    private Integer follow;
    private Batch batch;
    private ReplayRecording recording;
    private final LinkedHashMap<Long, Integer> replayChanges = new LinkedHashMap<>();
    private volatile boolean stopped;
    volatile View view;

    Population(IntegratedServer server, Session session, ServerLevel level, Settings settings, CustomCourse course,
               GeneratedCourse generated, UUID ownerId) {
        this.server = server;
        this.session = session;
        this.level = level;
        this.settings = settings;
        this.course = course;
        this.generated = generated;
        this.ownerId = ownerId;
        this.start = course == null ? settings.course().start() : course.start();
        this.yaw = course == null ? settings.course().yaw() : course.yaw();
        this.pitch = course == null ? 0 : course.pitch();
    }

    void requireGeneratedSwitch() {
        if (stopped || batch != null || recording != null) {
            throw new IllegalStateException("Finish the current step and recording before switching maps");
        }
    }

    void switchGenerated(GeneratedCourse next) {
        generated = next;
        course = next.course();
        start = course.start();
        yaw = course.yaw();
        pitch = course.pitch();
        // Per-agent task starts belong to the old map; never carry them to a new map.
        spawns.clear();
        agents.replaceAll((id, previous) -> resetAgent(id));
        publishView();
    }

    void submit(Request request) {
        server.execute(() -> {
            if (session.closed) return;
            try {
                var owner = server.getPlayerList().getPlayer(ownerId);
                if (stopped || !server.isRunning() || server.isPublished() || owner == null || owner.level() != level) {
                    throw new IllegalStateException("Private training world unavailable");
                }
                if (batch != null) throw new IllegalStateException("A population step is already running");
                handle(request);
            } catch (IllegalArgumentException | IllegalStateException e) {
                if (batch != null && batch.request == request) batch = null;
                session.send(Protocol.error(request.id(), "bad_request", e.getMessage()));
            } catch (RuntimeException e) {
                fail(request, e);
            }
        });
    }

    synchronized void stop() {
        if (stopped) return;
        stopped = true;
        view = null;
        server.execute(() -> {
            if (batch != null) {
                session.send(Protocol.error(batch.request.id(), "world_changed", "Private training world changed"));
                batch = null;
            }
            agents.clear();
            if (recording != null) {
                recording.stop(true);
                recording = null;
            }
        });
    }

    void clearOverrides() { spawns.clear(); }

    private void handle(Request request) {
        var data = request.data();
        switch (request.command()) {
            case "population_spawns" -> {
                if (!settings.custom()) throw new IllegalArgumentException("Requires custom mode");
                var pending = new LinkedHashMap<Integer, CurriculumSpawn>();
                for (var item : data.getAsJsonArray("spawns")) {
                    var row = item.getAsJsonObject();
                    int id = Protocol.integer(row, "agent", -1, 0, Integer.MAX_VALUE);
                    if (!agents.containsKey(id) || pending.containsKey(id)) throw new IllegalArgumentException("Bad agent ID");
                    pending.put(id, CurriculumSpawn.parse(row, level, course));
                }
                spawns.putAll(pending);
                session.send(Protocol.ok(request.id()));
                return;
            }
            case "population_clear_spawns" -> {
                for (int id : requestedIds(data)) spawns.remove(id);
                session.send(Protocol.ok(request.id()));
                return;
            }
            case "population_record_start" -> {
                startRecording(request);
                return;
            }
            case "population_record_stop" -> {
                stopRecording(request);
                return;
            }
            case "population_create" -> {
                if (recording != null) throw new IllegalStateException("Finish recording before changing the roster");
                int count = Protocol.integer(data, "count", 1, 1, 50);
                if (agents.size() + count > 50) throw new IllegalArgumentException("Population limit is 50 agents");
                validateCourse();
                for (int i = 0; i < count; i++) {
                    int id = nextId++;
                    agents.put(id, resetAgent(id));
                }
            }
            case "population_remove" -> {
                if (recording != null) throw new IllegalStateException("Finish recording before changing the roster");
                for (int id : requestedIds(data)) { agents.remove(id); spawns.remove(id); }
                if (!agents.containsKey(follow)) follow = null;
            }
            case "population_reset" -> {
                recordRewards(data);
                var ids = requestedIds(data);
                validateCourse();
                for (int id : ids) {
                    var override = spawns.getOrDefault(id, session.spawn);
                    if (override != null) override.validate(level, course);
                }
                for (int id : ids) agents.put(id, resetAgent(id));
                if (recording != null && recording.frames() > 0) recordFrame(true, null);
            }
            case "population_respawn" -> {
                handleRespawn(request);
                return;
            }
            case "population_state" -> {}
            case "population_view" -> {
                Integer selected = data.has("follow") ? Protocol.integer(data, "follow", -1, 0, Integer.MAX_VALUE) : null;
                if (selected != null && !agents.containsKey(selected)) {
                    throw new IllegalArgumentException("Unknown agent " + selected);
                }
                visualize = Protocol.bool(data, "enabled");
                follow = visualize ? selected : null;
            }
            case "population_step" -> {
                startBatch(request);
                return;
            }
            default -> throw new IllegalArgumentException("Unknown command " + request.command());
        }
        publishView();
        send(request, null);
    }

    /**
     * Atomically replaces spawn overrides and respawns the selected agents.
     *
     * Every field is parsed and every spawn is validated before any state is
     * changed, so a rejected request leaves the population and overrides exactly
     * as they were. Agents that are not selected are not touched. The reply
     * contains observations for the respawned agents only (compact by default
     * when requested), which avoids re-encoding the other agents.
     */
    private void handleRespawn(Request request) {
        long started = System.nanoTime();
        long queued = started - request.receivedAt();
        var data = request.data();
        recordRewards(data);
        var ids = requestedIds(data);
        String format = data.has("format") ? Protocol.string(data, "format") : "json";
        if (!format.equals("json") && !format.equals("compact")) {
            throw new IllegalArgumentException("format must be json or compact");
        }
        boolean profile = Protocol.bool(data, "profile");
        var pending = new LinkedHashMap<Integer, CurriculumSpawn>();
        if (data.has("spawns")) {
            if (!(data.get("spawns") instanceof JsonArray rows) || rows.size() > 50) {
                throw new IllegalArgumentException("spawns must be an array of up to 50 objects");
            }
            if (!rows.isEmpty() && !settings.custom() && !(settings.generated() && generated != null)) {
                throw new IllegalArgumentException("Spawns require custom or generated mode");
            }
            var selected = new HashSet<>(ids);
            for (var item : rows) {
                if (!(item instanceof JsonObject row)) {
                    throw new IllegalArgumentException("spawns must contain objects");
                }
                int id = Protocol.integer(row, "agent", -1, 0, Integer.MAX_VALUE);
                if (!selected.contains(id)) {
                    throw new IllegalArgumentException("Spawn for an agent that is not being respawned: " + id);
                }
                if (pending.containsKey(id)) {
                    throw new IllegalArgumentException("Duplicate spawn for agent " + id);
                }
                pending.put(id, CurriculumSpawn.parse(row, level, course));
            }
        }
        validateCourse();
        long validated = System.nanoTime();
        // All validation passed: this loop is the only mutation of population state.
        for (int id : ids) {
            var spawn = pending.get(id);
            if (spawn == null) spawns.remove(id);
            else spawns.put(id, spawn);
            agents.put(id, resetAgent(id));
        }
        if (recording != null && recording.frames() > 0) recordFrame(true, null);
        long applied = System.nanoTime();
        publishView();
        var reply = respawnReply(request, ids, format.equals("compact"));
        if (profile) {
            var details = new JsonObject();
            details.addProperty("queue_ns", queued);
            details.addProperty("validate_ns", validated - started);
            details.addProperty("apply_ns", applied - validated);
            details.addProperty("observation_ns", System.nanoTime() - applied);
            reply.add("profile", details);
        }
        session.send(reply);
    }

    /** Reply with records for the requested agents only, in request order. */
    private JsonObject respawnReply(Request request, List<Integer> ids, boolean compact) {
        PackedBlocks snapshots = compact ? new PackedBlocks(level, settings) : null;
        var windows = new JsonArray();
        var windowIds = new java.util.IdentityHashMap<PackedBlocks.Volume, Integer>();
        var reply = Protocol.ok(request.id());
        reply.addProperty("ticks", 0);
        reply.addProperty("population_tick", populationTicks);
        reply.addProperty("world_tick", level.getGameTime());
        var records = new JsonArray();
        for (int id : ids) {
            Agent agent = agents.get(id);
            var record = new JsonObject();
            record.addProperty("id", id);
            var activeSpawn = agent.initialPosition;
            if (activeSpawn != null) record.add("episode_origin", Protocol.vector(activeSpawn));
            record.addProperty("ticks", 0);
            record.addProperty("episode_ticks", 0);
            record.addProperty("steps", 0);
            record.addProperty("reason", agent.reason);
            record.addProperty("ended_this_step", false);
            record.addProperty("terminated", false);
            record.addProperty("truncated", false);
            record.add("new_checkpoints", new JsonArray());
            if (compact) {
                var volume = snapshots.capture(agent.player);
                Integer slot = windowIds.get(volume);
                if (slot == null) {
                    slot = windows.size();
                    windowIds.put(volume, slot);
                    windows.add(volume.base64());
                }
                record.addProperty("block_index", slot);
                record.add("observation", state(agent));
            } else {
                record.add("observation", observation(agent));
            }
            records.add(record);
        }
        reply.add("agents", records);
        if (compact) {
            reply.add("block_shape", PackedBlocks.shape(settings));
            reply.add("block_windows", windows);
        }
        return reply;
    }

    private static String replayName(JsonObject data, String field) {
        String value = Protocol.string(data, field);
        if (!value.matches("[\\p{L}\\p{N}_-]{1,64}")) {
            throw new IllegalArgumentException(field + " must be 1–64 letters, numbers, underscores or hyphens");
        }
        return value;
    }

    private void startRecording(Request request) {
        if (recording != null || agents.isEmpty()) throw new IllegalStateException("Create the population and finish any current recording first");
        var data = request.data();
        String experiment = replayName(data, "experiment");
        String episode = replayName(data, "episode");
        int generation = Protocol.integer(data, "generation", 0, 0, Integer.MAX_VALUE);
        int limit = Protocol.integer(data, "max_mib", 128, 1, 2048);
        var snapshotRequest = generated == null ? data : ReplaySnapshot.generatedBounds(data, generated.course(), level);
        var snapshot = ReplaySnapshot.capture(level, start, course == null ? settings.course().goal() : course.goal(),
                snapshotRequest, course == null || generated != null);
        var metadata = settings.json(course);
        metadata.addProperty("map_mode", generated != null ? "generated" : course == null ? "gap" : "custom");
        if (generated != null) metadata.add("generator", generated.metadata());
        if (data.has("clock")) {
            String clock = Protocol.string(data, "clock");
            if (!List.of("world", "agent", "fast").contains(clock)) throw new IllegalArgumentException("Invalid replay clock");
            metadata.addProperty("clock", clock);
        }
        if (course == null) {
            metadata.addProperty("yaw", yaw);
            metadata.addProperty("pitch", pitch);
            metadata.add("checkpoints", new JsonArray());
        }
        metadata.addProperty("format", 1);
        metadata.addProperty("ticks_per_second", 20);
        metadata.addProperty("experiment", experiment);
        metadata.addProperty("generation", generation);
        metadata.addProperty("episode", episode);
        metadata.addProperty("map", data.has("map") ? Protocol.string(data, "map") : episode);
        metadata.addProperty("minecraft", "26.3");
        metadata.addProperty("world", server.getWorldData().getLevelName());
        metadata.addProperty("dimension", CustomCourse.dimension(level));
        metadata.add("snapshot_min", ReplaySnapshot.json(snapshot.min()));
        metadata.add("snapshot_max", ReplaySnapshot.json(snapshot.max()));
        var roster = new JsonArray();
        agents.keySet().forEach(roster::add);
        metadata.add("agent_ids", roster);
        replayChanges.clear();
        recording = new ReplayRecording(Path.of("replays"), experiment, generation, episode, snapshot, metadata,
                (long) limit * 1024 * 1024);
        session.send(Protocol.ok(request.id()));
    }

    private void stopRecording(Request request) {
        if (recording == null) throw new IllegalStateException("No recording active");
        ReplayRecording current = recording;
        // A failed writer must still be detachable so later episodes can run.
        if (request.data().has("replay_rewards")) {
            try { recordRewards(request.data()); } catch (IllegalStateException ignored) {}
        }
        if (current.frames() == 0) {
            try { recordFrame(false, null); } catch (IllegalStateException ignored) {}
        }
        recording = null;
        replayChanges.clear();
        current.stop(!request.data().has("keep") || Protocol.bool(request.data(), "keep")).whenComplete((file, failure) -> {
            if (failure != null) {
                session.send(Protocol.error(request.id(), "replay_io", failure.getMessage()));
                return;
            }
            var reply = Protocol.ok(request.id());
            reply.addProperty("file", file == null ? null : file.toAbsolutePath().normalize().toString());
            reply.addProperty("frames", current.frames());
            session.send(reply);
        });
    }

    private void recordRewards(JsonObject request) {
        if (recording != null && request.has("replay_rewards")) recording.annotate(request.get("replay_rewards").toString());
    }

    void recordBlock(ServerLevel source, BlockPos pos) {
        if (source != level || recording == null || !recording.snapshot().contains(pos)) return;
        replayChanges.put(pos.asLong(), Block.getId(level.getBlockState(pos)));
    }

    private void recordFrame(boolean reset, java.util.Map<Integer, Action> actions) {
        recording.frame(reset, out -> {
            out.writeLong(populationTicks);
            out.writeLong(level.getGameTime());
            out.writeLong(level.getDefaultClockTime());
            out.writeFloat(level.getRainLevel(1));
            out.writeFloat(level.getThunderLevel(1));
            out.writeInt(replayChanges.size());
            for (var change : replayChanges.entrySet()) {
                out.writeLong(change.getKey());
                out.writeInt(change.getValue());
            }
            int skin = 0;
            for (var entry : agents.entrySet()) {
                var agent = entry.getValue();
                var player = agent.player;
                var pos = player.position();
                var vel = player.getDeltaMovement();
                var action = actions == null ? null : actions.get(entry.getKey());
                out.writeInt(entry.getKey());
                out.writeByte(skin++);
                out.writeInt(agent.ticks);
                out.writeDouble(pos.x); out.writeDouble(pos.y); out.writeDouble(pos.z);
                out.writeDouble(vel.x); out.writeDouble(vel.y); out.writeDouble(vel.z);
                out.writeFloat(player.getYRot()); out.writeFloat(player.getXRot());
                out.writeFloat(player.getYHeadRot()); out.writeFloat(player.yBodyRot);
                out.writeFloat(player.walkAnimation.position());
                out.writeFloat(player.walkAnimation.speed());
                int flags = (player.onGround() ? 1 : 0) | (player.isJumping() ? 2 : 0)
                        | (player.isSprinting() ? 4 : 0) | (player.isCrouching() ? 8 : 0);
                out.writeByte(flags);
                int keys = action == null ? 0 : (action.forward() ? 1 : 0) | (action.back() ? 2 : 0)
                        | (action.left() ? 4 : 0) | (action.right() ? 8 : 0) | (action.jump() ? 16 : 0)
                        | (action.sprint() ? 32 : 0) | (action.sneak() ? 64 : 0);
                out.writeByte(keys);
                out.writeFloat(action == null ? 0 : action.yaw());
                out.writeFloat(action == null ? 0 : action.pitch());
                out.writeByte(action == null ? -1 : action.slot());
                out.writeByte(agent.reason == null ? 0 : switch (agent.reason) {
                    case "goal" -> 1; case "fall" -> 2; case "death" -> 3; case "step_limit" -> 4; default -> 5;
                });
                byte[] visits = agent.visited.toByteArray();
                out.writeByte(visits.length);
                out.write(visits);
            }
        });
        replayChanges.clear();
    }

    private List<Integer> requestedIds(JsonObject data) {
        if (!data.has("ids")) return List.copyOf(agents.keySet());
        if (!(data.get("ids") instanceof JsonArray values) || values.size() > 50) {
            throw new IllegalArgumentException("ids must be an array of up to 50 agent IDs");
        }
        var ids = new java.util.LinkedHashSet<Integer>();
        for (var value : values) {
            double number = Protocol.number(value, "id", 0, Integer.MAX_VALUE);
            int id = (int) number;
            if (number != id || !agents.containsKey(id) || !ids.add(id)) {
                throw new IllegalArgumentException("Invalid, unknown or duplicate agent ID " + value);
            }
        }
        return List.copyOf(ids);
    }

    private void validateCourse() {
        if (course != null) {
            course.validateMarkers(level);
        } else if (!prepared) {
            TrainingWorld.build(server, level, settings.course());
        }
        prepared = true;
    }

    private Agent resetAgent(int id) {
        var agent = new Agent();
        var spawn = spawns.getOrDefault(id, session.spawn);
        agent.player = spawn == null ? new VirtualPlayer(level, id, start, yaw, pitch)
                : new VirtualPlayer(level, id, spawn.position(), spawn.yaw(), spawn.pitch());
        if (spawn != null) agent.initialPosition = spawn.position();
        return agent;
    }

    private void startBatch(Request request) {
        long queued = System.nanoTime() - request.receivedAt();
        var data = request.data();
        recordRewards(data);
        if (agents.isEmpty()) throw new IllegalStateException("Create agents first");
        if (!(data.get("actions") instanceof JsonArray values) || values.size() != agents.size()) {
            throw new IllegalArgumentException("Provide one action per agent, in ID order");
        }
        int ticks = Protocol.integer(data, "ticks", settings.ticks(), 1, 120);
        String clock = data.has("clock") ? Protocol.string(data, "clock") : "world";
        if (!clock.equals("world") && !clock.equals("agent") && !clock.equals("fast")) {
            throw new IllegalArgumentException("clock must be world, agent or fast");
        }
        if (clock.equals("fast") && ticks != 1) throw new IllegalArgumentException("fast requires ticks=1");
        String format = data.has("format") ? Protocol.string(data, "format") : "json";
        if (!format.equals("json") && !format.equals("compact")) {
            throw new IllegalArgumentException("format must be json or compact");
        }
        if (clock.equals("world") && (server.isPaused() || !server.tickRateManager().runsNormally())) {
            throw new IllegalStateException("Unpause and unfreeze the Minecraft world");
        }
        var actions = new LinkedHashMap<Integer, Action>();
        int i = 0;
        for (var entry : agents.entrySet()) {
            var value = values.get(i++);
            if (!(value instanceof JsonObject object)) throw new IllegalArgumentException("Actions must be objects");
            Action action = Action.parse(object);
            if (action.attack() || action.use()) {
                throw new IllegalArgumentException("Population supports movement and camera, not attack or use");
            }
            if (entry.getValue().reason == null) actions.put(entry.getKey(), action);
        }
        batch = new Batch(request, actions, ticks, queued, format.equals("compact"), Protocol.bool(data, "profile"));
        if (recording != null && recording.frames() == 0) recordFrame(false, null);
        actions.keySet().forEach(id -> agents.get(id).steps++);
        if (actions.isEmpty()) {
            finishBatch();
        } else if (!clock.equals("world")) {
            while (batch != null && !session.closed && !stopped && !server.isPublished()) advance();
            if (batch != null && !session.closed) {
                batch = null;
                throw new IllegalStateException("Private training world changed");
            }
        }
    }

    void worldTick(IntegratedServer instance) {
        if (instance != server || batch == null || stopped || session.closed) return;
        if (server.isPublished() || System.nanoTime() > batch.deadline) {
            var request = batch.request;
            batch = null;
            session.send(Protocol.error(request.id(), "step_timeout", "World ticks stopped or world is no longer private"));
            return;
        }
        if (server.isPaused() || !server.tickRateManager().runsNormally()) return;
        try {
            advance();
        } catch (RuntimeException e) {
            fail(batch == null ? null : batch.request, e);
        }
    }

    private void advance() {
        long startTime = System.nanoTime();
        long frozenNanos = 0;
        PackedBlocks frozen = null;
        populationTicks++;
        batch.ticks++;
        var entries = batch.actions.entrySet().iterator();
        var replayActions = recording == null ? null : new LinkedHashMap<>(batch.actions);
        while (entries.hasNext()) {
            var entry = entries.next();
            int id = entry.getKey();
            var agent = agents.get(id);
            var player = agent.player;
            if (level.getChunkSource().getChunkNow(player.getBlockX() >> 4, player.getBlockZ() >> 4) == null) {
                agent.reason = "unloaded";
            } else {
                player.advance(entry.getValue(), batch.ticks == 1);
                agent.ticks++;
                batch.advanced.merge(id, 1, Integer::sum);
                updateEpisode(agent, id);
            }
            if (agent.reason == null && batch.ticks == batch.requestedTicks && agent.steps >= settings.maxSteps()) {
                agent.reason = "step_limit";
            }
            if (agent.reason != null) {
                long started = System.nanoTime();
                if (frozen == null) frozen = new PackedBlocks(level, settings);
                agent.terminalState = state(agent);
                agent.terminalBlocks = frozen.capture(player);
                frozenNanos += System.nanoTime() - started;
                batch.ended.add(id);
                entries.remove();
            }
        }
        batch.observationNanos += frozenNanos;
        batch.physicsNanos += System.nanoTime() - startTime - frozenNanos;
        if (recording != null) recordFrame(false, replayActions);
        if (batch.ticks >= batch.requestedTicks || batch.actions.isEmpty()) finishBatch();
    }

    private void updateEpisode(Agent agent, int id) {
        var player = agent.player;
        if (!player.isAlive()) {
            agent.reason = "death";
        } else if (player.getY() < (course == null ? start.y - 4 : course.fallY())) {
            agent.reason = "fall";
        } else if (course == null) {
            if (TrainingWorld.landedOnFinish(player, settings.course())) agent.reason = "goal";
        } else if (generated != null ? generated.landedOnFinish(player) : course.landedOnFinish(player)) {
            agent.reason = "goal";
        } else if (player.onGround() && player.mainSupportingBlockPos.isPresent()) {
            var pos = player.mainSupportingBlockPos.get();
            var block = level.getBlockState(pos);
            if (block.is(Blocks.GOLD_BLOCK)) {
                int index = course.checkpoints().indexOf(pos);
                if (index >= 0 && !agent.visited.get(index)) {
                    agent.visited.set(index);
                    batch.checkpoints.computeIfAbsent(id, ignored -> new JsonArray()).add(index);
                }
            }
        }
    }

    private void finishBatch() {
        Batch finished = batch;
        batch = null;
        try {
            publishView();
            send(finished.request, finished);
        } catch (RuntimeException e) {
            fail(finished.request, e);
        }
    }

    private void fail(Request request, RuntimeException error) {
        batch = null;
        RlMod.LOG.error("Minecraft RL population failed", error);
        if (request != null) session.send(Protocol.error(request.id(), "population_error", error.toString()));
    }

    private void send(Request request, Batch finished) {
        long started = System.nanoTime();
        boolean compact = finished != null && finished.compact;
        PackedBlocks snapshots = compact ? new PackedBlocks(level, settings) : null;
        var windows = new JsonArray();
        var windowIds = new java.util.IdentityHashMap<PackedBlocks.Volume, Integer>();
        var reply = Protocol.ok(request.id());
        reply.addProperty("ticks", finished == null ? 0 : finished.ticks);
        reply.addProperty("population_tick", populationTicks);
        reply.addProperty("world_tick", level.getGameTime());
        var records = new JsonArray();
        for (var entry : agents.entrySet()) {
            int id = entry.getKey();
            Agent agent = entry.getValue();
            var record = new JsonObject();
            int elapsed = finished == null ? 0 : finished.advanced.getOrDefault(id, 0);
            var checkpoints = finished == null ? new JsonArray() : finished.checkpoints.getOrDefault(id, new JsonArray());
            boolean truncated = "step_limit".equals(agent.reason) || "unloaded".equals(agent.reason);
            record.addProperty("id", id);
            var activeSpawn = agent.initialPosition;
            if (activeSpawn != null) record.add("episode_origin", Protocol.vector(activeSpawn));
            record.addProperty("ticks", elapsed);
            record.addProperty("episode_ticks", agent.ticks);
            record.addProperty("steps", agent.steps);
            record.addProperty("reason", agent.reason);
            record.addProperty("ended_this_step", finished != null && finished.ended.contains(id));
            record.addProperty("terminated", agent.reason != null && !truncated);
            record.addProperty("truncated", truncated);
            record.add("new_checkpoints", checkpoints);
            if (compact) {
                var volume = agent.terminalBlocks == null ? snapshots.capture(agent.player) : agent.terminalBlocks;
                Integer slot = windowIds.get(volume);
                if (slot == null) {
                    slot = windows.size();
                    windowIds.put(volume, slot);
                    windows.add(volume.base64());
                }
                record.addProperty("block_index", slot);
                record.add("observation", state(agent));
            } else {
                record.add("observation", observation(agent));
            }
            records.add(record);
        }
        reply.add("agents", records);
        if (compact) {
            reply.add("block_shape", PackedBlocks.shape(settings));
            reply.add("block_windows", windows);
        }
        if (finished != null && finished.profile) {
            var profile = new JsonObject();
            profile.addProperty("queue_ns", finished.queueNanos);
            profile.addProperty("physics_ns", finished.physicsNanos);
            profile.addProperty("observation_ns", finished.observationNanos + System.nanoTime() - started);
            reply.add("profile", profile);
        }
        session.send(reply);
    }

    private JsonObject state(Agent agent) {
        return agent.terminalState != null ? agent.terminalState
                : Observation.captureState(agent.player, agent.ticks, course, agent.visited, generated);
    }

    private JsonObject observation(Agent agent) {
        if (agent.terminalState == null) {
            return Observation.capture(agent.player, settings, agent.ticks, course, agent.visited, generated);
        }
        if (agent.terminalLegacyBlocks == null) agent.terminalLegacyBlocks = agent.terminalBlocks.legacy(settings);
        var result = agent.terminalState.deepCopy();
        result.add("blocks", agent.terminalLegacyBlocks);
        return result;
    }

    private void publishView() {
        if (!visualize || stopped) {
            view = null;
            return;
        }
        var markers = new ArrayList<Marker>();
        agents.forEach((id, agent) -> markers.add(new Marker(id, agent.player.position(),
                agent.player.getYRot(), agent.player.getXRot(), agent.player.isCrouching(), agent.reason)));
        view = new View(List.copyOf(markers), follow);
    }
}
