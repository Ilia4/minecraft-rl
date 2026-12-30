package local.minecraftrl;

import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.clock.ClockNetworkState;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.phys.Vec3;

/** Client-only playback, enabled by a JVM property in a separate instance. */
public final class ReplayPlayback {
    private record Camera(double tick, Vec3 point, float yaw, float pitch, int fov) {}
    private final String source = System.getProperty("minecraft.rl.replay");
    private final String sandbox = "rl-replay-" + UUID.randomUUID().toString().substring(0, 12);
    private final LinkedHashMap<Integer, PopulationAvatar> avatars = new LinkedHashMap<>();
    private final Set<Integer> hidden = new HashSet<>();
    private ReplayReader reader;
    private CompletableFuture<Void> loading;
    private ClientLevel level;
    private PopulationAvatar cameraEntity;
    private List<Camera> camera = List.of();
    private List<Entity> visible = List.of();
    private Vec3 defaultCamera;
    private Path export;
    private volatile boolean writing;
    private volatile IOException exportError;
    private volatile int exported;
    private int fps, exportCount, applied = -1;
    private double exportStart, loopStart = -1, loopEnd;
    private double cursor, speed = 1;
    private long previous, origin, lastTick, readyAt;
    private boolean opened, ready, disabled, paused, free, names, hud;
    private Integer follow;
    private String angle = "orbit";

    public boolean selected() { return source != null; }

    public void tick(Minecraft game) {
        if (!selected() || disabled) return;
        try {
            if (!opened && game.isGameLoadFinished() && game.gui.screen() instanceof TitleScreen title) {
                opened = true;
                reader = new ReplayReader(Path.of(source));
                origin = reader.frame(0).tick();
                lastTick = reader.frame(reader.frames - 1).tick();
                configureExport();
                readCamera();
                game.options.pauseOnLostFocus = false;
                game.createWorldOpenFlows().createFreshLevel(sandbox,
                        new LevelSettings(sandbox, GameType.SPECTATOR, LevelSettings.DifficultySettings.DEFAULT,
                                false, WorldDataConfiguration.DEFAULT), new WorldOptions(2026, false, false),
                        WorldPresets::createTestWorldDimensions, title);
            }
            var server = game.getSingleplayerServer();
            if (!opened || server == null || game.level == null || game.player == null
                    || !sandbox.equals(server.getWorldData().getLevelName()) || server.isPublished()) return;
            if (loading == null && game.gui.screen() == null) {
                level = game.level;
                UUID viewer = game.player.getUUID();
                var start = reader.frame(0).actors().getFirst().position();
                defaultCamera = start.add(6, 4, -7);
                loading = server.submit(() -> {
                    if (server.isPublished()) throw new IllegalStateException("Replay requires a private world");
                    var target = server.overworld();
                    reader.snapshot.apply(target);
                    var player = server.getPlayerList().getPlayer(viewer);
                    if (player != null) player.connection.teleport(defaultCamera.x, defaultCamera.y, defaultCamera.z, 0, 0);
                });
            }
            if (!ready && loading != null && loading.isDone()) {
                loading.join();
                if (!game.level.hasChunkAt(BlockPos.containing(defaultCamera))) return;
                ready = true;
                readyAt = System.nanoTime();
                if (game.gui.hud.isHidden() == hud) game.gui.hud.toggle();
                RlMod.LOG.info("Replay ready: {} frames, {} physical ticks, {} agents", reader.frames,
                        duration(), reader.frame(0).actors().size());
            }
            if (ready && hud && game.player.tickCount % 10 == 0) {
                var frame = reader.frame(index(cursor));
                long wins = frame.actors().stream().filter(a -> a.reason() == 1).count();
                long fallen = frame.actors().stream().filter(a -> a.reason() == 2 || a.reason() == 3).count();
                long active = frame.actors().stream().filter(a -> a.reason() == 0).count();
                game.player.sendOverlayMessage(Component.literal("Replay  G" + reader.metadata.get("generation").getAsInt()
                        + "  " + (long) cursor + "/" + duration() + "t  active " + active + "  goal " + wins + "  fall " + fallen));
            }
        } catch (Exception e) {
            fail(game, e);
        }
    }

    private void configureExport() throws IOException {
        String out = System.getProperty("minecraft.rl.export");
        if (out == null) return;
        fps = Integer.getInteger("minecraft.rl.fps", 60);
        if (fps != 30 && fps != 60 && fps != 120) throw new IOException("Export FPS must be 30, 60 or 120");
        exportStart = Double.parseDouble(System.getProperty("minecraft.rl.from", "0"));
        double end = Double.parseDouble(System.getProperty("minecraft.rl.to", Long.toString(duration())));
        if (!Double.isFinite(exportStart) || !Double.isFinite(end) || exportStart < 0
                || end <= exportStart || end > duration()) throw new IOException("Invalid export tick range");
        exportCount = Math.max(1, (int) Math.ceil((end - exportStart) * fps / 20));
        export = Path.of(out).toAbsolutePath();
        Files.createDirectory(export);
    }

    private void readCamera() throws IOException {
        String path = System.getProperty("minecraft.rl.camera");
        if (path == null) return;
        var frames = new ArrayList<Camera>();
        try (var input = Files.newBufferedReader(Path.of(path))) {
            for (var item : JsonParser.parseReader(input).getAsJsonArray()) {
                var key = item.getAsJsonObject();
                var point = key.getAsJsonArray("position");
                double tick = key.get("tick").getAsDouble();
                if (!Double.isFinite(tick) || tick < 0 || (!frames.isEmpty() && tick <= frames.getLast().tick)) {
                    throw new IOException("Camera ticks must be increasing");
                }
                frames.add(new Camera(tick, new Vec3(point.get(0).getAsDouble(), point.get(1).getAsDouble(),
                        point.get(2).getAsDouble()), key.get("yaw").getAsFloat(), key.get("pitch").getAsFloat(),
                        Mth.clamp(key.get("fov").getAsInt(), 30, 110)));
            }
        }
        camera = List.copyOf(frames);
    }

    public void beforeRender(Minecraft game) {
        if (!ready || disabled || game.level != level || game.player == null) return;
        try {
            if (exportError != null) throw exportError;
            long now = System.nanoTime();
            if (export != null) {
                cursor = exportStart + Math.min(exported, exportCount - 1) * 20.0 / fps;
            } else if (!paused && previous != 0 && game.gui.screen() == null && now - readyAt >= 800_000_000L) {
                cursor += (now - previous) * 20e-9 * speed;
                if (loopStart >= 0 && cursor >= loopEnd) cursor = loopStart + (cursor - loopStart) % (loopEnd - loopStart);
                if (cursor >= duration()) {
                    cursor = duration();
                    paused = true;
                }
            }
            previous = now;
            render(game);
        } catch (Exception e) {
            fail(game, e);
        }
    }

    public void afterRender(Minecraft game) {
        if (!ready || disabled || export == null || writing || exported >= exportCount
                || game.level != level || game.gui.screen() != null || System.nanoTime() - readyAt < 800_000_000L) return;
        writing = true;
        Path out = export.resolve("frame-%06d.png".formatted(exported));
        Screenshot.takeScreenshot(game.gameRenderer.mainRenderTarget(), image -> {
            Thread.startVirtualThread(() -> {
                try (image) {
                    image.writeToFile(out);
                    if (++exported == exportCount) {
                        Files.writeString(export.resolve("done.txt"), exported + " frames, " + fps + " fps");
                        RlMod.LOG.info("Replay export finished: {}", export);
                    }
                } catch (IOException e) {
                    exportError = e;
                } finally {
                    writing = false;
                }
            });
        });
    }

    private long duration() { return lastTick - origin; }

    private int index(double tick) throws IOException {
        int near = Math.max(0, applied);
        for (int i = near; i < Math.min(near + 5, reader.frames); i++) {
            if (reader.frame(i).tick() - origin > tick) break;
            if (i == reader.frames - 1 || reader.frame(i + 1).tick() - origin > tick) return i;
        }
        int low = 0, high = reader.frames - 1;
        while (low < high) {
            int mid = (low + high + 1) >>> 1;
            if (reader.frame(mid).tick() - origin <= tick) low = mid;
            else high = mid - 1;
        }
        return low;
    }

    private void render(Minecraft game) throws IOException {
        int index = index(cursor);
        var a = reader.frame(index);
        var b = reader.frame(Math.min(index + 1, reader.frames - 1));
        float fraction = b.reset() ? 0 : (float) Mth.clamp(cursor - (a.tick() - origin), 0, 1);
        applyChanges(index);
        level.setRainLevel(a.rain());
        level.setThunderLevel(a.thunder());
        level.dimensionType().defaultClock().ifPresent(clock -> {
            double time = Mth.lerp((double) fraction, a.time(), b.time());
            long whole = (long) Math.floor(time);
            level.clockManager().handleUpdates(level.getGameTime(),
                    java.util.Map.of(clock, new ClockNetworkState(whole, (float) (time - whole), 0)));
        });
        var models = new ArrayList<Entity>(a.actors().size());
        for (int i = 0; i < a.actors().size(); i++) {
            var actor = a.actors().get(i);
            var next = b.actors().get(i);
            var model = avatars.computeIfAbsent(actor.id(), id -> new PopulationAvatar(level,
                    new Population.Marker(id, actor.position(), actor.yaw(), actor.pitch(), false, null), actor.skin()));
            model.replayPose(actor, next, fraction, names);
            if (!hidden.contains(actor.id())) models.add(model);
        }
        visible = List.copyOf(models);
        if (free) {
            if (game.getCameraEntity() == cameraEntity) game.setCameraEntity(game.player);
            return;
        }
        Camera view = camera.isEmpty() || follow != null ? automatic(a) : cameraAt(cursor);
        if (cameraEntity == null) {
            cameraEntity = new PopulationAvatar(level,
                    new Population.Marker(0, view.point, view.yaw, view.pitch, false, null), 0);
        }
        cameraEntity.setPos(view.point.subtract(0, cameraEntity.getEyeHeight(), 0));
        cameraEntity.setYRot(view.yaw);
        cameraEntity.setXRot(view.pitch);
        cameraEntity.setOldPosAndRot();
        if (game.getCameraEntity() != cameraEntity) game.setCameraEntity(cameraEntity);
        if (game.options.fov().get() != view.fov) game.options.fov().set(view.fov);
    }

    private void applyChanges(int index) throws IOException {
        if (index < applied) {
            // Undo only the changed blocks, leaving the snapshot and unrelated terrain intact.
            var snapshot = reader.snapshot;
            for (int j = index + 1; j <= applied; j++) {
                for (var change : reader.frame(j).changes()) {
                    var pos = BlockPos.of(change.pos());
                    if (snapshot.contains(pos)) level.setBlock(pos, Block.stateById(snapshot.state(pos)), Block.UPDATE_CLIENTS);
                }
            }
            applied = -1;
        }
        for (int j = applied + 1; j <= index; j++) {
            for (var change : reader.frame(j).changes()) {
                var pos = BlockPos.of(change.pos());
                if (reader.snapshot.contains(pos)) level.setBlock(pos, Block.stateById(change.state()), Block.UPDATE_CLIENTS);
            }
        }
        applied = index;
    }

    private Camera automatic(ReplayReader.Frame frame) {
        var actor = frame.actors().getFirst();
        var selected = follow == null ? null : avatars.get(follow);
        Vec3 focus = selected == null ? actor.position().add(0, 0.8, 0) : selected.position().add(0, 0.9, 0);
        double phase = cursor * 0.018 + .7;
        Vec3 point = focus.add(switch (angle) {
            case "top" -> new Vec3(0, 13, -0.5);
            case "side" -> new Vec3(7, 2.5, 0);
            default -> new Vec3(7 * Math.cos(phase), 3 + Math.sin(phase), -7 * Math.sin(phase));
        });
        if (selected == null && follow == null) {
            var first = avatars.get(actor.id());
            if (first != null) {
                Vec3 smooth = first.position().subtract(actor.position());
                point = point.add(smooth);
                focus = focus.add(smooth);
            }
        }
        Vec3 delta = focus.subtract(point);
        return new Camera(cursor, point, (float) Math.toDegrees(Math.atan2(-delta.x, delta.z)),
                (float) -Math.toDegrees(Math.atan2(delta.y, delta.horizontalDistance())), 65);
    }

    private Camera cameraAt(double tick) {
        Camera first = camera.getFirst();
        if (tick <= first.tick()) return first;
        for (int i = 1; i < camera.size(); i++) {
            Camera next = camera.get(i);
            if (tick <= next.tick()) {
                float t = (float) ((tick - first.tick()) / (next.tick() - first.tick()));
                t = t * t * (3 - 2 * t);
                return new Camera(tick, first.point().lerp(next.point(), t), Mth.rotLerp(t, first.yaw(), next.yaw()),
                        Mth.lerp(t, first.pitch(), next.pitch()), Math.round(Mth.lerp(t, first.fov(), next.fov())));
            }
            first = next;
        }
        return first;
    }

    public Iterable<Entity> entities(ClientLevel queried, Iterable<Entity> vanilla) {
        if (!ready || disabled || queried != level) return vanilla;
        return com.google.common.collect.Iterables.concat(vanilla, visible);
    }

    public boolean command(Minecraft game, String command) {
        var tokens = command.split("\\s+");
        if (!tokens[0].equals("rlreplay")) return false;
        if (!ready || disabled) return false;
        try {
            String verb = tokens.length > 1 ? tokens[1] : "status";
            switch (verb) {
                case "play" -> { if (cursor >= duration()) cursor = 0; paused = false; }
                case "pause" -> paused = true;
                case "speed" -> speed = number(tokens[2], .1, 10);
                case "tick", "seek" -> { cursor = number(tokens[2], 0, duration()); paused = true; }
                case "step" -> { cursor = Mth.clamp(cursor + Integer.parseInt(tokens[2]), 0, duration()); paused = true; }
                case "loop" -> {
                    if (tokens[2].equals("off")) loopStart = -1;
                    else {
                        double start = number(tokens[2], 0, duration());
                        double end = number(tokens[3], 0, duration());
                        if (end <= start) throw new IllegalArgumentException("Loop end must be after start");
                        loopStart = start; loopEnd = end; cursor = start; paused = false;
                    }
                }
                case "free" -> { free = true; follow = null; }
                case "follow" -> { follow = Integer.parseInt(tokens[2]); angle = "orbit"; free = false; }
                case "top", "side", "orbit" -> { angle = verb; free = false; follow = null; camera = List.of(); }
                case "path" -> { readCamera(); free = false; follow = null; }
                case "names" -> names = !names;
                case "hud" -> {
                    hud = !hud;
                    if (game.gui.hud.isHidden() == hud) game.gui.hud.toggle();
                    if (!hud) game.player.sendOverlayMessage(Component.empty());
                }
                case "hide" -> hidden.add(Integer.parseInt(tokens[2]));
                case "best" -> {
                    int count = (int) number(tokens[2], 1, 50);
                    var actors = new ArrayList<>(reader.frame(reader.frames - 1).actors());
                    var goal = reader.metadata.getAsJsonArray("goal");
                    var finish = new Vec3(goal.get(0).getAsDouble(), goal.get(1).getAsDouble(), goal.get(2).getAsDouble());
                    actors.sort(java.util.Comparator
                            .comparing((ReplayReader.Actor actor) -> actor.reason() != 1)
                            .thenComparingDouble(actor -> actor.reason() == 1 ? actor.age() : actor.position().distanceToSqr(finish))
                            .thenComparingInt(ReplayReader.Actor::id));
                    hidden.clear();
                    actors.stream().skip(count).forEach(actor -> hidden.add(actor.id()));
                }
                case "show" -> {
                    if (tokens[2].equals("all")) hidden.clear();
                    else hidden.remove(Integer.parseInt(tokens[2]));
                }
                case "status" -> {}
                default -> throw new IllegalArgumentException("play pause speed tick step loop free follow top side orbit path names hud hide best show status");
            }
            game.showDebugChat(Component.literal(String.format(Locale.ROOT,
                    "Replay %s · %.1f/%dt · %.2fx · %s", verb, cursor, duration(), speed, paused ? "paused" : "playing")));
        } catch (Exception e) {
            game.showDebugChat(Component.literal("Replay: " + e.getMessage()));
        }
        return true;
    }

    private static double number(String value, double min, double max) {
        double number = Double.parseDouble(value);
        if (!Double.isFinite(number) || number < min || number > max) throw new IllegalArgumentException("Out of range: " + value);
        return number;
    }

    private void fail(Minecraft game, Exception e) {
        disabled = true;
        if (game.player != null && game.getCameraEntity() == cameraEntity) game.setCameraEntity(game.player);
        if (reader != null) {
            try { reader.close(); } catch (IOException ignored) {}
        }
        RlMod.LOG.error("Minecraft RL replay stopped", e);
    }
}
