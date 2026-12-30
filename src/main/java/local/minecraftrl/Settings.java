package local.minecraftrl;

import com.google.gson.JsonObject;
import net.minecraft.core.BlockPos;
import net.minecraft.world.phys.Vec3;

record Settings(String mode, int ticks, int sx, int sy, int sz, int maxSteps, Course course) {
    static final Settings DEFAULT = new Settings("stepped", 4, 11, 7, 11, 200,
            new Course(new Vec3(0.5, 250, 0.5), new Vec3(5.5, 250, 0.5), 2));

    boolean custom() {
        return mode.equals("custom");
    }

    boolean generated() {
        return mode.equals("generated");
    }

    boolean stepped() {
        return !mode.equals("realtime");
    }

    Settings update(JsonObject data) {
        String nextMode = data.has("mode") ? Protocol.string(data, "mode") : mode;
        if (nextMode.equals("gap")) nextMode = "stepped";
        if (!nextMode.equals("stepped") && !nextMode.equals("realtime") && !nextMode.equals("custom")
                && !nextMode.equals("generated")) {
            throw new IllegalArgumentException("mode must be gap, stepped, realtime, custom or generated");
        }
        boolean hasGeometry = data.has("start") || data.has("goal") || data.has("gap");
        if ((nextMode.equals("custom") || nextMode.equals("generated")) && hasGeometry) {
            throw new IllegalArgumentException("Use /rl setup for custom courses or generate_map for generated courses");
        }
        Vec3 start = Protocol.vector(data, "start", course.start());
        int gap = Protocol.integer(data, "gap", course.gap(), 1, 24);
        Vec3 goal = course.goal();
        if ((data.has("gap") || data.has("start")) && !data.has("goal")) {
            int distance = gap + 3;
            goal = start.add(course.dx() * distance, 0, course.dz() * distance);
        }
        goal = Protocol.vector(data, "goal", goal);
        return new Settings(nextMode, Protocol.integer(data, "ticks", ticks, 1, 120),
                dimension(data, "size_x", sx), dimension(data, "size_y", sy), dimension(data, "size_z", sz),
                Protocol.integer(data, "max_steps", maxSteps, 1, 100_000), new Course(start, goal, gap));
    }

    private static int dimension(JsonObject data, String key, int fallback) {
        int size = Protocol.integer(data, key, fallback, 1, 21);
        if (size % 2 != 1) {
            throw new IllegalArgumentException(key + " must be odd");
        }
        return size;
    }

    JsonObject json(CustomCourse customCourse) {
        JsonObject json = new JsonObject();
        json.addProperty("mode", mode);
        json.addProperty("ticks", ticks);
        json.addProperty("size_x", sx);
        json.addProperty("size_y", sy);
        json.addProperty("size_z", sz);
        json.addProperty("max_steps", maxSteps);
        if (customCourse == null && generated()) {
            json.add("checkpoints", new com.google.gson.JsonArray());
        } else if (customCourse == null) {
            json.addProperty("gap", course.gap());
            json.add("start", Protocol.vector(course.start()));
            json.add("goal", Protocol.vector(course.goal()));
        } else {
            json.add("start", Protocol.vector(customCourse.start()));
            json.add("goal", Protocol.vector(customCourse.goal()));
            json.addProperty("fall_y", customCourse.fallY());
            json.addProperty("yaw", customCourse.yaw());
            json.addProperty("pitch", customCourse.pitch());
            json.addProperty("dimension", customCourse.dimension());
            var checkpoints = new com.google.gson.JsonArray();
            for (BlockPos pos : customCourse.checkpoints()) {
                var coordinates = new com.google.gson.JsonArray();
                coordinates.add(pos.getX());
                coordinates.add(pos.getY());
                coordinates.add(pos.getZ());
                checkpoints.add(coordinates);
            }
            json.add("checkpoints", checkpoints);
        }
        return json;
    }

    record Course(Vec3 start, Vec3 goal, int gap) {
        static final int HALF_WIDTH = 1;

        Course {
            int x = BlockPos.containing(goal).getX() - BlockPos.containing(start).getX();
            int z = BlockPos.containing(goal).getZ() - BlockPos.containing(start).getZ();
            int distance = Math.abs(x) + Math.abs(z);
            if ((x != 0 && z != 0) || start.y != goal.y || Math.floor(start.y) != start.y
                    || distance < gap + 1 || distance > gap + 16) {
                throw new IllegalArgumentException(
                        "Course needs integer Y, equal Y, one horizontal axis, and goal " +
                        "between gap + 1 and gap + 16 blocks away");
            }
        }

        BlockPos origin() {
            return BlockPos.containing(start).below();
        }

        int dx() {
            return Integer.compare(BlockPos.containing(goal).getX(), origin().getX());
        }

        int dz() {
            return Integer.compare(BlockPos.containing(goal).getZ(), origin().getZ());
        }

        int distance() {
            return Math.abs(BlockPos.containing(goal).getX() - origin().getX())
                    + Math.abs(BlockPos.containing(goal).getZ() - origin().getZ());
        }

        float yaw() {
            return (float) Math.toDegrees(Math.atan2(-dx(), dz()));
        }

        BlockPos floor(int forward, int side) {
            return origin().offset(dx() * forward + dz() * side, 0, dz() * forward + dx() * side);
        }

        int firstFinishRow() {
            return gap + 1;
        }

        int lastFinishRow() {
            return distance() + 2;
        }

        boolean isFinishBlock(BlockPos pos) {
            BlockPos origin = origin();
            int x = pos.getX() - origin.getX();
            int z = pos.getZ() - origin.getZ();
            int forward = x * dx() + z * dz();
            int side = x * dz() + z * dx();
            return pos.getY() == origin.getY() && Math.abs(side) <= HALF_WIDTH
                    && forward >= firstFinishRow() && forward <= lastFinishRow();
        }
    }
}
