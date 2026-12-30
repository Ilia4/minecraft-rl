package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

record CurriculumSpawn(Vec3 position, float yaw, float pitch) {
    static CurriculumSpawn parse(JsonObject data, ServerLevel level, CustomCourse course) {
        for (String field : java.util.List.of("x", "y", "z", "yaw", "pitch")) {
            if (!data.has(field)) throw new IllegalArgumentException("Missing " + field);
        }
        var point = new Vec3(Protocol.number(data, "x", 0, -29999984, 29999984),
                Protocol.number(data, "y", 0, level.getMinY(), level.getMaxY()),
                Protocol.number(data, "z", 0, -29999984, 29999984));
        var spawn = new CurriculumSpawn(point, (float) (Protocol.number(data, "yaw", 0, -Float.MAX_VALUE, Float.MAX_VALUE) % 360),
                (float) Protocol.number(data, "pitch", 0, -90, 90));
        spawn.validate(level, course);
        return spawn;
    }

    void validate(ServerLevel level, CustomCourse course) {
        var box = new AABB(position.x - .3, position.y, position.z - .3,
                position.x + .3, position.y + 1.8, position.z + .3);
        if (position.y < course.fallY() || box.maxY > level.getMaxY() + 1
                || !level.getWorldBorder().isWithinBounds(box)) {
            throw new IllegalArgumentException("Spawn outside playable world or below fall_y");
        }
        level.getChunk(BlockPos.containing(position));
        if (!level.noCollision(box)) throw new IllegalArgumentException("Spawn obstructed");
        var feet = new AABB(box.minX, box.minY - 1e-6, box.minZ, box.maxX, box.minY, box.maxZ);
        if (!level.getBlockCollisions(null, feet).iterator().hasNext()) {
            throw new IllegalArgumentException("Spawn requires a supporting block");
        }
    }

    static JsonArray blocks(ServerLevel level, CustomCourse course) {
        var bounds = course.bounds().orElseThrow(() -> new IllegalArgumentException(
                "Missing registration bounds. Register the course again with /rl setup"));
        long volume = (long) bounds.getXSpan() * bounds.getYSpan() * bounds.getZSpan();
        if (volume < 1 || volume > 262144) throw new IllegalArgumentException("Invalid course bounds");
        var rows = new JsonArray((int) volume);
        for (var pos : BlockPos.betweenClosed(bounds.minX(), bounds.minY(), bounds.minZ(),
                bounds.maxX(), bounds.maxY(), bounds.maxZ())) {
            var row = ReplaySnapshot.json(pos);
            row.add(BuiltInRegistries.BLOCK.getId(level.getBlockState(pos).getBlock()));
            rows.add(row);
        }
        return rows;
    }
}
