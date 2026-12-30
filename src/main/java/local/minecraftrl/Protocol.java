package local.minecraftrl;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import net.minecraft.world.phys.Vec3;

final class Protocol {
    private Protocol() {}

    static JsonObject ok(String id) {
        JsonObject json = new JsonObject();
        json.addProperty("id", id);
        json.addProperty("ok", true);
        return json;
    }

    static JsonObject error(String id, String code, String message) {
        JsonObject json = new JsonObject();
        if (id == null) {
            json.add("id", com.google.gson.JsonNull.INSTANCE);
        } else {
            json.addProperty("id", id);
        }
        json.addProperty("ok", false);
        JsonObject details = new JsonObject();
        details.addProperty("code", code);
        details.addProperty("message", message);
        json.add("error", details);
        return json;
    }

    static String string(JsonObject json, String key) {
        JsonElement value = json.get(key);
        if (value == null || !value.isJsonPrimitive() || !value.getAsJsonPrimitive().isString()) {
            throw new IllegalArgumentException(key + " must be a string");
        }
        return value.getAsString();
    }

    static double number(JsonElement value, String key, double min, double max) {
        if (value == null || !value.isJsonPrimitive() || !value.getAsJsonPrimitive().isNumber()) {
            throw new IllegalArgumentException(key + " must be a number");
        }
        double result = value.getAsDouble();
        if (!Double.isFinite(result) || result < min || result > max) {
            throw new IllegalArgumentException(key + " out of range [" + min + ", " + max + "]");
        }
        return result;
    }

    static double number(JsonObject json, String key, double fallback, double min, double max) {
        return json.has(key) ? number(json.get(key), key, min, max) : fallback;
    }

    static int integer(JsonObject json, String key, int fallback, int min, int max) {
        double value = number(json, key, fallback, min, max);
        if (Math.rint(value) != value) {
            throw new IllegalArgumentException(key + " must be an integer");
        }
        return (int) value;
    }

    static boolean bool(JsonObject json, String key) {
        if (!json.has(key)) {
            return false;
        }
        JsonElement value = json.get(key);
        if (!value.isJsonPrimitive() || !value.getAsJsonPrimitive().isBoolean()) {
            throw new IllegalArgumentException(key + " must be a boolean");
        }
        return value.getAsBoolean();
    }

    static Vec3 vector(JsonObject json, String key, Vec3 fallback) {
        if (!json.has(key)) {
            return fallback;
        }
        JsonElement value = json.get(key);
        if (!(value instanceof JsonArray array) || array.size() != 3) {
            throw new IllegalArgumentException(key + " must be [x, y, z]");
        }
        return new Vec3(number(array.get(0), key, -100_000, 100_000),
                number(array.get(1), key, -50, 300),
                number(array.get(2), key, -100_000, 100_000));
    }

    static JsonArray vector(Vec3 vector) {
        JsonArray array = new JsonArray();
        array.add(vector.x);
        array.add(vector.y);
        array.add(vector.z);
        return array;
    }
}
