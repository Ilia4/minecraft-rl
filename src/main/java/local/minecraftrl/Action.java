package local.minecraftrl;

import com.google.gson.JsonObject;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Options;

record Action(boolean forward, boolean back, boolean left, boolean right, boolean jump, boolean sprint,
              boolean sneak, boolean attack, boolean use, float yaw, float pitch, int slot) {
    static Action parse(JsonObject action) {
        return new Action(Protocol.bool(action, "forward"), Protocol.bool(action, "back"),
                Protocol.bool(action, "left"), Protocol.bool(action, "right"), Protocol.bool(action, "jump"),
                Protocol.bool(action, "sprint"), Protocol.bool(action, "sneak"), Protocol.bool(action, "attack"),
                Protocol.bool(action, "use"), (float) Protocol.number(action, "yaw", 0, -180, 180),
                (float) Protocol.number(action, "pitch", 0, -180, 180),
                Protocol.integer(action, "slot", -1, 0, 8));
    }

    Boolean pressed(Options options, KeyMapping key) {
        if (key == options.keyUp) return forward;
        if (key == options.keyDown) return back;
        if (key == options.keyLeft) return left;
        if (key == options.keyRight) return right;
        if (key == options.keyJump) return jump;
        if (key == options.keySprint) return sprint;
        if (key == options.keyShift) return sneak;
        if (key == options.keyAttack) return attack;
        if (key == options.keyUse) return use;
        return null;
    }
}
