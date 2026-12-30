package local.minecraftrl.mixin;

import local.minecraftrl.EpisodeControls;
import local.minecraftrl.RlMod;
import net.minecraft.client.player.ClientInput;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.entity.player.Input;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(LocalPlayer.class)
abstract class LocalPlayerMixin implements EpisodeControls {
    @Shadow public ClientInput input;
    @Shadow private boolean crouching;
    @Shadow protected int sprintTriggerTime;
    @Shadow private int autoJumpTime;

    @Override
    public void rlResetInput() {
        input.keyPresses = Input.EMPTY;
        crouching = false;
        sprintTriggerTime = 0;
        autoJumpTime = 0;
    }

    @Inject(method = "tick", at = @At("HEAD"), cancellable = true)
    private void rlBeforePlayerTick(CallbackInfo callback) {
        if (RlMod.BRIDGE.beforePlayerTick((LocalPlayer) (Object) this)) {
            callback.cancel();
        }
    }

    @Inject(method = "tick", at = @At("RETURN"))
    private void rlAfterPlayerTick(CallbackInfo callback) {
        RlMod.BRIDGE.afterPlayerTick((LocalPlayer) (Object) this);
    }
}
