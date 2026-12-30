package local.minecraftrl.mixin;

import local.minecraftrl.RlMod;
import net.minecraft.client.MouseHandler;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(MouseHandler.class)
abstract class MouseHandlerMixin {
    @Shadow private double accumulatedDX;
    @Shadow private double accumulatedDY;

    @Inject(method = "turnPlayer", at = @At("HEAD"), cancellable = true)
    private void rlSuppressManualLook(CallbackInfo callback) {
        if (RlMod.BRIDGE.ownsInput()) {
            accumulatedDX = 0;
            accumulatedDY = 0;
            callback.cancel();
        }
    }
}
