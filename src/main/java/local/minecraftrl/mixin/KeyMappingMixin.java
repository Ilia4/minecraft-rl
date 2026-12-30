package local.minecraftrl.mixin;

import local.minecraftrl.RlMod;
import net.minecraft.client.KeyMapping;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(KeyMapping.class)
abstract class KeyMappingMixin {
    @Inject(method = "isDown", at = @At("HEAD"), cancellable = true)
    private void rlKey(CallbackInfoReturnable<Boolean> callback) {
        Boolean pressed = RlMod.BRIDGE.key((KeyMapping) (Object) this);
        if (pressed != null) {
            callback.setReturnValue(pressed);
        }
    }
}
