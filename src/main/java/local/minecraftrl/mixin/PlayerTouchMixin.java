package local.minecraftrl.mixin;

import local.minecraftrl.VirtualPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.player.Player;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Player.class)
abstract class PlayerTouchMixin {
    @Inject(method = "touch", at = @At("HEAD"), cancellable = true)
    private void rlIgnoreTouch(Entity entity, CallbackInfo callback) {
        if ((Object) this instanceof VirtualPlayer) callback.cancel();
    }
}
