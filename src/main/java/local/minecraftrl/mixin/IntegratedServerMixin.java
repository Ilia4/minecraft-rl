package local.minecraftrl.mixin;

import java.util.function.BooleanSupplier;
import local.minecraftrl.RlMod;
import net.minecraft.client.server.IntegratedServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(IntegratedServer.class)
abstract class IntegratedServerMixin {
    @Inject(method = "tickServer", at = @At("RETURN"))
    private void rlPopulationTick(BooleanSupplier timeRemaining, CallbackInfo callback) {
        RlMod.BRIDGE.populationWorldTick((IntegratedServer) (Object) this);
    }
}
