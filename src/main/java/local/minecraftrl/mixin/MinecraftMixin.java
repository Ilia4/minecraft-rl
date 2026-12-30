package local.minecraftrl.mixin;

import local.minecraftrl.GameControls;
import local.minecraftrl.RlMod;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.gen.Invoker;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Minecraft.class)
public abstract class MinecraftMixin implements GameControls {
    @Shadow private int rightClickDelay;

    @Override
    @Invoker("startAttack")
    public abstract boolean rlStartAttack();

    @Override
    @Invoker("continueAttack")
    public abstract void rlContinueAttack(boolean attacking);

    @Override
    @Invoker("startUseItem")
    public abstract void rlUseItem();

    @Override
    @Invoker("pick")
    public abstract void rlPick(float partialTick);

    @Override
    public int rlUseDelay() {
        return rightClickDelay;
    }

    @Inject(method = "tick", at = @At("HEAD"))
    private void rlBeforeTick(CallbackInfo callback) {
        var game = (Minecraft) (Object) this;
        if (RlMod.REPLAY.selected()) RlMod.REPLAY.tick(game);
        else RlMod.BRIDGE.beforeTick(game);
    }

    @Inject(method = "tick", at = @At("RETURN"))
    private void rlAfterTick(CallbackInfo callback) {
        if (!RlMod.REPLAY.selected()) RlMod.BRIDGE.afterTick((Minecraft) (Object) this);
    }

    @Inject(method = "renderFrame", at = @At("HEAD"))
    private void rlBeforeFrame(boolean ticking, CallbackInfo callback) {
        RlMod.REPLAY.beforeRender((Minecraft) (Object) this);
    }

    @Inject(method = "renderFrame", at = @At("RETURN"))
    private void rlAfterFrame(boolean ticking, CallbackInfo callback) {
        RlMod.REPLAY.afterRender((Minecraft) (Object) this);
    }

    @Inject(method = "handleKeybinds", at = @At("HEAD"), cancellable = true)
    private void rlManualControls(CallbackInfo callback) {
        if (RlMod.BRIDGE.ownsInput()) {
            callback.cancel();
        }
    }
}
