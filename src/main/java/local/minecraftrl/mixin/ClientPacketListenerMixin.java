package local.minecraftrl.mixin;

import local.minecraftrl.RlMod;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientPacketListener;
import net.minecraft.network.protocol.game.ClientboundPlayerPositionPacket;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ClientPacketListener.class)
abstract class ClientPacketListenerMixin {
    @Inject(method = "sendCommand", at = @At("HEAD"), cancellable = true)
    private void rlReplayCommand(String command, CallbackInfo callback) {
        if (RlMod.REPLAY.command(Minecraft.getInstance(), command)) callback.cancel();
    }

    @Inject(method = "handleMovePlayer", at = @At("RETURN"))
    private void rlTeleportReceived(ClientboundPlayerPositionPacket packet, CallbackInfo callback) {
        RlMod.BRIDGE.teleportReceived();
    }
}
