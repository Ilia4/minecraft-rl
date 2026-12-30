package local.minecraftrl.mixin;

import local.minecraftrl.RlMod;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.extract.LevelExtractor;
import net.minecraft.world.entity.Entity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

@Mixin(LevelExtractor.class)
abstract class LevelExtractorMixin {
    @Redirect(method = "extractVisibleEntities", at = @At(value = "INVOKE",
            target = "Lnet/minecraft/client/multiplayer/ClientLevel;entitiesForRendering()Ljava/lang/Iterable;"))
    private Iterable<Entity> rlDisplayPopulation(ClientLevel level) {
        if (RlMod.REPLAY.selected()) return RlMod.REPLAY.entities(level, level.entitiesForRendering());
        return RlMod.BRIDGE.populationRenderEntities(level, level.entitiesForRendering());
    }
}
