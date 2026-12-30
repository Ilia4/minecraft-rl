package local.minecraftrl.mixin;

import net.minecraft.world.entity.WalkAnimationState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(WalkAnimationState.class)
public interface WalkAnimationAccessor {
    @Accessor("speedOld") void rlPreviousSpeed(float speed);
    @Accessor("position") void rlPosition(float position);
    @Accessor("positionScale") void rlScale(float scale);
}
