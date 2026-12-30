package local.minecraftrl.mixin;

import local.minecraftrl.CourseCommands;
import net.minecraft.commands.Commands;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Commands.class)
abstract class CommandsMixin {
    @Inject(method = "<init>", at = @At("RETURN"))
    private void rlRegister(CallbackInfo callback) {
        CourseCommands.register((Commands) (Object) this);
    }
}
