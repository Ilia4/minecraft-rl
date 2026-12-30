package local.minecraftrl;

import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.SimpleCommandExceptionType;
import java.io.IOException;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.commands.Commands;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.arguments.coordinates.BlockPosArgument;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;

public final class CourseCommands {
    public static void register(Commands commands) {
        commands.getDispatcher().register(Commands.literal("rl")
                .requires(CourseCommands::privatePlayer)
                .then(Commands.literal("setup")
                        .then(Commands.argument("from", BlockPosArgument.blockPos())
                                .then(Commands.argument("to", BlockPosArgument.blockPos())
                                        .executes(context -> setup(context, null))
                                        .then(Commands.argument("fall_y", IntegerArgumentType.integer())
                                                .executes(context -> setup(context, IntegerArgumentType.getInteger(context, "fall_y"))))))));
    }

    private static boolean privatePlayer(CommandSourceStack source) {
        return source.getServer() instanceof IntegratedServer server && !server.isPublished()
                && source.getPlayer() != null;
    }

    private static int setup(CommandContext<CommandSourceStack> context, Integer fallY)
            throws com.mojang.brigadier.exceptions.CommandSyntaxException {
        var source = context.getSource();
        if (!privatePlayer(source)) {
            throw error("Use /rl setup in a private singleplayer world");
        }
        if (LocalSocket.CONTROLLER.get() != null) {
            throw error("Close the Python controller before registering a course");
        }
        try {
            var rotation = source.getRotation();
            var course = CustomCourse.scan(source.getLevel(), BlockPosArgument.getBlockPos(context, "from"),
                    BlockPosArgument.getBlockPos(context, "to"), Mth.wrapDegrees(rotation.y),
                    Mth.clamp(rotation.x, -90, 90), fallY);
            course.save(source.getServer());
            source.sendSuccess(() -> Component.literal("RL course saved. Start " + course.origin().toShortString()
                    + ", finish " + course.finish().toShortString() + ", checkpoints " + course.checkpoints().size()
                    + ", fall_y " + course.fallY() + ", yaw " + course.yaw() + ", pitch " + course.pitch()), false);
            return 1;
        } catch (IllegalArgumentException e) {
            throw error(e.getMessage());
        } catch (IOException e) {
            RlMod.LOG.error("Could not save the custom course", e);
            throw error("Could not save the custom course. See Minecraft log");
        }
    }

    private static com.mojang.brigadier.exceptions.CommandSyntaxException error(String message) {
        return new SimpleCommandExceptionType(Component.literal(message)).create();
    }
}
