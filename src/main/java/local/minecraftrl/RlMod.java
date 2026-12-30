package local.minecraftrl;

import net.fabricmc.api.ClientModInitializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public final class RlMod implements ClientModInitializer {
    static final Logger LOG = LoggerFactory.getLogger("MinecraftRL");
    public static final Bridge BRIDGE = new Bridge();
    public static final ReplayPlayback REPLAY = new ReplayPlayback();

    @Override
    public void onInitializeClient() {
        if (REPLAY.selected()) return;
        int port = Integer.getInteger("minecraft.rl.port", 8765);
        new LocalSocket(port).start();
    }
}
