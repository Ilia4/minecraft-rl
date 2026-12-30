package local.minecraftrl;

import java.util.BitSet;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.network.chat.Component;
import net.minecraft.world.entity.Entity;

final class PopulationDisplay {
    private final LinkedHashMap<Integer, PopulationAvatar> avatars = new LinkedHashMap<>();
    private List<Entity> renderList = List.of();
    private ClientLevel level;
    private Population.View previousView;
    private PopulationAvatar camera;
    private int frames;
    private boolean showing;

    void update(Minecraft minecraft, Population.View view) {
        if (view == null || minecraft.level == null || minecraft.player == null) {
            releaseCamera(minecraft);
            clearAvatars();
            if (showing && minecraft.player != null) minecraft.player.sendOverlayMessage(Component.empty());
            showing = false;
            return;
        }
        if (level != minecraft.level) {
            releaseCamera(minecraft);
            clearAvatars();
            level = minecraft.level;
        }
        if (view != previousView) {
            reconcile(view);
            previousView = view;
        }
        showing = true;
        int active = 0, finished = 0, fallen = 0;
        var selected = avatars.get(view.follow());
        frames++;
        for (var marker : view.markers()) {
            if (marker.reason() == null) active++;
            if ("goal".equals(marker.reason())) finished++;
            if ("fall".equals(marker.reason()) || "death".equals(marker.reason())) fallen++;
            avatars.get(marker.id()).update(marker);
        }
        if (selected == null) {
            releaseCamera(minecraft);
        } else if (camera != selected) {
            camera = selected;
            minecraft.setCameraEntity(camera);
        }
        if (frames % 10 == 0) {
            minecraft.player.sendOverlayMessage(Component.literal("RL   active " + active + "   goal " + finished
                    + "   fall/death " + fallen + (selected == null ? "" : "   following #" + view.follow())));
        }
    }

    private void reconcile(Population.View view) {
        var ids = new HashSet<Integer>();
        view.markers().forEach(marker -> ids.add(marker.id()));
        boolean changed = avatars.keySet().retainAll(ids);
        if (avatars.size() != ids.size()) {
            var used = new BitSet();
            avatars.values().forEach(avatar -> used.set(avatar.skinIndex()));
            for (var marker : view.markers()) {
                if (!avatars.containsKey(marker.id())) {
                    int slot = used.nextClearBit(0);
                    avatars.put(marker.id(), new PopulationAvatar(level, marker, slot));
                    used.set(slot);
                }
            }
            changed = true;
        }
        if (changed) renderList = List.copyOf(avatars.values());
    }

    Iterable<Entity> forRendering(ClientLevel queriedLevel, Iterable<Entity> vanilla) {
        if (level != queriedLevel || renderList.isEmpty()) return vanilla;
        return com.google.common.collect.Iterables.concat(vanilla, renderList);
    }

    private void clearAvatars() {
        avatars.clear();
        renderList = List.of();
        previousView = null;
        level = null;
    }

    private void releaseCamera(Minecraft minecraft) {
        if (camera != null && minecraft.getCameraEntity() == camera) minecraft.setCameraEntity(minecraft.player);
        camera = null;
    }
}
