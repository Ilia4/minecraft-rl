package local.minecraftrl;

import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.authlib.GameProfile;
import java.io.IOException;
import java.util.UUID;
import local.minecraftrl.mixin.WalkAnimationAccessor;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.RemotePlayer;
import net.minecraft.client.renderer.texture.DynamicTexture;
import net.minecraft.client.resources.DefaultPlayerSkin;
import net.minecraft.core.ClientAsset;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.entity.player.PlayerModelType;
import net.minecraft.world.entity.player.PlayerSkin;

/** Client-side player model supplied only to the render extractor. */
final class PopulationAvatar extends RemotePlayer {
    private static final PlayerSkin[] SKINS = new PlayerSkin[50];
    private final int skinIndex;
    private final PlayerSkin skin;

    PopulationAvatar(ClientLevel level, Population.Marker marker, int skinIndex) {
        super(level, new GameProfile(UUID.randomUUID(), "RL_" + marker.id()));
        this.skinIndex = skinIndex;
        // The item renderer seeds its render state with an entity ID.
        // These models are never registered with ClientLevel.
        setId(-1 - skinIndex);
        skin = loadSkin(skinIndex);
        entityData.set(DATA_PLAYER_MODE_CUSTOMISATION, (byte) 0x7f);
        setCustomName(Component.literal("RL_" + marker.id()));
        setCustomNameVisible(true);
        snapTo(marker.position(), marker.yaw(), marker.pitch());
        update(marker);
    }

    private static PlayerSkin loadSkin(int index) {
        PlayerSkin existing = SKINS[index];
        if (existing != null) return existing;
        var id = Identifier.fromNamespaceAndPath("minecraft_rl", "agents/skin_" + index);
        String path = "/assets/minecraft_rl/textures/" + id.getPath() + ".png";
        try (var stream = PopulationAvatar.class.getResourceAsStream(path)) {
            if (stream == null) throw new IOException("Missing " + path);
            var texture = new DynamicTexture(id::toString, NativeImage.read(stream));
            Minecraft.getInstance().getTextureManager().register(id, texture);
            SKINS[index] = PlayerSkin.insecure(new ClientAsset.ResourceTexture(id, id),
                    null, null, PlayerModelType.WIDE);
        } catch (IOException e) {
            RlMod.LOG.error("Could not load population skin {}", id, e);
            SKINS[index] = DefaultPlayerSkin.getDefaultSkin();
        }
        return SKINS[index];
    }

    int skinIndex() {
        return skinIndex;
    }

    @Override
    public PlayerSkin getSkin() {
        return skin;
    }

    void update(Population.Marker marker) {
        var position = marker.position();
        var motion = position.subtract(position());
        setOldPosAndRot();
        yHeadRotO = yHeadRot;
        yBodyRotO = yBodyRot;
        setPos(position);
        setYRot(marker.yaw());
        setXRot(marker.pitch());
        setYHeadRot(marker.yaw());
        setYBodyRot(marker.yaw());
        setPose(marker.sneaking() ? Pose.CROUCHING : Pose.STANDING);
        if (motion.lengthSqr() > 4) {
            setOldPosAndRot();
            yHeadRotO = yHeadRot;
            yBodyRotO = yBodyRot;
        }
        float speed = marker.reason() == null && motion.lengthSqr() <= 4
                ? (float) Math.min(1, motion.horizontalDistance() * 4) : 0;
        walkAnimation.update(speed, .4f, 1);
        tickCount++;
    }

    void replayPose(ReplayReader.Actor actor, ReplayReader.Actor next, float fraction, boolean names) {
        setPos(actor.position().lerp(next.position(), fraction));
        setYRot(Mth.rotLerp(fraction, actor.yaw(), next.yaw()));
        setXRot(Mth.lerp(fraction, actor.pitch(), next.pitch()));
        setYHeadRot(Mth.rotLerp(fraction, actor.head(), next.head()));
        setYBodyRot(Mth.rotLerp(fraction, actor.body(), next.body()));
        setOldPosAndRot();
        yHeadRotO = yHeadRot;
        yBodyRotO = yBodyRot;
        setOnGround((actor.flags() & 1) != 0);
        setPose((actor.flags() & 8) != 0 ? Pose.CROUCHING : Pose.STANDING);
        setCustomNameVisible(names);
        float speed = Mth.lerp(fraction, actor.walkSpeed(), next.walkSpeed());
        walkAnimation.setSpeed(speed);
        var walk = (WalkAnimationAccessor) walkAnimation;
        walk.rlPreviousSpeed(speed);
        walk.rlPosition(Mth.lerp(fraction, actor.walkPosition(), next.walkPosition()));
        walk.rlScale(1);
        tickCount = actor.age();
    }
}
