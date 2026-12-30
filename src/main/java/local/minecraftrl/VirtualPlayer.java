package local.minecraftrl;

import com.mojang.authlib.GameProfile;
import java.util.UUID;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.gameevent.GameEvent;
import net.minecraft.world.phys.Vec3;

/** A server-side player body that is never added to the world's entity index. */
public final class VirtualPlayer extends Player {
    private Action action;

    VirtualPlayer(ServerLevel level, int id, Vec3 start, float yaw, float pitch) {
        super(level, new GameProfile(UUID.randomUUID(), "RL_" + id));
        snapTo(start, yaw, pitch);
        TrainingWorld.restore(this);
        setSpeed((float) getAttributeValue(Attributes.MOVEMENT_SPEED));
    }

    void advance(Action action, boolean firstTick) {
        this.action = action;
        if (firstTick) {
            setYRot(Mth.wrapDegrees(getYRot() + action.yaw()));
            setXRot(Mth.clamp(getXRot() + action.pitch(), -90, 90));
            if (action.slot() >= 0) getInventory().setSelectedSlot(action.slot());
        }
        setShiftKeyDown(action.sneak());
        boolean crouching = canPlayerFitWithinBlocksAndEntitiesWhen(Pose.CROUCHING)
                && (action.sneak() || !canPlayerFitWithinBlocksAndEntitiesWhen(Pose.STANDING));
        setPose(crouching ? Pose.CROUCHING : Pose.STANDING);
        boolean forward = action.forward() && !action.back();
        if (isSprinting()) {
            if (!forward || crouching || !canSprint() || (horizontalCollision && !minorHorizontalCollision)) {
                setSprinting(false);
            }
        } else if (action.sprint() && forward && !crouching && canSprint()) {
            setSprinting(true);
        }
        tickCount++;
        super.tick();
    }

    @Override
    protected void applyInput() {
        float side = (action.left() ? 1 : 0) - (action.right() ? 1 : 0);
        float forward = (action.forward() ? 1 : 0) - (action.back() ? 1 : 0);
        float length = Mth.sqrt(side * side + forward * forward);
        float speed = 0.98f;
        if (isCrouching()) speed *= (float) getAttributeValue(Attributes.SNEAKING_SPEED);
        if (length > 1) speed = Math.min(1, speed * length) / length;
        xxa = side * speed;
        zza = forward * speed;
        setJumping(action.jump());
    }

    @Override
    public GameType gameMode() {
        return GameType.ADVENTURE;
    }

    @Override
    public boolean isClientAuthoritative() {
        return false;
    }

    @Override
    public boolean isEffectiveAi() {
        return true;
    }

    @Override
    protected void pushEntities() {}

    @Override
    public void push(Entity entity) {}

    @Override
    public boolean canCollideWith(Entity entity) {
        return false;
    }

    @Override
    public boolean mayInteract(ServerLevel world, BlockPos pos) {
        return false;
    }

    @Override
    protected MovementEmission getMovementEmission() {
        return MovementEmission.NONE;
    }

    @Override
    public void gameEvent(Holder<GameEvent> event, Entity source) {}

    @Override
    public void gameEvent(Holder<GameEvent> event) {}

    @Override
    protected void applyEffectsFromBlocks() {
        // Skip block callbacks (pressure plates, farmland, portals and other writes).
        clearMovementThisTick();
    }

    @Override
    protected void checkFallDamage(double dy, boolean grounded, BlockState block, BlockPos pos) {
        if (grounded) {
            if (fallDistance > 0) causeFallDamage(fallDistance, 1, damageSources().fall());
            resetFallDistance();
        } else if (dy < 0) {
            fallDistance -= dy;
        }
    }
}
