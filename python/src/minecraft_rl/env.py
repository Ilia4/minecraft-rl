from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.error import ResetNeeded

from .client import MinecraftClient, decode_blocks


def observation_space(shape, checkpoints=None):
    block_high = np.broadcast_to(np.array([2**31 - 1, 1, 1, 1], np.int32), (*shape, 4)).copy()
    result = {
        "player": spaces.Box(np.array([-1] * 8 + [0] * 10, np.float32), 1),
        "blocks": spaces.Box(np.zeros_like(block_high), block_high, dtype=np.int32),
    }
    if checkpoints is not None:
        result.update(
            navigation=spaces.Box(np.array([-1, -1, -1, 0, -1], dtype=np.float32), 1),
            checkpoints=spaces.Box(0, 1, shape=(checkpoints,), dtype=np.int8),
        )
    return spaces.Dict(result)


def decode_observation(raw, settings, space, blocks=None):
    state = raw["player"]
    relative = np.subtract(state["position"], settings["start"]) / 32.0
    player = np.asarray([
        *relative, *state["velocity"], ((state["yaw"] + 180) % 360 - 180) / 180,
        state["pitch"] / 90, state["on_ground"], state["sprinting"], state["sneaking"],
        state["horizontal_collision"], state["vertical_collision"], state["health"] / state["max_health"],
        state["food"] / 20, state["fall_distance"] / 16, state["alive"], state["slot"] / 8,
    ], dtype=np.float32)
    observation = {"player": np.clip(player, space["player"].low, 1),
                   "blocks": decode_blocks(raw["blocks"]) if blocks is None else blocks}
    if "navigation" in space.spaces:
        navigation = raw["navigation"]
        values = np.asarray([
            *(coordinate / 32 for coordinate in navigation["goal_delta"]),
            navigation["distance"] / 32, navigation["bearing"] / 180,
        ], dtype=np.float32)
        observation["navigation"] = np.clip(values, space["navigation"].low, 1)
        observation["checkpoints"] = np.asarray(navigation["checkpoints"], dtype=np.int8)
    return observation


def goal_distance(raw, settings):
    if "navigation" in raw:
        return raw["navigation"]["distance"]
    x, _, z = raw["player"]["position"]
    gx, _, gz = settings["goal"]
    return float(np.hypot(gx - x, gz - z))


def support_info(raw, *, generated):
    support = raw.get("support")
    info = {
        "supporting_block_pos": None if support is None else support[:3],
        "supporting_block_id": None if support is None else support[3],
    }
    if generated:
        info["platform_id"] = -1 if support is None or len(support) < 5 else support[4]
    return info


def transition_reward(rewards, progress, events, checkpoints):
    reward = rewards.progress * progress + rewards.step
    if "goal" in events:
        reward += rewards.goal
    if "fall" in events or "death" in events:
        reward += rewards.fall
    return reward + rewards.checkpoint * checkpoints


@dataclass(frozen=True)
class Rewards:
    progress: float = 1.0
    goal: float = 10.0
    fall: float = -5.0
    step: float = -0.01
    checkpoint: float = 0.0

    def __post_init__(self):
        values = (self.progress, self.goal, self.fall, self.step, self.checkpoint)
        if not np.isfinite(values).all():
            raise ValueError("Rewards must be finite")
        if min(self.progress, self.goal, self.checkpoint) < 0 or max(self.fall, self.step) > 0:
            raise ValueError("Bonuses must be nonnegative and penalties nonpositive")


class MinecraftEnv(gym.Env):
    """Parkour with visible Minecraft rendering and client-player tick stepping."""

    metadata = {"render_modes": ["human"], "render_fps": 20}
    BUTTONS = ("forward", "back", "left", "right", "jump", "sprint", "sneak", "attack", "use")
    YAW = (0, -30, -10, 10, 30)
    PITCH = (0, -10, 10)

    def __init__(
        self, *, port=8765, ticks=4, shape=(11, 7, 11), max_steps=200,
        start=None, goal=None, gap=None, rewards=Rewards(), render_mode=None,
        mode="gap", include_navigation=False,
    ):
        if mode not in ("gap", "custom", "generated"):
            raise ValueError("mode must be gap, custom or generated")
        if mode != "gap" and any(value is not None for value in (start, goal, gap)):
            raise ValueError("Use /rl setup for custom courses or generate_map for generated courses")
        if include_navigation and mode == "gap":
            raise ValueError("include_navigation requires mode=custom or generated")
        if render_mode not in (None, "human"):
            raise ValueError("Only human rendering is supported")
        if len(shape) != 3 or any(
            not isinstance(value, int) or value not in range(1, 22, 2) for value in shape
        ):
            raise ValueError("shape must contain three odd dimensions between 1 and 21")
        self.render_mode = render_mode
        self.rewards = rewards
        self.mode = mode
        self.include_navigation = include_navigation
        self.spec = EnvSpec(
            id="MinecraftParkour-v0", entry_point=type(self), nondeterministic=True,
            kwargs=dict(port=port, ticks=ticks, shape=shape, max_steps=max_steps,
                        start=start, goal=goal, gap=gap, rewards=rewards, render_mode=render_mode,
                        mode=mode, include_navigation=include_navigation),
        )
        self.action_space = spaces.MultiDiscrete([2] * len(self.BUTTONS) + [5, 3, 10])
        self._parameters = dict(
            mode="stepped" if mode == "gap" else mode, ticks=ticks, max_steps=max_steps,
            size_x=shape[0], size_y=shape[1], size_z=shape[2],
        )
        self._parameters.update({
            key: value for key, value in {"start": start, "goal": goal, "gap": gap}.items()
            if value is not None
        })
        self._client = MinecraftClient(port)
        try:
            self._settings = self._client.configure(**self._parameters)
        except Exception:
            self._client.close()
            raise
        count = len(self._settings["checkpoints"]) if include_navigation else None
        self.observation_space = observation_space(shape, count)
        self._needs_reset = True
        self._best_distance = 0.0

    def set_spawn(self, *, x, y, z, yaw, pitch):
        """Set the feet position and camera for subsequent custom resets."""
        self._client.request("set_spawn", x=float(x), y=float(y), z=float(z),
                             yaw=float(yaw), pitch=float(pitch))

    def clear_spawn(self):
        """Use the registered course start on subsequent resets."""
        self._client.request("clear_spawn")

    def get_course_blocks(self):
        """Return [world_x, world_y, world_z, block_id] rows including air."""
        return np.asarray(self._client.request("course_blocks")["blocks"], dtype=np.int32)

    def generate_map(self, *, seed, difficulty="medium", platforms=10, **parameters):
        """Replace the procedural course and return its metadata. Call reset next."""
        if self.mode != "generated":
            raise ValueError("generate_map requires mode='generated'")
        result = self._client.generate_map(seed=seed, difficulty=difficulty, platforms=platforms, **parameters)
        self._settings = result["settings"]
        self._needs_reset = True
        return result["map"]

    def get_map_metadata(self):
        return self._client.get_map_metadata()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._needs_reset = True
        self._client.resume()
        bridge_seed = None if seed is None else int(seed) % (1 << 63)
        response = self._client.reset(seed=bridge_seed)
        self._settings = response["settings"]
        raw = response["observation"]
        self._best_distance = goal_distance(raw, self._settings)
        self._needs_reset = False
        info = support_info(raw, generated=self.mode == "generated")
        info.update(self._checkpoint_info(raw))
        return decode_observation(raw, self._settings, self.observation_space), info

    def step(self, action):
        if self._needs_reset:
            raise ResetNeeded("Call reset before step")
        if not self.action_space.contains(action):
            raise ValueError("Action is outside the Minecraft action space")
        response = self._client.step(self.decode_action(action))
        raw = response["observation"]
        distance = goal_distance(raw, self._settings)
        progress = max(0.0, self._best_distance - distance)
        self._best_distance = min(self._best_distance, distance)
        events = response["events"]
        reward = transition_reward(self.rewards, progress, events, len(response.get("new_checkpoints", ())))
        terminated, truncated = response["terminated"], response["truncated"]
        self._needs_reset = terminated or truncated
        info = {"events": events, "ticks": response["ticks"], "steps": response["steps"]}
        info.update(support_info(raw, generated=self.mode == "generated"))
        info.update(self._checkpoint_info(raw, response.get("new_checkpoints", ())))
        observation = decode_observation(raw, self._settings, self.observation_space)
        return observation, float(reward), terminated, truncated, info

    @classmethod
    def decode_action(cls, action):
        command = {button: bool(action[i]) for i, button in enumerate(cls.BUTTONS)}
        yaw, pitch, slot = action[-3:]
        command.update(yaw=cls.YAW[yaw], pitch=cls.PITCH[pitch])
        if slot:
            command["slot"] = int(slot) - 1
        return command

    def render(self):
        # Minecraft owns the game window.
        return None

    def close(self):
        self._client.close()
        self._needs_reset = True

    def _checkpoint_info(self, raw, new_checkpoints=()):
        if self.mode == "gap":
            return {}
        return {"visited_checkpoints": [i for i, visited in enumerate(raw["navigation"]["checkpoints"]) if visited],
                "new_checkpoints": list(new_checkpoints)}
