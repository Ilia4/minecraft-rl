from base64 import b64decode
from pathlib import Path
from time import perf_counter

import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from .client import MinecraftClient
from .env import MinecraftEnv, Rewards, decode_observation, goal_distance, observation_space, support_info, transition_reward


class MinecraftPopulationEnv:
    """Fixed-size batch of independently terminating parkour agents."""

    def __init__(
        self, *, num_agents=1, port=8765, ticks=1, max_steps=1000, mode="gap",
        shape=(11, 7, 11), include_navigation=False, rewards=Rewards(), clock="world",
        gap=None, start=None, goal=None, visualize=False, transport=None, profile=False,
    ):
        if not isinstance(num_agents, int) or not 1 <= num_agents <= 50:
            raise ValueError("num_agents must be an integer from 1 through 50")
        if mode not in ("gap", "custom", "generated") or clock not in ("world", "agent", "fast"):
            raise ValueError("mode must be gap, custom or generated; clock must be world, agent or fast")
        if clock == "fast" and ticks != 1:
            raise ValueError("fast requires ticks=1")
        if transport not in (None, "json", "compact"):
            raise ValueError("transport must be json or compact")
        if mode != "gap" and any(value is not None for value in (start, goal, gap)):
            raise ValueError("Use /rl setup for custom courses or generate_map for generated courses")
        if include_navigation and mode == "gap":
            raise ValueError("include_navigation requires mode=custom or generated")
        if len(shape) != 3 or any(not isinstance(n, int) or n not in range(1, 22, 2) for n in shape):
            raise ValueError("shape must contain three odd dimensions between 1 and 21")
        self.num_agents = num_agents
        self.ticks = ticks
        self.clock = clock
        self.mode = mode
        self.transport = transport
        self.profile = profile
        self.rewards = rewards
        dimensions = [2] * 7 + [1, 1, 5, 3, 10]
        self.single_action_space = spaces.MultiDiscrete(dimensions)
        self.action_space = spaces.MultiDiscrete(np.tile(dimensions, (num_agents, 1)))
        self._client = MinecraftClient(port)
        self.agent_ids = ()
        self._agent_index = {}
        self._initial_visualization = visualize
        try:
            parameters = {key: value for key, value in {"start": start, "goal": goal, "gap": gap}.items()
                          if value is not None}
            self.settings = self._client.configure(
                mode="stepped" if mode == "gap" else mode, ticks=ticks, max_steps=max_steps,
                size_x=shape[0], size_y=shape[1], size_z=shape[2], **parameters,
            )
            if mode != "generated":
                self._create_agents()
        except Exception:
            self._client.close()
            raise
        count = len(self.settings["checkpoints"]) if include_navigation else None
        self.single_observation_space = observation_space(shape, count)
        self.observation_space = spaces.Dict({
            key: spaces.Box(np.broadcast_to(space.low, (num_agents, *space.shape)).copy(),
                            np.broadcast_to(space.high, (num_agents, *space.shape)).copy(), dtype=space.dtype)
            for key, space in self.single_observation_space.spaces.items()
        })
        self._return = np.zeros(num_agents, dtype=np.float64)
        self._best = np.zeros(num_agents, dtype=np.float64)
        self._steps = np.zeros(num_agents, dtype=np.int64)
        self._needs_reset = True
        self.last_batch = {}
        self.last_profile = {}
        self.last_reset_profile = {}
        self._recording = False
        self._replay_rewards = None

    def _create_agents(self):
        created = self._client.request("population_create", count=self.num_agents)
        self.agent_ids = tuple(record["id"] for record in created["agents"])
        self._agent_index = {agent_id: i for i, agent_id in enumerate(self.agent_ids)}
        if self._initial_visualization:
            self.view()

    def _spawn_rows(self, spawns):
        rows = []
        for agent, point in spawns.items():
            if agent not in self.agent_ids:
                raise ValueError(f"Unknown agent {agent}")
            rows.append(dict(agent=int(agent), **{k: float(point[k]) for k in ("x", "y", "z", "yaw", "pitch")}))
        return rows

    def set_spawns(self, spawns):
        """Atomically set {agent_id: dict(x=..., y=..., z=..., yaw=..., pitch=...)}."""
        self._client.request("population_spawns", spawns=self._spawn_rows(spawns))

    def set_spawn(self, *, x, y, z, yaw, pitch, agent_ids=None):
        """Set the feet position and camera for subsequent custom resets."""
        if agent_ids is not None:
            return self.set_spawns({i: dict(x=x, y=y, z=z, yaw=yaw, pitch=pitch) for i in agent_ids})
        self._client.request("set_spawn", x=float(x), y=float(y), z=float(z),
                             yaw=float(yaw), pitch=float(pitch))

    def clear_spawn(self, *, agent_ids=None):
        """Use the registered course start on subsequent resets."""
        if agent_ids is not None:
            self._client.request("population_clear_spawns", ids=[int(i) for i in agent_ids])
            return
        self._client.request("clear_spawn")

    def get_course_geometry(self):
        data = self._client.request("course_blocks")
        return np.asarray(data["blocks"], dtype=np.int32), {int(k): v for k, v in data["block_names"].items()}

    def get_course_blocks(self):
        """Return [world_x, world_y, world_z, block_id] rows including air."""
        return np.asarray(self._client.request("course_blocks")["blocks"], dtype=np.int32)

    def generate_map(self, *, seed, difficulty="medium", platforms=10, **parameters):
        """Replace the procedural course without changing population IDs. Call reset next."""
        if self.mode != "generated":
            raise ValueError("generate_map requires mode='generated'")
        if self._recording:
            raise RuntimeError("Stop recording before switching maps")
        result = self._client.generate_map(seed=seed, difficulty=difficulty, platforms=platforms, **parameters)
        self.settings = result["settings"]
        self._needs_reset = True
        self.last_batch = {}
        self.last_profile = {}
        if not self.agent_ids:
            self._create_agents()
        return result["map"]

    def get_map_metadata(self):
        return self._client.get_map_metadata()

    def start_recording(self, *, experiment, generation, episode, map_name=None,
                        bounds=None, max_mib=512, every=1):
        """Start recording on selected generations. Return whether recording started."""
        if type(every) is not int or every < 1:
            raise ValueError("every must be a positive integer")
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        if self._recording:
            raise RuntimeError("Stop the active recording first")
        if generation % every:
            return False
        fields = dict(experiment=experiment, generation=generation, episode=episode, max_mib=max_mib,
                      clock=self.clock)
        if map_name is not None:
            fields["map"] = map_name
        if bounds is not None:
            fields["min"], fields["max"] = [list(corner) for corner in bounds]
        self._client.request("population_record_start", **fields)
        self._recording = True
        return True

    def stop_recording(self, *, save=True):
        """Return the replay path, or a candidate path when save=None."""
        if not self._recording:
            return None
        try:
            result = self._client.request("population_record_stop", keep=save is not False,
                                          **self._reward_fields())
        finally:
            self._recording = False
            self._replay_rewards = None
        if result["file"] is None:
            return None
        replay = Path(result["file"])
        return replay.rename(replay.with_suffix(".candidate")) if save is None else replay

    @staticmethod
    def finalize_recording(candidate, *, save):
        candidate = Path(candidate)
        if candidate.suffix != ".candidate":
            raise ValueError("Expected a candidate returned by stop_recording(save=None)")
        if save:
            return candidate.rename(candidate.with_suffix(".rlreplay"))
        candidate.unlink()
        return None

    def _reward_fields(self):
        return {} if self._replay_rewards is None else {"replay_rewards": self._replay_rewards}

    def reset(self, *, agent_ids=None):
        if not self.agent_ids:
            raise ResetNeeded("Generate a map before reset")
        if agent_ids is None:
            ids = self.agent_ids
        else:
            if self._needs_reset:
                raise ResetNeeded("Reset the full population before resetting individual agents")
            ids = tuple(agent_ids)
            if len(set(ids)) != len(ids) or any(agent_id not in self.agent_ids for agent_id in ids):
                raise ValueError("Unknown or duplicate agent ID")
        result = self._client.request("population_reset", ids=list(ids), **self._reward_fields())
        self._replay_rewards = None
        self._needs_reset = False
        for i, record in enumerate(result["agents"]):
            if record["id"] in ids:
                self._return[i] = 0
                self._steps[i] = 0
                self._best[i] = goal_distance(record["observation"], self.settings)
        return self._observations(result), self._infos(result)

    def respawn(self, agent_ids=None, spawns=None):
        """Atomically apply spawn overrides and reset the selected agents in one request.

        Args:
            agent_ids: IDs to respawn in the order results are returned; None means
                the whole population (equivalent to a full reset).
            spawns: optional {agent_id: dict(x=..., y=..., z=..., yaw=..., pitch=...)}
                for a subset of ``agent_ids``. Every selected agent without a row
                falls back to the registered start (any previous override is cleared),
                matching ``clear_spawn(agent_ids=...)`` + ``set_spawns(...)`` + ``reset``.
                All rows are validated before anything changes; an invalid request
                leaves spawns and agents untouched.

        Returns:
            (observations, infos) for the respawned agents only, in ``agent_ids``
            order. ``observations`` is a dict of stacked arrays with leading size
            len(agent_ids); ``infos`` is a list in the same order. Timing details
            are available in ``last_reset_profile``.
        """
        if not self.agent_ids:
            raise ResetNeeded("Generate a map before reset")
        if agent_ids is None:
            ids = tuple(self.agent_ids)
        else:
            if self._needs_reset:
                raise ResetNeeded("Reset the full population before respawning individual agents")
            ids = tuple(agent_ids)
            if len(set(ids)) != len(ids) or any(agent_id not in self.agent_ids for agent_id in ids):
                raise ValueError("Unknown or duplicate agent ID")
        if not ids:
            raise ValueError("agent_ids must not be empty")
        rows = self._spawn_rows(spawns) if spawns else []
        selected = set(ids)
        if any(row["agent"] not in selected for row in rows):
            raise ValueError("Spawn given for an agent that is not being respawned")
        compact = self.transport == "compact" or (self.transport is None and self.clock == "fast")
        fields = {"format": "compact"} if compact else {}
        started = perf_counter()
        result = self._client.request("population_respawn", ids=[int(i) for i in ids], spawns=rows,
                                      profile=True, **fields, **self._reward_fields())
        request_time = perf_counter() - started
        self._replay_rewards = None
        if len(ids) == len(self.agent_ids):
            self._needs_reset = False
        records = result["agents"]
        wanted = [int(i) for i in ids]
        if [record["id"] for record in records] != wanted:
            by_id = {record["id"]: record for record in records}
            records = [by_id[agent_id] for agent_id in wanted]
            result = {**result, "agents": records}
        position = {agent_id: i for i, agent_id in enumerate(self.agent_ids)}
        for record in records:
            i = position[record["id"]]
            self._return[i] = 0
            self._steps[i] = 0
            self._best[i] = goal_distance(record["observation"], self.settings)
        started = perf_counter()
        observations = self._observations(result)
        decode_time = perf_counter() - started
        started = perf_counter()
        infos = self._infos(result)
        infos_time = perf_counter() - started
        profile = {
            "request_s": request_time,
            "wire_s": self._client.last_round_trip,
            "json_decode_s": self._client.last_json_decode,
            "observations_s": decode_time,
            "infos_s": infos_time,
        }
        if isinstance(result.get("profile"), dict):
            profile.update(result["profile"])
        if "encode_ns" in result:
            profile["encode_ns"] = result["encode_ns"]
        self.last_reset_profile = profile
        return observations, infos

    def step(self, actions):
        if self._needs_reset:
            raise ResetNeeded("Reset the full population before step")
        if not self.action_space.contains(actions):
            raise ValueError("Actions must be an (N, 12) integer array in the population action space")
        commands = [MinecraftEnv.decode_action(action) for action in actions]
        compact = self.transport == "compact" or (self.transport is None and self.clock == "fast")
        fields = {"format": "compact"} if compact else {}
        if self.profile:
            fields["profile"] = True
        result = self._client.request("population_step", actions=commands, ticks=self.ticks,
                                      clock=self.clock, **fields, **self._reward_fields())
        self.last_batch = {key: result[key] for key in ("ticks", "population_tick", "world_tick")}
        rewards = np.zeros(self.num_agents, dtype=np.float32)
        for i, record in enumerate(result["agents"]):
            if record["steps"] == self._steps[i]:
                continue
            distance = goal_distance(record["observation"], self.settings)
            progress = max(0.0, self._best[i] - distance)
            self._best[i] = min(self._best[i], distance)
            reward = transition_reward(self.rewards, progress, self._events(record), len(record["new_checkpoints"]))
            rewards[i] = reward
            self._return[i] += reward
            self._steps[i] = record["steps"]
        if self._recording:
            self._replay_rewards = {
                "population_tick": result["population_tick"], "ticks": result["ticks"],
                "reward": rewards.tolist(), "return": self._return.tolist(),
            }
        terminated = np.asarray([record["terminated"] for record in result["agents"]], dtype=np.bool_)
        truncated = np.asarray([record["truncated"] for record in result["agents"]], dtype=np.bool_)
        start = perf_counter()
        observations = self._observations(result)
        if self.profile:
            self.last_profile = {
                **result["profile"], "encode_ns": result["encode_ns"],
                "wire_ns": round(self._client.last_round_trip * 1e9),
                "json_decode_ns": round(self._client.last_json_decode * 1e9),
                "numpy_ns": round((perf_counter() - start) * 1e9),
            }
        return observations, rewards, terminated, truncated, self._infos(result)

    def view(self, *, enabled=True, follow=None):
        fields = {"enabled": enabled}
        if follow is not None:
            fields["follow"] = int(follow)
        self._client.request("population_view", **fields)

    def close(self):
        self._client.close()
        self._needs_reset = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _observations(self, result):
        windows = None
        if "block_windows" in result:
            shape = tuple(result["block_shape"])
            windows = []
            for encoded in result["block_windows"]:
                packed = np.frombuffer(b64decode(encoded), dtype="<u4").reshape(shape)
                cells = np.empty((*shape, 4), dtype=np.int32)
                cells[..., 0] = packed >> 3
                cells[..., 1] = packed & 1
                cells[..., 2] = (packed >> 1) & 1
                cells[..., 3] = (packed >> 2) & 1
                windows.append(cells)
        items = [decode_observation(record["observation"], self.settings, self.single_observation_space,
                                    None if windows is None else windows[record["block_index"]])
                 for record in result["agents"]]
        return {key: np.stack([item[key] for item in items]) for key in items[0]}

    def _infos(self, result):
        infos = []
        for i, record in enumerate(result["agents"]):
            navigation = record["observation"].get("navigation", {})
            # Records of partial replies (respawn) keep their own ids, so the
            # episode return must be looked up by agent id rather than position.
            index = self._agent_index.get(record["id"], i)
            infos.append({
                "world_position": record["observation"]["player"]["position"],
                "yaw": record["observation"]["player"]["yaw"],
                "pitch": record["observation"]["player"]["pitch"],
                "episode_origin": record.get("episode_origin", self.settings["start"]),
                "id": record["id"], "reason": record["reason"], "events": self._events(record),
                "ticks": record["ticks"], "episode_ticks": record["episode_ticks"], "steps": record["steps"],
                "episode_return": float(self._return[index]), "new_checkpoints": record["new_checkpoints"],
                "visited_checkpoints": [j for j, visited in enumerate(navigation.get("checkpoints", ())) if visited],
                **support_info(record["observation"], generated=self.mode == "generated"),
            })
        return infos

    @staticmethod
    def _events(record):
        events = ["checkpoint"] if record["new_checkpoints"] else []
        if record["ended_this_step"]:
            events.append(record["reason"])
        return events

