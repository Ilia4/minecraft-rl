"""V9 vision: V8.2 geometry with per-agent local goal support.

The 978-feature vector is unchanged in size, order and scaling. With
``goals=None`` the class behaves exactly like V8.2 (global course goal).

With ``goals`` (an (N, 3) array of local goal points aligned with ``infos``)
only the goal-dependent parts are recomputed per agent:

* the 5 navigation features (columns 865..869): world goal delta, distance
  and bearing to the local goal point, clipped and rotated by the same rules
  as the server/observation coder;
* the platform "distance to goal" column (index 6 of each 9-value slot:
  right, dy, forward, size_x, size_z, distance, finish, clearance, one):
  distance from the local goal point to the platform surface divided by 128,
  computed with the same clip/norm formula the V8 Geometry uses for the
  global goal.

Every other player, block, navigation-independent and platform feature is
produced by the same code path and stays bit-identical to V8.2.
"""
import numpy as np

from training.observations.observation_v71 import prepare_population_observation_v71, world_to_local
from v81.vision import Geometry as _V81Geometry, Vision, full_block  # noqa: F401

NAV_LOW = np.asarray([-1.0, -1.0, -1.0, 0.0, -1.0], dtype=np.float32)


class Geometry(_V81Geometry):
    """V8.1/V8.2 geometry extended with optional per-agent local goals."""

    def prepare(self, obs, infos, ready=None, goals=None):
        """Prepare 978 features, optionally relative to per-agent local goals.

        Args:
            obs: stacked observation dict (player/blocks/navigation) for all agents.
            infos: per-agent info dicts for all agents.
            ready: optional indices of agents needing a new action.
            goals: optional (len(infos), 3) array of local goal points (world
                coordinates, e.g. top centre of a target block) aligned with
                ``infos``. None keeps the V8.2 global-goal behaviour.

        Returns:
            float32 array (n, 978); n = len(ready) when ready is a strict
            subset, otherwise len(infos).
        """
        if goals is None:
            return super().prepare(obs, infos, ready)
        goals = np.asarray(goals, dtype=np.float64)
        if goals.ndim != 2 or goals.shape[1] != 3 or len(goals) != len(infos):
            raise ValueError("goals must have shape (len(infos), 3)")
        if ready is None or len(ready) == len(infos):
            part_obs, part_infos, part_goals = obs, infos, goals
        else:
            index = np.asarray(ready, dtype=np.intp)
            part_obs = {key: value[index] for key, value in obs.items()}
            part_infos = [infos[i] for i in index]
            part_goals = goals[index]
        base = self._base_local(part_obs, part_infos, part_goals)
        extra, _ = self._platform_features(part_infos, goals=part_goals)
        return np.concatenate([base, extra], axis=1)

    def prepare_all(self, obs, infos, goals=None):
        """Explicit full-population prepare."""
        return self.prepare(obs, infos, None, goals)

    @staticmethod
    def _base_local(obs, infos, goals):
        """870 base features with navigation recomputed for local goals."""
        n = len(infos)
        positions = np.empty((n, 3), dtype=np.float64)
        yaws = np.empty(n, dtype=np.float64)
        for k, info in enumerate(infos):
            positions[k] = info["world_position"]
            yaws[k] = info["yaw"]
        delta = goals - positions
        distance = np.linalg.norm(delta, axis=1)
        bearing = (np.degrees(np.arctan2(-delta[:, 0], delta[:, 2])) - yaws + 180.0) % 360.0 - 180.0
        values = np.asarray(
            [delta[:, 0] / 32.0, delta[:, 1] / 32.0, delta[:, 2] / 32.0, distance / 32.0, bearing / 180.0],
            dtype=np.float32,
        ).T
        adjusted = dict(obs)
        adjusted["navigation"] = np.clip(values, NAV_LOW, np.float32(1.0))
        return prepare_population_observation_v71(adjusted)

    def _platform_features(self, infos, goals=None, debug=False):
        """V8 platform features; with goals also recomputes finish distances.

        Copy of v8.vision.Geometry._platform_features with one addition: when
        ``goals`` is given, ``finish`` is an (n, groups) matrix of distances
        from each agent's local goal point to every platform surface instead of
        one global per-platform distance.
        """
        c = self.config
        n = len(infos)
        coords = np.array([info["world_position"] for info in infos], dtype=float)
        angles = np.array([info["yaw"] for info in infos])
        origins = []
        for info in infos:
            self.track(info)
            origins.append(self.anchor[info["id"]])
        base, support = np.array(origins).T
        features = np.zeros((n, 3, c.slots, 9), dtype=np.float32)
        details = []
        if not self.groups:
            return features.reshape(n, -1), details

        count = len(self.groups)
        ds = np.full((n, count), np.inf)
        nearest = np.zeros((n, count, 3))
        room = np.zeros((n, count))
        sizes = np.zeros((count, 2))
        local = goals is not None
        goal_points = np.asarray(goals, dtype=float) if local else None
        if local and (goal_points.ndim != 2 or goal_points.shape != (n, 3)):
            raise ValueError("goals must have shape (len(infos), 3)")
        finish = np.zeros((n, count)) if local else np.zeros(count)
        heights = np.array([g[1][1] for g in self.groups])
        for i, (points, lo, hi, goal_dist, headroom) in enumerate(self.groups):
            candidates = np.flatnonzero((support != i) & (coords[:, 0] >= lo[0] - c.radius)
                                        & (coords[:, 0] <= hi[0] + c.radius)
                                        & (coords[:, 2] >= lo[2] - c.radius)
                                        & (coords[:, 2] <= hi[2] + c.radius))
            if not len(candidates):
                continue
            origin = coords[candidates, None, :]
            surface = np.clip(origin, points, points + [1, 0, 1])
            delta = surface - origin
            distance = (delta * delta).sum(2)
            j = distance.argmin(1)
            rows = np.arange(len(j))
            near = surface[rows, j]
            horizontal = np.hypot(near[:, 0] - origin[:, 0, 0], near[:, 2] - origin[:, 0, 2])
            ds[candidates, i] = np.where(horizontal <= c.radius, distance[rows, j], np.inf)
            nearest[candidates, i] = near
            room[candidates, i] = headroom[j]
            sizes[i] = (hi - lo)[[0, 2]]
            if local:
                goal_c = goal_points[candidates]
                target = np.clip(goal_c[:, None, :], points[None, :, :], points[None, :, :] + [1, 0, 1])
                finish[candidates, i] = np.linalg.norm(goal_c[:, None, :] - target, axis=2).min(axis=1)
            else:
                finish[i] = goal_dist
        diff = heights[None, :] - base[:, None]
        labels = np.where(diff > c.band, 0, np.where(diff < -c.band, 2, 1))
        for g in range(3):
            ranked = np.where(labels == g, ds, np.inf)
            indices = np.argsort(ranked, axis=1, kind="stable")[:, :c.slots]
            agents, slots = np.where(np.isfinite(np.take_along_axis(ranked, indices, axis=1)))
            ids = indices[agents, slots]
            point = nearest[agents, ids]
            delta = point - coords[agents]
            right, forward = world_to_local(delta[:, 0], delta[:, 2], angles[agents])
            distance = np.sqrt(ds[agents, ids])
            clearance = room[agents, ids]
            finish_values = finish[agents, ids] if local else finish[ids]
            features[agents, g, slots] = np.clip(np.column_stack((
                right / c.radius, delta[:, 1] / 16, forward / c.radius, sizes[ids] / 16,
                distance / 32, finish_values / 128, clearance / 4, np.ones(len(ids)))), -1, 1)
            if debug:
                for k, i in enumerate(ids):
                    details.append(dict(group=("above", "same", "below")[g], slot=int(slots[k]),
                                        platform=int(i), world=point[k].tolist(),
                                        local=[right[k], delta[k, 1], forward[k]],
                                        clearance=int(clearance[k]), size=sizes[i].tolist(),
                                        distance=distance[k], finish_distance=float(finish_values[k])))
        return features.reshape(n, -1), details