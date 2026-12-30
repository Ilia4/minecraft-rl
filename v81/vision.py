"""V8.1 vision: exact V8 geometry plus subset observation preparation.

Geometry and platform features are inherited from ``v8.vision`` unchanged, so
the first 870 features and the 108 platform features stay bit-identical to V8.

The only addition is ``prepare(obs, infos, ready=None)``: when ``ready`` lists
a strict subset of agents, the 978 features are computed only for them. This
is exact, not approximate, because:

* ``prepare_population_observation_v71`` is per-agent independent (rotation
  and local-frame transforms use each agent's own yaw);
* ``_platform_features`` reads only each agent's own position, yaw and anchor;
* ``Geometry.track()`` is still called for every active agent on every tick by
  the training loop (stats processing), so anchors of skipped agents remain
  exact for the ticks when they become ready.
"""
import numpy as np

from training.observations.observation_v71 import prepare_population_observation_v71
from v8.vision import Geometry as _V8Geometry, Vision, full_block  # noqa: F401


class Geometry(_V8Geometry):
    """V8 geometry with an optional ready-subset prepare()."""

    def prepare(self, obs, infos, ready=None):
        """Prepare the 978 V8.1 features.

        Args:
            obs: stacked observation dict (player/blocks/navigation) for all agents.
            infos: per-agent info dicts for all agents.
            ready: optional integer array of agent indices needing a new action.
                   When it covers a strict subset, only those rows are computed.

        Returns:
            float32 array of shape (n, 978); n is all agents when ``ready`` is
            None or complete, otherwise len(ready).
        """
        if ready is None or len(ready) == len(infos):
            return super().prepare(obs, infos)
        sliced = {key: value[ready] for key, value in obs.items()}
        base = prepare_population_observation_v71(sliced)
        extra, _ = self._platform_features([infos[i] for i in ready])
        return np.concatenate([base, extra], axis=1)

    def prepare_all(self, obs, infos):
        """Explicit full-population prepare (identical to v8.vision.Geometry.prepare)."""
        return super().prepare(obs, infos)