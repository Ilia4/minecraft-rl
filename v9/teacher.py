"""Adaptive Teacher for V9 Teacher-Student Curriculum Learning.

Three switchable strategies map task statistics to selection probabilities:

* ``uniform``           - equal probability for every available task;
* ``failure``           - preference for tasks with low smoothed success rate;
* ``learning-progress`` - mixture of high learning-progress tasks, rehearsal of
                          mastered tasks and exploration of new/random tasks
                          (default shares 60% / 20% / 20%).

Common safeguards:
* every available task keeps a non-zero probability (uniform epsilon mixture);
* no task may exceed ``max_share`` of selections (no endless concentration on
  zero-success tasks);
* tasks not selected for a long time get a starvation boost in the exploration
  and failure weights;
* difficulty levels unlock only when lower-level tasks of the same skill are
  mastered (not by iteration number) and lock again if a skill is forgotten;
* zero-success tasks are never marked impossible or removed from the pool.

All thresholds are configurable; ``snapshot()`` produces statistics per task
and per skill, ``state_dict()``/``load_state_dict()`` support checkpointing.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

STRATEGIES = ("uniform", "failure", "learning-progress")
OUTCOMES = ("success", "fall", "death", "timeout")


class Teacher:
    def __init__(
        self,
        tasks,
        strategy="learning-progress",
        *,
        progress_share=0.6,
        rehearsal_share=0.2,
        explore_share=0.2,
        window=20,
        min_episodes=10,
        smoothing=2.0,
        epsilon=0.05,
        mastery_threshold=0.8,
        mastery_min_episodes=None,
        difficulty_gating=True,
        starve_window=50.0,
        max_share=0.5,
        rng=None,
    ):
        tasks = list(tasks)
        if not tasks:
            raise ValueError("Teacher requires at least one task")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        for name, value in (("window", window), ("min_episodes", min_episodes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if window < min_episodes:
            raise ValueError("window must be >= min_episodes")
        if not isinstance(smoothing, (int, float)) or smoothing < 0:
            raise ValueError("smoothing must be >= 0")
        if not 0.0 <= epsilon < 1.0:
            raise ValueError("epsilon must be in [0, 1)")
        if not 0.0 <= mastery_threshold <= 1.0:
            raise ValueError("mastery_threshold must be in [0, 1]")
        if mastery_min_episodes is None:
            mastery_min_episodes = min_episodes
        if isinstance(mastery_min_episodes, bool) or not isinstance(mastery_min_episodes, int) or mastery_min_episodes < 1:
            raise ValueError("mastery_min_episodes must be a positive integer")
        if not 0.0 < max_share <= 1.0:
            raise ValueError("max_share must be in (0, 1]")
        if not isinstance(starve_window, (int, float)) or starve_window <= 0:
            raise ValueError("starve_window must be > 0")
        shares = (progress_share, rehearsal_share, explore_share)
        if any(not isinstance(v, (int, float)) or v < 0 for v in shares) or sum(shares) <= 0:
            raise ValueError("progress/rehearsal/explore shares must be nonnegative with positive sum")

        self.tasks = {task.id: task for task in tasks}
        self.task_ids = [task.id for task in tasks]
        self.strategy = strategy
        self.progress_share = float(progress_share)
        self.rehearsal_share = float(rehearsal_share)
        self.explore_share = float(explore_share)
        self.window = window
        self.min_episodes = min_episodes
        self.smoothing = float(smoothing)
        self.epsilon = float(epsilon)
        self.mastery_threshold = float(mastery_threshold)
        self.mastery_min_episodes = mastery_min_episodes
        self.difficulty_gating = bool(difficulty_gating)
        self.starve_window = float(starve_window)
        self.max_share = float(max_share)
        self.rng = rng if rng is not None else random.Random(0)

        self.history = {task_id: deque(maxlen=2 * window) for task_id in self.task_ids}
        self.stats = {task_id: self._empty_stats() for task_id in self.task_ids}
        self.last_selected_episode = {task_id: 0 for task_id in self.task_ids}
        self.total_episodes = 0
        self.total_selections = 0

    @staticmethod
    def _empty_stats():
        return {
            "episodes": 0, "wins": 0, "falls": 0, "deaths": 0, "timeouts": 0,
            "landings": 0, "total_reward": 0.0, "total_ticks": 0, "success_ticks": 0,
            "physical_steps": 0, "selections": 0,
        }

    # ------------------------------------------------------------------ updates
    def record_episode(self, task_id, outcome, reward=0.0, ticks=0):
        """Record one finished episode (outcome: success/fall/death/timeout)."""
        if task_id not in self.tasks:
            raise KeyError(f"Unknown task {task_id!r}")
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        stats = self.stats[task_id]
        stats["episodes"] += 1
        stats["total_reward"] += float(reward)
        stats["total_ticks"] += int(ticks)
        if outcome == "success":
            stats["wins"] += 1
            stats["landings"] += 1
            stats["success_ticks"] += int(ticks)
        elif outcome in ("fall", "death"):
            stats["falls"] += 1
            if outcome == "death":
                stats["deaths"] += 1
        else:
            stats["timeouts"] += 1
        self.history[task_id].append(1 if outcome == "success" else 0)
        self.total_episodes += 1

    def add_physical_steps(self, steps_by_task):
        """Add physical agent-ticks spent on tasks: {task_id: count}."""
        for task_id, count in steps_by_task.items():
            if task_id in self.stats:
                self.stats[task_id]["physical_steps"] += int(count)

    def note_selection(self, task_id):
        stats = self.stats[task_id]
        stats["selections"] += 1
        self.total_selections += 1
        self.last_selected_episode[task_id] = self.total_episodes

    # ------------------------------------------------------------- estimates
    def _smoothed(self, wins, count):
        s = self.smoothing
        if s <= 0:
            return wins / count if count else 0.0
        return (wins + 0.5 * s) / (count + s)

    def smoothed_total(self, task_id):
        s = self.stats[task_id]
        return self._smoothed(s["wins"], s["episodes"]) if s["episodes"] else 0.5

    def recent_success_rate(self, task_id):
        """Raw success rate over the last ``window`` episodes (None if no data)."""
        history = self.history[task_id]
        if not history:
            return None
        tail = list(history)[-self.window:]
        return sum(tail) / len(tail)

    def smoothed_recent(self, task_id):
        history = self.history[task_id]
        if not history:
            return 0.5
        tail = list(history)[-self.window:]
        return self._smoothed(sum(tail), len(tail))

    def learning_progress(self, task_id):
        """|rate(recent window) - rate(previous window)|, None until enough data.

        Uses two consecutive windows of size w = min(window, n // 2) and
        requires w >= min_episodes and smoothing to reduce small-sample noise.
        """
        history = self.history[task_id]
        n = len(history)
        if n < 2 * self.min_episodes:
            return None
        w = min(self.window, n // 2)
        if w < self.min_episodes:
            return None
        outcomes = list(history)
        recent = outcomes[-w:]
        previous = outcomes[-2 * w:-w]
        return abs(self._smoothed(sum(recent), w) - self._smoothed(sum(previous), w))

    def is_mastered(self, task_id):
        stats = self.stats[task_id]
        if stats["episodes"] < self.mastery_min_episodes:
            return False
        return self.smoothed_recent(task_id) >= self.mastery_threshold

    def is_available(self, task_id):
        task = self.tasks[task_id]
        if not self.difficulty_gating:
            return True
        lower_ids = [other.id for other in self.tasks.values()
                     if other.skill == task.skill and other.difficulty < task.difficulty]
        return all(self.is_mastered(other_id) for other_id in lower_ids)

    def available_ids(self):
        available = [task_id for task_id in self.task_ids if self.is_available(task_id)]
        # The minimal-difficulty task of every skill is always available, so the
        # list is non-empty; this fallback only protects against odd configs.
        return available or list(self.task_ids)

    def _starvation_boost(self, task_id):
        stale = max(0, self.total_episodes - self.last_selected_episode[task_id])
        return 1.0 + stale / self.starve_window

    # ----------------------------------------------------------- distributions
    def _uniform(self, available):
        return {task_id: 1.0 / len(available) for task_id in available}

    def _normalize(self, weights):
        total = sum(weights.values())
        if total <= 0:
            return {task_id: 1.0 / len(weights) for task_id in weights}
        return {task_id: value / total for task_id, value in weights.items()}

    def _failure_dist(self, available):
        weights = {}
        for task_id in available:
            failure = (1.0 - self.smoothed_total(task_id)) + 0.02
            weights[task_id] = failure * self._starvation_boost(task_id)
        return self._normalize(weights)

    def _explore_dist(self, available):
        weights = {}
        for task_id in available:
            new_bonus = 2.0 if self.stats[task_id]["episodes"] < self.min_episodes else 1.0
            weights[task_id] = new_bonus * self._starvation_boost(task_id)
        return self._normalize(weights)

    def _progress_dist(self, available):
        weights = {}
        for task_id in available:
            progress = self.learning_progress(task_id)
            if progress is not None and progress > 0:
                weights[task_id] = progress
        if not weights:
            return self._failure_dist(available)
        return self._normalize(weights)

    def _rehearsal_dist(self, available):
        mastered = [task_id for task_id in available if self.is_mastered(task_id)]
        if not mastered:
            return self._uniform(available)
        weights = {}
        for task_id in mastered:
            forgetting_risk = (1.0 - self.smoothed_recent(task_id)) + 0.05
            weights[task_id] = forgetting_risk * self._starvation_boost(task_id)
        return self._normalize(weights)

    def _blend(self, dist, uniform, epsilon):
        return {task_id: (1.0 - epsilon) * dist.get(task_id, 0.0) + epsilon * uniform[task_id]
                for task_id in uniform}

    def _cap(self, probs):
        """Water-filling cap so no task exceeds max_share of probability mass."""
        n = len(probs)
        if n <= 1:
            return {task_id: 1.0 for task_id in probs}
        cap = max(self.max_share, 1.0 / n)
        remaining = dict(probs)
        capped = {}
        while True:
            over = [task_id for task_id, value in remaining.items() if value > cap + 1e-12]
            if not over:
                break
            for task_id in over:
                capped[task_id] = cap
                del remaining[task_id]
            if not remaining:
                break
            budget = max(0.0, 1.0 - cap * len(capped))
            total = sum(remaining.values())
            if total <= 0:
                remaining = {task_id: budget / len(remaining) for task_id in remaining}
                break
            remaining = {task_id: value * budget / total for task_id, value in remaining.items()}
        capped.update(remaining)
        return capped

    def probabilities(self):
        """Selection probability of every task (0 for locked tasks)."""
        available = self.available_ids()
        uniform = self._uniform(available)
        if self.strategy == "uniform":
            probs = uniform
        elif self.strategy == "failure":
            probs = self._blend(self._failure_dist(available), uniform, self.epsilon)
            probs = self._cap(probs)
        else:
            total = self.progress_share + self.rehearsal_share + self.explore_share
            p_progress = self.progress_share / total
            p_rehearsal = self.rehearsal_share / total
            p_explore = self.explore_share / total
            d_progress = self._progress_dist(available)
            d_rehearsal = self._rehearsal_dist(available)
            d_explore = self._explore_dist(available)
            dist = {
                task_id: p_progress * d_progress.get(task_id, 0.0)
                + p_rehearsal * d_rehearsal.get(task_id, 0.0)
                + p_explore * d_explore.get(task_id, 0.0)
                for task_id in available
            }
            probs = self._blend(dist, uniform, self.epsilon)
            probs = self._cap(probs)
        return {task_id: (probs.get(task_id, 0.0) if task_id in available else 0.0)
                for task_id in self.task_ids}

    def select(self):
        """Sample a task according to the current probabilities and note selection."""
        probs = self.probabilities()
        roll = self.rng.random()
        acc = 0.0
        chosen = None
        for task_id in self.task_ids:
            prob = probs[task_id]
            if prob <= 0.0:
                continue
            acc += prob
            chosen = task_id
            if roll < acc:
                break
        if chosen is None:
            chosen = self.available_ids()[0]
        self.note_selection(chosen)
        return self.tasks[chosen]

    # ---------------------------------------------------------------- snapshot
    def snapshot(self):
        probs = self.probabilities()
        available = set(self.available_ids())
        tasks_out = {}
        for task_id in self.task_ids:
            task = self.tasks[task_id]
            stats = self.stats[task_id]
            episodes = stats["episodes"]
            tasks_out[task_id] = {
                "skill": task.skill,
                "difficulty": task.difficulty,
                "available": task_id in available,
                "mastered": self.is_mastered(task_id),
                "episodes": episodes,
                "wins": stats["wins"],
                "falls": stats["falls"],
                "deaths": stats["deaths"],
                "timeouts": stats["timeouts"],
                "landings": stats["landings"],
                "success_rate": stats["wins"] / episodes if episodes else 0.0,
                "recent_success_rate": self.recent_success_rate(task_id),
                "learning_progress": self.learning_progress(task_id),
                "mean_reward": stats["total_reward"] / episodes if episodes else 0.0,
                "mean_ticks": stats["total_ticks"] / episodes if episodes else 0.0,
                "mean_seconds_to_success": (stats["success_ticks"] / stats["wins"] / 20.0) if stats["wins"] else None,
                "physical_steps": stats["physical_steps"],
                "selection_probability": probs[task_id],
                "selection_share": (stats["selections"] / self.total_selections) if self.total_selections else 0.0,
                "selections": stats["selections"],
            }
        return {
            "strategy": self.strategy,
            "total_episodes": self.total_episodes,
            "total_selections": self.total_selections,
            "available": sorted(available),
            "tasks": tasks_out,
            "skills": self._skill_snapshot(tasks_out),
        }

    def _skill_snapshot(self, tasks_out):
        skills = {}
        for task_id, row in tasks_out.items():
            agg = skills.setdefault(row["skill"], {
                "tasks": 0, "available_tasks": 0, "episodes": 0, "wins": 0, "falls": 0,
                "deaths": 0, "timeouts": 0, "landings": 0, "total_reward": 0.0,
                "total_ticks": 0, "success_ticks": 0, "physical_steps": 0,
                "selection_probability": 0.0, "selections": 0,
                "_recent": [], "_progress": [],
            })
            stats = self.stats[task_id]
            agg["tasks"] += 1
            agg["available_tasks"] += int(row["available"])
            for key in ("episodes", "wins", "falls", "deaths", "timeouts", "landings",
                        "physical_steps", "selections"):
                agg[key] += stats[key]
            agg["total_reward"] += stats["total_reward"]
            agg["total_ticks"] += stats["total_ticks"]
            agg["success_ticks"] += stats["success_ticks"]
            agg["selection_probability"] += row["selection_probability"]
            history = list(self.history[task_id])[-self.window:]
            agg["_recent"].extend(history)
            if row["learning_progress"] is not None:
                agg["_progress"].append(row["learning_progress"])
        out = {}
        for skill, agg in skills.items():
            episodes = agg["episodes"]
            recent = agg.pop("_recent")
            progress = agg.pop("_progress")
            agg["success_rate"] = agg["wins"] / episodes if episodes else 0.0
            agg["recent_success_rate"] = (sum(recent) / len(recent)) if recent else None
            agg["learning_progress"] = (sum(progress) / len(progress)) if progress else None
            agg["mean_reward"] = agg["total_reward"] / episodes if episodes else 0.0
            agg["mean_ticks"] = agg["total_ticks"] / episodes if episodes else 0.0
            agg["mean_seconds_to_success"] = (agg["success_ticks"] / agg["wins"] / 20.0) if agg["wins"] else None
            agg["selection_share"] = (agg["selections"] / self.total_selections) if self.total_selections else 0.0
            out[skill] = agg
        return out

    def format_table(self, snapshot=None, include_skills=True):
        snap = snapshot or self.snapshot()
        lines = [f"Teacher strategy={snap['strategy']} episodes={snap['total_episodes']} "
                 f"selections={snap['total_selections']} available={len(snap['available'])}/{len(self.task_ids)}",
                 f"{'task':<24}{'skill':<20}{'D':>2}{'ep':>6}{'win%':>6}{'rec%':>6}{'prog':>6}"
                 f"{'rew':>8}{'tick':>6}{'phys':>7}{'prob%':>7}{'sel%':>6}"]
        for task_id, row in snap["tasks"].items():
            recent = "-" if row["recent_success_rate"] is None else f"{100 * row['recent_success_rate']:.0f}"
            progress = "-" if row["learning_progress"] is None else f"{row['learning_progress']:.2f}"
            lines.append(
                f"{task_id[:23]:<24}{row['skill'][:19]:<20}{row['difficulty']:>2}"
                f"{row['episodes']:>6}{100 * row['success_rate']:>6.0f}{recent:>6}{progress:>6}"
                f"{row['mean_reward']:>8.1f}{row['mean_ticks']:>6.1f}{row['physical_steps']:>7}"
                f"{100 * row['selection_probability']:>7.1f}{100 * row['selection_share']:>6.1f}"
                + ("" if row["available"] else " locked")
            )
        if include_skills and snap["skills"]:
            lines.append("by skill:")
            lines.append(f"{'skill':<24}{'tasks':>6}{'ep':>6}{'win%':>6}{'rec%':>6}{'prog':>6}"
                         f"{'rew':>8}{'tick':>6}{'phys':>7}{'prob%':>7}{'sel%':>6}")
            for skill, row in snap["skills"].items():
                recent = "-" if row["recent_success_rate"] is None else f"{100 * row['recent_success_rate']:.0f}"
                progress = "-" if row["learning_progress"] is None else f"{row['learning_progress']:.2f}"
                lines.append(
                    f"{skill[:23]:<24}{row['tasks']:>6}{row['episodes']:>6}{100 * row['success_rate']:>6.0f}"
                    f"{recent:>6}{progress:>6}{row['mean_reward']:>8.1f}{row['mean_ticks']:>6.1f}"
                    f"{row['physical_steps']:>7}{100 * row['selection_probability']:>7.1f}"
                    f"{100 * row['selection_share']:>6.1f}"
                )
        return "\n".join(lines)

    # ---------------------------------------------------------- serialization
    def state_dict(self):
        return {
            "format": "v9-teacher",
            "version": 1,
            "strategy": self.strategy,
            "config": {
                "progress_share": self.progress_share,
                "rehearsal_share": self.rehearsal_share,
                "explore_share": self.explore_share,
                "window": self.window,
                "min_episodes": self.min_episodes,
                "smoothing": self.smoothing,
                "epsilon": self.epsilon,
                "mastery_threshold": self.mastery_threshold,
                "mastery_min_episodes": self.mastery_min_episodes,
                "difficulty_gating": self.difficulty_gating,
                "starve_window": self.starve_window,
                "max_share": self.max_share,
            },
            "task_ids": list(self.task_ids),
            "total_episodes": self.total_episodes,
            "total_selections": self.total_selections,
            "stats": {task_id: dict(self.stats[task_id]) for task_id in self.task_ids},
            "history": {task_id: list(self.history[task_id]) for task_id in self.task_ids},
            "last_selected_episode": dict(self.last_selected_episode),
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("format") != "v9-teacher":
            raise ValueError("Not a V9 Teacher state")
        if state.get("task_ids") != self.task_ids:
            raise ValueError("Checkpoint Teacher tasks differ from the current task file")
        self.total_episodes = int(state.get("total_episodes", 0))
        self.total_selections = int(state.get("total_selections", 0))
        for task_id in self.task_ids:
            saved = state.get("stats", {}).get(task_id, {})
            stats = self._empty_stats()
            for key in stats:
                stats[key] = type(stats[key])(saved.get(key, stats[key]))
            self.stats[task_id] = stats
            history = state.get("history", {}).get(task_id, [])
            self.history[task_id] = deque([int(v) for v in history], maxlen=2 * self.window)
            self.last_selected_episode[task_id] = int(
                state.get("last_selected_episode", {}).get(task_id, 0))
        if "rng_state" in state:
            self.rng.setstate(state["rng_state"])
        return self