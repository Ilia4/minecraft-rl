"""ParkourTask definitions and JSON loading/validation for V9.

A task describes one local parkour exercise on the shared course map:
where the agent starts (feet position + camera orientation), which block(s)
count as a successful landing (the supporting block under the agent's feet),
how long the episode may last and how much the initial yaw/pitch may be
randomized per episode.

Target coordinates are block coordinates of the platform the agent must land
on, i.e. the block reported by ``supporting_block_pos`` while standing on it.
The local goal point used by navigation/platform-distance features is the top
centre of the target block: ``(x + 0.5, y + 1.0, z + 0.5)``, the same
convention the Java mod uses for the registered finish block
(``Vec3.atBottomCenterOf(finish.above())``).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SKILLS = (
    "straight_jump",
    "diagonal_jump",
    "jump_up",
    "jump_down",
    "turn",
    "spatial_orientation",
    "jump_sequence",
)

SKILL_LABELS_RU = {
    "straight_jump": "прямые прыжки",
    "diagonal_jump": "диагональные прыжки",
    "jump_up": "прыжки вверх",
    "jump_down": "прыжки вниз",
    "turn": "повороты",
    "spatial_orientation": "ориентация в пространстве",
    "jump_sequence": "последовательности прыжков",
}

MAX_COORD = 29_999_984.0  # same bound CurriculumSpawn uses for x/z


def _finite(value, label, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if low is not None and number < low or high is not None and number > high:
        raise ValueError(f"{label} out of range [{low}, {high}]")
    return number


def _integer(value, label, low, high):
    number = _finite(value, label)
    if number != int(number):
        raise ValueError(f"{label} must be an integer")
    result = int(number)
    if result < low or result > high:
        raise ValueError(f"{label} out of range [{low}, {high}]")
    return result


@dataclass(frozen=True, eq=False)
class ParkourTask:
    """One curriculum exercise. Immutable; see module docstring for coordinates."""

    id: str
    skill: str
    difficulty: int
    start: tuple  # (x, y, z, yaw, pitch); feet position and camera orientation
    targets: tuple  # tuple of (x, y, z) integer block coordinates
    max_ticks: int
    yaw_jitter: float = 15.0
    pitch_jitter: float = 0.0
    description: str = ""
    points: np.ndarray = field(init=False, repr=False, compare=False)
    point_tuples: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        tuples = tuple((x + 0.5, y + 1.0, z + 0.5) for x, y, z in self.targets)
        object.__setattr__(self, "point_tuples", tuples)
        object.__setattr__(self, "points", np.asarray(tuples, dtype=np.float64))

    @property
    def target_set(self):
        return frozenset(self.targets)

    @property
    def start_dict(self):
        x, y, z, yaw, pitch = self.start
        return dict(x=x, y=y, z=z, yaw=yaw, pitch=pitch)


def parse_task(data, index=0):
    if not isinstance(data, dict):
        raise ValueError(f"task #{index}: must be an object")
    for key in ("id", "skill", "difficulty", "start", "targets", "max_ticks"):
        if key not in data:
            raise ValueError(f"task #{index}: missing field {key!r}")
    task_id = data["id"]
    if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 64:
        raise ValueError(f"task #{index}: id must be a non-empty string up to 64 chars")
    skill = data["skill"]
    if skill not in SKILLS:
        raise ValueError(f"task {task_id}: unknown skill {skill!r}; expected one of {SKILLS}")
    difficulty = _integer(data["difficulty"], f"task {task_id}: difficulty", 1, 99)

    start = data["start"]
    if not isinstance(start, dict):
        raise ValueError(f"task {task_id}: start must be an object")
    for key in ("x", "y", "z", "yaw", "pitch"):
        if key not in start:
            raise ValueError(f"task {task_id}: start.{key} is required")
    x = _finite(start["x"], f"task {task_id}: start.x", -MAX_COORD, MAX_COORD)
    y = _finite(start["y"], f"task {task_id}: start.y", -2048.0, 4096.0)
    z = _finite(start["z"], f"task {task_id}: start.z", -MAX_COORD, MAX_COORD)
    yaw = _finite(start["yaw"], f"task {task_id}: start.yaw", -1e9, 1e9)
    pitch = _finite(start["pitch"], f"task {task_id}: start.pitch", -90.0, 90.0)

    raw_targets = data["targets"]
    if not isinstance(raw_targets, list) or not 1 <= len(raw_targets) <= 256:
        raise ValueError(f"task {task_id}: targets must be a non-empty array (max 256 blocks)")
    targets = []
    for k, item in enumerate(raw_targets):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"task {task_id}: targets[{k}] must be [x, y, z]")
        bx = _integer(item[0], f"task {task_id}: targets[{k}].x", -int(MAX_COORD), int(MAX_COORD))
        by = _integer(item[1], f"task {task_id}: targets[{k}].y", -2048, 4096)
        bz = _integer(item[2], f"task {task_id}: targets[{k}].z", -int(MAX_COORD), int(MAX_COORD))
        point = (bx, by, bz)
        if point not in targets:
            targets.append(point)

    max_ticks = _integer(data["max_ticks"], f"task {task_id}: max_ticks", 1, 100_000)
    yaw_jitter = _finite(data.get("yaw_jitter", 15.0), f"task {task_id}: yaw_jitter", 0.0, 360.0)
    pitch_jitter = _finite(data.get("pitch_jitter", 0.0), f"task {task_id}: pitch_jitter", 0.0, 90.0)
    description = data.get("description", "")
    if not isinstance(description, str) or len(description) > 500:
        raise ValueError(f"task {task_id}: description must be a string up to 500 chars")

    return ParkourTask(
        id=task_id.strip(),
        skill=skill,
        difficulty=difficulty,
        start=(x, y, z, yaw, pitch),
        targets=tuple(targets),
        max_ticks=max_ticks,
        yaw_jitter=yaw_jitter,
        pitch_jitter=pitch_jitter,
        description=description,
    )


def load_tasks(path):
    """Load and validate a task JSON file (object with "tasks" or a bare array)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        if "tasks" not in data:
            raise ValueError(f"{path}: missing 'tasks' array")
        raw = data["tasks"]
    elif isinstance(data, list):
        raw = data
    else:
        raise ValueError(f"{path}: expected an object with 'tasks' or an array")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: tasks must be a non-empty array")
    tasks = []
    seen = set()
    for index, item in enumerate(raw):
        task = parse_task(item, index)
        if task.id in seen:
            raise ValueError(f"{path}: duplicate task id {task.id!r}")
        seen.add(task.id)
        tasks.append(task)
    return tasks


def nearest_target_point(task, position):
    """Top-centre point of the nearest target block for an agent position."""
    points = task.points
    if len(points) == 1:
        return points[0]
    delta = points - np.asarray(position, dtype=np.float64)
    return points[int((delta * delta).sum(axis=1).argmin())]


def jittered_spawn(task, rng=random):
    """Spawn row with random yaw/pitch offset inside the task's allowed range."""
    x, y, z, yaw, pitch = task.start
    if task.yaw_jitter > 0:
        yaw = yaw + rng.uniform(-task.yaw_jitter, task.yaw_jitter)
    if task.pitch_jitter > 0:
        pitch = min(90.0, max(-90.0, pitch + rng.uniform(-task.pitch_jitter, task.pitch_jitter)))
    return dict(x=x, y=y, z=z, yaw=yaw, pitch=pitch)


def fixed_spawn(task):
    """Deterministic spawn row (used by fixed-task evaluation, no jitter)."""
    return task.start_dict