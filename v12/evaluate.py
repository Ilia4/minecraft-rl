
import argparse
import random
import time
import json

from collections import Counter
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

from minecraft_rl import MinecraftPopulationEnv

from v9.vision import Geometry
from v9.tasks import load_tasks, jittered_spawn
from v9.train import task_goal_points
from v82.train import merge_respawn

from .config import Config
from .model import QNetwork
from .actions import decode_actions, ACTION_NAMES
from .outcome import task_step_outcome
from contextlib import nullcontext

def arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--tasks",
        default="v9/tower_tasks.json"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=200
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8765
    )

    parser.add_argument(
        "--device",
        default="cuda"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=7001
    )

    parser.add_argument(
        "--visualize",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        default=None
    )

    return parser.parse_args()


def load_model(path, config, device):

    model = QNetwork(
        config.observation_size,
        config.num_actions,
        config.hidden_size
    ).to(device)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    if "online" in checkpoint:
        weights = checkpoint["online"]
    else:
        weights = checkpoint

    model.load_state_dict(weights)

    model.eval()
    model.requires_grad_(False)

    return model


@torch.no_grad()
def predict_q(model, states, device):
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    q = model(states).cpu().numpy()
    if not np.isfinite(q).all():
        raise RuntimeError("Non-finite evaluation Q-values")
    return q


@torch.no_grad()
def select_actions(model, states, device):
    return predict_q(model, states, device).argmax(axis=1)


class QStats:
    def __init__(self):
        self.count = 0
        self.sums = np.zeros(len(ACTION_NAMES), dtype=np.float64)
        self.actions = np.zeros(len(ACTION_NAMES), dtype=np.int64)
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.non_idle_sum = 0.0
        self.gap_sum = 0.0

    def add(self, q):
        if len(q) == 0:
            return
        idle = ACTION_NAMES.index("idle")
        self.count += len(q)
        self.sums += q.sum(axis=0, dtype=np.float64)
        self.actions += np.bincount(q.argmax(axis=1), minlength=len(ACTION_NAMES))
        self.minimum = min(self.minimum, float(q.min()))
        self.maximum = max(self.maximum, float(q.max()))
        self.non_idle_sum += float(np.delete(q, idle, axis=1).max(axis=1).sum(dtype=np.float64))
        top = np.sort(q, axis=1)[:, -2:]
        self.gap_sum += float((top[:, 1] - top[:, 0]).sum(dtype=np.float64))

    def result(self):
        if not self.count:
            return None
        idle = ACTION_NAMES.index("idle")
        means = self.sums / self.count
        best = self.non_idle_sum / self.count
        return {
            "states": self.count,
            "mean_q": float(means.mean()),
            "min_q": self.minimum,
            "max_q": self.maximum,
            "q_idle": float(means[idle]),
            "q_best_non_idle": best,
            "idle_advantage": float(means[idle] - best),
            "mean_q_gap": self.gap_sum / self.count,
            "greedy_idle_pct": float(100 * self.actions[idle] / self.count),
            "q_per_action": {name: float(means[i]) for i, name in enumerate(ACTION_NAMES)},
            "greedy_action_pct": {name: float(100 * self.actions[i] / self.count) for i, name in enumerate(ACTION_NAMES)},
            "action_counts": {name: int(self.actions[i]) for i, name in enumerate(ACTION_NAMES)},
        }


def evaluate(model, tasks, args, config, device, env=None):

    if not tasks or args.episodes < 1:
        raise ValueError("Evaluation requires tasks and positive episodes")

    rng = random.Random(args.seed)

    # Fixed evaluation schedule
    schedule = []

    for task in tasks:

        for _ in range(args.episodes):

            schedule.append((
                task,
                jittered_spawn(task, rng)
            ))

    rng.shuffle(schedule)

    total_episodes = len(schedule)

    count = min(
        config.num_agents,
        total_episodes
    )

    stats = {
        task.id: Counter()
        for task in tasks
    }

    q_stats = {task.id: QStats() for task in tasks}
    initial_q_stats = {task.id: QStats() for task in tasks}

    action_stats = np.zeros(
        config.num_actions,
        dtype=np.int64
    )

    reward_args = SimpleNamespace(
        goal=100.0,
        fall=-5.0,
        timeout=-10.0,
        tick=-0.02,
        progress=0.0
    )

    completed = 0
    physical_steps = 0
    cursor = count

    started = time.perf_counter()

    if env is None:

        context = MinecraftPopulationEnv(
            num_agents=count,
            mode="custom",
            port=args.port,
            include_navigation=True,
            clock="fast",
            ticks=1,
            max_steps=config.max_steps,
            visualize=args.visualize
        )

    else:

        count = len(env.agent_ids)

        if total_episodes < count:
            raise ValueError(
                "Not enough evaluation episodes"
            )

        cursor = count

        context = nullcontext(env)

    with context as env:

        geometry = Geometry.capture(env)

        agent_ids = list(env.agent_ids)

        tasks_of = [
            schedule[i][0]
            for i in range(count)
        ]

        spawns = {
            agent_ids[i]: schedule[i][1]
            for i in range(count)
        }

        active = np.ones(
            count,
            dtype=np.bool_
        )

        task_ticks = np.zeros(
            count,
            dtype=np.int64
        )

        obs, infos = env.respawn(
            None,
            spawns
        )

        goals = task_goal_points(
            tasks_of,
            infos
        )

        states = geometry.prepare(
            obs,
            infos,
            goals=goals
        )

        while completed < total_episodes:

            q_values = predict_q(model, states, device)
            action_ids = q_values.argmax(axis=1)

            for task in tasks:
                mask = active & np.array([t.id == task.id for t in tasks_of])
                q_stats[task.id].add(q_values[mask])
                initial_q_stats[task.id].add(q_values[mask & (task_ticks == 0)])

            # Ignore completed evaluation slots
            action_ids[~active] = 0

            action_stats += np.bincount(
                action_ids[active],
                minlength=config.num_actions
            )

            commands = decode_actions(
                action_ids
            )

            previous_goals = goals.copy()

            (
                obs,
                _,
                terminated,
                truncated,
                infos
            ) = env.step(commands)

            physical_steps += int(
                active.sum()
            )

            task_ticks[active] += 1

            respawn_indices = []
            respawn_batch = {}

            for i in range(count):

                if not active[i]:
                    continue

                task = tasks_of[i]

                done, event, reward = (
                    task_step_outcome(
                        task,
                        infos[i],
                        task_ticks[i],
                        reward_args,
                        previous_goals[i]
                    )
                )

                if not done and (
                    terminated[i] or truncated[i]
                ):
                    done = True
                    event = "timeout"

                if not done:
                    continue

                if event == "death":
                    event = "fall"

                task_stats = stats[task.id]

                task_stats["episodes"] += 1
                task_stats[event] += 1
                task_stats["ticks"] += int(
                    task_ticks[i]
                )

                if event == "success":
                    task_stats["success_ticks"] += int(
                        task_ticks[i]
                    )

                completed += 1

                if cursor < total_episodes:

                    new_task, spawn = schedule[cursor]

                    cursor += 1

                    tasks_of[i] = new_task

                    respawn_indices.append(i)

                    respawn_batch[
                        agent_ids[i]
                    ] = spawn

                    task_ticks[i] = 0

                    geometry.anchor.pop(
                        agent_ids[i],
                        None
                    )

                else:

                    active[i] = False

            if respawn_indices:

                part_obs, part_infos = env.respawn(
                    [
                        agent_ids[i]
                        for i in respawn_indices
                    ],
                    respawn_batch
                )

                merge_respawn(
                    obs,
                    infos,
                    respawn_indices,
                    part_obs,
                    part_infos
                )

            if completed >= total_episodes:
                break

            goals = task_goal_points(
                tasks_of,
                infos
            )

            states = geometry.prepare(
                obs,
                infos,
                goals=goals
            )

            if not np.isfinite(states).all():

                raise RuntimeError(
                    "Non-finite observations"
                )

    elapsed = time.perf_counter() - started

    total_wins = sum(
        s["success"]
        for s in stats.values()
    )

    result = {
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "episodes": completed,
        "wins": total_wins,
        "success_pct": (
            100 * total_wins / completed
        ),
        "physical_steps": physical_steps,
        "time": elapsed,
        "tasks": {}
    }

    print("\n=== EVALUATION RESULTS ===")

    for task in tasks:

        s = stats[task.id]

        episodes = s["episodes"]
        wins = s["success"]

        success = (
            100 * wins / max(episodes, 1)
        )

        mean_ticks = (
            s["ticks"] / max(episodes, 1)
        )

        success_ticks = (
            s["success_ticks"] / wins
            if wins else None
        )

        result["tasks"][task.id] = {
            "episodes": episodes,
            "wins": wins,
            "falls": s["fall"],
            "timeouts": s["timeout"],
            "success_pct": success,
            "mean_ticks": mean_ticks,
            "mean_success_ticks": success_ticks,
            "q_diagnostics": q_stats[task.id].result(),
            "initial_q_diagnostics": initial_q_stats[task.id].result()
        }

        print(
            f"{task.id:20s} | "
            f"Episodes: {episodes:4d} | "
            f"Wins: {wins:4d} | "
            f"Falls: {s['fall']:4d} | "
            f"Timeouts: {s['timeout']:4d} | "
            f"Success: {success:6.2f}% | "
            f"Mean ticks: {mean_ticks:.2f}"
        )

        for label, diagnostics in (
            ("All states", q_stats[task.id].result()),
            ("Initial states", initial_q_stats[task.id].result())
        ):
            if diagnostics is not None:
                print(
                    f"  Q-DIAG {label} | N: {diagnostics['states']} | "
                    f"Idle: {diagnostics['q_idle']:.3f} | "
                    f"Best non-idle: {diagnostics['q_best_non_idle']:.3f} | "
                    f"Idle advantage: {diagnostics['idle_advantage']:+.3f} | "
                    f"Greedy idle: {diagnostics['greedy_idle_pct']:.2f}% | "
                    f"Q range: [{diagnostics['min_q']:.3f}, {diagnostics['max_q']:.3f}]"
                )

    print("\nTotal episodes:", completed)
    print("Total wins:", total_wins)

    print(
        "Total success:",
        f"{result['success_pct']:.2f}%"
    )

    print("Physical steps:", physical_steps)
    print("Time:", round(elapsed, 2), "s")

    print("\nAction distribution:")

    result["actions"] = {}

    for i, name in enumerate(ACTION_NAMES):

        percent = (
            100 * action_stats[i]
            / max(action_stats.sum(), 1)
        )

        result["actions"][name] = {
            "count": int(action_stats[i]),
            "percent": float(percent)
        }

        print(
            f"{name:25s} "
            f"{percent:6.2f}%"
        )

    return result


def main():

    args = arguments()

    if args.episodes < 1:
        raise ValueError(
            "--episodes must be positive"
        )

    config = Config()

    torch.set_num_threads(1)

    device = torch.device(args.device)

    tasks = load_tasks(
        Path(args.tasks)
    )

    model = load_model(
        args.checkpoint,
        config,
        device
    )

    print("Device:", device)
    print("Checkpoint:", args.checkpoint)
    print("Episodes per task:", args.episodes)
    print("Tasks:", len(tasks))
    print("Epsilon: 0.0")
    print("Training: disabled")

    result = evaluate(
        model,
        tasks,
        args,
        config,
        device
    )

    if args.output:

        output = Path(args.output)

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        print("Results saved:", output)


if __name__ == "__main__":
    main()
