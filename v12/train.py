
import argparse
import json
import random
import time

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from minecraft_rl import MinecraftPopulationEnv

from v9.vision import Geometry
from v9.tasks import load_tasks, jittered_spawn
from v9.train import task_goal_points
from .outcome import task_step_outcome
from v82.train import merge_respawn
from .rewards import shaping_reward, potential
from v11.rewards import shaping_reward as legacy_shaping_reward

from .config import Config
from .agent import DQNAgent
from .actions import decode_actions, ACTION_NAMES

from types import SimpleNamespace
from .evaluate import evaluate

def arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8765)

    parser.add_argument(
        "--tasks",
        default="v9/tower_tasks.json"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=5_000_000
    )

    parser.add_argument(
        "--output",
        default="runs/v12/test01"
    )

    parser.add_argument(
        "--device",
        default="cuda"
    )

    parser.add_argument(
        "--visualize",
        action="store_true"
    )

    parser.add_argument(
        "--task-id",
        default=None
    )

    parser.add_argument(
        "--updates-per-tick",
        type=int,
        default=1
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--reward-mode", choices=["legacy", "base", "pbrs"],
        default=None
    )
    parser.add_argument("--potential-coef", type=float, default=None)
    parser.add_argument("--reward-shaping", action="store_true",
                        help="Compatibility flag: select PBRS")

    parser.add_argument(
        "--progress-coef",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--camera-coef",
        type=float,
        default=0.002
    )

    parser.add_argument(
        "--angle-tolerance",
        type=float,
        default=15.0
    )

    return parser.parse_args()


def main():

    args = arguments()

    config = Config(
        port=args.port,
        total_steps=args.steps,
        output_dir=args.output,
        seed=args.seed
    )

    if args.reward_shaping and args.reward_mode not in (None, "pbrs"):
        raise ValueError("Conflicting reward options")
    args.reward_mode = args.reward_mode or (
        "pbrs" if args.reward_shaping or config.use_potential_shaping else "base"
    )
    config.use_potential_shaping = args.reward_mode == "pbrs"
    if args.potential_coef is not None:
        config.potential_coef = args.potential_coef
    if not np.isfinite(config.potential_coef) or config.potential_coef < 0:
        raise ValueError("Invalid potential coefficient")
    if args.reward_mode == "legacy":
        config.reward_goal = 100.0
        config.reward_tick = -0.02
    args.goal = config.reward_goal
    args.fall = config.reward_fall
    args.timeout = config.reward_timeout
    args.tick = config.reward_tick
    args.progress = 0.0

    if args.steps < 50 or args.steps % 50 != 0:
        raise ValueError(
            "--steps must be divisible by 50"
        )

    if args.updates_per_tick < 1:
        raise ValueError(
            "updates-per-tick must be positive"
        )

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    torch.set_num_threads(1)

    rng = random.Random(config.seed)

    tasks = load_tasks(Path(args.tasks))

    if args.task_id is not None:

        tasks = [
            task for task in tasks
            if task.id == args.task_id
        ]

    if not tasks:
        raise ValueError("No matching tasks")

    output = Path(args.output)

    # Не перезаписываем старые эксперименты
    output.mkdir(parents=True, exist_ok=False)

    (output / "config.json").write_text(
        json.dumps(
            {
                "config": asdict(config),
                "arguments": vars(args)
            },
            indent=2
        ),
        encoding="utf-8"
    )

    agent = DQNAgent(
        config,
        device=args.device
    )

    count = config.num_agents

    print("Device:", agent.device)
    print("Agents:", count)
    print("Tasks:", [t.id for t in tasks])
    print("Actions:", config.num_actions)
    print("Reward mode:", args.reward_mode)
    print("Base rewards:", args.goal, args.fall, args.timeout, args.tick)
    print("Potential coefficient:", config.potential_coef)
    print("Step budget:", config.total_steps)
    print("Replay capacity:", config.buffer_size)

    print(
        "Replay allocated MiB:",
        round(agent.buffer.memory_mb(), 2)
    )

    total_stats = Counter()
    window_stats = Counter()

    task_stats = {
        task.id: Counter()
        for task in tasks
    }

    action_stats = np.zeros(
        config.num_actions,
        dtype=np.int64
    )

    task_ticks = np.zeros(
        count, dtype=np.int64
    )

    episode_returns = np.zeros(
        count, dtype=np.float64
    )

    episode_base = np.zeros(count, dtype=np.float64)
    episode_shaping = np.zeros(count, dtype=np.float64)
    last_metrics = {}

    best_score = -1.0
    best_step = 0

    next_eval = config.eval_every

    with MinecraftPopulationEnv(
        num_agents=count,
        mode="custom",
        port=config.port,
        include_navigation=True,
        clock="fast",
        ticks=1,
        max_steps=config.max_steps,
        visualize=args.visualize
    ) as env:

        geometry = Geometry.capture(env)

        print(
            "Geometry groups:",
            len(geometry.groups)
        )

        agent_ids = list(env.agent_ids)

        # Каждому агенту назначаем задачу
        tasks_of = [
            tasks[i % len(tasks)]
            for i in range(count)
        ]

        spawns = {
            agent_ids[i]: jittered_spawn(
                tasks_of[i], rng
            )
            for i in range(count)
        }

        obs, infos = env.respawn(
            None, spawns
        )

        goals = task_goal_points(
            tasks_of, infos
        )

        states = geometry.prepare(
            obs, infos, goals=goals
        )

        assert states.shape == (count, 978)

        if not np.isfinite(states).all():
            raise RuntimeError(
                "Invalid initial observations"
            )

        print("Observations:", states.shape)
        print("Minecraft connected")
        print("Training started", flush=True)

        started = time.perf_counter()
        window_started = started

        next_save = config.save_every
        next_log = 10_000

        try:

            while agent.total_steps < config.total_steps:

                # 1. Выбор действий
                action_ids = agent.select_actions(
                    states,
                    explore=True
                )

                action_stats += np.bincount(
                    action_ids,
                    minlength=config.num_actions
                )

                commands = decode_actions(
                    action_ids
                )

                previous_positions = np.array(
                    [info["world_position"] for info in infos],
                    dtype=np.float64
                )

                previous_goals = np.asarray(goals).copy()
                if args.reward_mode == "legacy":
                    previous_yaws = np.array([info["yaw"] for info in infos])
                    previous_on_ground = (obs["player"][:, 8] > 0.5).copy()

                # 2. Один физический тик Minecraft
                (
                    obs,
                    _,
                    terminated,
                    truncated,
                    infos
                ) = env.step(commands)

                task_ticks += 1
                goals = task_goal_points(tasks_of, infos)

                rewards = np.zeros(
                    count, dtype=np.float32
                )

                dones = np.zeros(
                    count, dtype=np.bool_
                )

                ended = []

                # 3. Проверка результата действий
                for i in range(count):

                    task = tasks_of[i]

                    done, event, reward = (
                        task_step_outcome(
                            task,
                            infos[i],
                            task_ticks[i],
                            args,
                            previous_goals[i]
                        )
                    )

                    # Защита от неожиданного
                    # завершения со стороны среды
                    if not done and (
                        terminated[i] or truncated[i]
                    ):
                        done = True
                        event = "timeout"
                        reward = args.tick + args.timeout

                    base_reward = float(reward)
                    extra_reward = 0.0
                    if args.reward_mode == "pbrs":
                        # Use the actual goal of each state, including when
                        # the nearest target changes between states.
                        if np.array_equal(previous_goals[i], goals[i]):
                            extra_reward = shaping_reward(
                                previous_positions[i], infos[i]["world_position"],
                                previous_goals[i], done, config.gamma,
                                config.potential_coef
                            )
                        else:
                            old_phi = potential(previous_positions[i], previous_goals[i], config.potential_coef)
                            new_phi = 0.0 if done else potential(infos[i]["world_position"], goals[i], config.potential_coef)
                            extra_reward = config.gamma * new_phi - old_phi
                    elif args.reward_mode == "legacy":
                        progress_reward, camera_penalty = legacy_shaping_reward(
                            previous_position=previous_positions[i],
                            current_position=infos[i]["world_position"],
                            previous_yaw=previous_yaws[i],
                            current_yaw=infos[i]["yaw"],
                            goal=previous_goals[i],
                            in_air=not previous_on_ground[i] and obs["player"][i, 8] < 0.5,
                            done=done,
                            progress_coef=args.progress_coef,
                            camera_coef=args.camera_coef,
                            angle_tolerance=args.angle_tolerance
                        )
                        extra_reward = progress_reward + camera_penalty
                    reward = base_reward + extra_reward
                    if not np.isfinite(reward):
                        raise RuntimeError("Non-finite reward")
                    episode_base[i] += base_reward
                    episode_shaping[i] += extra_reward

                    rewards[i] = reward
                    dones[i] = done

                    episode_returns[i] += reward

                    if done:

                        ended.append(i)

                        for stats in (
                            total_stats,
                            window_stats,
                            task_stats[task.id]
                        ):
                            stats["episodes"] += 1
                            stats["base_reward"] += float(episode_base[i])
                            stats["shaping_reward"] += float(episode_shaping[i])
                            stats[event] += 1

                            stats["reward"] += (
                                episode_returns[i]
                            )

                            stats["ticks"] += (
                                int(task_ticks[i])
                            )

                # 4. Состояние ПОСЛЕ действия,
                # но ДО возрождения
                goals = task_goal_points(
                    tasks_of, infos
                )

                next_states = geometry.prepare(
                    obs,
                    infos,
                    goals=goals
                )

                if not np.isfinite(next_states).all():
                    raise RuntimeError(
                        "Non-finite observations"
                    )

                # 5. Сохраняем опыт
                agent.remember(
                    states,
                    action_ids,
                    rewards,
                    next_states,
                    dones
                )

                # 6. Обновляем нейросеть
                for _ in range(
                    args.updates_per_tick
                ):

                    metrics = agent.train_step()

                    if metrics is not None:
                        last_metrics = metrics

                # 7. Возрождаем завершивших агентов
                if ended:

                    batch = {}

                    for i in ended:

                        tasks_of[i] = rng.choice(tasks)

                        batch[agent_ids[i]] = (
                            jittered_spawn(
                                tasks_of[i], rng
                            )
                        )

                        task_ticks[i] = 0
                        episode_returns[i] = 0.0
                        episode_base[i] = 0.0
                        episode_shaping[i] = 0.0

                        geometry.anchor.pop(
                            agent_ids[i], None
                        )

                    part_obs, part_infos = (
                        env.respawn(
                            [agent_ids[i] for i in ended],
                            batch
                        )
                    )

                    merge_respawn(
                        obs,
                        infos,
                        ended,
                        part_obs,
                        part_infos
                    )

                    goals = task_goal_points(
                        tasks_of, infos
                    )

                    # Обновляем только состояния
                    # возродившихся агентов
                    states = next_states.copy()

                    states[ended] = geometry.prepare(
                        obs,
                        infos,
                        ready=ended,
                        goals=goals
                    )

                else:
                    states = next_states

                # 8. Вывод статистики
                if agent.total_steps >= next_log:

                    elapsed = (
                        time.perf_counter()
                        - window_started
                    )

                    episodes = window_stats["episodes"]
                    wins = window_stats["success"]

                    success = (
                        100 * wins / max(episodes, 1)
                    )

                    speed = (
                        10_000 / max(elapsed, 0.001)
                    )

                    mean_reward = (
                        window_stats["reward"]
                        / max(episodes, 1)
                    )

                    loss = last_metrics.get(
                        "loss", 0.0
                    )

                    print(
                        f"Steps: {agent.total_steps:,} | "
                        f"Episodes: {episodes} | "
                        f"Wins: {wins} | "
                        f"Success: {success:.1f}% | "
                        f"Falls: {window_stats['fall']} | "
                        f"Timeouts: {window_stats['timeout']} | "
                        f"Reward: {mean_reward:.2f} | "
                        f"Loss: {loss:.4f} | "
                        f"Eps: {agent.epsilon:.3f} | "
                        f"Speed: {speed:.0f} steps/s",
                        flush=True
                    )

                    row = {
                        "steps": agent.total_steps,
                        "window": dict(window_stats),
                        "total": dict(total_stats),
                        "success_pct": success,
                        "speed": speed,
                        "mean_reward": mean_reward,
                        "epsilon": agent.epsilon,
                        "metrics": last_metrics,
                        "tasks": {
                            key: dict(value)
                            for key, value
                            in task_stats.items()
                        },
                        "actions": {
                            name: int(action_stats[i])
                            for i, name
                            in enumerate(ACTION_NAMES)
                        }
                    }

                    with (
                        output / "stats.jsonl"
                    ).open("a", encoding="utf-8") as log:

                        log.write(
                            json.dumps(row) + "\n"
                        )

                    print(
                        f"Rewards/episode | Base: {window_stats['base_reward']/max(episodes, 1):.3f} | "
                        f"Shaping: {window_stats['shaping_reward']/max(episodes, 1):.3f}",
                        flush=True
                    )
                    diag = last_metrics.get("diagnostics", {})
                    if diag:
                        print(
                            f"Q-DIAG @ {diag['steps']:,} | Idle: {diag['q_idle']:.3f} | "
                            f"Best non-idle: {diag['q_best_non_idle']:.3f} | "
                            f"Idle advantage: {diag['idle_advantage']:.3f} | "
                            f"Greedy idle: {diag['greedy_idle_pct']:.2f}% | "
                            f"TD error: {diag['td_error_mean']:.3f}",
                            flush=True
                        )

                    window_stats.clear()
                    window_started = time.perf_counter()
                    next_log += 10_000

                # 9. Промежуточное сохранение
                if agent.total_steps >= next_save:

                    path = (
                        output /
                        f"checkpoint_{agent.total_steps}.pt"
                    )

                    agent.save(path)

                    print(
                        "Saved:", path,
                        flush=True
                    )

                    next_save += config.save_every

                # 10. Independent evaluation
                if (
                    config.eval_every > 0
                    and agent.total_steps >= next_eval
                ):

                    print(
                        "\n=== AUTOMATIC EVALUATION ===",
                        flush=True
                    )

                    eval_started = time.perf_counter()

                    eval_args = SimpleNamespace(
                        checkpoint=f"step_{agent.total_steps}",
                        episodes=config.eval_episodes,
                        seed=config.eval_seed,
                        port=config.port,
                        visualize=args.visualize
                    )

                    agent.online.eval()

                    result = evaluate(
                        model=agent.online,
                        tasks=tasks,
                        args=eval_args,
                        config=config,
                        device=agent.device,
                        env=env
                    )

                    agent.online.train()

                    result["steps"] = agent.total_steps

                    # Save evaluation history
                    with (
                        output / "evaluation.jsonl"
                    ).open("a", encoding="utf-8") as log:

                        log.write(
                            json.dumps(result) + "\n"
                        )

                    score = result["success_pct"]

                    # Save the best model
                    if score > best_score:

                        best_score = score
                        best_step = agent.total_steps

                        agent.save(
                            output / "best.pt"
                        )

                        torch.save(
                            agent.online.state_dict(),
                            output / "best.pth"
                        )

                        (output / "best.json").write_text(
                            json.dumps(result, indent=2),
                            encoding="utf-8"
                        )

                        print(
                            f"NEW BEST: {best_score:.2f}% "
                            f"at {best_step:,} steps",
                            flush=True
                        )

                    else:

                        print(
                            f"Best remains: {best_score:.2f}% "
                            f"at {best_step:,} steps",
                            flush=True
                        )

                    # Reset the training population
                    tasks_of = [
                        rng.choice(tasks)
                        for _ in range(count)
                    ]

                    spawns = {
                        agent_ids[i]: jittered_spawn(
                            tasks_of[i], rng
                        )
                        for i in range(count)
                    }

                    obs, infos = env.respawn(
                        None,
                        spawns
                    )

                    task_ticks.fill(0)
                    episode_returns.fill(0.0)
                    episode_base.fill(0.0)
                    episode_shaping.fill(0.0)

                    geometry.anchor.clear()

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
                            "Invalid states after evaluation"
                        )

                    next_eval += config.eval_every

                    eval_elapsed = (
                        time.perf_counter() - eval_started
                    )

                    window_started += eval_elapsed

                    print(
                        "Training resumed\n",
                        flush=True
                    )
        except KeyboardInterrupt:

            print("\nTraining interrupted")

        finally:

            agent.save(
                output / "latest.pt"
            )

            torch.save(
                agent.online.state_dict(),
                output / "dqn.pth"
            )

            elapsed = (
                time.perf_counter() - started
            )

            print("\n=== FINAL RESULTS ===")

            print("Steps:", agent.total_steps)
            print("Time:", round(elapsed, 2), "s")

            print(
                "Mean speed:",
                round(
                    agent.total_steps
                    / max(elapsed, 0.001), 2
                )
            )

            print(
                "Gradient updates:",
                agent.gradient_steps
            )

            for task_id, stats in task_stats.items():

                episodes = stats["episodes"]
                wins = stats["success"]

                success = (
                    100 * wins / max(episodes, 1)
                )

                print(
                    f"{task_id:20s} | "
                    f"Episodes: {episodes:6d} | "
                    f"Wins: {wins:6d} | "
                    f"Success: {success:.2f}%"
                )

            print("\nAction distribution:")

            for i, name in enumerate(ACTION_NAMES):

                percent = (
                    100 * action_stats[i]
                    / max(action_stats.sum(), 1)
                )

                print(
                    f"{name:25s} "
                    f"{percent:6.2f}%"
                )

            print("Model saved:", output)


if __name__ == "__main__":
    main()
