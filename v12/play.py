
import argparse
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from minecraft_rl import MinecraftPopulationEnv

from v9.vision import Geometry
from v9.tasks import load_tasks
from v9.train import task_goal_points

from .config import Config
from .evaluate import load_model, predict_q
from .actions import decode_actions, ACTION_NAMES
from .outcome import task_step_outcome


ROUTE = [
    "tower_4_5",
    "tower_5_6",
    "tower_6_7",
    "tower_7_finish"
]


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
        "--port",
        type=int,
        default=8765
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
        "--delay",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--verbose",
        action="store_true"
    )

    return parser.parse_args()


def play(model, tasks, args, device):

    task_index = 0
    task_ticks = 0
    total_ticks = 0

    completed = 0
    result = "timeout"

    reward_args = SimpleNamespace(
        goal=10.0,
        fall=-5.0,
        timeout=-10.0,
        tick=-0.1,
        progress=0.0
    )

    max_ticks = sum(
        task.max_ticks for task in tasks
    )

    with MinecraftPopulationEnv(
        num_agents=1,
        mode="custom",
        port=args.port,
        include_navigation=True,
        clock="fast",
        ticks=1,
        max_steps=max_ticks + 10,
        visualize=args.visualize
    ) as env:

        geometry = Geometry.capture(env)

        agent_id = env.agent_ids[0]

        task = tasks[task_index]

        # Spawn only once, at the beginning.
        obs, infos = env.respawn(
            None,
            {
                agent_id: task.start_dict
            }
        )

        print("\n=== ROUTE START ===")
        print("Agent:", agent_id)
        print("Start:", task.start_dict)
        print("Target:", task.id)
        print("Targets:", task.targets)

        # Give time to observe the agent.
        if args.visualize:
            time.sleep(2)

        while total_ticks < max_ticks:

            task = tasks[task_index]

            goals = task_goal_points(
                [task],
                infos
            )

            states = geometry.prepare(
                obs,
                infos,
                goals=goals
            )

            if states.shape != (1, 978):
                raise RuntimeError(
                    f"Invalid state shape: {states.shape}"
                )

            if not np.isfinite(states).all():
                raise RuntimeError(
                    "Non-finite observations"
                )

            q_values = predict_q(
                model,
                states,
                device
            )

            action_ids = q_values.argmax(axis=1)

            action_id = int(action_ids[0])

            commands = decode_actions(
                action_ids
            )

            (
                obs,
                _,
                terminated,
                truncated,
                infos
            ) = env.step(commands)

            total_ticks += 1
            task_ticks += 1

            info = infos[0]

            if args.verbose:

                position = np.round(
                    info["world_position"],
                    3
                ).tolist()

                yaw = float(info["yaw"])

                print(
                    f"Tick {total_ticks:3d} | "
                    f"Action: {ACTION_NAMES[action_id]:22s} | "
                    f"Position: {position} | "
                    f"Yaw: {yaw:.1f} | "
                    f"Q: {q_values[0, action_id]:.3f}"
                )

            if args.visualize and args.delay > 0:
                time.sleep(args.delay)

            done, event, _ = task_step_outcome(
                task,
                info,
                task_ticks,
                reward_args,
                goals[0]
            )

            if done and event == "success":

                completed += 1

                print(
                    f"\n[SUCCESS] {task.id} | "
                    f"Ticks: {task_ticks} | "
                    f"Time: {task_ticks / 20:.2f} s"
                )

                print(
                    "Landing position:",
                    info["world_position"]
                )

                print(
                    "Landing yaw:",
                    info["yaw"]
                )

                if completed == len(tasks):

                    result = "success"
                    break

                if terminated[0] or truncated[0]:

                    result = "environment_stopped"
                    break

                # Change only the target.
                # No teleportation.
                # No velocity reset.
                # No camera correction.

                task_index += 1
                task_ticks = 0

                print(
                    "\n[NEXT TARGET]",
                    tasks[task_index].id
                )

                continue

            if done:

                result = event

                print(
                    f"\n[FAILED] {task.id} | "
                    f"Reason: {event}"
                )

                break

            if terminated[0] or truncated[0]:

                result = (
                    info.get("reason")
                    or "environment_stopped"
                )

                break

        print("\n=== ROUTE RESULTS ===")

        print("Result:", result)
        print(
            "Completed:",
            f"{completed}/{len(tasks)}"
        )

        print("Total ticks:", total_ticks)

        print(
            "Game time:",
            f"{total_ticks / 20:.3f} s"
        )

        print(
            "Final position:",
            infos[0]["world_position"]
        )

        if args.visualize:
            time.sleep(3)


def main():

    args = arguments()

    config = Config()

    torch.set_num_threads(1)

    device = torch.device(args.device)

    all_tasks = load_tasks(
        Path(args.tasks)
    )

    tasks_by_id = {
        task.id: task
        for task in all_tasks
    }

    tasks = [
        tasks_by_id[task_id]
        for task_id in ROUTE
    ]

    model = load_model(
        args.checkpoint,
        config,
        device
    )

    print("Device:", device)
    print("Checkpoint:", args.checkpoint)
    print("Agents: 1")
    print("Training: disabled")
    print("Epsilon: 0.0")
    print("Continuous route: enabled")

    play(
        model,
        tasks,
        args,
        device
    )


if __name__ == "__main__":
    main()
