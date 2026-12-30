
from v9.train import task_step_outcome as original_outcome


def local_fall_height(task, goal, margin=2.0):

    start_y = float(task.start[1])
    target_y = float(goal[1])

    return min(start_y, target_y) - margin


def task_step_outcome(task, info, ticks, args, goal):

    done, event, reward = original_outcome(
        task,
        info,
        ticks,
        args
    )

    if done:
        return done, event, reward

    fall_y = local_fall_height(
        task,
        goal,
        margin=2.0
    )

    current_y = float(
        info["world_position"][1]
    )

    if current_y < fall_y:

        return True, "fall", args.tick + args.fall

    return False, None, reward
