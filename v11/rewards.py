
import numpy as np


def horizontal_distance(position, goal):

    dx = goal[0] - position[0]
    dz = goal[2] - position[2]

    return float(np.hypot(dx, dz))


def angle_error(position, yaw, goal):

    dx = goal[0] - position[0]
    dz = goal[2] - position[2]

    target_yaw = np.degrees(
        np.arctan2(-dx, dz)
    )

    error = (
        target_yaw - yaw + 180
    ) % 360 - 180

    return abs(float(error))


def shaping_reward(
    previous_position,
    current_position,
    previous_yaw,
    current_yaw,
    goal,
    in_air,
    done,
    progress_coef=2.0,
    camera_coef=0.002,
    angle_tolerance=15.0
):

    # На последнем тике сохраняем
    # исходную терминальную награду
    if done:
        return 0.0, 0.0

    previous_distance = horizontal_distance(
        previous_position, goal
    )

    current_distance = horizontal_distance(
        current_position, goal
    )

    # Награда за приближение
    progress = progress_coef * (
        previous_distance - current_distance
    )

    # Если агент уже падает ниже платформы,
    # положительную награду не начисляем
    if current_position[1] < goal[1] - 0.5:

        progress = min(progress, 0.0)

    camera_penalty = 0.0

    # Штраф только за поворот камеры
    # во время нахождения в воздухе
    yaw_change = abs(
        (current_yaw - previous_yaw + 180)
        % 360 - 180
    )

    if (
        in_air
        and yaw_change > 0.01
        and current_distance > 0.5
    ):

        # Сравниваем направления камеры
        # относительно одной позиции,
        # чтобы не штрафовать за движение
        old_error = angle_error(
            current_position,
            previous_yaw,
            goal
        )

        new_error = angle_error(
            current_position,
            current_yaw,
            goal
        )

        old_excess = max(
            0.0, old_error - angle_tolerance
        )

        new_excess = max(
            0.0, new_error - angle_tolerance
        )

        camera_penalty = -camera_coef * max(
            0.0, new_excess - old_excess
        )

    return progress, camera_penalty
