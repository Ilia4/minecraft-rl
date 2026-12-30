import numpy as np


def world_to_local(x, z, yaw):

    angle = np.deg2rad(yaw)

    cos_yaw = np.cos(angle)
    sin_yaw = np.sin(angle)

    right = (
        -x * cos_yaw
        - z * sin_yaw
    )

    forward = (
        -x * sin_yaw
        + z * cos_yaw
    )

    return right, forward

def rotate_blocks(blocks, yaw):

    rotations = np.floor(
        (yaw + 45) / 90
    ).astype(np.int32)

    result = np.empty_like(blocks)

    for rotation in range(4):

        indices = np.flatnonzero(
            rotations % 4 == rotation
        )

        if len(indices) == 0:
            continue

        rotated = np.rot90(
            blocks[indices],
            k=-rotation,
            axes=(1, 3)
        )

        result[indices] = np.flip(
            rotated,
            axis=1
        )

    residual_yaw = (
        yaw - rotations * 90
    )

    return result, residual_yaw

def prepare_population_observation_v71(observation):

    player = observation["player"].copy()

    navigation = observation["navigation"].copy()

    blocks = observation["blocks"][:, :, :, :, 1]

    num_agents = len(player)

    # Восстанавливаем угол в градусах

    yaw = player[:, 6] * 180.0

    # Поворачиваем окружающие блоки

    blocks, residual_yaw = rotate_blocks(
        blocks,
        yaw
    )

    # Направление координатной сетки

    grid_yaw = yaw - residual_yaw

    # Преобразуем положение относительно старта

    player[:, 0], player[:, 2] = world_to_local(
        player[:, 0],
        player[:, 2],
        grid_yaw
    )

    # Преобразуем скорость

    player[:, 3], player[:, 5] = world_to_local(
        player[:, 3],
        player[:, 5],
        grid_yaw
    )

    # Вместо абсолютного угла используем остаточный

    player[:, 6] = residual_yaw / 45.0

    # Преобразуем направление до финиша

    navigation[:, 0], navigation[:, 2] = world_to_local(
        navigation[:, 0],
        navigation[:, 2],
        grid_yaw
    )

    # Превращаем кубы блоков в одномерные массивы

    blocks = blocks.reshape(
        num_agents,
        -1
    )

    # Объединяем все данные

    return np.concatenate(
        (
            player,
            blocks,
            navigation
        ),
        axis=1
    ).astype(np.float32)