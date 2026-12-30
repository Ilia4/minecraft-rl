import numpy as np


def distance_to_goal(position, goal):
    """
    Расстояние до цели в трёхмерном пространстве.
    """

    position = np.asarray(
        position,
        dtype=np.float64
    )

    goal = np.asarray(
        goal,
        dtype=np.float64
    )

    return float(
        np.linalg.norm(goal - position)
    )


def potential(position, goal, coef=1.0):
    """
    Потенциал состояния:

    Phi(s) = -coef * distance
    """

    distance = distance_to_goal(
        position,
        goal
    )

    return -coef * distance


def shaping_reward(
    previous_position,
    current_position,
    goal,
    done,
    gamma=0.995,
    potential_coef=1.0
):
    """
    Potential-based Reward Shaping:

    F(s, s') = gamma * Phi(s') - Phi(s)
    """

    previous_potential = potential(
        previous_position,
        goal,
        coef=potential_coef
    )

    # Потенциал терминального состояния
    # обязательно равен нулю
    if done:

        current_potential = 0.0

    else:

        current_potential = potential(
            current_position,
            goal,
            coef=potential_coef
        )

    reward = (
        gamma * current_potential
        - previous_potential
    )

    return float(reward)