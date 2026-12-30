import numpy as np

from .rewards import (
    distance_to_goal,
    potential,
    shaping_reward
)


def main():

    gamma = 0.995

    goal = (0.0, 0.0, 0.0)

    start = (3.0, 0.0, 0.0)

    print("=== REWARD TEST ===")

    cases = [
        ("Approach", (2.0, 0.0, 0.0), False),
        ("Idle", (3.0, 0.0, 0.0), False),
        ("Move away", (4.0, 0.0, 0.0), False),
        ("Success", goal, True),
        ("Fall", (3.0, -3.0, 0.0), True)
    ]

    for name, position, done in cases:

        reward = shaping_reward(
            previous_position=start,
            current_position=position,
            goal=goal,
            done=done,
            gamma=gamma,
            potential_coef=1.0
        )

        print(f"{name:15s}: {reward:+.6f}")

    # Проверка трёхмерного расстояния
    assert np.isclose(
        distance_to_goal(
            (3, 4, 0),
            goal
        ),
        5.0
    )

    print("\n=== CYCLE TEST ===")

    # Агент приблизился, а затем вернулся
    # на исходную позицию

    middle = (2.0, 0.0, 0.0)

    r1 = shaping_reward(
        start,
        middle,
        goal,
        False,
        gamma
    )

    r2 = shaping_reward(
        middle,
        start,
        goal,
        False,
        gamma
    )

    cycle_reward = r1 + gamma * r2

    expected_cycle = (
        gamma ** 2 * potential(start, goal)
        - potential(start, goal)
    )

    print(f"Step 1: {r1:+.6f}")
    print(f"Step 2: {r2:+.6f}")
    print(f"Discounted sum: {cycle_reward:+.6f}")
    print(f"Expected: {expected_cycle:+.6f}")

    assert np.isclose(
        cycle_reward,
        expected_cycle
    )

    print("\n=== EPISODE TEST ===")

    # Разные траектории из одной точки.
    # Суммарная дисконтированная shaping-награда
    # должна быть одинаковой.

    paths = [
        [
            start,
            (2, 0, 0),
            (1, 0, 0),
            goal
        ],
        [
            start,
            (4, 0, 0),
            (2, 0, 0),
            (3, 0, 0),
            (1, 0, 0),
            goal
        ],
        [
            start,
            start,
            start,
            (3, -3, 0)
        ]
    ]

    expected = -potential(start, goal)

    for path_index, path in enumerate(paths):

        total = 0.0

        for i in range(len(path) - 1):

            done = i == len(path) - 2

            reward = shaping_reward(
                previous_position=path[i],
                current_position=path[i + 1],
                goal=goal,
                done=done,
                gamma=gamma
            )

            total += gamma ** i * reward

        print(
            f"Path {path_index + 1}: "
            f"{total:.6f}"
        )

        assert np.isclose(
            total,
            expected
        )

    print("\nALL REWARD TESTS PASSED")


if __name__ == "__main__":
    main()