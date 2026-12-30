
import numpy as np


ACTION_NAMES = [
    "idle",
    "forward",
    "forward_sprint",
    "forward_jump",
    "forward_sprint_jump",
    "backward",
    "strafe_left",
    "strafe_right",
    "forward_left",
    "forward_right",
    "yaw_left_10",
    "yaw_right_10",
    "yaw_left_30",
    "yaw_right_30",
    "jump",
]


ACTION_TABLE = np.zeros((15, 12), dtype=np.int64)

ACTION_TABLE[1, 0] = 1

ACTION_TABLE[2, [0, 5]] = 1

ACTION_TABLE[3, [0, 4]] = 1

ACTION_TABLE[4, [0, 4, 5]] = 1

ACTION_TABLE[5, 1] = 1

ACTION_TABLE[6, 2] = 1

ACTION_TABLE[7, 3] = 1

ACTION_TABLE[8, [0, 2]] = 1

ACTION_TABLE[9, [0, 3]] = 1

ACTION_TABLE[10, 9] = 2

ACTION_TABLE[11, 9] = 3

ACTION_TABLE[12, 9] = 1

ACTION_TABLE[13, 9] = 4

ACTION_TABLE[14, 4] = 1


def decode_actions(action_ids):
    action_ids = np.asarray(
        action_ids, dtype=np.int64
    )

    if np.any(action_ids < 0):
        raise ValueError("Negative action ID")

    if np.any(action_ids >= len(ACTION_TABLE)):
        raise ValueError("Invalid action ID")

    return ACTION_TABLE[action_ids].copy()


if __name__ == "__main__":

    for i, name in enumerate(ACTION_NAMES):
        print(i, name, decode_actions(i))

    ids = np.random.randint(0, 15, size=50)

    actions = decode_actions(ids)

    print("Action IDs:", ids.shape)
    print("Decoded actions:", actions.shape)

    assert actions.shape == (50, 12)

    print("TEST PASSED")
