
import numpy as np
import torch


class ReplayBuffer:

    def __init__(
        self,
        capacity=200_000,
        observation_size=978,
        seed=42
    ):
        self.capacity = capacity
        self.position = 0
        self.size = 0

        self.rng = np.random.default_rng(seed)

        self.states = np.zeros(
            (capacity, observation_size),
            dtype=np.float16
        )

        self.next_states = np.zeros(
            (capacity, observation_size),
            dtype=np.float16
        )

        self.actions = np.zeros(
            capacity, dtype=np.int64
        )

        self.rewards = np.zeros(
            capacity, dtype=np.float32
        )

        self.dones = np.zeros(
            capacity, dtype=np.bool_
        )

    def add_batch(
        self,
        states,
        actions,
        rewards,
        next_states,
        dones
    ):
        count = len(states)

        if count > self.capacity:
            raise ValueError("Batch exceeds capacity")

        indices = (
            np.arange(count) + self.position
        ) % self.capacity

        self.states[indices] = states
        self.actions[indices] = actions
        self.rewards[indices] = rewards
        self.next_states[indices] = next_states
        self.dones[indices] = dones

        self.position = (
            self.position + count
        ) % self.capacity

        self.size = min(
            self.size + count,
            self.capacity
        )

    def sample(self, batch_size, device="cpu"):

        if self.size < batch_size:
            raise ValueError("Not enough transitions")

        indices = self.rng.integers(
            0, self.size, size=batch_size
        )

        states = torch.as_tensor(
            self.states[indices],
            dtype=torch.float32,
            device=device
        )

        actions = torch.as_tensor(
            self.actions[indices],
            dtype=torch.long,
            device=device
        )

        rewards = torch.as_tensor(
            self.rewards[indices],
            dtype=torch.float32,
            device=device
        )

        next_states = torch.as_tensor(
            self.next_states[indices],
            dtype=torch.float32,
            device=device
        )

        dones = torch.as_tensor(
            self.dones[indices],
            dtype=torch.float32,
            device=device
        )

        return (
            states,
            actions,
            rewards,
            next_states,
            dones
        )

    def __len__(self):
        return self.size

    def memory_mb(self):
        arrays = [
            self.states,
            self.next_states,
            self.actions,
            self.rewards,
            self.dones
        ]

        return sum(
            a.nbytes for a in arrays
        ) / (1024 ** 2)


if __name__ == "__main__":

    buffer = ReplayBuffer(capacity=1000)

    for _ in range(25):

        states = np.random.randn(50, 978)
        next_states = np.random.randn(50, 978)

        actions = np.random.randint(0, 15, 50)
        rewards = np.random.randn(50)
        dones = np.random.rand(50) < 0.1

        buffer.add_batch(
            states,
            actions,
            rewards,
            next_states,
            dones
        )

    print("Buffer size:", len(buffer))
    print("Write position:", buffer.position)
    print("Memory MiB:", buffer.memory_mb())

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    batch = buffer.sample(256, device)

    for name, tensor in zip(
        ["states", "actions", "rewards",
         "next_states", "dones"],
        batch
    ):
        print(
            name,
            tensor.shape,
            tensor.dtype,
            tensor.device
        )

    assert len(buffer) == 1000
    assert buffer.position == 250
    assert batch[0].shape == (256, 978)

    print("TEST PASSED")
