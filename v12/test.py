
import numpy as np
import torch
import tempfile

from pathlib import Path

from .config import Config
from .agent import DQNAgent


def main():

    config = Config(
        buffer_size=10_000,
        learning_starts=1000,
        batch_size=256,
        target_update_every=100,
        epsilon_decay_steps=5000
    )

    agent = DQNAgent(config)

    print("Device:", agent.device)

    states = np.zeros(
        (50, 978), dtype=np.float32
    )

    next_states = states.copy()

    dones = np.ones(
        50, dtype=np.bool_
    )

    initial_weights = [
        p.detach().clone()
        for p in agent.online.parameters()
    ]

    print("Training started")

    for iteration in range(500):

        actions = agent.select_actions(states)

        rewards = np.where(
            actions == 4,
            1.0,
            -1.0
        ).astype(np.float32)

        agent.remember(
            states,
            actions,
            rewards,
            next_states,
            dones
        )

        stats = agent.train_step()

        if stats and iteration % 50 == 0:

            print(
                f"Iteration: {iteration:3d} | "
                f"Loss: {stats['loss']:.5f} | "
                f"Q: {stats['mean_q']:.3f} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Buffer: {len(agent.buffer)}"
            )

    # Проверяем изменение весов
    changed = any(
        not torch.equal(before, after)
        for before, after in zip(
            initial_weights,
            agent.online.parameters()
        )
    )

    assert changed, "Weights did not change"

    # Проверяем выбор правильного действия
    actions = agent.select_actions(
        states,
        explore=False
    )

    accuracy = np.mean(actions == 4)

    print("\nFinal actions:", actions)
    print("Accuracy:", accuracy * 100, "%")

    assert accuracy == 1.0

    # Проверяем сохранение и загрузку
    with tempfile.TemporaryDirectory() as tmp:

        path = Path(tmp) / "checkpoint.pt"

        agent.save(path)

        restored = DQNAgent(config)
        restored.load(path)

        restored_actions = restored.select_actions(
            states,
            explore=False
        )

        assert np.array_equal(
            actions, restored_actions
        )

        assert (
            restored.total_steps
            == agent.total_steps
        )

        assert (
            restored.gradient_steps
            == agent.gradient_steps
        )

    print("Weights update: PASS")
    print("Action learning: PASS")
    print("Checkpoint: PASS")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
