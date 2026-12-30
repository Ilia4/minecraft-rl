from dataclasses import dataclass


@dataclass
class Config:
    # Minecraft
    port: int = 8765
    num_agents: int = 50
    max_steps: int = 200
    action_ticks: int = 1

    # Neural network
    observation_size: int = 978
    num_actions: int = 15
    hidden_size: int = 128

    # Double DQN
    learning_rate: float = 0.00005
    gamma: float = 0.995
    batch_size: int = 256

    # Replay Buffer
    buffer_size: int = 500_000
    learning_starts: int = 10_000

    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 1_000_000

    # Training
    train_every: int = 4
    target_update_every: int = 1000
    gradient_clip: float = 10.0
    total_steps: int = 5_000_000

    # Reward system
    reward_goal: float = 10.0
    reward_fall: float = -5.0
    reward_timeout: float = -10.0
    reward_tick: float = -0.1

    # Potential-based reward shaping
    potential_coef: float = 1.0
    use_potential_shaping: bool = True

    # Diagnostics
    diagnostics_every: int = 10_000

    # Checkpoints
    save_every: int = 100_000
    output_dir: str = "runs/v12/test01"

    # Evaluation
    eval_every: int = 100_000
    eval_episodes: int = 200
    eval_seed: int = 7001

    seed: int = 42

    def __post_init__(self):

        if self.batch_size <= 0:
            raise ValueError("Invalid batch_size")

        if self.buffer_size < max(
            self.batch_size,
            self.learning_starts
        ):
            raise ValueError(
                "Replay buffer is too small"
            )

        if not 0 < self.gamma <= 1:
            raise ValueError("Invalid gamma")

        if self.potential_coef < 0:
            raise ValueError("Invalid potential_coef")

        if self.diagnostics_every <= 0:
            raise ValueError("Invalid diagnostics_every")