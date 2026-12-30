import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path

from .config import Config
from .model import QNetwork
from .replay_buffer import ReplayBuffer
from .actions import ACTION_NAMES


class DQNAgent:

    def __init__(self, config=None, device=None):

        self.config = config or Config()

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        torch.manual_seed(self.config.seed)

        self.rng = np.random.default_rng(
            self.config.seed
        )

        # Основная нейросеть
        self.online = QNetwork(
            self.config.observation_size,
            self.config.num_actions,
            self.config.hidden_size
        ).to(self.device)

        # Целевая нейросеть
        self.target = QNetwork(
            self.config.observation_size,
            self.config.num_actions,
            self.config.hidden_size
        ).to(self.device)

        self.target.load_state_dict(
            self.online.state_dict()
        )

        self.target.eval()
        self.target.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            lr=self.config.learning_rate
        )

        self.buffer = ReplayBuffer(
            capacity=self.config.buffer_size,
            observation_size=self.config.observation_size,
            seed=self.config.seed
        )

        self.total_steps = 0
        self.gradient_steps = 0

        # Диагностика
        self.last_diagnostics = {}

    @property
    def epsilon(self):

        progress = min(
            self.total_steps /
            self.config.epsilon_decay_steps,
            1.0
        )

        return (
            self.config.epsilon_start
            + progress * (
                self.config.epsilon_end
                - self.config.epsilon_start
            )
        )

    @torch.no_grad()
    def select_actions(self, observations, explore=True):

        states = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device
        )

        q_values = self.online(states)

        actions = (
            q_values.argmax(dim=1)
            .cpu()
            .numpy()
        )

        if explore:

            random_mask = (
                self.rng.random(len(actions))
                < self.epsilon
            )

            random_actions = self.rng.integers(
                0,
                self.config.num_actions,
                size=len(actions)
            )

            actions[random_mask] = (
                random_actions[random_mask]
            )

        return actions

    def remember(
        self,
        states,
        actions,
        rewards,
        next_states,
        dones
    ):

        self.buffer.add_batch(
            states,
            actions,
            rewards,
            next_states,
            dones
        )

        self.total_steps += len(states)

    @torch.no_grad()
    def q_diagnostics(self, observations):

        states = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device
        )

        q_values = self.online(states)

        if not torch.isfinite(q_values).all():
            raise RuntimeError("Non-finite Q-values")

        greedy_actions = q_values.argmax(dim=1)

        action_means = (
            q_values.mean(dim=0)
            .cpu()
            .numpy()
        )

        action_counts = torch.bincount(
            greedy_actions,
            minlength=self.config.num_actions
        ).cpu().numpy()

        action_percentages = (
            action_counts / len(states) * 100.0
        )

        idle_index = ACTION_NAMES.index("idle")

        idle_q = q_values[:, idle_index]

        non_idle_indices = [
            i for i in range(self.config.num_actions)
            if i != idle_index
        ]

        best_non_idle_q = (
            q_values[:, non_idle_indices]
            .max(dim=1)
            .values
        )

        top_values = q_values.topk(
            2, dim=1
        ).values

        q_gap = (
            top_values[:, 0]
            - top_values[:, 1]
        )

        result = {
            "mean_q": float(
                q_values.mean().item()
            ),

            "min_q": float(
                q_values.min().item()
            ),

            "max_q": float(
                q_values.max().item()
            ),

            "std_q": float(
                q_values.std(
                    unbiased=False
                ).item()
            ),

            "q_idle": float(
                idle_q.mean().item()
            ),

            "q_best_non_idle": float(
                best_non_idle_q.mean().item()
            ),

            "idle_advantage": float(
                (idle_q - best_non_idle_q)
                .mean().item()
            ),

            "mean_q_gap": float(
                q_gap.mean().item()
            ),

            "greedy_idle_pct": float(
                action_percentages[idle_index]
            ),

            "q_per_action": {
                name: float(action_means[i])
                for i, name in enumerate(ACTION_NAMES)
            },

            "greedy_action_pct": {
                name: float(action_percentages[i])
                for i, name in enumerate(ACTION_NAMES)
            }
        }

        return result

    def train_step(self):

        required = max(
            self.config.learning_starts,
            self.config.batch_size
        )

        if len(self.buffer) < required:
            return None

        (
            states,
            actions,
            rewards,
            next_states,
            dones
        ) = self.buffer.sample(
            self.config.batch_size,
            self.device
        )

        # Q(s, a) — текущая оценка действия
        q_values = self.online(states)

        current_q = q_values.gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Double DQN
        with torch.no_grad():

            # Основная сеть выбирает действие
            next_actions = self.online(
                next_states
            ).argmax(
                dim=1, keepdim=True
            )

            # Целевая сеть оценивает действие
            next_q = self.target(
                next_states
            ).gather(
                1, next_actions
            ).squeeze(1)

            target_q = (
                rewards
                + self.config.gamma
                * (1.0 - dones)
                * next_q
            )

        # Huber Loss
        loss = F.smooth_l1_loss(
            current_q,
            target_q
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite DQN loss")

        self.optimizer.zero_grad()

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.online.parameters(),
            self.config.gradient_clip
        )

        self.optimizer.step()

        self.gradient_steps += 1

        # Обновление целевой сети
        if (
            self.gradient_steps
            % self.config.target_update_every == 0
        ):
            self.target.load_state_dict(
                self.online.state_dict()
            )

        # Дополнительная диагностика
        if (
            self.total_steps
            % self.config.diagnostics_every == 0
        ):

            with torch.no_grad():

                td_error = (
                    target_q - current_q.detach()
                ).abs()

                self.last_diagnostics = (
                    self.q_diagnostics(states)
                )

                self.last_diagnostics.update({
                    "steps": self.total_steps,

                    "td_error_mean": float(
                        td_error.mean().item()
                    ),

                    "td_error_max": float(
                        td_error.max().item()
                    ),

                    "td_error_std": float(
                        td_error.std(
                            unbiased=False
                        ).item()
                    ),

                    "batch_reward_mean": float(
                        rewards.mean().item()
                    ),

                    "batch_reward_min": float(
                        rewards.min().item()
                    ),

                    "batch_reward_max": float(
                        rewards.max().item()
                    ),

                    "batch_terminal_pct": float(
                        dones.float().mean().item()
                        * 100.0
                    )
                })

        return {
            "loss": float(loss.item()),

            "mean_q": float(
                current_q.detach().mean().item()
            ),

            "max_q": float(
                q_values.detach().max().item()
            ),

            "target_q": float(
                target_q.mean().item()
            ),

            "grad_norm": float(grad_norm.item()),

            "epsilon": self.epsilon,

            "buffer_size": len(self.buffer),

            "gradient_steps": self.gradient_steps,

            "diagnostics": self.last_diagnostics
        }

    def save(self, path):

        path = Path(path)
        path.parent.mkdir(
            parents=True, exist_ok=True
        )

        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
            "gradient_steps": self.gradient_steps
        }, path)

    def load(self, path):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.online.load_state_dict(
            checkpoint["online"]
        )

        self.target.load_state_dict(
            checkpoint["target"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.total_steps = checkpoint["total_steps"]

        self.gradient_steps = (
            checkpoint["gradient_steps"]
        )

        self.last_diagnostics = {}