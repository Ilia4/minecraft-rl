
import torch
import torch.nn as nn


class QNetwork(nn.Module):

    def __init__(
        self,
        observation_size=978,
        num_actions=15,
        hidden_size=128
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, 64),
            nn.ReLU(),

            nn.Linear(64, num_actions)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = QNetwork().to(device)

    observations = torch.randn(
        50, 978, device=device
    )

    q_values = model(observations)

    actions = q_values.argmax(dim=1)

    print("Device:", device)
    print("Observations:", observations.shape)
    print("Q-values:", q_values.shape)
    print("Actions:", actions.shape)
    print("First agent Q-values:", q_values[0])
    print("Selected actions:", actions)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )
