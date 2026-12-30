import torch
from torch import nn


class ParkourNetV7(nn.Module):

    def __init__(self):
        super().__init__()

        # Обработка окружающих блоков
        self.conv1 = nn.Conv3d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv3d(8, 16, 3, padding=1)

        self.pool = nn.MaxPool3d(2)
        self.flatten = nn.Flatten()

        # Общая часть нейросети
        self.fc1 = nn.Linear(1223, 128)
        self.fc2 = nn.Linear(128, 64)

        # Выбор действий
        self.actor = nn.Linear(64, 15)

        # Оценка состояния
        self.critic = nn.Linear(64, 1)

    def forward(self, x):

        player = x[:, :18]

        blocks = x[:, 18:865].reshape(
            -1, 1, 11, 7, 11
        )

        navigation = x[:, 865:870]

        blocks = torch.relu(self.conv1(blocks))
        blocks = torch.relu(self.conv2(blocks))

        blocks = self.pool(blocks)
        blocks = self.flatten(blocks)

        x = torch.cat(
            (blocks, player, navigation),
            dim=1
        )

        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))

        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)

        return logits, value