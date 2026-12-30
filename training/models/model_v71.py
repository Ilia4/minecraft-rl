from torch import nn

from training.models.model_v7 import ParkourNetV7


class ParkourNetV71(ParkourNetV7):

    def __init__(self):

        super().__init__()

        self.actor = nn.Linear(64, 19)