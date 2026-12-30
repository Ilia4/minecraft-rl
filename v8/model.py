import torch
from torch import nn
from training.models.model_v71 import ParkourNetV71


class ParkourNetV8(ParkourNetV71):
    def __init__(self, slots=4):
        super().__init__()
        self.extra = slots * 27
        self.fc1 = nn.Linear(1223 + self.extra, 128)

    def forward(self, x):
        if x.shape[-1] != 870 + self.extra:
            raise ValueError("Wrong number of V8 features")
        grid = x[:,18:865].reshape(-1,1,11,7,11)
        encoded = self.flatten(self.pool(torch.relu(self.conv2(torch.relu(self.conv1(grid))))))
        hidden = torch.relu(self.fc1(torch.cat([encoded,x[:,:18],x[:,865:]],dim=1)))
        hidden = torch.relu(self.fc2(hidden))
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def transfer(path, device="cuda", slots=4):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights["fc1.weight"].shape[1] == 1223+27*slots:
        net=ParkourNetV8(slots)
        net.load_state_dict(weights)
        return net.to(device)
    old = ParkourNetV71()
    old.load_state_dict(weights)
    net = ParkourNetV8(slots)
    weights["fc1.weight"] = torch.nn.functional.pad(weights["fc1.weight"],(0,net.extra))
    net.load_state_dict(weights)
    x = torch.randn(50,870)
    with torch.no_grad():
        for a,b in zip(old(x),net(torch.cat([x,torch.randn(50,net.extra)],1))):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
    return net.to(device)
