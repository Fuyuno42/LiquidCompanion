"""Independent synthetic contexts; train the recurrent core and eight outputs end-to-end."""

from pathlib import Path
import torch
from liquidcompanion.networks import Network
from liquidcompanion.curriculum import social_data


def train(kind):
    torch.manual_seed(303)
    net = Network(kind, 32, 21, 8)
    opt = torch.optim.Adam(net.parameters(), lr=0.009)
    x, dt, y = social_data(303, 512)
    for _ in range(240):
        ids = torch.randint(len(x), (18,))
        loss = (net.rollout(x[ids], dt[ids]) - y[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    torch.save(
        dict(
            format=2, kind=kind, hidden_size=32, input_size=21, outputs=8, weights=net.state_dict()
        ),
        Path(f"models/{kind}-social-v03.pt"),
    )
    x, dt, y = social_data(904, 64)
    with torch.no_grad():
        print(kind, "test MSE", (net.rollout(x, dt) - y).square().mean().item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    for kind in ("ltc", "gru"):
        train(kind)
