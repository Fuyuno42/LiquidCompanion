"""Single-step CPU networks. The caller owns each stream's recurrent state."""

from pathlib import Path
from typing import BinaryIO

import torch
from torch import nn
from ncps.torch import LTCCell
from ncps.wirings import FullyConnected

from .features import INPUT_SIZE, STATES

KINDS = ("ltc", "gru", "fixed")


class Network(nn.Module):
    def __init__(self, kind="ltc", hidden_size=32, input_size=INPUT_SIZE, outputs=len(STATES)):
        super().__init__()
        self.outputs = outputs
        self.kind = kind
        self.hidden_size = hidden_size
        if kind == "ltc":
            self.cell = LTCCell(
                FullyConnected(hidden_size),
                input_size,
                input_mapping="identity",
                output_mapping="identity",
                ode_unfolds=3,
                implicit_param_constraints=True,
            )
        elif kind == "gru":
            # Conventional GRU with elapsed seconds as an extra covariate.
            self.cell = nn.GRUCell(input_size + 1, hidden_size)
        elif kind == "fixed":
            self.cell = nn.RNNCell(input_size, hidden_size)
        else:
            raise ValueError(f"Unknown network: {kind}")
        self.readout = nn.Linear(hidden_size, outputs)

    def forward(self, inputs, hidden, seconds):
        if self.kind == "ltc":
            _, hidden = self.cell(inputs, hidden, seconds)
        elif self.kind == "gru":
            hidden = self.cell(torch.cat((inputs, torch.log1p(seconds)), dim=-1), hidden)
        else:
            fraction = -torch.expm1(-seconds / 3.0)
            hidden = hidden.lerp(self.cell(inputs, hidden), fraction)
        return torch.sigmoid(self.readout(hidden)), hidden

    def initial(self, batch=1):
        return (
            self.readout.weight.new_zeros(batch, self.hidden_size),
            self.readout.weight.new_full((batch, self.outputs), 0.5),
        )

    def rollout(self, environment, intervals):
        hidden, previous = self.initial(len(environment))
        outputs = []
        for features, seconds in zip(environment.unbind(1), intervals.unbind(1)):
            previous, hidden = self(torch.cat((features, previous), -1), hidden, seconds)
            outputs.append(previous)
        return torch.stack(outputs, dim=1)

    def effective_tau(self, inputs, hidden):
        """Local frozen-conductance time constant (seconds) at the observed state."""
        if self.kind != "ltc":
            return None
        cell = self.cell

        def conductance(signal, mu, sigma, weights, mask):
            gate = torch.sigmoid((signal.unsqueeze(-1) - mu) * sigma)
            return (gate * cell.make_positive_fn(weights) * mask).sum(dim=1)

        sensory = conductance(
            inputs, cell.sensory_mu, cell.sensory_sigma, cell.sensory_w, cell.sensory_sparsity_mask
        )
        recurrent = conductance(hidden, cell.mu, cell.sigma, cell.w, cell.sparsity_mask)
        return cell.make_positive_fn(cell.cm) / (
            cell.make_positive_fn(cell.gleak) + sensory + recurrent
        )


def load_network(path: Path | BinaryIO) -> Network:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] not in (1, 2):
        raise ValueError("Unsupported model format")
    net = Network(
        saved["kind"],
        saved["hidden_size"],
        saved.get("input_size", INPUT_SIZE),
        saved.get("outputs", len(STATES)),
    )
    net.load_state_dict(saved["weights"])
    return net.eval()
