import copy
from pathlib import Path

import torch

from liquidcompanion.learning import Learner, defaults, example, fit
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.networks import load_network

MODEL = Path(__file__).resolve().parents[1] / "models/ltc-social-v03.pt"


def samples():
    brain = Brain(MODEL)
    rows = []
    for i in range(72):
        y = brain.step([0.2, 0.1, 0.55, 0, 0, 0.3, 0.4], 1.0, [0.1, 0.6, 0, 0.4, 0.5, 0.5])
        rows.append(example("positive", brain.hidden[0].tolist(), y))
    return rows


def test_feedback_types_neutral_ignore_and_correction():
    h = [0.2] * 32
    y = [0.5] * 8
    for kind in ("active", "positive", "negative", "refused"):
        row = example(kind, h, y)
        assert row[3] > 0 and row[2][4] == 1
    ignored = example("ignored", h, y)
    assert ignored[2] == [0] * 8 and ignored[3] == 0
    assert example("corrected", h, y, "Sleep")[2][:5] == [1] * 5


def test_isolated_update_gate_restore_and_corrupt_rollback(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    learner = Learner(store, MODEL)
    learner.enabled = True
    rows = samples()
    for kind in ("positive", "ignored", "negative", "refused", "active", "corrected"):
        learner.record(kind, rows[0][0], rows[0][1], "Sleep")
    assert len(learner.samples()) == 6
    learner.options["replay_capacity"] = 4
    learner.record("ignored", rows[0][0], rows[0][1])
    assert len(learner.samples()) == 4
    origin = learner.family
    proposal = learner.prepare(origin, rows)
    assert proposal[2]["accepted"], proposal[2]
    assert learner.active() == origin
    learner.enabled = False
    assert learner.activate(proposal) is None
    learner.enabled = True
    candidate = learner.activate(proposal)
    assert candidate.identity != origin and learner.active() == candidate.identity
    assert learner.activate(proposal) is None  # stale parent
    current = load_network(MODEL)
    assert torch.equal(candidate.network.cell.cm, current.cell.cm)
    assert not torch.equal(candidate.network.readout.weight, current.readout.weight)
    assert learner.checkout().identity == candidate.identity
    learner.path(candidate.identity).write_bytes(b"simulated interrupted storage")
    assert learner.checkout().identity == origin and learner.active() == origin
    store.close()


def test_forgetting_gate_rejects_and_keeps_current():
    net = load_network(MODEL)
    initial = copy.deepcopy(net.state_dict())
    # Simulate damage to the candidate's inherited core, compare with clean reference.
    damaged = copy.deepcopy(net)
    with torch.no_grad():
        damaged.cell.vleak.fill_(50)
    next_net, metrics = fit(damaged, net, samples(), defaults())
    assert next_net is None and not metrics["accepted"]
    assert metrics["retention_after"] > metrics["retention_base"] + 0.012
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in initial.items())
