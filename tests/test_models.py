import pytest
import torch
from ncps.torch import LTCCell

from liquidcompanion.behavior import ANCHORS, NAMES, choose
from liquidcompanion.networks import KINDS, Network, load_network
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.synthetic import CONTEXTS, dataset


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("width", [32, 64])
def test_backpropagation_and_variable_time(kind, width):
    torch.manual_seed(13)
    net = Network(kind, width)
    env, dt, target = dataset(11, 3, 4)
    prediction = net.rollout(env, dt)
    (prediction - target).square().mean().backward()
    for p in net.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
    assert net.readout.weight.grad.abs().max() > 0
    assert not torch.allclose(prediction, net.rollout(env, 2 * dt))


def test_trained_ltc_expressions_and_tau(model_path):
    net = load_network(model_path)
    assert isinstance(net.cell, LTCCell)
    brain = Brain(model_path)
    reached = set()
    taus = []
    for env in CONTEXTS:
        brain.reset()
        for _ in range(30):
            brain.step([*env[:3], *(env[3:] > .5), .5, .1], 1.)
        reached.add(brain.behavior)
        tau = brain.tau()
        assert tau.shape == brain.hidden.shape
        assert torch.isfinite(tau).all() and (tau > 0).all()
        taus.append(tau)
    assert reached == set(NAMES)
    assert not torch.allclose(taus[0], taus[-1])
    assert [choose(anchor) for anchor in ANCHORS] == list(NAMES)


def test_save_resume_reset_and_model_identity(tmp_path, model_path):
    brain = Brain(model_path)
    store = StateStore(tmp_path / "state.db")
    assert not store.restore(brain)
    env = [.3] * 7
    brain.step(env, .8)
    store.save(brain)
    store.close()
    store = StateStore(tmp_path / "state.db")
    other = Brain(model_path.with_name("ltc-32-29.pt"))
    assert not store.restore(other)
    continued = Brain(model_path)
    assert store.restore(continued)
    for dt in [1., .2, 4.8]:
        assert brain.step(env, dt) == continued.step(env, dt)
        assert torch.equal(brain.hidden, continued.hidden)
    brain.reset()
    assert torch.equal(brain.hidden, torch.zeros_like(brain.hidden)) and brain.tau() is None
    with store.db:
        store.db.execute("UPDATE checkpoint SET payload='[[], []]'")
    with pytest.raises(ValueError):
        store.restore(brain)
    assert torch.equal(brain.output, torch.full_like(brain.output, .5))
    store.clear()
    assert not store.restore(brain)
    store.close()


@pytest.mark.parametrize("delta", [0, -1, float("nan"), float("inf")])
def test_invalid_interval(model_path, delta):
    brain = Brain(model_path)
    with pytest.raises(ValueError):
        brain.step([0] * 7, delta)


def test_invalid_features(model_path):
    brain = Brain(model_path)
    for data in ([0], [float("nan")] * 7, [1.1] * 7):
        with pytest.raises(ValueError):
            brain.step(data, 1.)


@pytest.mark.parametrize("seed", [17, 29, 43])
@torch.inference_mode()
def test_learned_history_shock_and_recovery(model_path, seed):
    brain = Brain(model_path.with_name(f"ltc-32-{seed}.pt"))
    same = torch.full((1, 12), .5)
    histories = []
    for mode in (3, 4):
        brain.reset()
        for _ in range(12):
            brain.step([*CONTEXTS[mode], .5, .1], 1.)
        output, _ = brain.network(same, brain.hidden, torch.tensor([[.35]]))
        histories.append(choose(output[0].tolist()))
    assert histories[0] != histories[1]

    brain.reset()
    normal = [*CONTEXTS[0], .5, .1]
    for _ in range(24):
        brain.step(normal, 1.)
    baseline = brain.output.clone()
    for _ in range(8):
        brain.step([*CONTEXTS[2], .5, .1], 1.)
    shock = (brain.output - baseline).norm()
    for _ in range(32):
        brain.step(normal, 1.)
    assert shock > .1 and (brain.output - baseline).norm() < shock / 4
