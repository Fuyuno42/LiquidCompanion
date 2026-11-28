from pathlib import Path
from liquidcompanion.runtime import Brain
from liquidcompanion.social import Social
from social_trials import Defaults


def test_personality_activity_history_and_intervals():
    path = Path(__file__).resolve().parents[1] / "models/ltc-social-v03.pt"

    def score(outgoing, busy, dt):
        b = Brain(path)
        env = [0.1, busy, 1 - busy, 0, 0, 0.4, 0.5]
        for _ in range(12):
            y = b.step(env, dt, [busy, outgoing, 0, 0.4, 0.5, 0.5])
        before = y[4]
        return before, b.step([0.2] * 7, 1.0, [0.5] * 6)

    assert score(0.95, 0, 1.0)[0] > score(0.1, 0, 1.0)[0] + 0.10
    assert score(0.9, 0, 1.0)[0] > score(0.9, 1, 1.0)[0] + 0.1
    assert score(0.8, 0, 0.1)[1] != score(0.8, 0, 2.0)[1]
    assert score(0.9, 0, 1.0)[1] != score(0.9, 1, 1.0)[1]


def test_invitation_cooldown_and_refusal():
    s = Social(Defaults())
    assert s.decide([1] * 8, 0) and not s.decide([1] * 8, 3)
    s.respond(False)
    assert s.context([0] * 7, "idle", 1.0)[2] > 0.9
    s.dnd = True
    assert not s.decide([1] * 8, 1000)
