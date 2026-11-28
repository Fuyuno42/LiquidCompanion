"""Simulate independent days and report observable invitation rates."""
import csv
from pathlib import Path
import numpy as np
from liquidcompanion.runtime import Brain
from liquidcompanion.social import Social


class Defaults:
    def get(self, _, default):
        return default


def run(seed, outgoing):
    rng = np.random.default_rng(seed)
    brain = Brain(Path("models/ltc-social-v03.pt"))
    social = Social(Defaults())
    social.outgoing = outgoing
    invitations = busy_invites = switches = 0
    last = None
    for i in range(360):
        busy = (i//30)%2 == 0
        env = [rng.uniform(0,.2), .8 if busy else .01, 0. if busy else .8,0,0,.4,.6]
        c = social.context(env, "work" if busy else "idle", 5.)
        y = brain.step(env,5.,c)
        if social.decide(y,5*i):
            invitations += 1
            busy_invites += int(busy)
            social.respond(not busy)
        if last is not None and last != brain.behavior:
            switches += 1
        last = brain.behavior
    return seed, outgoing, invitations, busy_invites, switches


if __name__ == "__main__":
    rows = [run(s,o) for s in (701,702,703) for o in (.15,.55,.95)]
    with open("reports/v03-social.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","outgoing","invitations_per_half_hour","busy_invitations","behavior_switches"])
        w.writerows(rows)
    print(rows)
