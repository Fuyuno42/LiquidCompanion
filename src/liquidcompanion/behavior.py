"""Interpret the five learned outputs using fixed, inspectable expression anchors."""

NAMES = ("Idle", "Observe", "Curious", "Happy", "Sleep", "Seek Interaction")
ANCHORS = (
    (.40, .30, .49, .51, .28),
    (.90, .32, .64, .52, .15),
    (.82, .93, .76, .61, .43),
    (.78, .68, .86, .94, .83),
    (.09, .11, .12, .42, .12),
    (.47, .50, .58, .54, .92),
)


def choose(values) -> str:
    if len(values) != 5:
        raise ValueError("Expected five behavioral outputs")
    distances = [sum((v - a) ** 2 for v, a in zip(values, anchor)) for anchor in ANCHORS]
    return NAMES[distances.index(min(distances))]
