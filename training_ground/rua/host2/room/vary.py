"""(setting HOST2_VARY, default 0 = the room as it is written): things a person could just as well have put a little elsewhere stand a little elsewhere.

Why: every simulator of a lab starts from the same room, and the helper sets every thing down at the middle of its place.  In run3 a verb was seen from 2.4 places of its thing in the robot's axes,
two tries of three from the commonest one, and at 245 of 355 verbs the robot always stood at the same spot.

  1  the start of each TRAINING try (labtask/varystart.py): what stands free on a pad or a shelf stands off the middle of its place and turned; the robot stands a little beside the place where the
     walk ends; the empty hands wait a little elsewhere.
  2  1, and the room of each training episode: the pads, racks and tool stands of a station stand elsewhere on their bench (spots.py asks shift()), and the task's own glassware is dealt anew among
     its start places (starts.py).

Never: an instrument, a door, a cabinet, an amount, a name, a judge.  Never nearer to a neighbour than today, unless today's room there is more than COMFORT_M; never out of the hand's reach.
Exams have the room as written; HOST2_VARY_EXAM=1 asks for a varied one there too.  The same key gives the same room and the same start.
Pure functions here (no simulator): the draws, the rule about neighbours, the packer's shift."""
from __future__ import annotations

import hashlib
import math
import os
import random

ENV, EXAM = "HOST2_VARY", "HOST2_VARY_EXAM"
COMFORT_M = 0.10                 # room round a thing beyond which it may stand nearer than today: an open hand's thumb or fingers and the palm's edge beside it
EPS_M = 0.001
OFF_M = 0.025                    # a thing off the middle of its place, at most; and at most half of what the place's own judge allows
TURN_DEG = 20.0                  # and turned about its own axis, to either side
U_M, BACK_M = 0.04, 0.04         # the robot beside the end of the walk, to either side, and further back (never nearer to the bench than a walk stops)
PROVEN_M = 0.015                 # the same, each way, where the standing place itself is a proven or a worked out one (stands.json, door_stands.json, start_reach.py)
HAND_X_M, HAND_Y_M = (0.15, 0.28), (0.21, 0.29)      # where the empty hands wait: the places the walk itself gives lie in it (bodies.py READY_XY_M: 0.15, 0.22 or 0.28 ahead, 0.25 aside)
HAND_Z_M = (1.02, 1.15)          # READY_Z_M: 1.15 down to 0.95
BENCH_M, THING_M = 0.05, 0.03    # 2: all of a station's things together along and across their bench; then each by itself
DRAWS = 16


def level() -> int:
    try:
        return max(0, int(float(os.environ.get(ENV) or 0)))
    except ValueError:
        return 0


def in_exams() -> bool:
    return (os.environ.get(EXAM) or "0").strip() not in ("", "0")


def rng(*key) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(str(k) for k in key).encode()).hexdigest()[:16], 16))


def episode_seed(run, slot, episode) -> int:
    """The seed of one episode of one simulator of a training: another room for each, the same again after a restart in the same episode."""
    return int(hashlib.sha256(f"{run}|{slot}|{episode}".encode()).hexdigest()[:7], 16)


def disc(rnd, r, least=0.3):
    """A point of a disc of radius r, not nearer to its middle than least * r."""
    a, d = rnd.uniform(0.0, 2.0 * math.pi), r * math.sqrt(rnd.uniform(least ** 2, 1.0))
    return d * math.cos(a), d * math.sin(a)


def allowed(new, today, comfort=COMFORT_M) -> bool:
    """new, today: {neighbour: room to it in m}.  No neighbour nearer than today, but where today's room is more than `comfort` it only has to stay that."""
    return all(g >= min(today.get(k, comfort), comfort) - EPS_M for k, g in new.items())


def off_middle(rnd, r, room, comfort=COMFORT_M, draws=DRAWS, today=None):
    """An offset (dx, dy) of at most r that the rule allows, (0, 0) when none of the draws does.  room(dx, dy) -> {neighbour: m} | None (nothing flat to stand on there).
    today: the room at its middle with every other thing at ITS middle (None: as room() has it now)."""
    today = room(0.0, 0.0) if today is None else today
    if today is None or r <= 0.0:
        return 0.0, 0.0
    for i in range(draws):
        dx, dy = disc(rnd, r * (1.0 if i < draws // 2 else 0.5))
        new = room(dx, dy)
        if new is not None and allowed(new, today, comfort):
            return dx, dy
    return 0.0, 0.0


# ------------------------------------------------------------------------------------------------ the packer (level 2)
MOVES = ("pad ", "tools ", "tray ", "holder_")      # things of a station a person sets out; an instrument's own stand, a clamp on its rod, a pan on a stirrer stay
STATE = {"seed": None, "places": {}, "entries": {}, "record": {}}      # of the room that stands: {place: (dx, dy)}, {build entry: (dx, dy)}, {station: what was done}


def begin(seed) -> None:
    """A room is opened: its seed (None: as written)."""
    STATE.update(seed=None if seed is None else int(seed), places={}, entries={}, record={})


def packs() -> bool:
    return level() >= 2 and STATE["seed"] is not None


def gap(a, b) -> float:
    """Free room between two upright rectangles ((lo xy), (hi xy)); 0: they touch or overlap."""
    return math.hypot(*[max(0.0, a[0][i] - b[1][i], b[0][i] - a[1][i]) for i in (0, 1)])


def shift(rnd, names, ok, room, along, across) -> dict:
    """{name: (dx, dy)}: the things of one station stand elsewhere on their bench: first all together along it (their places to each other, by which hands have worked there, stay), then each by itself.
    ok(name, d, at): it stands free, on the surface and in reach there, the others being at `at`; room(name, d, at) -> {neighbour: m}.  All of it 0 when today's arrangement does not pass itself."""
    at = {n: (0.0, 0.0) for n in names}
    if not names or not all(ok(n, at[n], at) for n in names):
        return at
    today = {n: room(n, at[n], at) for n in names}
    fits = lambda n, c: ok(n, c[n], c) and allowed(room(n, c[n], c), today[n])  # noqa: E731
    for i in range(DRAWS):
        k = 1.0 if i < DRAWS // 2 else 0.5
        a, b = k * rnd.uniform(-BENCH_M, BENCH_M), k * rnd.uniform(-0.4 * BENCH_M, 0.4 * BENCH_M)
        c = {n: (a * along[0] + b * across[0], a * along[1] + b * across[1]) for n in names}
        if all(fits(n, c) for n in names):
            at = c
            break
    for n in rnd.sample(sorted(names), len(names)):
        for i in range(DRAWS):
            e = disc(rnd, THING_M * (1.0 if i < DRAWS // 2 else 0.5))
            c = dict(at, **{n: (at[n][0] + e[0], at[n][1] + e[1])})
            if fits(n, c):
                at = c
                break
    return at


def place_shift(place) -> tuple:
    """How far a place of the task stands from where the room file has it, (dx, dy) in m; (0, 0) in the room as written."""
    return STATE["places"].get(str(place), (0.0, 0.0)) if packs() else (0.0, 0.0)


def as_written(entry, pos) -> tuple:
    """The place of a build entry without its shift."""
    d = STATE["entries"].get(entry) or STATE["entries"].get(str(entry).removesuffix("_cap")) or (0.0, 0.0)
    return (float(pos[0]) - d[0], float(pos[1]) - d[1], *pos[2:])


def poses_as_written(bodies, pose0):
    """The start poses (n, 7) of a stage's bodies (their paths), those that stand elsewhere by the seed taken back: the picture program keeps a room by its fixed things' places, and a room of its own
    for every episode would fill the card."""
    import numpy as np

    p = np.array(pose0, np.float64, copy=True)
    for e, d in STATE["entries"].items() if packs() else ():
        for i, b in enumerate(bodies):
            n = b.rsplit("/", 1)[-1]
            if n == e or n.endswith(f"_{e}"):
                p[i, :2] -= d
    return p
