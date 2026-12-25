"""HOST2_ROBOT_GIVES=1 (default 0): a standing robot pushes and pulls no harder than it can stand.

What was wrong.  The arms' motors have their real limits in the simulator, but the base of a standing robot is held in place without any (basehold.py covers only a base that drives): the robot could lean on
a thing with more than its own weight on its wheels holds.  And the number in the text said something else: the contact force is the sum of the normal forces alone, a hand wedged between two walls has hundreds of
N there that friction holds and no motor gives.
What it does.  Read is what holds the robot in its place (each body has its own reading, below): all that the world does to it, friction too.  With the robot's weight at its centre of mass that gives the point of
the floor on which it stands.  A motion ends (reason "contact", as when something is met) when that point has come to the edge of the wheels or feet, or when the floor would have to hold more than they do, and it
grows; a motion that lets the load fall runs on.  A base that drives is not looked at.  At any other contact stop of an arm the text's number becomes what that arm itself pushes with, read at its shoulder.

The readings.  A held base whose root velocity is written before every physics step (G1-D): what the writing takes out in a step is what the world put in: of_writing().  A pelvis on a stiff hold (H2 Plus): the
hold's own joint force and the floor under the feet.
Pure here; each body gives its numbers (spec.STAND) and its reading (session._gives_load, _arm_push)."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_ROBOT_GIVES"
MEAN_S = 0.25                # the mean of so long: a touch or the swing of an arm is no push
RISE = 0.02                  # of the limit: so much more than when the motion began
TOUCH_N = 10.0               # looked at only while some link has that much on it
G = 9.81
UP = np.array([0.0, 0.0, 1.0])


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def edges(pts) -> list:
    """[(outward normal, its offset)] of the outline of the feet or wheels, points (x, y)."""
    P = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in pts})
    half = []
    for seq in (P, P[::-1]):
        h = []
        for p in seq:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        half.append(h[:-1])
    H, out = half[0] + half[1], []
    for a, b in zip(H, H[1:] + H[:1]):
        n = np.array([b[1] - a[1], a[0] - b[0]], float)
        n /= np.linalg.norm(n)
        out.append((n, float(n @ np.array(a))))
    return out


def load(F, M, at, com, weight_n, rim, floor) -> dict:
    """F (N), M (N m, about the point `at`): what the world does to the robot, its weight and the floor left out; com: its centre of mass; axes: x ahead, y left, z up from the floor.
    rim: edges(); floor: (N along x, N along y) that the wheels or feet hold.  -> {"share": 1 at the limit, "why": "tips" | "slides", "to": the way it goes, "n": the force, "f": F}"""
    F, M, at, com = (np.asarray(v, float) for v in (F, M, at, com))
    M0, fz = M + np.cross(at, F) + np.cross(com, -weight_n * UP), float(F[2]) - weight_n
    n = float(np.linalg.norm(F))
    if fz >= -1e-6:
        return {"share": 99.0, "why": "tips", "to": np.zeros(2), "n": n, "f": F}
    foot = np.array([-M0[1] / fz, M0[0] / fz])                        # the point of the floor that carries it
    tip, i = max((float(e_n @ (foot - com[:2])) / max(1e-3, e - float(e_n @ com[:2])), i) for i, (e_n, e) in enumerate(rim))
    slide = math.hypot(F[0] / floor[0], F[1] / floor[1])
    return {"share": tip, "why": "tips", "to": rim[i][0], "n": n, "f": F} if tip >= slide else {"share": slide, "why": "slides", "to": F[:2] / max(math.hypot(F[0], F[1]), 1e-9), "n": n, "f": F}


def of_writing(change, root, com, mass, inertia, dt):
    """(F, M about com): what the world did to a robot in the last physics step whose root velocity (linear, angular; world) is then written back by `change`.  mass, inertia: of the whole robot, about com."""
    dw = np.asarray(change[3:], float)
    dv = np.asarray(change[:3], float) + np.cross(dw, np.asarray(com, float) - np.asarray(root, float))
    return -mass * dv / dt, -np.asarray(inertia, float) @ dw / dt


def whole(m, com_pos, com_R, inertia):
    """(centre of mass, inertia about it) of all links together, world axes.  inertia: each link's own, in its com frame."""
    M = float(m.sum())
    c = (com_pos * m[:, None]).sum(0) / M
    r = com_pos - c
    own = np.einsum("nij,njk,nlk->il", com_R, inertia, com_R)
    return c, own + float((m * (r * r).sum(1)).sum()) * np.eye(3) - np.einsum("n,ni,nj->ij", m, r, r)


class Watch:
    """One motion: tick(load, or None in a step in which nothing touches) once a physics step -> the load at which the motion has to end, or None.
    a pressed hand chatters: a step without touch counts as no load in the mean, but it neither empties the window nor makes a motion that began over the limit look like one that grows."""

    def __init__(self, dt):
        self.n, self.h, self.s0 = max(1, int(round(MEAN_S / dt))), [], None

    def tick(self, q) -> dict | None:
        self.h.append(q)
        del self.h[:-self.n]
        if len(self.h) < self.n:
            return None
        on_ = [x for x in self.h if x is not None]
        touched = sum(x["share"] for x in on_) / max(1, len(on_))
        if self.s0 is None:                                         # it leaned on something when the motion began: only more than that counts
            self.s0 = touched if 2 * len(on_) >= self.n else 0.0
        share = touched * len(on_) / self.n
        if share < 1.0 or touched < self.s0 + RISE:
            return None
        return dict(max(on_, key=lambda x: x["share"]), share=share, n=sum(x["n"] for x in on_) / self.n, f=sum(np.asarray(x["f"], float) for x in on_) / self.n)


WAYS = (("forward", (1, 0)), ("back", (-1, 0)), ("to its left", (0, 1)), ("to its right", (0, -1)))


def fields(q) -> dict:
    """What the outcome carries of it (key robot_gives); along: which way the force acts on the robot (x ahead, y left, z up)."""
    f = np.asarray(q["f"], float)
    return {"n": round(q["n"], 1), "share": round(q["share"], 2), "why": q["why"], "to": max(WAYS, key=lambda w: float(np.dot(w[1], q["to"])))[0], "along": [round(float(v), 2) + 0.0 for v in f / max(float(np.linalg.norm(f)), 1e-9)]}


def who(by, on_) -> str:
    """What of the robot has the force on it: contact_by, contact_on of the outcome."""
    on_ = str(on_ or "body")
    return f"the robot's {on_.replace('_', ' ')}" if by not in ("left", "right") else f"{on_[5:]} in the {by} hand" if on_.startswith("held ") else f"the {by} hand"


def words(g, who, thing) -> str:
    """12-23 20:57: plainly which limit it was and in which direction."""
    return (f"this is the robot's own limit, not the thing's: with more than these {g['n']:.0f} N between {who} and {thing or 'something'} the robot itself would {'tip over' if g['why'] == 'tips' else 'slide'} {g['to']}"
            f" (the force acts on it along [{', '.join(f'{v:.2f}' for v in g['along'])}])")


def number(contact_n, arm_n, limit_n):
    """The force the text gives for an arm that met something: what the arm pushes with, never more than the contact's own number and not less than the level that ended the motion."""
    return contact_n if arm_n is None else min(float(contact_n), max(float(arm_n), float(limit_n)))
