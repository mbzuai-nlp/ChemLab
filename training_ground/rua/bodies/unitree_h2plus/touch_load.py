"""HOST2_H2PLUS_TOUCH_LOAD=1 (default 0; only this body): what the world does to the standing robot (HOST2_ROBOT_GIVES), added up from its contacts.

What was wrong.  The load was the weight less what the pelvis hold gives, read as PhysX' incoming joint force.  That number is false on this body: with nothing touched it left 70 to 217 N, mostly upward, by how the arms
stand, and each shoulder's 23 to 46 N (above.py); the legs carry just their weight, so it is not the floor.  Pulls at a door ended after 3 deg at "the robot's own limit".
What it does.  Every contact of a link with anything that is not the robot, straight and by friction, from the simulator's full contact report; the feet are left out: the floor is no push.  Nothing touched: 0 N.  A vial
of 2.08 N in the hand: 2.25 N down.  Friction comes only through the subscription (get_full_contact_report gives its list empty), and two actors may have several headers: each header's own forces are taken once."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_H2PLUS_TOUCH_LOAD"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def total(rows, p, turn, to_base):
    """(F, M about p), axes of the base.  rows: [(force on the robot, where)], world axes; turn: world -> base; to_base: a point's coordinates there"""
    F, M = np.zeros(3), np.zeros(3)
    for f, at in rows:
        f = turn @ f
        F, M = F + f, M + np.cross(to_base(at) - p, f)
    return F, M


def rows(heads, data, anchors, path, own, feet, dt) -> list:
    """[(force, where)] of one contact report on the robot's links but the feet.  path(id) -> prim path, own(path): it is the robot's; an impulse acts on the first actor of its header"""
    v3, out = lambda v: np.array([v[0], v[1], v[2]], float), []
    for h in heads:
        a, b = path(h.actor0), path(h.actor1)
        i, j = own(a), own(b)
        if i == j or (a if i else b).rsplit("/", 1)[-1] in feet:
            continue
        s = (1.0 if i else -1.0) / dt
        for v, o, n in ((data, h.contact_data_offset, h.num_contact_data), (anchors, h.friction_anchors_offset, h.num_friction_anchors_data)):
            out += [(s * v3(v[k].impulse), v3(v[k].position)) for k in range(o, min(o + n, len(v)))]
    return out


class Reader:
    """Listens to the full contact report of every physics step; the last step's rows are here."""

    def __init__(self, ses):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools as T
        wc, feet, self.last, self.error = ses.wc, frozenset(ses.feet), [], None

        def hear(heads, data, anchors):
            try:
                self.last = rows(heads, data, anchors, lambda a: wc._path(T, a), wc._own, feet, wc.dt)
            except Exception as e:  # noqa: BLE001 - a listener that throws would end the simulator's step
                self.last, self.error = [], repr(e)[:200]
        self.sub = get_physx_simulation_interface().subscribe_full_contact_report_events(hear)


def of(ses, p, turn):
    """The load of this session's last physics step; the first call begins to listen and has none yet."""
    r = getattr(ses, "_touch_reader", None)
    if r is None:
        r = ses._touch_reader = Reader(ses)
    if r.error and not getattr(r, "told", False):
        r.told = True
        print(f"[h2plus] touch load: the contact report could not be read, the robot's own limit is not watched: {r.error}", flush=True)
    return total(r.last, p, turn, ses._to_base)
