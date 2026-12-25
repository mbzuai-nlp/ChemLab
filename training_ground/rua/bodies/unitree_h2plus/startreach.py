"""Can this hand be at these places from there?  The H2 Plus's side of rua/host2/labtask/start_reach.py (HOST2_START_REACH=1).

The search is the first body's file (rua/bodies/unitree_g1d_dex3/startreach.py), loaded once more with this body's finder, joints and balance in place of its own, as nearstart.py does it;
written out here is what differs: the finder's root is the pelvis, the hand's shapes and grip points, and how the body is set down."""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import numpy as np

from rua.bodies.unitree_g1d_dex3 import startreach as OTHER

from . import around as MINE
from . import nearstart as NS
from . import spec as S
from .session import R_REF, Session, euler_H


def _shared():
    p = importlib.util.spec_from_file_location("rua.bodies.unitree_g1d_dex3._startreach_h2plus", OTHER.__file__)
    m = importlib.util.module_from_spec(p)
    p.loader.exec_module(m)
    m.MINE = types.SimpleNamespace(finder=lambda ses: MINE.finder(getattr(ses, "ses", ses)))
    m.NS, m.S = NS.N, NS.N.S
    return m


N = _shared()
any_way, along = N.any_way, N.along


class Hand(N.Hand):
    """One hand, its fingers at given angles, the feet at one place (label, R, p) (p: the pelvis' place over them, ses.root_p)."""

    AROUND = MINE

    def __init__(self, ses, side, root, fingers, of=(), held=False):
        ses = NS.View(ses)
        off = np.asarray(root[1], float) @ ses.root_R.T @ ses.pelvis_off(ses.h_cmd)            # the finder's root is the pelvis itself (nearstart.py postures)
        super().__init__(ses, side, (root[0], np.asarray(root[1], float), np.asarray(root[2], float) + off), fingers, of, held=held)


def fingers_now(ses, side) -> dict:
    return {n: float(ses.q[ses.idx[n]]) for n in ses.fing[side]}


def palm_of(ses, side):
    """(R, p) of the hand frame (what a move places, world) -> (R, p) of the palm link."""
    return lambda R, p: (R @ R_REF, p - R @ R_REF @ np.asarray(S.GRASP_POINT[side], float))


def tool_grips(ses, side, grips, R, p) -> list:
    out = {}
    for g in NS.at_tool(ses, [g for g in grips if g["hand"] == side], R, p):
        h = g["hands"][side]
        out.setdefault(g["id"], (g["tool"], h["fingers"], []))[2].append((h["R"], h["p"]))
    return list(out.values())


SHAPE, OPEN_M = "tripod", 0.070         # thumb, index and middle finger round a tool: as this hand took the pipette in lab 1 (12-23 by hand, 2 of 2; with "tip" the middle finger stood in the tool)
PINCHES = (("away",), ("in",))          # the palm away from the robot's middle (as by hand: the wide hand then stands over its neighbours in the stand), or towards it
LOWER_M = (0.053, 0.040, 0.0)           # so much above the held place that the facts name: this hand is 90 mm broad, 43 mm below its grip point would be in the stand
BACKS_M = (0.0, -0.07, -0.14, 0.04, 0.10)       # its feet may stand nearer than where a walk stops (v 0.24): by hand it poured and turned caps from v 0.02 to 0.10 (5 verbs of 6)


def pinches(ses, side, x, turns, palm="in") -> tuple:
    """(fingers, [(R, p)]): a level hand, palm to the side, open OPEN_M with the grip point at x (world), the fingers turned by each of `turns` (deg from straight ahead)."""
    from . import closing as C

    g, to, out = np.asarray(C.of_hand(C.grip_from_point(SHAPE), side), float), palm_of(ses, side), []
    for t in turns:
        R = ses.RA @ euler_H(float(t), 0.0, 90.0 if (side == "right") == (palm == "in") else -90.0)
        out.append(to(R, np.asarray(x, float) - R @ g))
    return Session.shape_goal(None, side, SHAPE, Session.s_of_opening(SHAPE, OPEN_M)), out


def step_in(ses, at, station) -> None:
    """The feet set down there (x, y, floor z, yaw) with every joint as it is: the last few centimetres of a placed walk, the hands already up in front."""
    import torch as t

    ses.base, ses.station = [float(at[0]), float(at[1]), float(at[3])], station
    q = ses.q.copy()
    ses.q_cmd[ses.hold_ids], ses.qd_cmd[:] = ses._hold_q(), 0.0
    q[ses.hold_ids] = ses.q_cmd[ses.hold_ids]
    ses.robot.write_joint_state_to_sim_index(position=t.tensor(q[None], dtype=t.float32), velocity=t.zeros(1, len(ses.names)))
    ses._tick()
    ses.foot0 = {s: ses._body_b(f"{s}_ankle_pitch_link")[1].copy() for s in ("left", "right")}


def places() -> dict:
    """Places found before, by step (as the first body's; none written yet for this one: every place is looked for)."""
    global _PLACES
    if _PLACES is None:
        f = Path(__file__).with_name("start_reach.json")
        _PLACES = json.loads(f.read_text())["places"] if f.exists() else {}
    return _PLACES


_PLACES = None
