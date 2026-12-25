"""(HOST2_KNOB_HOLDS=1 with HOST2_H2PLUS_KNOB_HOLDS=1, default 0): what thumb and fingers of this hand end on when it closes round a round part that stands out of a fixed thing (a regulator's
adjusting knob).  The first body's question (rua/bodies/unitree_g1d_dex3/closes.py), asked of this body's own picture of the room; the wording is rua/skills/regulator/holds.py's.

Written out here is what differs: five digits; and how this hand closes (session._drive_fingers, HOST2_CLOSE_AT_TOUCH): a digit waits where it first touches until EVERY other one has met something or is
at its end, so each digit is told by its own first touch.  A finger that does not move in a shape (pinch: the middle, ring and little finger stay straight) is told by what it stands in.
Only the hand's own links; no arm, nothing moves.  OFFLINE ONLY so far: not held against this hand's contacts in the simulator."""
from __future__ import annotations

import numpy as np

from rua.bodies._twohand.around import Finder

from . import around as AW
from . import spec as S
from .session import R_REF, Session

DEEP_M, SLIDE_M, STEPS = 0.001, 0.006, 41                      # the first body's (closes.py): a digit has met the part, a fixed face; angles looked at


def _tree(f, side, Rp, palm_at, axis) -> tuple:
    """The hand on a joint along the part's axis, in the world's frame: (tree, links)."""
    palm, I, O, old = S.PALM_LINK.format(side=side), np.eye(3), np.zeros(3), f.b["tree"]["kids"]
    kids, links, todo = {}, [palm], [palm]
    while todo:
        n = todo.pop()
        kids[n] = list(old.get(n, ()))
        links += [j["child"] for j in kids[n]]
        todo += [j["child"] for j in kids[n]]
    kids["world"] = [{"name": "in_front", "type": "prismatic", "child": "_front", "xyz": O, "R0": I, "axis": np.asarray(axis, float)}]
    kids["_front"] = [{"name": "hand_stays", "type": "fixed", "child": palm, "xyz": np.asarray(palm_at, float), "R0": np.asarray(Rp, float), "axis": O}]
    return {"root": "world", "kids": kids}, links


def look(f, side, shape, R, centre, axis, grip, fronts, part) -> list:
    """f: the body's finder; R: the hand's turn (world, as the calls have it); centre, axis: the part's middle and its line, out of the thing (world); grip: the shape's grip point seen from the grasp point
    (hand frame); fronts: how far (m) in front of the middle the grip point is; part: a piece of the part's own prim path.  -> [{digit: "it" | the fixed thing's path | None (on nothing)}] per front."""
    R, centre, axis = np.asarray(R, float), np.asarray(centre, float), np.asarray(axis, float)
    Rp = R @ R_REF
    tree, links = _tree(f, side, Rp, centre - R @ np.asarray(grip, float) - Rp @ np.asarray(S.GRASP_POINT[side], float), axis)
    fj = [f"{side}_{k}" for k in S.FINGER_LIMIT_RAD]
    b = dict(f.b, tree=tree, spheres={k: v for k, v in f.b["spheres"].items() if k in links}, limits={"in_front": (-0.2, 0.2), **{n: (-9.0, 9.0) for n in fj}}, arms={side: ["in_front"]},
             shoulder={side: links[0]}, torso=[], solid=None, near_body=())
    f2 = Finder(b, f._room, f.name)
    f2.meshes = f.meshes
    goal = lambda s: Session.shape_goal(None, side, shape, float(s))      # noqa: E731
    _mv, sc = f2.picture(["in_front", *fj], {"in_front": 0.0, **goal(0.0)}, (np.eye(3), np.zeros(3)))
    ids = np.array([i for i in np.nonzero(~sc.own)[0] if sc.ids[i] is not None and not isinstance(sc.ids[i], str)], int)      # (a string: a link of the robot itself)
    if not len(ids):
        return []
    names = [sc.room.name(sc.ids[i]) for i in ids]
    mine = np.array([part in n for n in names])
    Q = np.array([[goal(s)[n] for n in fj] for s in np.linspace(0.0, 1.0, STEPS)])
    of = {d: [i for i, n in enumerate(sc.links) if n.startswith(f"{side}_{d}_")] for d in S.FINGERS}
    D = sc.pairs([[y, *q] for y in fronts for q in Q])[:, :, ids].reshape(len(fronts), STEPS, len(sc.links), len(ids))
    out, lim = [], np.where(mine, DEEP_M, SLIDE_M)
    for i in range(len(fronts)):
        on = {}
        for d in S.FINGERS:
            E = D[i][:, of[d]].min(1)
            met = np.nonzero((E < -lim[None]).any(1))[0]
            w = int((E[met[0]] + lim).argmin()) if len(met) else None
            on[d] = None if w is None else "it" if mine[w] else names[w]
        out.append(on)
    return out


def closes_on(ses, hand, shape, R, centre, axis, grip, fronts, part) -> list | None:
    """look() with the session's own finder; R, centre and axis in the action frame.  None: no picture of the room."""
    if not AW.on():
        return None
    RA, oA = np.asarray(ses.RA, float), np.asarray(ses.oA, float)
    return look(AW.finder(ses), hand, shape, RA @ np.asarray(R, float), RA @ np.asarray(centre, float) + oA, RA @ np.asarray(axis, float), grip, fronts, part)
