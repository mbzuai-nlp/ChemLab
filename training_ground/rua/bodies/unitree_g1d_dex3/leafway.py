"""(part of HOST2_TURN_LED): the leaf that goes round with the hand, against the robot's own head and trunk.  led.py ended a turn where the turning HAND would meet the robot itself; at the L9
furnace's flap the trunk leans 21 deg forward with the hand on the bar and the flap's bar came down on the head at 58 to 78 deg (run4 twice, by hand once with 213 N), the hand shut in between.
The leaf is taken as its pieces stand at the turn's start; they turn about the same line by the same angle as the hand.  Root frame of the robot throughout (as the joints' own model gives its links)."""
from __future__ import annotations

import numpy as np

from rua.bodies._twohand.roomshapes import BALL, BOX, HULL, PILL, ROD

PARTS = ("head_link", "torso_link")
ROOM_M = 0.015                                  # room wanted: the arm stands up to 10 mm beside its plan with a door in the hand


def _rot(k, a):
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * K @ K


class Leaf:
    """pieces: [(kind, planes, centre, axis, radius, half length)] (roomshapes.shape) in the root frame at the turn's start; axis, c: the line; ang (rad): the whole turn."""

    def __init__(self, pieces, axis, c, ang):
        self.pieces, self.k, self.c, self.ang = pieces, np.asarray(axis, float), np.asarray(c, float), float(ang)

    def gap(self, share, x, r) -> float:
        """Room (m) between balls (centres x, radii r) and the leaf after this share of the turn; below 0: inside."""
        y = self.c + (np.asarray(x, float) - self.c) @ _rot(self.k, self.ang * share)          # turned back with the leaf, that is to where it stood at the start
        return min((float((_far(p, y) - r).min()) for p in self.pieces), default=np.inf)


def _far(p, y) -> np.ndarray:
    """Distance of points y to one convex piece (beside a corner a little less than the true one)."""
    kind, P, ctr, ax, r, h = p[:6]
    if kind == HULL:
        return (y @ P[:, :3].T - P[:, 3]).max(1)
    d = y - ctr
    if kind == BOX:
        o = np.abs(d @ P[:, :3].T) - P[:, 3]
        return np.linalg.norm(np.maximum(o, 0.0), axis=1) + np.minimum(o.max(1), 0.0)
    if kind == BALL:
        return np.linalg.norm(d, axis=1) - r
    a = d @ ax
    if kind == PILL:
        return np.linalg.norm(d - np.clip(a, -h, h)[:, None] * ax, axis=1) - r
    assert kind == ROD, kind
    return np.maximum(np.linalg.norm(d - a[:, None] * ax, axis=1) - r, np.abs(a) - h)


def of_boxes(ses, boxes, axis, c, ang):
    """The leaf from boxes [(centre, axes = columns, half sizes)] and a line in the action frame (what a start text has)."""
    A = lambda p: ses.RAc.T @ (np.asarray(p, float) - ses.pAc)          # noqa: E731
    no = np.zeros(3)
    pcs = [(BOX, np.concatenate([(ses.RAc.T @ np.asarray(R, float)).T, np.asarray(h, float)[:, None]], 1), A(q), no, 0.0, 0.0) for q, R, h in boxes]
    return Leaf(pcs, ses.RAc.T @ np.asarray(axis, float), A(c), ang) if pcs else None


def in_hand(ses, side, axis, c, ang):
    """The leaf this hand's fingers press on, as the simulator has it now (its collision shapes); None: no such body, or no look at the room (the way finder is off)."""
    from . import around as AW

    try:
        if not AW.on() or not ses.on_fixed(side):
            return None
        from rua.bodies._twohand.around import pieces_of

        thumb, rest = {}, {}
        for fin, ls in ses.finger_links[side].items():
            d = thumb if fin == "thumb" else rest
            for e in ses.wc.pairs():
                if e["link"] in ls:
                    d[e["other"]] = d.get(e["other"], 0.0) + float(np.linalg.norm(e["force"]))
        f = {p: min(thumb[p], rest[p]) for p in thumb if p in rest}          # gripped is what thumb AND fingers press on (a knuckle can lean harder on the cabinet's front beside it: an earlier check)
        room = AW.finder(ses)._room()
        at = [room.bodies.index(p) for p in sorted(f, key=f.get, reverse=True) if p in room.bodies]
        if not at:
            return None
        R, t = room.poses()
        pcs, _mesh = pieces_of(room, np.nonzero(room.body == at[0])[0], R, t, ses.root_R, ses.root_p)
        return Leaf([g for _i, g in pcs], ses.RAc.T @ np.asarray(axis, float), ses.RAc.T @ (np.asarray(c, float) - ses.pAc), ang) if pcs else None
    except Exception as e:  # noqa: BLE001 - the turn goes as without this look, and it is written down
        ses.log(f"leafway: {type(e).__name__}: {e}")
        return None
