"""(asked by HOST2_KNOB_HOLDS=1): what thumb and fingers of this hand end on when it closes round a round part that stands out of a fixed thing (a regulator's adjusting knob), measured in the
body's own picture of the room (rua/bodies/_twohand/around.py).

Why: at a regulator the facts named the ways in which an OPEN hand stands clear at the knob's middle, and not that in all of them the fingers close on the regulator's body behind the knob, which stands
still.  The simulator's own contacts of run2 to run4 (347 turns after a closing): 199 with the thumb on the knob and the fingers on the body; with both on the knob alone 15 of 15 turns by hand went half
their angle or more, with a digit on the body 10 of 185 of the model's.  This picture against those contacts: the same in 221 of 253 closings.
Only the hand's own links (palm, wrist, digits); no arm, nothing moves."""
from __future__ import annotations

import numpy as np

DEEP_M = 0.001                    # a digit stops where its balls are this deep in the part (they stand for its mesh within a millimetre or two)
SLIDE_M = 0.006                   # a fingertip that goes this deep along a fixed face in the picture slides over it in the simulator (the finger gives way) and closes on
STEPS = 41
BOX_M = 0.008                     # a collider with its middle and half sizes this near to those of the described grip is that grip
DIGITS = ("thumb", "index", "middle")


def _tree(f, side, S, Rp, palm_at, axis):
    """The hand on a joint along the part's axis, in the world's frame: (tree, links)."""
    palm, up = f"{side}_hand_palm_link", f"{side}_wrist_yaw_link"
    old, I, O = f.b["tree"]["kids"], np.eye(3), np.zeros(3)
    j0 = next(j for j in old[up] if j["child"] == palm)
    kids, links, todo = {}, [palm, up], [palm]
    while todo:
        n = todo.pop()
        kids[n] = list(old.get(n, ()))
        links += [j["child"] for j in kids[n]]
        todo += [j["child"] for j in kids[n]]
    Rb = np.asarray(j0["R0"], float).T
    kids[palm] = kids[palm] + [{"name": "wrist_stays", "type": "fixed", "child": up, "xyz": -Rb @ np.asarray(j0["xyz"], float), "R0": Rb, "axis": O}]
    kids["world"] = [{"name": "in_front", "type": "prismatic", "child": "_front", "xyz": O, "R0": I, "axis": np.asarray(axis, float)}]
    kids["_front"] = [{"name": "hand_stays", "type": "fixed", "child": palm, "xyz": np.asarray(palm_at, float), "R0": np.asarray(Rp, float), "axis": O}]
    return {"root": "world", "kids": kids}, links


def look(f, side, shape, R, centre, axis, grip, fronts, part, S, M, opens=None) -> list:
    """f: the body's finder; R: the hand's turn (world, as the calls have it), M: its palm in it; centre, axis: the part's middle and its line, out of the thing (world); grip: the shape's grip point seen
    from the grasp point (hand frame); fronts: how far (m) in front of the middle the grip point is; part: a piece of the part's own prim path.
    -> [{digit: "it" | the fixed thing's path | None (on nothing)}] per front.
    opens: the openings (m) the closing begins from (a hand that goes in 40 mm open does not come from 126), for one front: one answer per opening.  None: from the shape's widest."""
    from rua.bodies._twohand.around import Finder

    R, centre, axis = np.asarray(R, float), np.asarray(centre, float), np.asarray(axis, float)
    Rp = R @ np.asarray(M, float)
    tree, links = _tree(f, side, S, Rp, centre - R @ np.asarray(grip, float) - Rp @ np.array([S.GRASP_X_M, 0.0, 0.0]), axis)
    fj = [f"{side}_hand_{n}_joint" for n in S.FINGER_ORDER]
    J = ["in_front", *fj]
    b = dict(f.b, tree=tree, spheres={k: v for k, v in f.b["spheres"].items() if k in links}, limits={"in_front": (-0.2, 0.2), **S.FINGER_LIMITS_RAD[side]}, arms={side: ["in_front"]},
             shoulder={side: links[0]}, torso=[], solid=None, near_body=())
    f2 = Finder(b, f._room, f.name)
    f2.meshes = f.meshes
    _mv, sc = f2.picture(J, {"in_front": 0.0, **S.shape_joint_q(side, shape, 0.0)}, (np.eye(3), np.zeros(3)))
    ids = np.array([i for i in np.nonzero(~sc.own)[0] if sc.ids[i] is not None and not isinstance(sc.ids[i], str)], int)      # (a string: a link of the robot itself)
    if not len(ids):
        return []
    names = [sc.room.name(sc.ids[i]) for i in ids]
    mine = part(sc, ids) if callable(part) else np.array([part in n for n in names])
    Q = np.array([[S.shape_joint_q(side, shape, float(t))[n] for n in fj] for t in np.linspace(0.0, 1.0, STEPS)])
    of = {d: [i for i, n in enumerate(sc.links) if n.startswith(f"{side}_hand_{d}")] for d in DIGITS}
    D = sc.pairs([[y, *q] for y in fronts for q in Q])[:, :, ids].reshape(len(fronts), STEPS, len(sc.links), len(ids))
    out = []
    for i, k0 in [(i, 0) for i in range(len(fronts))] if opens is None else [(0, int(np.ceil(S.aperture_to_t(shape, o) * (STEPS - 1) - 1e-6))) for o in opens]:
        hit = {}
        for d in DIGITS:
            E = D[i][:, of[d]].min(1)
            h = k0 + np.nonzero((E[k0:] < np.where(mine, -DEEP_M, -SLIDE_M)[None]).any(1))[0]
            hit[d] = (int(h[0]) if len(h) else STEPS - 1, E, bool(len(h)))
        end = max(hit["thumb"][0], min(hit["index"][0], hit["middle"][0]))                    # the thumb and a finger stand: the hand has closed, the other finger stays where it is then
        on = {}
        for d in DIGITS:
            k, E, met = hit[d]
            w = int((E[k] + np.where(mine, DEEP_M, SLIDE_M)).argmin())
            on[d] = None if not met or k > end else "it" if mine[w] else names[w]
        out.append(on)
    return out


def ends_at(ses, hand, shape, R, centre, half, grip, opens=None) -> dict | None:
    """HOST2_HOLD_ENDS: the same for the grip of a door or lid, a box of its own on the leaf: the hand closes with its grip point at the box's middle (centre, half sizes; action frame).
    -> {digit: "it" (that box) | "leaf" (another piece of the same body) | what else it is | None (on nothing)}; None: no picture of the room, or the box is not in it.
    opens: the openings (m) the hand goes in with (as look()); of several the answer in which a finger ends on the box, if there is one."""
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.bodies.unitree_g1d_dex3 import spec as S

    if not AW.on():
        return None
    RA, c, body = np.asarray(ses.RA, float), np.asarray(ses.RA, float) @ np.asarray(centre, float) + np.asarray(ses.oA, float), []

    def box(sc, ids):
        R_, t_ = sc.pose[:2]
        k = [sc.ids[i] for i in ids]
        far = [float(np.linalg.norm(R_[sc.room.body[j]] @ sc.room.centre[j] + t_[sc.room.body[j]] - c)) for j in k]
        mine = np.array([f < BOX_M and float(np.abs(np.sort(sc.room.half[j]) - np.sort(np.abs(half))).max()) < BOX_M for f, j in zip(far, k)], bool)
        body[:] = {sc.room.name(j) for j, m in zip(k, mine) if m}
        return mine
    r = look(AW.finder(ses), hand, shape, RA @ np.asarray(R, float), c, RA @ np.array([1.0, 0.0, 0.0]), grip, (0.0,), box, S, ses.M[hand], opens=opens)
    r = sorted(r, key=lambda e: not any(v == "it" for d, v in e.items() if d != "thumb"))
    from rua.bodies._twohand.worldcontact import said          # any other piece by the name its owner has in the other texts
    n = AW.finder(ses).name
    return {d: v if v in (None, "it") else "leaf" if v in body else str(said(n(v))) for d, v in r[0].items()} if r and body else None


def closes_on(ses, hand, shape, R, centre, axis, grip, fronts, part) -> list | None:
    """look() with the session's own finder; R, centre and axis in the action frame.  None: no picture of the room."""
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.bodies.unitree_g1d_dex3 import spec as S

    if not AW.on():
        return None
    RA = np.asarray(ses.RA, float)
    return look(AW.finder(ses), hand, shape, RA @ np.asarray(R, float), RA @ np.asarray(centre, float) + np.asarray(ses.oA, float), RA @ np.asarray(axis, float), grip, fronts, part, S, ses.M[hand])


WAY_M = 0.0045      # from this depth on a digit's picture is said to go into a thing on its way (run6's 94 closings, see _cap_room.py: gripped 36 of 37 that went less deep, 28 of 43 deeper)


def shut_way(ses, hand, shape, R, at, grip, cap, now=False) -> dict | None:
    """HOST2_CAP_ROOM_ENDS: this hand, turned R, its grip point at `at` (action frame), closes to `shape` round the loose cap named cap: what do thumb and fingers go into on the way?
    The way as the session drives it (_run_fingers): every finger joint in one ramp from where it is to the closed shape; from the shape's widest, or (now) from how the fingers stand at this moment: a hand
    in "open" (177 mm) that is closed to "pinch" swings its straight fingers down 20 mm further out than one opened in pinch (126 mm).
    -> {"on": thumb and a finger come onto the cap, "digit", "mm", "thing": the deepest place in anything but the cap, None if nowhere deeper than WAY_M}; None: no picture, or the cap is not in it.
    Only the hand's own links; no arm, nothing moves."""
    from rua.bodies._twohand.around import Finder
    from rua.bodies._twohand.worldcontact import said
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.bodies.unitree_g1d_dex3 import spec as S

    if not AW.on():
        return None
    f, RA, M = AW.finder(ses), np.asarray(ses.RA, float), np.asarray(ses.M[hand], float)
    R, c = RA @ np.asarray(R, float), RA @ np.asarray(at, float) + np.asarray(ses.oA, float)
    tree, links = _tree(f, hand, S, R @ M, c - R @ np.asarray(grip, float) - R @ M @ np.array([S.GRASP_X_M, 0.0, 0.0]), RA @ np.array([0.0, 0.0, 1.0]))
    fj = [f"{hand}_hand_{n}_joint" for n in S.FINGER_ORDER]
    q0, q1 = ses.qdict(ses.tgt) if now else S.shape_joint_q(hand, shape, 0.0), S.shape_joint_q(hand, shape, 1.0)
    b = dict(f.b, tree=tree, spheres={k: v for k, v in f.b["spheres"].items() if k in links}, limits={"in_front": (-0.2, 0.2), **S.FINGER_LIMITS_RAD[hand]}, arms={hand: ["in_front"]},
             shoulder={hand: links[0]}, torso=[], solid=None, near_body=())
    f2 = Finder(b, f._room, f.name)
    f2.meshes = f.meshes
    _mv, sc = f2.picture(["in_front", *fj], {"in_front": 0.0, **{n: float(q0[n]) for n in fj}}, (np.eye(3), np.zeros(3)))
    ids = np.array([i for i in np.nonzero(~sc.own)[0] if sc.ids[i] is not None and not isinstance(sc.ids[i], str)], int)
    names = [sc.room.name(sc.ids[i]) for i in ids]
    mine = np.array([n.endswith("_" + cap) or n.endswith("/" + cap) or f"_{cap}/" in n for n in names], bool)
    if not mine.any():
        return None
    k, (R_, t_) = np.array([sc.ids[i] for i in ids], int), sc.pose[:2]
    mid, half = np.einsum("nij,nj->ni", R_[sc.room.body[k]], sc.room.centre[k]) + t_[sc.room.body[k]], np.einsum("nij,nj->ni", np.abs(R_[sc.room.body[k]]), sc.room.half[k])
    under = mid[:, 2] + half[:, 2] <= (mid[mine, 2] - half[mine, 2]).min() + 0.002
    lets = np.where(under, 9.0, WAY_M)                    # what the cap lies on is not spoken of: a digit slides along it (power, thumb 12 mm "deep" in the bench: 9 of 9 gripped); the heights' line names that
    E = sc.pairs([[0.0, *[q0[n] + (q1[n] - q0[n]) * t for n in fj]] for t in np.linspace(0.0, 1.0, STEPS)])[:, :, ids]
    D = {d: E[:, [i for i, n in enumerate(sc.links) if n.startswith(f"{hand}_hand_{d}")]].min(1) for d in DIGITS}
    first = {d: int(h[0]) if len(h) else None for d in DIGITS for h in [np.nonzero((D[d][:, mine] < -DEEP_M).any(1))[0]]}
    fing = [v for d, v in first.items() if d != "thumb" and v is not None]
    end = max(first["thumb"], min(fing)) if first["thumb"] is not None and fing else STEPS - 1      # both sides stand on it: the hand has closed
    out = {"on": first["thumb"] is not None and bool(fing), "digit": None, "mm": 0.0, "thing": None}
    for d in DIGITS:
        W = D[d][:min(end, first[d] if first[d] is not None else end) + 1]
        w = np.where(mine[None], 9.0, W + lets[None])
        if w.size and w.min() < 0.0:
            i, j = np.unravel_index(int(w.argmin()), w.shape)
            if -1e3 * W[i, j] > out["mm"]:
                out.update(digit=d, mm=round(-1e3 * float(W[i, j]), 1), thing=str(said(f.name(names[j]))))
    return out
