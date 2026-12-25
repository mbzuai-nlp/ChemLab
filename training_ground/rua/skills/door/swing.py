"""The moving part of a door / lid / sash as plain geometry: its boxes at any joint value, which way each point of it starts to
go toward the asked value, the faces a push on which takes it there, how far a point is from such a face on the side one can push from, what the
contacts of the hands do to it, and how much of its way the robot's body leaves free where it stands.

Read by this pack's reward and facts and by the automatic walk (rua/host2/labtask/host_side.py r_walk).  Everything is a function of the
part and of points and forces; no hand, no grip, no way of doing it is named here.  Lengths m, angles rad, env frame."""
from __future__ import annotations

import contextlib
import itertools
import math

import numpy as np

FINGER_M = 0.02          # free room in front of a face below this: nothing of a hand gets there
COVER_M = 0.003          # a face with another piece of the part this near in front of it is no outer face of the part
DRIVE_COS = 0.5          # a face counts when a push on it (against its normal) goes at least this much along the part's motion
SAME_SIDE_M = 0.01       # a point this little behind a face still counts as in front of it (a fingertip pressed on it)
EDGE_FREE = 0.25         # an edge nearer to the hinge line than this share of the farthest one is the hinge side: nothing passes there
WAY_STEPS = 24           # values between now and the asked one at which the part's way is looked at
NOT_BODY = ("shoulder", "elbow", "wrist", "hand", "arm")     # links of the robot that move out of a part's way by themselves
LOW_M = 0.45                                                 # what of the robot is found lower than this is its foot: it does not lean
LEAN_M = 0.15                                                # so far forward the trunk comes when it leans or turns with a hand (moves with the torso)


def rot(axis, ang):
    a = np.asarray(axis, float)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


class Part:
    """boxes: [(centre, axes = columns, half sizes)] at joint value v0; the value grows right-handed about (hinge) / along (slide) axis."""

    def __init__(self, kind, point, axis, boxes, v0=0.0, shut=0.0, friction=0.0, opens=0.0, pulls=()):
        self.slide = kind == "prismatic"
        self.point, self.axis = np.asarray(point, float), np.asarray(axis, float) / max(1e-9, float(np.linalg.norm(axis)))
        self._b = [(np.asarray(c, float), np.asarray(R, float), np.asarray(h, float)) for c, R, h in boxes]
        self.v0, self.shut, self.friction, self.opens = float(v0), float(shut), float(friction or 0.0), float(opens)
        self._pulls = [(np.asarray(c, float), np.asarray(R, float), np.asarray(h, float), float(room)) for c, R, h, room in pulls]     # strips of its inner side with room for a
        #                                                          fingertip behind them while it is shut (a recess in the housing): centre, axes (first: out of the leaf), half sizes

    def opening(self, v) -> float:
        """+1 / -1: the way its value goes as it opens - by the joint's range; a shut door reads a little below 0 as often as above."""
        return self.opens or (1.0 if v >= self.shut - 1e-3 else -1.0)

    def move(self, p, dv):
        """Where the part's point p is after the value has grown by dv."""
        p = np.asarray(p, float)
        return p + self.axis * dv if self.slide else self.point + rot(self.axis, dv) @ (p - self.point)

    def boxes(self, v):
        dv = float(v) - self.v0
        if self.slide:
            return [(c + self.axis * dv, R, h) for c, R, h in self._b]
        Q = rot(self.axis, dv)
        return [(self.point + Q @ (c - self.point), Q @ R, h) for c, R, h in self._b]

    def pulls(self, v):
        if self.slide or not self._pulls:
            return [(c + self.axis * (float(v) - self.v0), R, h, r) for c, R, h, r in self._pulls]
        Q = rot(self.axis, float(v) - self.v0)
        return [(self.point + Q @ (c - self.point), Q @ R, h, r) for c, R, h, r in self._pulls]

    def leaf(self, v):
        return max(self.boxes(v), key=lambda b: float(np.prod(b[2])))

    def radius(self, p) -> float:
        d = np.asarray(p, float) - self.point
        return float(np.linalg.norm(d - self.axis * float(d @ self.axis)))

    def toward(self, p, sign):
        """Unit direction in which the part's point p starts to go when the value moves by sign (+1 / -1); None on the hinge line."""
        if self.slide:
            return self.axis * sign
        t = np.cross(self.axis, np.asarray(p, float) - self.point) * sign
        n = float(np.linalg.norm(t))
        return None if n < 1e-6 else t / n

    def effort(self, at, f, sign) -> float:
        """What a force f (N, on the part, at a point) does toward the asked value: N m about the hinge, N along the slide."""
        f = np.asarray(f, float)
        if self.slide:
            return float(f @ self.axis) * sign
        return float(np.cross(np.asarray(at, float) - self.point, f) @ self.axis) * sign


def _in_box(p, b, grow=0.0):
    c, R, h = b
    return np.all(np.abs((np.asarray(p, float) - c) @ R) <= h + grow, axis=-1)


def _ahead(p, n, b) -> float:
    """Distance from p along n to box b (inf: not hit)."""
    c, R, h = b
    q, d = (np.asarray(p, float) - c) @ R, np.asarray(n, float) @ R
    lo, hi = 0.0, math.inf
    for i in range(3):
        if abs(d[i]) < 1e-9:
            if abs(q[i]) > h[i]:
                return math.inf
            continue
        a, e = sorted(((-h[i] - q[i]) / d[i], (h[i] - q[i]) / d[i]))
        lo, hi = max(lo, a), min(hi, e)
    return lo if lo <= hi else math.inf


def _room(part, i, c, n, corners, boxes, v) -> float:
    """Free room in front of a face: to another piece of the part, else - where the face looks the way the part goes when it shuts - what
    has opened there since it was shut."""
    d = min([_ahead(c, n, b) for j, b in enumerate(boxes) if j != i] or [math.inf])
    if d < 0.3:
        return d
    back = part.toward(c, -part.opening(v))
    if back is None or float(back @ n) < DRIVE_COS:
        return math.inf
    gone = max(float(np.linalg.norm(part.move(e, part.shut - v) - e)) for e in corners)
    if part.slide:                                       # a ledge stands off the edge that meets the sill
        ends = [float((b[0] + b[1] @ (np.array(s) * b[2])) @ back) for b in boxes for s in itertools.product((-1, 1), repeat=3)]
        gone += max(0.0, max(ends) - float(c @ back))
    return gone


def faces(part, v, sign, pulls=True, cos=None) -> list:
    """The outer faces of the part that a push takes toward the asked value and that a hand can get in front of now:
    [{c, n, ax (2 rows), h (2), edges [(a, b)], room}].  pulls: also the strip a fingertip gets behind in a recess of the housing."""
    boxes, out = part.boxes(v), []
    far = max([part.radius(b[0] + b[1] @ (np.array(s) * b[2])) for b in boxes for s in itertools.product((-1, 1), repeat=3)] or [0.0])
    for i, (c0, R, h) in enumerate(boxes):
        for k, s in itertools.product(range(3), (1.0, -1.0)):
            n = s * R[:, k]
            c = c0 + n * h[k]
            t = part.toward(c, sign)
            if t is None or -float(n @ t) < (DRIVE_COS if cos is None else cos):       # (cos: far.push_lines names slanting pushes too, with the force they need)
                continue
            u, w = [j for j in range(3) if j != k]
            g = [(a, b) for a in np.linspace(-0.9, 0.9, 7) for b in np.linspace(-0.9, 0.9, 7)]
            P = np.array([c + n * COVER_M + R[:, u] * h[u] * a + R[:, w] * h[w] * b for a, b in g])
            hid = np.zeros(len(P), bool)
            for j, b in enumerate(boxes):
                if j != i:
                    hid |= _in_box(P, b)
            if hid.mean() > 0.9:
                continue
            q = [c + a * R[:, u] * h[u] + b * R[:, w] * h[w] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            edges = [(q[m], q[(m + 1) % 4]) for m in range(4)]
            room = _room(part, i, c, n, [0.5 * (a + b) for a, b in edges], boxes, v)
            if room < FINGER_M:
                continue
            if not part.slide:
                edges = [e for e in edges if part.radius(0.5 * (e[0] + e[1])) > EDGE_FREE * far] or edges
            out.append({"c": c, "n": n, "ax": np.array([R[:, u], R[:, w]]), "h": np.array([h[u], h[w]]), "edges": edges, "room": room, "box": i})
    for c, R, h, room in part.pulls(v) if pulls else ():
        n, t = R[:, 0], part.toward(c, sign)
        if t is not None and -float(n @ t) >= DRIVE_COS:
            far_ = max((1.0, -1.0), key=lambda s: part.radius(c + s * R[:, 1] * h[1]))                    # one comes round the edge away from the hinge only
            e = c + far_ * R[:, 1] * h[1]
            out.append({"c": c, "n": n, "ax": np.array([R[:, 1], R[:, 2]]), "h": np.array([h[1], h[2]]), "edges": [(e - R[:, 2] * h[2], e + R[:, 2] * h[2])], "room": room, "box": -1})
    return out


def _to_edge(p, a, b) -> float:
    d = b - a
    s = float(np.clip((p - a) @ d / max(1e-12, float(d @ d)), 0.0, 1.0))
    return float(np.linalg.norm(p - a - s * d))


def in_front(p, f) -> bool:
    return float((np.asarray(p, float) - f["c"]) @ f["n"]) >= -SAME_SIDE_M


def face_dist(p, f) -> float:
    """Way of a point to a face on the side it is pushed from: straight there from that side, else to the nearest edge one can come round."""
    p = np.asarray(p, float)
    if not in_front(p, f):
        return min(_to_edge(p, a, b) for a, b in f["edges"])
    d = p - f["c"]
    over = np.maximum(np.abs(f["ax"] @ d) - f["h"], 0.0)
    return float(math.hypot(float(np.linalg.norm(over)), max(0.0, float(d @ f["n"]))))


def nearest(points, fs) -> tuple:
    """(way to the nearest face, is that point on the side the face is pushed from)."""
    best = (math.inf, False)
    for p in points:
        for f in fs:
            d = face_dist(p, f)
            if d < best[0] - 1e-9:
                best = (d, in_front(p, f))
    return best


def on_part(prim, root, links) -> bool:
    p = str(prim or "")
    return p.startswith(root + "/") and any(x in links for x in p[len(root) + 1:].split("/"))


def pushes(part, touches, sign) -> tuple:
    """(effort toward the asked value, N of contact in all) of contacts [{at, f (N on the hand), n}] with the part."""
    e = f = 0.0
    for c in touches:
        f += float(c.get("n") or 0.0)
        if c.get("f") is not None and c.get("at") is not None:
            e += part.effort(c["at"], -np.asarray(c["f"], float), sign)
    return e, f


# ---------------------------------------------------------------- from the scene
def _friction(inner, iid, joint) -> float:
    try:
        art = inner.attach_gestures().runner._art(iid)
        j = list(art.joint_names).index(joint)
        for nm in ("joint_friction_coeff", "joint_friction"):
            x = getattr(art.data, nm, None)
            if x is not None:
                return max(0.0, float((x.torch if hasattr(x, "torch") else x)[0, j]))
    except Exception:  # noqa: BLE001 - a part whose friction nobody can read moves at a touch
        pass
    return 0.0


def hidden(iid) -> set:
    """The links of an instrument that are modelled but switched off in the scene (the asset's own syringe, tube and cartridge in a mixer's block), as the build's st_geom.instrument_obbs leaves them out."""
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        h = set((X._json("chemsim_articulated/slots_index.json").get(X.instrument_asset(iid)) or {}).get("hidden_parts") or [])
        return h | {x.split("__", 1)[1] for x in h if "__" in x}
    except Exception:  # noqa: BLE001 - not known: all of them count, as before
        return set()


def load(inner, iid, joint, lookups=contextlib.nullcontext):
    """The Part of an instrument's / cupboard's joint, from the asset's own description, or None."""
    from matterix_tasks.chemlab_embodied import gestures as G

    with lookups():
        ji = G.joint_info(iid, joint)
        if not ji:
            return None
        pl = inner.attach_gestures().runner.placement(iid)
        _, links = G._urdf(iid)
        rows = [(ln, r) for ln in G.fixed_subtree(iid, joint) for r in links.get(ln, [])]
        fr = G.link_frames(iid, {joint: 0.0}).get(ji.get("child"))
        if not rows or fr is None:
            return None
        bs = [G.box_world(iid, ln, r[0], r[1], r[2], {joint: 0.0}, pl.origin_w, pl.yaw_w) for ln, r in rows]
        Rw = np.asarray(G.yaw_R(pl.yaw_w), float)
        from rua.skills._facts import hinge_off
        off = hinge_off(inner, iid, joint) if ji.get("type") != "prismatic" else np.zeros(3)      # 12-23: the line the joint itself turns about
        pt = np.asarray(pl.origin_w, float) + Rw @ (np.asarray(fr[0], float) + np.asarray(fr[1], float) @ off)
        from rua.host2 import door_repairs as DR

        pulls, q = [], DR.pull(iid, joint)
        lf = G.link_frames(iid, {joint: 0.0}).get(q[0]) if q else None
        if lf is not None:                               # (link, lo, hi, normal, room) in the link's frame -> env frame
            a, b, n = (np.asarray(x, float) for x in q[1:4])
            Rl, k = Rw @ np.asarray(lf[1], float), int(np.argmax(np.abs(n)))
            along = max((i for i in range(3) if i != k), key=lambda i: abs(float((Rl.T @ Rw @ np.asarray(fr[1], float) @ np.asarray([float(c) for c in ji.get("axis") or (0, 0, 1)]))[i])))
            wide = next(i for i in range(3) if i not in (k, along))
            A = np.stack([Rl @ n, Rl[:, wide], Rl[:, along]], 1)
            pulls = [(np.asarray(pl.origin_w, float) + Rw @ np.asarray(lf[0], float) + Rl @ (0.5 * (a + b)), A, 0.5 * np.abs(b - a)[[k, wide, along]], q[4])]
        ax = Rw @ (np.asarray(fr[1], float) @ np.asarray([float(c) for c in ji.get("axis") or (0, 0, 1)]))
    from types import SimpleNamespace

    from rua.skills._facts import joint_range
    lo, hi = joint_range(ji, SimpleNamespace(inner=inner), iid, joint)
    shut = 0.0 if lo is None or hi is None else min((float(lo), float(hi)), key=abs)
    opens = 0.0 if lo is None or hi is None or float(lo) == float(hi) else 1.0 if float(hi) - shut >= shut - float(lo) else -1.0
    P = Part(ji.get("type"), pt, ax, [(b["c"], np.asarray(b["ax"], float).T, b["h"]) for b in bs], 0.0, shut, _friction(inner, iid, joint), opens, pulls)
    off_ = hidden(iid)
    P.hidden = frozenset(i for i, (ln, _r) in enumerate(rows) if ln in off_)      # read by far.there alone; grip and reward count every piece, as before
    return P


# ---------------------------------------------------------------- the robot's body in the part's way
def body_hits(sess, skip=NOT_BODY):
    """(centre, axes, half sizes) -> [names of the robot's links in that box now], arms and hands (skip) left out; None without a simulator."""
    try:
        import carb
        from omni.physx import get_physx_scene_query_interface

        q = get_physx_scene_query_interface()
        root = str(sess.ad.body_path(sess.bs))
        o0 = np.asarray(sess._o0(), float)
    except Exception:  # noqa: BLE001
        return None
    from rua.host2 import scene as SC

    says = getattr(sess.ad, "link_says", str)                # 12-24: a body whose fingers' links are not called "hand" says so (else its fingers counted as its trunk)

    roots = [str(r) for r in (SC.STATE.get("spawn") or [])] or [root]

    def hits(c, R, h):
        found = []

        def rep(hit):
            p = str(hit.rigid_body)
            if any(p.startswith(r) for r in roots):
                n = says(p.rsplit("/", 1)[-1])
                if not any(w in n for w in skip):
                    found.append(n)
            return True
        x, y, z, w = mat_quat(R)
        p = np.asarray(c, float) + o0
        q.overlap_box(carb.Float3(*[float(v) for v in h]), carb.Float3(*[float(v) for v in p]), carb.Float4(x, y, z, w), rep, False)
        return found
    return hits


def mat_quat(R) -> tuple:
    """3x3 -> (x, y, z, w); a left-handed set of axes (a box has no handedness) gets one axis turned round."""
    R = np.array(R, float)
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    if w > 1e-3:
        return ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2.0
    q = [0.0, 0.0, 0.0]
    q[i], q[j], q[k] = s / 4.0, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return (q[0], q[1], q[2], (R[k, j] - R[j, k]) / s)


def free_way(part, v, goal, hits, shift=None) -> tuple:
    """(share 0..1 of the way from v to goal the body leaves free, the value at which the part meets it or None, what it meets).
    shift: the part moved by this much (m) - the same as the body moved by minus this much."""
    if hits is None:
        return None, None, None
    s = np.zeros(3) if shift is None else np.asarray(shift, float)
    for i in range(WAY_STEPS + 1):
        x = v + (goal - v) * i / WAY_STEPS
        for c, R, h in part.boxes(x):
            if float(np.max(h)) < 0.02:
                continue
            got = hits(c + s, R, h)
            if got:
                return i / WAY_STEPS, x, got[0]
    return 1.0, None, None


def leaning(hits, x, y, r=0.9, under=None):
    """hits for the links that lean and turn with the robot's trunk only: those not found under LOW_M around the place (x, y) it stands on (under: a body on legs says its own height)."""
    low = 0.5 * float(under or LOW_M)
    low = set(hits((x, y, low), np.eye(3), (r, r, low)))
    return lambda c, R, h: [n for n in hits(c, R, h) if n not in low]


def stand_back(part, v, goal, hits, lean, off, backs) -> tuple:
    """(the first of `backs` (m) from which the body leaves the part's whole way free, also when its trunk leans LEAN_M forward; else the first without the
    leaning; else the best one; its share).  off(b) = how the part is moved against the body as it stands now when that goes b back."""
    best, first = (None, -1.0), None
    for b in backs:
        s = free_way(part, v, goal, hits, off(b))[0]
        if s is None:
            return None, None
        if s > best[1] + 1e-9:
            best = (float(b), s)
        if s >= 1.0:
            first = float(b) if first is None else first
            if free_way(part, v, goal, lean, off(b - LEAN_M))[0] >= 1.0:
                return float(b), 1.0
    return (first, 1.0) if first is not None else best


# ------------------------------------------------------------------------------------------------ on which side of the part the robot stands
WAIT_M = ((0.0, 0.34), 0.34, (0.85, 1.40))    # where the hands wait after a walk, in the robot's axes: ahead (0 .. 3 cm past the fingertips, at 0.31), to either side, heights
                                              # (0.42 until 18:46: a leaf 0.60 m wide then had no such place at all - acids, reagent and glassware cupboards - and the hand began on its inner side)
WAIT_TRUE_M = ((0.0, 0.32), 0.34, (0.85, 1.40))  # the same for a door with HOST2_TRUE_HINGE's other line, 1 cm past the fingertips: its leaf is reckoned where it really stands, 6 mm inside the 3 cm at the glassware cabinet's good place
FRONT_M = 0.06                                # a waiting hand is in front of a face when it is this far out of its plane
LEVER_N = 50.0                                # a push counts where this much is enough to turn the leaf (its hinge's friction / the lever; the most a motion presses with)
FAR_OUT, AHEAD_M = 0.5, 0.05                  # where a waiting hand first gets to it: this share of the leaf's width out from the hinge or more, and this far in front of the hand
ALONG = (0.25, 0.5, 0.75, 0.97)               # the shares of the way at which a hand has to get to it


def push_points(part, x, sign) -> tuple:
    """(points, normals) spread over the faces of the part at value x that a push takes toward the asked value, where the lever is long enough."""
    P, N = [], []
    for f in faces(part, x, sign, pulls=False):           # (a recess lets a fingertip in, no waiting hand)
        for a, b in itertools.product(np.linspace(-0.85, 0.85, 7), repeat=2):
            p = f["c"] + f["ax"][0] * f["h"][0] * a + f["ax"][1] * f["h"][1] * b
            if part.radius(p) * LEVER_N >= part.friction:
                P.append(p)
                N.append(f["n"])
    return np.array(P).reshape(-1, 3), np.array(N).reshape(-1, 3)


def pushing_side(part, v, goal, rel, turn, ready, reach, tos, backs, wait=None) -> list:
    """The places [(m to the left, m back), ..], the nearest to the walk's own first, from which a waiting hand is in front of a face that has to be pushed for the
    asked value and gets to it, and a hand gets to such a face all the way to the asked value; the part ends clear of where the hands wait.
    rel(points, to, b) -> the points in the robot's axes (ahead, left, up) with the robot at that place; turn(normals) likewise; ready = the waiting hands' points in
    those axes; reach(points) -> bools.  [] = there is none: a shut door has to be pulled, from in front of it."""
    sign = 1.0 if goal >= v else -1.0
    P0, N0 = push_points(part, v, sign)
    way = [push_points(part, v + (goal - v) * s, sign)[0] for s in ALONG]
    if not len(P0) or any(not len(p) for p in way):
        return []
    n0, H = turn(N0), np.asarray(ready, float)
    lever = np.array([part.radius(p) for p in P0])
    lever = lever >= FAR_OUT * float(lever.max())
    g = np.array(list(itertools.product((-1.0, -0.5, 0.0, 0.5, 1.0), repeat=3)))
    body = np.concatenate([np.asarray(c) + (g * h) @ np.asarray(R).T for c, R, h in part.boxes(v)])
    (xa, xb), yw, (za, zb) = wait or WAIT_M
    out = []
    for to, b in itertools.product(tos, backs):
        q = rel(body, to, b)
        if ((q[:, 0] > xa) & (q[:, 0] < xb) & (np.abs(q[:, 1]) < yw) & (q[:, 2] > za) & (q[:, 2] < zb)).any():
            continue
        p = rel(P0, to, b)
        ok = lever & reach(p) & (p[:, 0] >= float(H[:, 0].min()) + AHEAD_M)
        if not any((ok & (((h - p) * n0).sum(1) >= FRONT_M)).any() for h in H):
            continue
        if all(reach(rel(w, to, b)).any() for w in way):
            out.append((abs(to) + 0.5 * b, float(to), float(b)))
    return [(to, b) for _c, to, b in sorted(out)]
