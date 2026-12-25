"""Where a placed walk (HOST2_WALK_PLACE, route.py) may set the body down.

The floor map knows the room's furniture and the instruments as they stand shut.  It does not know an open door leaf, a drawer or a lid: a
robot that asked for a place 0.45 m from a cabinet was first set down at the nearest standoff the map calls free (0.21 m), in the middle of
the cabinet's half-open leaf.  The two solids pushed each other apart with 18 to 300 kN, the wheels were pressed into the floor and every
later call was refused, or the physics diverged.  So: what a joint moves is looked at here where it stands now (PhysX's own poses)."""
import math

import numpy as np

CLEAR_M = 0.02                                   # between the body's outline and such a part
TOP_M = 1.80                                     # the outline counts from the floor up to here (the arms are inside it and the torso upright when the base moves)
STEP_M, BACK_MAX_M = 0.05, 1.0                   # further back in these steps, at most this much


def hull2(P):
    """Convex outline of points (n, 2), in order."""
    P = sorted({(round(float(x), 5), round(float(y), 5)) for x, y in P})
    if len(P) < 3:
        return np.array(P, float).reshape(-1, 2)

    def half(Q):
        h = []
        for p in Q:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(half(P) + half(P[::-1]), float)


def cuts(P, box) -> bool:
    """Does the convex outline of the points P (n, 2) meet the box (x0, x1, y0, y1)?"""
    H, B = hull2(P), np.array([(box[i], box[j]) for i in (0, 1) for j in (2, 3)], float)
    E = np.roll(H, -1, 0) - H
    for a in [(1.0, 0.0), (0.0, 1.0)] + [(-e[1], e[0]) for e in E if abs(e[0]) + abs(e[1]) > 1e-9]:
        h, b = H @ np.array(a), B @ np.array(a)
        if h.max() <= b.min() or b.max() <= h.min():
            return False
    return True


def moved_by_joints(room) -> set:
    """Indices of the bodies of the room that a joint moves, with all that is fixed to them (doors with their handles, drawers, sashes, lids)."""
    got = getattr(room, "_jointed", None)
    if got is None:
        up = {}

        def top(x):
            while up.get(x, x) != x:
                x = up[x]
            return x
        for kind, a, b, *_r in room.joints:
            if kind == "PhysicsFixedJoint" and a:
                up[top(b)] = top(a)
        free = {top(b) for kind, a, b, *_r in room.joints if kind != "PhysicsFixedJoint"}
        got = room._jointed = {i for i, b in enumerate(room.bodies) if top(b) in free}
    return got


def meets(room, xy, yaw, outline, skip=(), pose=None) -> list:
    """What a joint moves that a body with this outline (x0, x1, y0, y1 in its own frame, x ahead) would stand in at (xy, yaw): paths.
    skip: paths that do not count (what comes along with the body: route.own_things).
    pose: room.poses(), when it is at hand."""
    if room is None:
        return []
    R, t = room.poses() if pose is None else pose
    x0, x1, y0, y1 = outline[0] - CLEAR_M, outline[1] + CLEAR_M, outline[2] - CLEAR_M, outline[3] + CLEAR_M
    r = math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
    c, s = math.cos(yaw), math.sin(yaw)
    Q, z0, out = np.array([[c, -s], [s, c]]), 0.0, []
    jointed = moved_by_joints(room)
    for k in room.near(R, t, (xy[0] - r, xy[1] - r, z0), (xy[0] + r, xy[1] + r, z0 + TOP_M)):
        b = int(room.body[k])
        if b not in jointed or room.name(k) in out or room.name(k) in skip:
            continue
        P = room.points(k)
        P = (P if len(P) <= 4000 else P[:: len(P) // 4000 + 1]) @ R[b].T + t[b]
        if len(P) and cuts((P[:, :2] - np.asarray(xy, float)[:2]) @ Q, (x0, x1, y0, y1)):
            out.append(room.name(k))
    return out


def room_of(ses):
    """The live shapes of the room (the way finder's own list), or None: then nothing is known and all is as before."""
    import importlib

    try:
        AW = importlib.import_module(type(ses).__module__.rsplit(".", 1)[0] + ".around")
        return AW.finder(ses)._room() if AW.on() else None
    except Exception:  # noqa: BLE001 - a body without a way finder
        return None


def free_backs(room, outline, yaw, at, backs, floor, shapes=None, skip=()) -> tuple:
    """HOST2_SET_INTO=1, for the helper's own set-down (assist.stand): of the distances it tries, those where the body does not stand in what
    a joint moves; none of them: the first one further back (5 cm steps, at most BACK_MAX_M) where that holds and the floor is free.
    at(dv) -> the body's (x, y); floor(dv) -> is the floor free; shapes(dv) -> do the body's own shapes stand free there: asked where the outline, one box from the floor
    to TOP_M, says no (a proven place beside an open leaf).  skip: as in meets (what the hands hold).  -> (distances, [what stood in the way])"""
    if room is None or outline is None:
        return tuple(backs), []
    pose, met, good = room.poses(), [], []

    def free(dv):
        got = meets(room, at(dv), yaw, outline, skip, pose)
        if not got or (shapes is not None and shapes(dv)):
            return True
        met.extend(g for g in got if g not in met)
        return False
    good = [dv for dv in backs if free(dv)]
    dv = max(backs)
    while not good and dv < max(backs) + BACK_MAX_M - 1e-9:
        dv = round(dv + STEP_M, 3)
        if free(dv) and floor(dv):
            good = [dv]
    return tuple(good), met


def place_at(room, occ, adapter, line, u, footprint, radius, goal, v0, v_ask, skip=()):
    """The standoff where a placed walk to position u of the station line sets the body down.  goal, v0: the map's nearest free one; v_ask:
    the asked standoff.  Asked further back and free there: there at once; then back in steps of 5 cm while the outline stands in what a
    joint moves.  From there the body drives to the asked place as always, and what is in the way stops it with the usual contact rule.
    -> (xy in the map's frame, standoff, [what stood in the way]), or (None, None, what) = no such place: walk, do not place."""
    ox, oy = line["origin_xy"]
    at = lambda v: adapter.frame_from_front(ox, oy, u, v, line["facing_yaw"], line["direction_xy"])  # noqa: E731
    fits = lambda p: occ.clearance(p) >= radius and (footprint is None or occ.box_free(p, line["facing_yaw"], footprint))  # noqa: E731
    v, met = float(v0), []
    if v_ask is not None and float(v_ask) > v + 1e-6 and fits(at(float(v_ask))):
        goal, v = at(float(v_ask)), float(v_ask)
    if footprint is None or room is None:
        return goal, v, met
    off = line["env_minus_room"]
    v1, p, pose = v, goal, room.poses()
    while v1 <= v + BACK_MAX_M + 1e-9:
        got = meets(room, (p[0] + off[0], p[1] + off[1]), line["facing_yaw"], footprint, skip, pose) if v1 == v or fits(p) else [None]
        if not got:
            return p, round(v1, 3), met
        met += [g for g in got if g is not None and g not in met]
        v1 += STEP_M
        p = at(v1)
    return None, None, met
