"""HOST2_BELOW_IT=1, default 0: what lies under a thing a hand holds, and how far down: "holding vial_cap, below it 132 mm of air, then the bench or a shelf".

Why (run4, rounds 1 to 4, read from the texts' own places): a place whose thing was let go within 10 mm over what bore it ended OK in 221 of 255, over 10 to 30 mm of air in 16 of 40, over more in 12 of 49; of the 68
steps not done in which a thing was let go, 52 had let it go over 10 mm of air or more.  4 of 6 dropped caps were let go over nothing but the floor.  No line said what is under a held thing.

How: the thing's lowest face, as a thin plate, swept straight down through the scene (nothing is moved): what it meets first, the robot itself and the thing left out.  A loose vessel counts (the judge's own look at a support,
isaac/checks.support_under, looks through those).  Rays from its middle and rim, the first way, passed beside whatever is narrower than the thing: over an open 15 mL tube a cap had "131 mm, then the rack" under it, the mouth
at 100 mm in none of nine (seen in the simulator).  Where the middle lies much farther over something else, only a part of it is over the first thing: that is said too.  No body has a part in it."""
from __future__ import annotations

import math
import os

RIM = 0.9                    # of the lowest face's half width: a tube held over its own hole passes, one 1 mm beside it does not
DEEP_M = 3.0
PLATE_M, OVER_M = 0.0005, 0.001      # half the plate's thickness; it starts this far over the face, so that what the thing stands on is met, not overlapped
PART_MM = 5.0                # the middle lies this much farther over something than the face: only a part of it is over the first thing
TOUCH_MM = 1.5
ROBOT = ("/robot", "Articulations_robot")      # (the two-handed robot's path has no "/robot": its own fingers were "what lies below")


def on() -> bool:
    return os.environ.get("HOST2_BELOW_IT", "0") == "1"


def turned(q, v) -> tuple:
    """v by the rotation q (x, y, z, w)"""
    x, y, z, w = (float(a) for a in q)
    R = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    return tuple(sum(R[i][k] * float(v[k]) for k in range(3)) for i in range(3))


def _mul(a, b) -> tuple:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def foot(corners, p, q) -> tuple:
    """(middle of the lowest face of a body's bound (world), [(rotation, half sizes) of the plates that cover it]): a round one (as wide as deep) by two squares, one turned 45 deg, of RIM of it; any other by itself."""
    lo, hi = [min(c[k] for c in corners) for k in range(3)], [max(c[k] for c in corners) for k in range(3)]
    mid, half = [(a + b) / 2 for a, b in zip(lo, hi)], [(b - a) / 2 for a, b in zip(lo, hi)]
    face = lambda k, s: tuple(float(a) + b for a, b in zip(p, turned(q, [mid[i] + (s * half[i] if i == k else 0.0) for i in range(3)])))      # noqa: E731
    ax, sg = min(((k, s) for k in range(3) for s in (-1, 1)), key=lambda t: face(*t)[2])
    u, v = [k for k in range(3) if k != ax]
    round_ = abs(half[u] - half[v]) <= 0.02 * max(half[u], half[v])
    out, a = [], RIM * (math.sqrt(0.5) if round_ else 1.0)
    for deg in ((0.0, 45.0) if round_ else (0.0,)):
        h, t = [PLATE_M] * 3, [0.0, 0.0, 0.0, math.cos(math.radians(deg / 2))]
        h[u], h[v], t[ax] = a * half[u], a * half[v], math.sin(math.radians(deg / 2))
        out.append((_mul(q, t), tuple(h)))
    return face(ax, sg), out


def cast(sess, skip):
    """(ray(point), plate(point, rotation, half sizes)): each straight down -> (m to the first collider, its prim path), None: nothing; the things of the scene in skip and the robot left out."""
    from omni.physx import get_physx_scene_query_interface

    sq, e = get_physx_scene_query_interface(), f"env_{int(getattr(sess.inner, 'env_index', 0))}"
    own = []
    for n in skip:
        try:
            own.append((getattr(sess.inner.env.scene[n].cfg, "prim_path", "") or "").replace("env_.*", e).replace(".*", "0"))
        except Exception:  # noqa: BLE001 - no such thing in this scene
            pass

    def first(ask):
        hits = []

        def cb(h):
            s = str(h.collision)
            if not any(o and (s == o or s.startswith(o + "/")) for o in own) and not any(m in s for m in ROBOT):
                hits.append((float(h.distance), s))
            return True
        ask(cb)
        return min(hits) if hits else None
    down = (0.0, 0.0, -1.0)
    return (lambda at: first(lambda cb: sq.raycast_all(tuple(map(float, at)), down, DEEP_M, cb)),
            lambda at, q, half: first(lambda cb: sq.sweep_box_all(tuple(map(float, half)), tuple(map(float, at)), tuple(map(float, q)), down, DEEP_M, cb)))


def called(sess, z, path) -> str:
    from rua.isaac import checks as CH
    from rua.skills import _now as NW

    k = sess._key_of_path(path) if hasattr(sess, "_key_of_path") else None
    if not k and z <= CH.FLOOR_SURFACE_Z_M + 0.01:
        return "the floor"
    return NW._called(str(k or "/".join(str(path).split("/")[-3:])))


def of(sess, n) -> dict | None:
    """{"air_mm", "then"} and, where only a part of it is over that, {"middle_air_mm", "middle_then"}; None: not known.  A closed container carried by its cap is one thing: what lies under the container."""
    from rua.isaac import checks as CH

    try:
        skip = [n]
        if str(n).endswith("_cap") and bool(sess.inner.cap_on(n[:-4])):
            skip, n = [n, n[:-4]], n[:-4]
        elif not str(n).endswith("_cap"):
            skip.append(f"{n}_cap")
        L = CH._local_corners(sess.inner, n)
        if not L:
            return None
        at, plates = foot(L, *sess.inner.pose(n))
        ray, plate = cast(sess, skip)
        up = (at[0], at[1], at[2] + OVER_M + PLATE_M)
        H = [h for q, half in plates if (h := plate(up, q, half))]
        if not H:
            return None                                              # (nothing at all under it: the query does not see the floor there; no guess)
        d, path = min(H)
        mm = lambda m: max(0.0, 1e3 * (m - OVER_M))                  # noqa: E731
        out = {"air_mm": round(mm(d)), "then": called(sess, at[2] - d, path)}
        m = ray(up)
        if mouth_on() and not (m and mm(m[0]) - mm(d) > PART_MM) and (rim := mouth(sess, (at[0], at[1], up[2] - d), path)) is not None:
            out["mouth_mm"] = round(1e3 * (at[2] - rim))             # (+: its rim is that much lower than the thing)
        if m and mm(m[0]) - mm(d) > PART_MM and (name := called(sess, at[2] - m[0], m[1])) != out["then"]:
            out.update(middle_air_mm=round(mm(m[0])), middle_then=name)
        return out
    except Exception:  # noqa: BLE001 - a fact for the state, never the end of a motion
        return None


def mouth_on() -> bool:
    return os.environ.get("HOST2_BELOW_MOUTH", "0") == "1"


ROUND_M, INSIDE_M, UNDER_RIM_M = 0.25, 0.003, 0.005


def mouth(sess, at, path) -> float | None:
    """HOST2_BELOW_MOUTH=1, default 0: the height of the rim of the open vessel whose inside the point `at` (just over what the way down met, path) lies in; None: not inside one.
    "below it 236 mm of air, then waste_org_rotavap" of a vial over an open bottle: the bottle's floor inside, its rim was 15 mm lower.  Inside: level rays to four sides all meet the same vessel."""
    from omni.physx import get_physx_scene_query_interface

    from rua.isaac import checks as CH
    k = sess._key_of_path(path) if hasattr(sess, "_key_of_path") else None
    if not k or k not in getattr(sess.inner.scene, "assets", {}):
        return None
    L = CH._local_corners(sess.inner, k)
    if not L:
        return None
    p, q = sess.inner.pose(k)
    rim = max(float(p[2]) + turned(q, c)[2] for c in L)
    if rim - at[2] < UNDER_RIM_M:
        return None
    sq, o = get_physx_scene_query_interface(), tuple(map(float, (at[0], at[1], at[2] + INSIDE_M)))
    for v in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)):
        h = sq.raycast_closest(o, v, ROUND_M)
        if not h.get("hit") or sess._key_of_path(str(h["collision"])) != k:
            return None
    return rim


def mouth_words(b) -> str:
    """'the open mouth of waste_org_rotavap: its rim 15 mm lower, its floor inside 236 mm lower'"""
    m = b["mouth_mm"]
    return (f"the open mouth of {b['then']}: its rim {m} mm lower, its floor inside {b['air_mm']} mm lower" if m > 0
            else f"the inside of {b['then']}: it is {-m} mm below the rim, {b['air_mm']} mm over the floor inside")


def words(b) -> str:
    """', below it 132 mm of air, then the bench' for the state line; '' without the fact."""
    if not b:
        return ""
    s = f", below it {b['air_mm']} mm of air, then {b['then']}" if b["air_mm"] > TOUCH_MM else f", right below it {b['then']}"
    if b.get("mouth_mm") is not None:
        s = ", below it " + mouth_words(b)
    if b.get("middle_then"):
        s += f" (under a part of it only; under its middle {b['middle_air_mm']} mm of air, then {b['middle_then']})"
    return s


def after(asked, out, hands) -> dict:
    """{"below": {hand: {"thing", "air_mm", "then", ..}}} for the outcome of a move that stopped or was refused, of the hands it was for that hold a thing; {} else.  The state line says the same, but only after
    the whole block: of run4's 84 place openings over 10 mm of air or more 59 came in the same block right after such a move."""
    if asked.get("control") not in ("move", "move_both") or out.get("status") not in ("stopped", "refused"):
        return {}
    who = (asked.get("hand"),) if asked["control"] == "move" else ("left", "right")
    b = {h: dict(v["below"], thing=v["holding"]) for h, v in (hands or {}).items() if h in who and v.get("holding") and v.get("below")}
    return {"below": b} if b else {}


def say(below) -> str:
    """The same for the call's line: '; under vial_2ml_1 in the left hand: 132 mm of air, then the bench'."""
    if not isinstance(below, dict):
        return ""
    return "".join(f"; under {b['thing']} in the {h} hand: " + (mouth_words(b) if b.get("mouth_mm") is not None else f"{b['air_mm']} mm of air, then {b['then']}" if b["air_mm"] > TOUCH_MM else f"right below it {b['then']}")
                   + (f" (only a part of it is over that; under its middle {b['middle_air_mm']} mm of air, then {b['middle_then']})" if b.get("middle_then") else "") for h, b in below.items())
