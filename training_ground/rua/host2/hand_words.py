"""A hand's pose as the model writes and reads it, and the forgiving forms of a call (used by step_session.py).

One point.  Every position of a hand the model sees or gives is its GRIP POINT: where a thing is held.  For the shapes that close with the
pads (pinch, tip, nip ...) that is where the pads meet, some 7 cm beside the point the body's move places; the offsets come with the
body's short manual (/rua/x/manual "points": {shape: [x, y, z]}, the left hand's frame; the right hand is its mirror image).  A host that
serves no points (another body, an older host): nothing is converted.
Two directions.  An orientation can be said as where the fingers point and where the palm faces ('forward', 'down', 'forward-left' or a
vector) instead of three angles, and is always shown that way too.
Nothing here names a robot or knows a task."""
from __future__ import annotations

import math
import os
import re

DIRS = {"forward": (1, 0, 0), "forwards": (1, 0, 0), "front": (1, 0, 0), "back": (-1, 0, 0), "backward": (-1, 0, 0), "backwards": (-1, 0, 0), "left": (0, 1, 0),
        "right": (0, -1, 0), "up": (0, 0, 1), "upward": (0, 0, 1), "upwards": (0, 0, 1), "down": (0, 0, -1), "downward": (0, 0, -1), "downwards": (0, 0, -1)}
NAMES = (("forward", "back"), ("left", "right"), ("up", "down"))
FACING = ("fingers", "palm")                       # the two directions move, move_both and press take beside the contract's angles


# ---------------------------------------------------------------------------------------------- small rotations (rows, no numpy)
def rot(q) -> list | None:
    """Unit quaternion (x, y, z, w) -> rotation matrix (rows)."""
    try:
        x, y, z, w = (float(v) for v in q)
    except (TypeError, ValueError):
        return None
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def quat(R) -> list:
    """Rotation matrix -> unit quaternion (x, y, z, w), w >= 0."""
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s = 2 * math.sqrt(t + 1.0)
        q = [(R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s, 0.25 * s]
    else:
        i = max(range(3), key=lambda k: R[k][k])
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(max(1e-12, 1.0 + R[i][i] - R[j][j] - R[k][k]))
        q = [0.0, 0.0, 0.0, (R[k][j] - R[j][k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (R[j][i] + R[i][j]) / s, (R[k][i] + R[i][k]) / s
    n = math.sqrt(sum(v * v for v in q)) * (1.0 if q[3] >= 0 else -1.0)
    return [round(v / n, 6) + 0.0 for v in q]


def rot_ypr(y, p, r) -> list:
    """Rz(yaw) Ry(pitch) Rx(roll), degrees: the contract's angles."""
    (cy, sy), (cp, sp), (cr, sr) = ((math.cos(math.radians(float(a))), math.sin(math.radians(float(a)))) for a in (y, p, r))
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]]


def mul(R, v) -> list:
    return [sum(R[i][k] * float(v[k]) for k in range(3)) for i in range(3)]


def mat(A, B) -> list:
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def unit(v) -> list | None:
    n = math.sqrt(sum(float(c) ** 2 for c in v))
    return [float(c) / n for c in v] if n > 1e-6 else None


def cross(a, b) -> list:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def carry(a, b, spare) -> list:
    """The smallest rotation that takes direction a to direction b (opposite ones: half a turn about `spare`)."""
    c = max(-1.0, min(1.0, dot(a, b)))
    v = cross(a, b)
    if c < -0.9999:
        u = unit(spare)
        return [[2 * u[i] * u[j] - (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    K = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]
    K2 = mat(K, K)
    return [[(1.0 if i == j else 0.0) + K[i][j] + K2[i][j] / (1 + c) for j in range(3)] for i in range(3)]


# ------------------------------------------------------------------------------------------------------------- directions in words
def direction(v, name="direction") -> list:
    """'down', 'forward-left', [0, 0, -1] -> a unit vector of the action frame; TypeError says what is taken."""
    if isinstance(v, str):
        ws = [w for w in re.split(r"[^a-z]+", v.lower()) if w and w not in ("and", "the", "to")]
        if ws and all(w in DIRS for w in ws):
            u = unit([sum(DIRS[w][k] for w in ws) for k in range(3)])
            if u:
                return u
    elif isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v):
        u = unit(v)
        if u:
            return u
    raise TypeError(f"{name} is a direction: 'forward', 'back', 'left', 'right', 'up', 'down', two of them ('forward-down') or [x, y, z]; got {v!r}")


def word(v) -> str:
    """A direction in words: its main axis, and the second one when it is more than about 20 deg off the first ('forward-down')."""
    r = sorted(((abs(c), NAMES[k][0 if c > 0 else 1]) for k, c in enumerate(v)), reverse=True)
    return "-".join(n for i, (a, n) in enumerate(r[:2]) if i == 0 or a > 0.36)


def facing(q) -> str:
    """'fingers forward, palm down' for a hand's orientation."""
    R = rot(q) if q is not None else None
    return "" if R is None else f"fingers {word([R[i][0] for i in range(3)])}, palm {word([-R[i][2] for i in range(3)])}"


def turned(q_now, fingers=None, palm=None) -> list:
    """The orientation (quaternion) whose fingers point along `fingers` and whose palm faces along `palm`.  One left out: the hand is turned
    from how it is now by the smallest turn that brings the other one there.  Both: the palm is squared to the fingers."""
    R = rot(q_now) or [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    col = lambda M, j: [M[i][j] for i in range(3)]
    if fingers is None and palm is None:
        return quat(R)
    if palm is None:
        return quat(mat(carry(col(R, 0), direction(fingers, "fingers"), col(R, 1)), R))
    if fingers is None:
        return quat(mat(carry([-c for c in col(R, 2)], direction(palm, "palm"), col(R, 0)), R))
    x, n = direction(fingers, "fingers"), direction(palm, "palm")
    z = unit([-(n[k] - dot(n, x) * x[k]) for k in range(3)]) if abs(dot(n, x)) < 0.95 else None
    if z is None:
        raise TypeError(f"the palm faces square to the fingers: fingers {fingers!r} and palm {palm!r} are along one line")
    y = cross(z, x)
    return quat([[x[i], y[i], z[i]] for i in range(3)])


def orientation(a: dict, q_now) -> list | None:
    """The orientation a pose asks for, as a quaternion: fingers / palm, quat_xyzw or the three angles (one left out = 0); None = as it is.  An angle given beside
    fingers / palm takes the place of theirs (fingers='forward', palm='down', pitch_deg=15 went level, the angle was dropped without a word)."""
    if a.get("fingers") is not None or a.get("palm") is not None:
        q = turned(q_now, a.get("fingers"), a.get("palm"))
        ang = angles_beside(a)
        return quat(rot_ypr(*[ang.get(k, v) for k, v in zip(("yaw_deg", "pitch_deg", "roll_deg"), angles(q))])) if ang else q
    if a.get("quat_xyzw") is not None:
        return a["quat_xyzw"] if rot(a["quat_xyzw"]) else None
    ang = [a.get(k) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
    if all(v is None for v in ang) or not all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in ang):
        return None
    return quat(rot_ypr(*[v or 0.0 for v in ang]))


def angles_beside(a: dict) -> dict:
    """The angles (deg) a pose gives, {name: number}."""
    return {k: float(a[k]) for k in ("yaw_deg", "pitch_deg", "roll_deg") if isinstance(a.get(k), (int, float)) and not isinstance(a.get(k), bool)}


def angles(q) -> list:
    """[yaw, pitch, roll] (deg) of an orientation, R = Rz(yaw) Ry(pitch) Rx(roll); fingers straight down or up: roll 0."""
    R = rot(q)
    p = math.asin(max(-1.0, min(1.0, -R[2][0])))
    if abs(R[2][0]) > 0.9995:
        return [math.degrees(math.atan2(-R[0][1], R[1][1])), math.degrees(p), 0.0]
    return [math.degrees(v) for v in (math.atan2(R[1][0], R[0][0]), p, math.atan2(R[2][1], R[2][2]))]


def same_words(a: dict, q_now) -> bool:
    """Do the call's fingers / palm say what the state says of the hand now ("left-forward" is "forward-left")?  12-23: every text with a thing in the hand says "these same words keep this
    turn"; the exact 45 deg pose of two-part words often has other words ("palm down-right" -> "down-back"), so the hand was turned to it: 81 of run3's 632 such starts, by about 20 deg."""
    R = rot(q_now)
    now = {"fingers": word([R[i][0] for i in range(3)]), "palm": word([-R[i][2] for i in range(3)])}
    return all(a.get(k) is None or (isinstance(a[k], str) and set(re.split(r"[-_ ]+", a[k].strip().lower())) == set(w.split("-"))) for k, w in now.items())


def as_it_is(a: dict, q_now) -> float | None:
    """How far (deg) the exact directions of a pose's fingers / palm are from how the hand is turned now, when those words are already the words for that (as the state
    says it) and no angle stands beside them; else None.  (12-22: a bottle handed over with the hand 17 deg below level, "fingers forward, palm down" in the state;
    the move that named the same words went level and leaned the bottle by 19 deg.)"""
    if (a.get("fingers") is None and a.get("palm") is None) or angles_beside(a) or a.get("quat_xyzw") is not None or rot(q_now) is None:
        return None
    same = os.environ.get("HOST2_TRUE_WORDS", "0") == "1" and same_words(a, q_now)
    try:
        q = turned(q_now, a.get("fingers"), a.get("palm"))
    except (TypeError, ValueError):                            # words that are no pose: the call itself says so
        return 0.0 if same else None
    if not same and facing(q) != facing(q_now):
        return None
    W, N = rot(q), rot(q_now)
    return math.degrees(math.acos(max(-1.0, min(1.0, (sum(W[i][j] * N[i][j] for i in range(3) for j in range(3)) - 1.0) / 2.0))))


def held_turn(a: dict, q_now) -> tuple | None:
    """(quat, deg off the exact directions, only about the vertical?) for a hand with a thing in it, when the words leave how it leans as it is: they are the words for its turn already
    (kept to the digit), or they become that by a turn about the vertical alone; None: another turn.  (12-22 19:00, 27B: hand at yaw 31, 20 deg below level, bottle upright;
    "fingers forward, palm down" turned it back to the front AND level, the bottle leaned 19 deg.)"""
    far = as_it_is(a, q_now)
    if far is not None:
        return list(q_now), far, False
    if (a.get("fingers") is None and a.get("palm") is None) or angles_beside(a) or a.get("quat_xyzw") is not None or rot(q_now) is None:
        return None
    try:
        q = turned(q_now, a.get("fingers"), a.get("palm"))
    except (TypeError, ValueError):
        return None
    W, N = rot(q), rot(q_now)
    A = [[sum(N[i][k] * W[j][k] for k in range(3)) for j in range(3)] for i in range(3)]                    # now . words^T: the turn about z that brings the two closest
    d = math.atan2(A[0][1] - A[1][0], A[0][0] + A[1][1])
    c, s = math.cos(d), math.sin(d)
    R = [[c * N[0][j] - s * N[1][j] for j in range(3)], [s * N[0][j] + c * N[1][j] for j in range(3)], list(N[2])]
    r = [float(x) for x in quat(R)]
    if facing(r) != facing(q):
        return None
    return r, math.degrees(math.acos(max(-1.0, min(1.0, (sum(W[i][j] * R[i][j] for i in range(3) for j in range(3)) - 1.0) / 2.0)))), True


def angle_note(a: dict, q_now) -> str | None:
    """What the call's line says when an angle given beside fingers / palm turned the hand more than 5 deg away from what the words alone say; None: nothing to say."""
    ang = angles_beside(a)
    if not ang or (a.get("fingers") is None and a.get("palm") is None):
        return None
    try:
        W, A = rot(turned(q_now, a.get("fingers"), a.get("palm"))), rot(orientation(a, q_now))
    except TypeError:                                          # words that are no pose: the call itself says so
        return None
    if (sum(W[i][j] * A[i][j] for i in range(3) for j in range(3)) - 1.0) / 2.0 > 0.9962:
        return None
    return f"{', '.join(f'{k} {v:g}' for k, v in ang.items())} used beside fingers / palm: the hand is turned to ypr [{', '.join(f'{v:.0f}' for v in angles(orientation(a, q_now)))}]"


def beside(d, least=0.010) -> str:
    """A difference of two places in words: '60 mm ahead, 20 mm lower' (parts under `least` are left out)."""
    w = (("ahead", "back"), ("left", "right"), ("higher", "lower"))
    return ", ".join(f"{1e3 * abs(c):.0f} mm {w[k][0 if c > 0 else 1]}" for k, c in enumerate(d) if abs(c) >= least)


# ------------------------------------------------------------------------------------------------------------------ the grip point
def offset(points, side, v) -> list | None:
    """The grip point seen from the point the body's move places, in the hand's own frame, for the shape the hand has now (v = its state);
    None = they are one point.  A shape of the caller's own ('custom', set joint by joint): where its pads are now."""
    if not points or not isinstance(v, dict):
        return None
    if v.get("grip_off"):                                   # a state shown() made: with the offset it used (its xyz is the grip point already)
        return list(v["grip_off"])
    s = v.get("shape")
    if s in points:
        p = [float(c) for c in points[s]]
        return p if side == "left" else [p[0], -p[1], p[2]]
    if s == "custom" and v.get("grip_xyz") and v.get("xyz") and v.get("quat_xyzw"):
        R = rot(v["quat_xyzw"])
        d = [float(a) - float(b) for a, b in zip(v["grip_xyz"], v["xyz"])]
        return [sum(R[k][i] * d[k] for k in range(3)) for i in range(3)]
    return None


def shift(xyz, q, off, sign=1.0) -> list:
    """xyz + sign * (off turned to the orientation q)."""
    R = rot(q)
    if off is None or R is None:
        return list(xyz)
    return [round(float(c) + sign * d, 4) for c, d in zip(xyz, mul(R, off))]


def shown(points, st) -> dict:
    """A state (or an outcome) of the host with every hand's xyz at its grip point; the host's own dict is not touched."""
    if not points or not isinstance((st or {}).get("hands"), dict):
        return st
    H = {}
    for s, v in st["hands"].items():
        if v.get("grip_off"):                               # shown already
            H[s] = v
            continue
        off = offset(points, s, v)
        H[s] = dict(v, xyz=shift(v["xyz"], v.get("quat_xyzw"), off), grip_off=off) if off and v.get("xyz") else v
        if off and v.get("xyz") and "grip_xyz" in v:
            H[s].update(grip_xyz=H[s]["xyz"], pads_xyz=v["grip_xyz"])              # pads_xyz: the middle between the pads as they are now (a turn's centre)
    return dict(st, hands=H)


# --------------------------------------------------------------------------------------------------------- forgiving forms of a call
ALIAS = {"u": "u_m", "v": "v_m", "yaw": "yaw_deg", "pitch": "pitch_deg", "roll": "roll_deg", "speed": "speed_m_s", "speed_ms": "speed_m_s", "force": "force_n", "push": "push_n",
         "depth": "depth_m", "standoff": "standoff_m", "height": "height_m", "lean": "lean_deg", "turn": "turn_deg", "angle": "angle_deg", "radius": "radius_m", "pos": "xyz", "position": "xyz",
         "target": "xyz", "side": "hand", "quat": "quat_xyzw", "finger_dir": "fingers", "palm_dir": "palm"}
SHAPE_WORDS = ("power", "pinch", "tip", "nip", "point", "hook", "open")
CLOSE = ("close", "closed", "grasp", "grip", "grab", "hold", "force_close")      # said in the place of a shape: the hand closes in the shape it has
HOW = ("speed_m_s", "use", "keep_hands", "push_n", "max_steps", "speed_deg_s", "hold_s", "standoff_m", "note")      # how a thing is done: ignored, and said, where a control has none


PATHS = ("around", "straight")


def _pose_words(p, notes) -> None:
    """In place: a palm along the fingers (no such hand) and a path that is no way are left out, with a note: the rest of the call is meant."""
    f, m = p.get("fingers"), p.get("palm")
    if isinstance(f, str) and isinstance(m, str):
        try:
            one_line = abs(dot(direction(f, "fingers"), direction(m, "palm"))) >= 0.95
        except TypeError:
            one_line = False
        if one_line:
            p.pop("palm")
            notes.append(f"palm {m!r} left out: it is along the fingers ({f!r}), the palm faces square to them")
    if p.get("path") is not None and p["path"] not in PATHS:
        notes.append(f"path {p.pop('path')!r} left out: it is one of {', '.join(PATHS)}")


def loose(control, args, kw, fields, notes) -> tuple:
    """(control, args, kw) of a call as it was meant: other names of an argument, move_both with one hand (= move), 'how' arguments a control
    does not have (left out).  What was changed in meaning goes to notes."""
    args, kw = list(args), dict(kw)
    for k in list(kw):
        t = ALIAS.get(k)
        if k not in fields and t in fields and kw.get(t) is None:
            kw[t] = kw.pop(k)
    if control == "move" and kw.get("xyz") is None:                   # 95 turns of run1's rounds 5-9 ended at one of these, nothing done
        if args[:1] == ["base"] or not args and kw.get("hand") is None and {"u_m", "v_m", "station"} & set(kw):
            return "base", tuple(args[1:]), kw                        # move('base', u_m=..)
        if args[:1] == ["both"] and len(args) == 2:                   # move('both', {'left': .., 'right': ..}) or a list of the two poses
            two = args[1]
            return "move_both", tuple(two) if isinstance(two, (list, tuple)) else (two,), kw
        if len(args) < 2 and kw.get("shape") is not None:             # move('left', shape='pinch', value=-1)
            return "hand", tuple(args), kw
    if control == "hand":
        s, v = (args[1] if len(args) > 1 else kw.get("shape")), (args[2] if len(args) > 2 else kw.get("value"))
        if isinstance(s, str) and s.strip().lower() in CLOSE:
            args, kw = args[:1], dict({k: w for k, w in kw.items() if k != "shape"}, value=v if isinstance(v, (int, float)) and v < 1.0 else -1.0)
            notes.append(f"{s!r} is no shape: the shape the hand has was closed")
        elif s == "open" and isinstance(v, (int, float)) and v >= 0.0:                     # open has no opening to set
            args, kw = args[:2], {k: w for k, w in kw.items() if k != "value"}
    if control == "move_both":
        if len(args) in (2, 4) and all(a in ("left", "right") for a in args[::2]) and all(isinstance(a, dict) for a in args[1::2]):      # move_both('left', {..}, 'right', {..})
            args, kw = [], dict(kw, **dict(zip(args[::2], args[1::2])))
        two = {k: v for k, v in zip(("left", "right"), args)}
        two.update({k: v for k, v in kw.items() if k in ("left", "right")})
        one = [k for k, v in two.items() if isinstance(v, dict) and v]
        if len(one) == 1 and all(v is None or v == {} for k, v in two.items() if k not in one):
            rest = {k: v for k, v in kw.items() if k not in ("left", "right")}
            return "move", (one[0],), dict(two[one[0]], **rest)
    if control in ("move", "press"):                                   # move('left', [..], 'down', 'left'): the manual lists fingers and palm first, then the angles
        args = list(args)
        n = 2 if control == "move" else 3
        for k in ("fingers", "palm"):
            if len(args) > n and isinstance(args[n], str):             # (three numbers in one list there are yaw, pitch, roll)
                kw.setdefault(k, args.pop(n))
        for k in ("fingers", "palm"):                                 # fingers='pinch': a hand shape in the place of a direction
            if isinstance(kw.get(k), str) and kw[k].strip().lower() in SHAPE_WORDS:
                notes.append(f"{k} is a direction: {kw.pop(k)!r} left out ({control} sets no hand shape, hand() does)")
        _pose_words(kw, notes)
    if control == "move" and ({"shape", "value"} & set(kw)) - set(fields):             # move('left', [..], shape='pinch'): the block ended there with nothing done
        given = ", ".join(k for k in ("shape", "value") if kw.pop(k, None) is not None)
        if given:
            notes.append(f"move sets no hand shape, hand() does: {given} left out")
    for k in [k for k in kw if k not in fields and k in HOW]:
        kw.pop(k)
        if k != "note":
            notes.append(f"{control} has no {k}: left out")
    return control, tuple(args), kw


RANGE = re.compile(r"(\w+) must be (a number|an integer) in \[(-?[\d.eE+-]+), (-?[\d.eE+-]+)\], got (-?[\d.eE+-]+)")


def fit(action, message, notes) -> bool:
    """The contract refused a number of the action for its range: that number is set to the nearest allowed one, in place; False when the
    refusal says something else.  A note says what was asked and what is allowed."""
    if "has no opening to set" in str(message) and action.get("value") is not None:      # hand('right', 'hook', 1) did not run (7 of 21 hooks and points of the 27B)
        notes.append(f"{action.get('shape')} has no opening to set: the value was left out")
        action.pop("value")
        return True
    m = RANGE.search(str(message))
    if not m or not isinstance(action.get(m.group(1)), (int, float)) or isinstance(action.get(m.group(1)), bool):
        return False
    k, whole, lo, hi, v = m.group(1), m.group(2) == "an integer", float(m.group(3)), float(m.group(4)), action[m.group(1)]
    if not math.isfinite(v):
        return False
    new = min(max(float(v), lo), hi)
    new = int(round(new)) if whole else new
    if new == v and type(new) is type(v):
        return False
    action[k] = new
    if abs(float(new) - float(v)) > 1e-9:
        notes.append(f"{k} {float(v):g} is outside {lo:g} .. {hi:g}, {new:g} was used")
    return True
