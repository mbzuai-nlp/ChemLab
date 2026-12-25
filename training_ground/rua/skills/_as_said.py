"""HOST2_POSE_AS_SAID=1 (default 0 = as before): the hand's pose a place's text names is asked once more in the numbers the text prints (xyz to 1 mm, angles to 1 deg), and named only when move() finds
a way to these too.

Why: the look asks the exact pose and prints it rounded.  At the furnace's hearth_3 the exact pose had a way 2 of 2 times, poses within that rounding 2 of 7; by hand the printed one stopped 82 mm before its place with
"no way around was found" 2 of 2 times and went on the second call.  run5, all labs: about 31 of 788 named poses played word for word were refused as in the way or inside.
A turn that fails so is passed over: the next turns, then the look inside the play.  When none of them does better the first exact one is named, as before.

HOST2_POSE_ROOM=1 (default 0; with HOST2_POSE_AS_SAID=1; at a furnace's slot only): passed over is also a pose at the slot's exact point at which the hand has less than TIGHT_M of air beside it.
move()'s check calls a hand up to 4 mm inside a wall clear.  At hearth_3, 27 mm from the chamber's right wall, the right hand turned 40 to 55 deg to the right met that wall 3 of 3 times on the way to the named
pose (once the crucible tipped over in the hand); at the spot 20 mm beside the point, which the look inside the play names, it was there in one move 2 of 2."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_POSE_AS_SAID"
ENV_ROOM = "HOST2_POSE_ROOM"
TIGHT_M = 0.003          # air beside the hand at the exact point below which the pose is passed over


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def room_on() -> bool:
    return on() and os.environ.get(ENV_ROOM, "0") == "1"


def air_of(sess, n, h):
    """f(point, rotation) -> air (m) of the hand alone there, None: not said; None instead of f: switched off, not a furnace's slot, or a body that does not say."""
    if not room_on() or getattr(sess, "tongs", None) is None:
        return None
    import importlib

    from . import _terms as TM
    try:
        B = importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.play_room")
    except Exception:  # noqa: BLE001 - a body without one: as before
        return None
    pics = {}

    def air(x, R):
        r = B.room(sess.bs, h, np.asarray([x], float), R, (n, f"{n}_cap"), pics)
        return None if r is None else float(r[0])
    return air


def back(xyz, ypr, H_now, R_now, x_now, grip_now) -> tuple:
    """(point, rotation) as would() takes them of the hand sent to the printed grip point xyz at the printed angles ypr (None: turned as it is now).  H_now: the hand's own turn as the angles are read from it; R_now, x_now:
    the pose of the hand as would() knows it; grip_now: its grip point as printed (unrounded).  Pure."""
    from rua.host2 import hand_words as HW

    H_now, R_now = np.asarray(H_now, float), np.asarray(R_now, float)
    H = H_now if ypr is None else np.asarray(HW.rot_ypr(*[float(a) for a in ypr]), float)
    o = H_now.T @ (np.asarray(grip_now, float) - np.asarray(x_now, float))
    return np.asarray(xyz, float) - H @ o, H @ H_now.T @ R_now


def asker(sess, d, h, v, goal_w):
    """told(turn, off) -> (point, rotation) of the pose hand_at() prints for this turn with the thing's foot off (m) from its place; None: that pose cannot be said.  None instead of told: switched off."""
    if not on():
        return None
    from rua.host2 import hand_words as HW

    from . import _facts as F

    q = sess.ad.observe(sess.bs)["hands"][h]["quat_xyzw"]
    H, (x, R), grip, there = HW.rot(q), sess.bs.hand_pose(h), F.model_xyz(sess, h), np.asarray(F.at(sess, goal_w), float)

    def told(turn, off=(0.0, 0.0, 0.0)):
        leans = turn or float(d.get("tilt") or 0.0) >= F.STANDS_DEG
        pose = F.turned_pose(sess, d, h, v, turn) if leans else (None, np.asarray(v, float))
        if pose is None or H is None:
            return None
        return back(np.round(np.asarray(pose[1], float) + there + np.array([*off, 0.0, 0.0][:3], float), 3), pose[0], H, R, x, grip)
    told.air = air_of(sess, d["n"], h)
    return told


def again(ad, bs, hand, r, told, turn, off=(0.0, 0.0, 0.0)) -> dict:
    """r, the answer for the exact pose; when that is free and the printed one is not: the answer for the printed one, marked."""
    if told is None or not r.get("free"):
        return r
    try:
        y = told(turn, off)
        s = None if y is None else ad.would(bs, hand, *y)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] _as_said: the printed pose was not asked: {exc!r}"[:300], flush=True)
        return r
    if s is None or not s.get("free"):
        return r if s is None else dict(r, **s, as_said=True)
    air = getattr(told, "air", None)
    if air is None or any(off):
        return r
    try:
        m = air(*y)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] _as_said: the air at the pose was not asked: {exc!r}"[:300], flush=True)
        return r
    return r if m is None or m >= TIGHT_M else dict(r, free=False, why="tight", as_said=True, air_mm=round(1e3 * m, 1))


def passed_over(rows):
    """The first turn whose exact pose was free and whose printed one was not; None: there is none."""
    return next((r["turn"] for r in rows or [] if r.get("as_said")), None)
