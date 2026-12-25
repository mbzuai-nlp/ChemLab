"""WITHDRAWN 12-24 13:29: leave HOST2_HELD_ROOM at 0.  By hand the lower grips it was built to name touch the stand (303 mm over the tip: 14 and 19 N on the middle finger, 2 of 2; 290 mm: not taken,
0 of 1).  Its first count was too small: lab 1's hood, begun with the pipette in its stand: 3 done of 35, not 2 of 12.  What it did:

HOST2_HELD_ROOM=1, default 0: the place on a pipette at which the text says it is held is one from which the whole arm gets through the step.

A pipette stands in its stand and the text names "its held place (the point of it that a hand is planned to hold)": one fixed point of the asset, 323 mm over the tip of a 10 mL pipette.  Under the front of
lab 1's fume hood no hand gets over a 100 mL bottle with it there, however turned; 20 mm lower on the same handle both do, turned as the text's own lines have it (the robot's model in the saved room, 12-24
11:36).  From the stand 2 of 28 tries were done there (run4 41-61, run5, whole tasks alone); the policy goes to the named point.  Where the pipette is given into the hand the helper has asked for room
already and holds it lower: 40 of 49 delivered.

Here the named point is the highest place on the handle (from the asset's own point down in STEP_M, the grip point staying on the handle: skills/_tool_room.py handle_low) at which one of the two hands, the
fingers forward and the palm to the robot's middle, has room where the pipette stands, and gets with it over the source, into it, up, level over the receiver and into it (as it took it; where that is at no height, turned
about the upright by up to 90 deg): trunk, arm, palm and the tool against
the room as it is, the wheels where they are (rua/bodies/<body>/startway.py).  Where no such place is on the handle, or the body cannot say, the asset's own point stays.  Asked once a verb, before the first
line; every place the text derives from the point moves with it.  Only words: no judge reads it, a hand may take the tool anywhere, nothing moves."""
from __future__ import annotations

import importlib
import os
import time

import numpy as np

SETTING = "HOST2_HELD_ROOM"
STEP_M = 0.02
OPEN_MM = (40, 56, 80, 126)      # the pinch at the stand: it has room at one of these at least
TURNS = (30, -30, 60, -60, 90, -90)      # about the upright, over the vessels: asked only where the hand as it takes the tool gets through at no height
ASK_S = 6.0                      # all heights together; then the asset's own point


def on() -> bool:
    return (os.environ.get(SETTING) or "0") not in ("0", "")


def heights(long_m, low_m) -> list:
    """How far below the asset's point, m: 0, STEP_M, .. and the last place on the handle."""
    if low_m is None or low_m >= long_m - 1e-3:
        return [0.0]
    d = [round(float(s), 4) for s in np.arange(0.0, long_m - low_m - 1e-6, STEP_M)]
    return d + ([round(float(long_m - low_m), 4)] if long_m - low_m - d[-1] > 0.005 else [])


def ways(sess, tu, grip, tip, side, left_s, turns=(0,)) -> str:
    """'' when the hand `side`, fingers forward, palm to the robot's middle, its pinch at grip (env frame) on the tool where it stands, has room there and gets the tool through all its strokes, in each
    of them turned about the upright by one of `turns` (deg); else why not (of the first turn)."""
    from rua.host2 import hand_words as HW
    from rua.host2.labtask import startway as SW
    from rua.isaac import observe as OB
    from rua.skills import _facts as F, _tool_words as TW

    bs, inner = sess.bs, sess.inner
    pairs, off = SW.pairs(tu, inner), F.closing(sess).of_hand(F.shape_points(sess)["pinch"], side)
    if not pairs:
        raise LookupError("no vessel's inside is known")
    R = HW.rot(HW.orientation({"fingers": "forward", "palm": "left" if side == "right" else "right"}, [0.0, 0.0, 0.0, 1.0]))
    xyz = HW.shift([float(c) for c in F.at(sess, grip)], HW.quat(R), off, -1.0)
    room = sess.ad.openings(bs, side, {"pinch": (xyz, R)}, {"pinch": OPEN_MM})
    if room is None:
        raise LookupError("this body does not say where its hand has room")
    if not room.get("pinch"):
        return "no " + ("room for the open hand where the tool stands" if "pinch" in room else "way of the arm to where the tool stands")
    prim = lambda v: v if isinstance(v, str) else v[1]      # noqa: E731
    leave = [prim(bs.objects[n]) for n in dict.fromkeys(inner.scene.containers.get(c) for p in pairs for c in p[:2]) if n in bs.objects]
    o0, RA = np.asarray(OB.env_origin(inner), float), np.asarray(bs.RA, float)
    Rh, ph = RA @ np.asarray(R, float), RA @ np.asarray(xyz, float) + np.asarray(bs.oA, float)
    way = importlib.import_module(type(bs).__module__.rsplit(".", 1)[0] + ".startway").Way(bs, side, [prim(bs.objects[tu.name])], took=(Rh, ph), leave=leave)
    d, rise = ph - (o0 + np.asarray(tip, float)), np.array([0.0, 0.0, float(grip[2]) - float(tip[2])])
    for pair in pairs:
        up = 0.0
        if TW.clear_on():                                     # the level the text will name (HOST2_WAY_CLEAR)
            a, b = (np.asarray(F.at(sess, (float(p[0]), float(p[1]), max(pair[3], pair[5]) + SW.RIM_M)), float) + rise for p in (pair[2], pair[4]))
            up = next((u for u in TW.HIGHER_M if TW.between(sess, tu.name, a, b, rise, u, pair[:2]) is None), 0.0)
        Z = [np.array(HW.rot_ypr(t, 0.0, 0.0), float) for t in turns]
        say = way.walk([(z @ Rh, [(o0 + np.asarray(p, float) + z @ d, deep) for p, deep in SW.places(pair, up)]) for z in Z], left_s())
        if all(w for w, _i in say):
            return f"{pair[0]} to {pair[1]}: {say[0][0]}"
    return ""


def ask(sess, tu, grip, tip, low_m) -> dict:
    """{"low_m": how far below the asset's point, "side": the hand found, "why": {(mm, side): what is wrong}, "s"}"""
    t0, why = time.perf_counter(), {}
    left = lambda: ASK_S - (time.perf_counter() - t0)      # noqa: E731
    for turns in ((0,), TURNS):
        for s in heights(float(grip[2]) - float(tip[2]), low_m):
            for side in ("right", "left"):
                if why.get((round(1e3 * s), side), "").startswith("no "):
                    continue
                if left() <= 0.0:
                    return {"low_m": 0.0, "side": None, "why": why, "late": True, "s": round(time.perf_counter() - t0, 2)}
                w = ways(sess, tu, [float(grip[0]), float(grip[1]), float(grip[2]) - s], tip, side, left, turns)
                if not w:
                    return {"low_m": s, "side": side, "turned": len(turns) > 1, "why": why, "s": round(time.perf_counter() - t0, 2)}
                why.setdefault((round(1e3 * s), side), w)
    return {"low_m": 0.0, "side": None, "why": why, "s": round(time.perf_counter() - t0, 2)}


def point(sess, tu, grip, tip, axis, h=None):
    """The held place the text names (env frame): grip, or lower on the handle.  h: the hand that holds the tool (then nothing is asked: the text has that hand's own place)."""
    from rua.skills import _held_up as HU                    # HOST2_HELD_UP: higher, where a finger would come to rest on the stand
    if HU.on():
        return HU.point(sess, tu, grip, tip, axis, h)
    if not on() or getattr(tu, "verb", None) != "pipette" or not isinstance(getattr(sess, "reward_mem", None), dict):
        return grip
    was = sess.reward_mem.get("held_room")
    if was is None or was["tool"] != tu.name:
        if h is not None or not getattr(tu, "docked0", False) or float(axis[2]) < 0.98:
            return grip                                        # not before the tool stands there: the point is chosen where the grip still is
        from rua.skills._tool_room import handle_low
        try:
            r = ask(sess, tu, [float(c) for c in grip], [float(c) for c in tip], handle_low(tu.tool))
        except Exception as exc:  # noqa: BLE001 - a point for a line, never the end of a verb's opening
            print(f"[held_room] {type(exc).__name__}: {exc}"[:200], flush=True)
            r = {"low_m": 0.0, "why": {"error": f"{type(exc).__name__}: {exc}"[:200]}}
        was = sess.reward_mem["held_room"] = dict(r, tool=tu.name)
    if not was["low_m"]:
        return grip
    g, w = np.asarray([float(c) for c in grip], float), np.asarray([float(c) for c in tip], float)
    out = g + (w - g) / np.linalg.norm(w - g) * was["low_m"]
    return out if isinstance(grip, np.ndarray) else type(grip)(float(c) for c in out)
