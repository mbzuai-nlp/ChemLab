"""HOST2_HELD_UPRIGHT=1 (default 0): an uncap's or a recap's container that leans in the hand by LEANS_DEG or more: the [target] line names the turn of that hand at which it stands
upright and the hand's xyz with its base centre where it stood: the sentence a place has for the thing it carries (_facts.hand_at), in the same words.

Why: a container that fell and is held again was upright in the hand afterwards 0 of 7 times in uncaps and recaps of run6 (rounds 1 to 3) and 6 of 93 in run4 and run5, where the line said "tilted 90 deg" and no
more; in places, whose line names the turn, 4 of 7 and 19 of 53.  run6: roll_deg 35, then -30: 124, then 61 deg; pitch_deg 75, 80, 95: 102 deg.  Of 36 uncaps and recaps of run5's last 8 rounds and run6 in which
the container leaned 10 deg or more in a hand 1 was done; of 29 in which it leaned 3 to 10 deg at most 17 were: below 10 deg nothing is said.

A pose is named only when move()'s own check (the arm, the room, with what the hand holds) finds a way to it, in the printed numbers too (_as_said): at the spot itself, else at the first height over it
(_clear_turn.ABOVE_M) at which there is one, and then it is said how high.  None: that is said.  Looked for again only when it lies otherwise in the hand or the robot has moved; MOST looks a step.

An open container that lay down has run out.  Where the judge counts that (_fallen.lost) nothing is said here, as after a fall; else the line says how much ran out and at which tilt (_spill.said, the words a
place has), from the largest tilt of the readings, for as long as anything is said of how it stands in the hand.  Read in the simulator, worded from the values."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_HELD_UPRIGHT"
LEANS_DEG = 10.0
MOST = 6                  # looks a step at most
SAME_M = 0.004            # the thing lies in the hand as at the last look: its two ends, seen from the hand, this near to where they were
SAME_BASE_M = 0.010       # ... and the spot where it stood, seen from the robot


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def add(sess, d) -> None:
    from . import _facts as F, _fallen as FL

    if d.get("kind") not in ("uncap", "recap") or not isinstance(d.get("of"), dict):
        return
    q, mem = d["of"], sess.reward_mem
    it = F.item(sess, q["name"])
    from . import _recap_spill as RS

    if d["kind"] == "recap" and RS.ON:                 # HOST2_RECAP_SPILL: the judge counts it: a place's words from the judge's own reading, standing or held, and nothing on how to stand it up
        q["ran"] = RS.now(sess, it["n"])
        if q["ran"]:
            return
    ran = _ran(sess, it["n"], mem)
    tilt = mem["held_most"] = max(float(q.get("tilt") or 0.0), mem.get("held_most", 0.0)) if d.get("on") is False or mem.get("held_most") else 0.0      # since its cap was first seen off
    h = q.get("hand")
    if h not in ("left", "right") or q.get("by_cap") or float(q.get("tilt") or 0.0) < LEANS_DEG or FL.lost(sess, d, it["n"]):
        return
    if ran:
        q["ran"] = ran
    elif d.get("on") is False and not (sess.ctx.get("plan") or {}).get("holds"):             # a recap: no record of what is in it; not silent, for the pose alone reads as if all were still in it
        q["open_most"] = round(tilt)
    to = FL.goal(sess, q["name"], d["kind"])
    if to is None or not hasattr(sess.ad, "would") or not hasattr(sess.ad, "stands_clear"):
        return
    key, was = _key(sess, it, h, to[0]), mem.get("held_up") or {"looks": 0}
    if was.get("key") and was["key"][0] == key[0] and max(math.dist(a, b) for a, b in zip(was["key"][1], key[1])) < SAME_M and math.dist(was["key"][2], key[2]) < SAME_BASE_M:
        q["held_up"] = was["said"]
        return
    if was["looks"] >= MOST:
        return
    q["held_up"] = look(sess, it, h, to[0])
    mem["held_up"] = {"key": key, "said": q["held_up"], "looks": was["looks"] + 1}


def _ran(sess, n, mem) -> dict | None:
    """The numbers of a spill at the largest tilt of the step's readings so far, as _spill.now gives them for a place; None: closed, empty, or nothing ran out."""
    from . import _spill as SP

    s = SP.spill(sess.inner, n, sess.ctx)
    if s and s["spills"] and s["runs_out_ml"] >= (mem.get("ran_out") or {}).get("runs_out_ml", 0.0):
        mem["ran_out"] = {k: s[k] for k in ("holds_ml", "runs_out_ml", "from_deg", "tilt_max_deg", "before")}
    r = mem.get("ran_out")
    return None if r is None else dict(r, before=not (s and s["spills"]) or bool(s["before"]))


def _key(sess, it, h, goal) -> tuple:
    """(hand, the two ends seen from the hand, the spot seen from the robot)"""
    from rua.host2 import hand_words as HW
    from . import _facts as F

    A, g = np.asarray(HW.rot(sess.ad.observe(sess.bs)["hands"][h]["quat_xyzw"]), float), np.asarray(F.model_xyz(sess, h), float)
    return h, [[float(c) for c in A.T @ (np.asarray(F.at(sess, it[k]), float) - g)] for k in ("base", "top")], [float(c) for c in F.at(sess, goal)]


def look(sess, it, h, goal) -> dict:
    """{"hand", "ypr", "xyz", "up_mm"} of the first pose with it upright over goal (env frame) to which move() finds a way; {"hand", "none_mm": up to how high was looked}: there is none."""
    from . import _as_said as AS, _clear_turn as CT, _facts as F

    v = np.asarray(F.model_xyz(sess, h), float) - np.asarray(F.at(sess, it["base"]), float)
    goal, told = [float(c) for c in goal], AS.asker(sess, it, h, v, goal)
    for u in (0.0, *CT.ABOVE_M):
        for turns in (CT.TURNS_DEG, CT.FINE_DEG + CT.FURTHER_DEG):
            b = CT.beside(sess.inner, sess.bs, sess.ad, it["n"], h, goal, [(0.0, 0.0, u)], turns)
            b = b and AS.again(sess.ad, sess.bs, h, b, told, b["turn"], b["off"])
            pose = F.turned_pose(sess, it, h, v, b["turn"]) if b and b["free"] else None
            if pose is not None:
                xyz = pose[1] + np.asarray(F.at(sess, goal), float) + np.array([0.0, 0.0, u])
                return {"hand": h, "ypr": [float(a) for a in pose[0]], "xyz": [round(float(c), 3) for c in xyz], "up_mm": round(1e3 * u)}
    return {"hand": h, "none_mm": round(1e3 * CT.ABOVE_M[-1])}


def text(now, ml) -> str:
    """What the [target] line gets, from the recorded values alone; ml: the line's own way to write an amount."""
    from . import _recap_spill as RS

    q = now.get("of") if isinstance(now.get("of"), dict) else {}
    u, s = q.get("held_up"), RS.said(q["ran"], ml) if q.get("ran") else ""
    if q.get("open_most"):
        now_ = round(float(q.get("tilt") or 0.0))
        s = "; it is open, " + (f"was seen tilted {q['open_most']} deg in this step" if q["open_most"] > now_ else f"tilted {now_} deg now") + ": whether and how much ran out is not measured in this step"
    if not u:
        return s
    if u.get("xyz") is None:
        return s + f"; upright in the {u['hand']} hand as that hand holds it now: no pose to which a way was found, where it stood or up to {u['none_mm']} mm over that"
    y, p, r = (f"{a:g}" for a in u["ypr"])
    there = "where it stood" if not u["up_mm"] else f"{u['up_mm']} mm over where it stood"
    return s + (f"; it would stand upright with the {u['hand']} hand at yaw_deg {y}, pitch_deg {p}, roll_deg {r}; turned so, its base centre is {there} when that hand's xyz is "
                f"[{', '.join(f'{c:.3f}' for c in u['xyz'])}]")
