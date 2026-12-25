"""Where the thing a verb works on stands NOW: the line "[target] ..." the driver prints after every turn (rua/host2/step_session.py).

measure(sess, r, terms) -> plain values, read on the simulator's main thread as part of POST /rua/x/reward (its key "now"; no call of its
own): the judge's read-out r, the reward's terms and the helpers of the start facts (rua/skills/_facts.py), so the line has the same
truth and the same words as the facts at the start.  Positions are in the action frame of now.
text(now) -> the line, or "".  Pure: made from the recorded values alone.

Facts only: no phi, no stage, no verdict, no advice."""
from __future__ import annotations

import math
import os
import re

from rua.host2 import told_plain as TP

from . import _hold_why as _HW
from . import _on_its_own as _OO
from ..host2 import let_fall as _LF
from . import _named_now as _NN

JOINT, TURN = ("door", "part", "knob"), ("valve", "regulator")
MOVED_MM = 2.0            # a thing that stands less than this from where it stood has not been moved
CLEAR_MM = 5.0            # more air than this under a thing: it does not stand there
HAND_NEAR_M = 0.30        # a hand whose grip is farther than this from the thing is not named


# ---------------------------------------------------------------------------------------------------------- the host's side
def measure(sess, r, terms) -> dict | None:
    cls = sess.step.get("verb_class")
    kind = "joint" if cls in JOINT else "turn" if cls in TURN else "tool" if cls in ("pipette", "scrape") else cls
    fn = _MEASURE.get(kind)
    if fn is None:
        return None
    here = getattr(sess, "_in_body_frame", None) or (lambda go: go())                # the action frame of this robot, as when the start facts are written
    d = here(lambda: fn(sess, r, terms or {}))
    if d:
        d = dict(d, kind=kind)
        from rua.skills import _pose
        if _pose.on():                                             # HOST2_HAND_POSE: one full pose of a hand at the thing as it stands now
            try:
                here(lambda: _pose.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["pose_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.skills import _band
        if _band.on():                                             # HOST2_GRIP_BAND: the heights at which thumb and finger press on the side, for the hand as it is turned now
            try:
                here(lambda: _band.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["band_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.skills import _low_now
        if _low_now.on():                                          # HOST2_LOW_AS_NOW: a hand as it is turned now gets below the thing's top in no shape
            try:
                here(lambda: _low_now.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["low_now_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.skills import _no_hold
        if _no_hold.on():                                          # HOST2_LOST_LYING: it lies flat and is too thin for this hand
            try:
                here(lambda: _no_hold.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the reading stands without it
                d["no_hold_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.skills import _fallen
        if _fallen.on():                                           # HOST2_FALLEN_SAYS: it fell in this step: from which height above its base a hand can have it upright where it belongs
            try:
                here(lambda: _fallen.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["fallen_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.skills import _held_upright
        if _held_upright.on():                                     # HOST2_HELD_UPRIGHT: the container of an uncap or a recap leans in the hand: the turn of that hand at which it stands upright where it stood
            try:
                here(lambda: _held_upright.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["held_upright_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.skills import _turn_over
        if _turn_over.on():                                        # HOST2_TURN_OVER: how far the hand that has the cap turns it in one grip, for the turns of that hand still to be chosen
            try:
                here(lambda: _turn_over.add(sess, d))
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["turn_over_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        from rua.host2 import not_opened as _NO
        if _NO.judged():                                           # HOST2_NOT_OPENED=2: what is still between fingers that have not opened
            try:
                _NO.add(sess, d)
            except Exception as exc:  # noqa: BLE001 - the line stands without it
                d["not_opened_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return d or None


def _joint(sess, r, _t):
    from rua.skills import _facts as F

    if r.get("value") is None or r.get("goal") is None:
        return None
    iid, j = r["instrument"], r["joint"]
    g = sess.step.get("gesture") or {}
    q = sess.reward_mem.get("now_part")
    if q is None:                                                  # the part's shape once a verb: its grip at any joint value from it
        q = sess.reward_mem["now_part"] = F.part_geometry(sess, iid, j, unit=g.get("unit") or iid)
    d = {"name": f"{g.get('part') or (j[:-6] if str(j).endswith('_joint') else j)} of {g.get('unit') or iid}", "slides": q.get("type") == "prismatic",
         "value": float(r["value"]), "asked": float(r["goal"]), "tol": r.get("tol")}
    if q.get("grip") or q.get("edge"):
        d["at"], d["what"] = F.at(sess, q["at"](d["value"])), "its grip" if q.get("grip") else "its edge away from the hinge"
    if sess.step.get("verb_class") == "door":                      # 12-22: which way it goes from here, its free edge, the hands near it and on it
        from rua.skills.door import facts as DF
        try:
            d.update(DF.now_of(sess))
        except Exception:  # noqa: BLE001 - the line goes without them
            pass
        if "wider" in r:                                           # (skills/door/wide.py): the judge's own word; which way it goes back to the asked value is no longer asked
            d = {k: x for k, x in d.items() if k not in ("goes", "side", "there", "fits", "flat")}
            d["wider"] = r["wider"]
    return d


def _turn(sess, r, _t):
    from rua.skills import _facts as F

    if r.get("turned_deg") is None or not r.get("need_deg"):
        return None
    wheel, up = r.get("part") == "handwheel", float(r.get("sense") or 1) > 0
    # 12-22: the wheel's axis stands, the knob's lies: its positive turn is clockwise seen from its front (the facts say so; here it read "counter-clockwise, seen from above")
    d = {"name": f"{'handwheel' if wheel else 'adjusting knob'} of {r.get('cylinder')}", "turned": float(r["turned_deg"]) * float(r.get("sense") or 1),
         "asked": float(r["need_deg"]), "ccw": up == wheel, "seen": "from above" if wheel else "from its front", "ok": r.get("success")}
    if r.get("shut_deg") is not None:                              # 12-22: a wheel to be closed is judged by where it stands
        d["stands"], d["shut"] = float(r["value_deg"]), float(r["shut_deg"])
    if r.get("goal_deg") is not None:                              # HOST2_REG_PRESSURE: a knob judged by the pressure it sets
        d["stands"], d["knob_band"], d["set_bar"] = float(r["value_deg"]), r["goal_deg"], float(r["set_bar"])
    box = sess.reward_mem.get("turn_box")
    if box is not None:
        from rua.skills import _reward as RW
        c, _R, _h = RW.link_box(sess.inner, sess.inner.env.scene["valvehead_" + str(r.get("cylinder"))], r.get("joint"), {"mem": sess.reward_mem})
        d["at"] = F.at(sess, c)
        if os.environ.get("HOST2_TRUE_WORDS", "0") == "1":        # the box of the whole link (knob with its stem) has its middle 15 mm behind the knob's, 6 mm under the wheel's: the facts name one point, this line another
            d["at"] = F.at(sess, _part_middle(sess, r.get("cylinder"), "handwheel" if wheel else "knob", c))
    return d


def _part_middle(sess, cid, part, other):
    """The middle of a cylinder's wheel or knob (world) as the start facts give it (rua/skills/_facts.valve, regulator/facts.py); `other` when the scene has none."""
    try:
        import numpy as np

        from matterix_tasks.chemlab_embodied import scene_more as SMO
        sc = sess.inner.scene
        o, yaw = sc.cylinder_pose(cid)
        k, s = math.cos(yaw), math.sin(yaw)
        return np.asarray(o, float) + np.array([[k, -s, 0.0], [s, k, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(SMO.cylinder_parts(sc.cylinders[cid][0])[part], float)
    except Exception:  # noqa: BLE001 - the box's middle, as before
        return other


SHIFT_TOLD = os.environ.get("HOST2_SHIFT_TOLD", "0") in ("1", "2")
SHIFT_BY_KIND = os.environ.get("HOST2_SHIFT_TOLD", "0") == "2"
#   12-23: the line of uncap and recap named how far the container stands from where it stood and not that this is no fault: of 49 recaps with the cap fully on (run2, run3)
#   35 let go and were OK, all 35; 14 put the shifted bottle back: 9 OK, 3 tipped, 2 still held.  1: ", 15 mm from where it stood (up to 71 mm is no fault)".  Read on the host.
#   2: the number with each place's own circle instead of 75 mm for every one.  1 says nothing where a cap's pad or a next cell is 75 mm away or less: never in run4 at the
#   quant rack's cells and at 5 bottles (std_cu_1000, std_zn_1000, rinse_water_rx, acid_2pct_bench, dodecane_100ml); 16 recaps there with the cap on: 6 acted again, 13 done; where it was told 2 of 82, 82 done.


def shift_ok(p0, key0, places) -> float | None:
    """mm that a container which stood at p0 (its base) at the place key0 may stand away from there, whichever way, and is still at that place as the judges read it (_loc_key of the lab's
    where(): the nearest place on its level, 300 mm at most; within a place's own circle, 75 mm at most, that place).  places: [(m beside p0, m over or under it, key, is it a pad for caps)]."""
    level = [(d, k, cap) for d, dz, k, cap in places if dz < 0.025]
    own = min((d for d, k, cap in level if k == key0 and not cap), default=None)
    if own is None or key0 is None:
        return None
    other = [d for d, k, cap in level if cap or k != key0]
    return max(0.0, 1e3 * min([0.300 - own] + [min(d - 0.075, 0.5 * (d - own)) for d in other]))


def circle(kind, radius_m, seat_tol_m=None, own=False) -> float:
    """m around a place within which the lab's where() (executor.py) takes a thing for being there, by the place's kind; for its own place (own) only the kinds whose number no setting makes smaller, else 0."""
    c = max(0.01, 0.075 - radius_m) if kind == "pad" else 0.05 if kind == "storage" else 0.04
    if own:
        return c if kind in ("pad", "storage", "holder") and not seat_tol_m else 0.0
    return max(c, 2.0 * float(seat_tol_m or 0.0))


def shift_ok_by_kind(p0, key0, places) -> float | None:
    """shift_ok with the circles themselves; places: [(m beside p0, m over or under it, key, is it a pad for caps, its circle, its circle as the thing's own place)].  Whichever way the container goes by
    less than this, where() still names its own place: against each other place, either that one's circle does not reach it and its own is the nearer (a cap's pad is never the nearest place), or it is
    still inside its own circle and nearer to it."""
    level = [q for q in places if q[1] < 0.025]
    mine, best = [q for q in level if q[2] == key0 and not q[3]], None
    for d0, *_, c0 in mine if key0 is not None else ():
        lim = 0.300 - d0
        for d, _dz, k, cap, c, _o in level:
            if cap or k != key0:
                half = 0.5 * (d - d0)
                lim = min(lim, max(d - c if cap else min(d - c, half), min(c0 - d0, half)))
        best = max(best or 0.0, 1e3 * lim)
    return best


def _shift_ok(sess, it, p0) -> float | None:
    from rua.isaac.checks import _loc_key

    out = []
    for t in sess.inner._candidate_targets(it["n"]):
        if t is not None and getattr(t, "rest_w", None) is not None:
            c = [float(x) for x in t.rest_w]
            cap = str(t.key).startswith("cap_pad:")
            if cap or getattr(t, "world_loc", None):
                out.append((math.dist(c[:2], p0[:2]), abs(c[2] - p0[2]), None if cap else _loc_key(dict(t.world_loc)), cap))
                if SHIFT_BY_KIND:
                    from rua.skills._reward import spec_of
                    r = float(spec_of(sess.inner, it["n"]).get("radius_m", 0.03))
                    st = (getattr(t, "grasp", None) or {}).get("seat_tol_m") if getattr(t, "item_rot_w", None) is not None else None
                    out[-1] += (circle(t.kind, r, st), circle(t.kind, r, st, own=True))
    return (shift_ok_by_kind if SHIFT_BY_KIND else shift_ok)(p0, _loc_key(sess.ctx.get("where0")), out)


def _carry(sess, n, h) -> dict:
    """{"carry": the share of its weight the robot carries} for a thing in a hand that does not hold it alone (HOST2_ONE_WORD); else {}."""
    from rua.host2 import one_word as OW

    c = OW.of_hand(sess, n, h) if h else None
    return {} if c is None else {"carry": c}


def _pair_up(sess, n) -> str | None:
    """HOST2_PAIR_UP=1 (default 0; needs HOST2_CAP_AND_GLASS=1): the hand that has a closed vessel with air under it between its thumb and its fingers, the one on the glass, the other on the
    cap, while something beside it still touches it.  gripped() asks for both on one body, so the vessel read "in no hand, leaning on or hanging in <rack>, 98 mm of air under its lowest point" in the feedback
    whose [state] said that it was between them: 12 such lines of run4 (14 to 111 mm up); the next reply opened that hand 6 times and set it down again twice."""
    if os.environ.get("HOST2_PAIR_UP", "0") != "1":
        return None
    from rua.host2 import cap_and_glass as CG

    return next((h for h in ("left", "right") if CG.each_on(sess, h).get("one_piece") == n), None)


def _thing(sess, cid) -> dict:
    """A container now: base centre (action frame), how it stands, in which hand, on what, how far from where it stood when the verb began."""
    from rua.skills import _facts as F
    from rua.skills import _reward as RW

    it = F.item(sess, cid)
    p0 = sess.reward_mem.setdefault(("now0", cid), [float(c) for c in it["base"]])
    d = {"name": cid, "at": F.at(sess, it["base"]), "tilt": it["tilt"], "up_mm": 1e3 * (float(it["base"][2]) - p0[2]),
         "side_mm": 1e3 * math.dist([float(c) for c in it["base"][:2]], p0[:2]), "hand": F.hand_of(sess, it), "held": bool(it["held"])}
    if not (d["held"] or d["hand"]):
        d["how"] = RW.standing(sess.inner, it["n"])
        d["on"], d["gap_mm"] = ("", 0.0) if d["how"] == "floor" else _on(sess, it["n"], it["where"])
        if d["gap_mm"] > CLEAR_MM and air_says():
            d["kept_by"] = _kept_by(sess, it["n"])
        if (u := _OO.held_up(sess.inner, it["n"], least=_OO.NAMED_DEG)) is not None:       # (HOST2_ON_ITS_OWN)
            d["leans_on"] = u
        if _LF.set_on() and (mm := _LF.fell_mm(sess, it["n"])):                            # (HOST2_SET_DOWN)
            d["fell_mm"] = mm
        by = F.holder(sess, f"{it['n']}_cap") if (it.get("cap") or {}).get("on") else None
        if by and d["gap_mm"] > CLEAR_MM:                              # a closed container lifted by its cap
            d["hand"], d["by_cap"] = by, True
            if os.environ.get("HOST2_CAP_HANGS", "0") == "1":              # the state line's own reading of what lies under it
                from rua.host2 import below_it as BI
                try:
                    d["below"] = BI.of(sess, f"{it['n']}_cap")
                except Exception:  # noqa: BLE001 - the line stands with gap_mm
                    pass
        elif d["gap_mm"] > CLEAR_MM and (h := _pair_up(sess, it["n"])):
            d["hand"] = h
    d.update(_carry(sess, it["n"], d["hand"]))
    w = getattr(sess, "ctx", {}).get("hold_watch")
    if w is not None and w.n == it["n"] and not w.had and (d["held"] or d["hand"]) and not w.carried():      # 12-23 (HOST2_HELD_STEADY): fingers round a tube that still stands have it "in the hand"
        d["only_gripped"] = True                                                                             # by one reading of the contacts; the judge says no, and so does the line
        if w.touched() and math.hypot(*w.push()) >= w.ALONE_N:                                               # 12-23 (HOST2_HELD_ALONE): what else touches it, by the lab's own names, and how hard
            d["touches"], d["push_n"] = list(dict.fromkeys(_called(k) for k in w.by()))[:3], math.hypot(*w.push())
        elif (y := _HW.of(sess, w, _called)):                                                                # HOST2_HOLD_WHY: nothing touches it now: what was measured in the 0.5 s
            d["why"] = y
    elif w is not None and w.n == it["n"] and not w.had and w.alone and (d["held"] or d["hand"]) and (off := _not_now(w)):       # (HOST2_IN_HAND_NOW)
        d["not_now"] = dict(off, by=list(dict.fromkeys(_called(k) for k in w.by()))[:3])
    elif w is not None and w.n == it["n"] and not w.had and w.alone and (d["held"] or d["hand"]) and os.environ.get("HOST2_TOUCH_NOW", "0") == "1" and math.hypot(*w.push()) >= w.ALONE_N:
        # (d["hand"]: 12-23: held() says no from 0.3 N on, so a touch of 0.05 N was told and one of 4 N was not)
        d["touch_now"] = (list(dict.fromkeys(_called(k) for k in w.by()))[:3], math.hypot(*w.push()))      # 12-23: clear while the arm moved, against a neighbour where it stopped:
    return d                                                                                                #   "in the hand", and the verdict of the next half second said no (4 of about 220 picks of run3)


def _not_now(w) -> dict | None:
    """HOST2_IN_HAND_NOW=1 (default 0; the pick, needs HOST2_HELD_ALONE=1): which of the three things the judge samples (HoldWatch._read: a hand grips it, that hand carries
    more than half of its weight, nothing else touches it) does not hold at this moment, though each held for the greater part of the last 0.5 s.  That half second is the end of the motion; the verdict's
    is the half second after it.  run4 until 23:47: of 1,291 picks "in the hand" at the last line before done() 12 were judged not in it; in 6 of them the readings on record said so already (held() no: 4,
    "touches X now": 2), and in 1 of the 1,279 good ones.  (Whether the hand carries its weight at that moment is in no record.)  Text only: verdict and reward are read as before."""
    if os.environ.get("HOST2_IN_HAND_NOW", "0") != "1":
        return None
    grips, bears, free = w._read()[:3]
    return None if grips and bears and free else {"grips": bool(grips), "bears": bool(bears), "free": bool(free), "push_n": math.hypot(*w.push())}


def _not_now_words(d) -> str:
    """'touches antonpaar_autosorb6100 (3.44 N)'; more than one of the three: joined."""
    o, s = d["not_now"], []
    if not o["free"]:
        s.append(f"touches {' and '.join(o['by']) or 'something beside the hand'} ({o['push_n']:.2f} N)")
    if not o["grips"]:
        s.append("no hand grips it")
    elif not o["bears"]:
        s.append("the hand carries less than half of its weight")
    return ", ".join(s)


def air_says() -> bool:
    """HOST2_AIR_SAYS=1 (default 0): a thing in no hand with air under it: what else touches it is named.  "in no hand, 33 mm of air between it and what is under it" stood for a tube
    that hung crooked in its holder: in 72 verbs of the exams of 12-23 and of run3; models read it as "it will fall, catch it", "hangs free", "no longer in the holder"."""
    return os.environ.get("HOST2_AIR_SAYS", "0") == "1"


def _kept_by(sess, n) -> list:
    """the lab's names of what pushes on it besides this robot, at most two; [] = nothing found, or no reading for this thing here"""
    from rua.skills import _in_hand as IH

    try:
        f = [float(c) for c in sess.ad.pushed_by_else(sess.bs, n)]
        # a thing that has come to rest sleeps in the physics and its contacts read 0.0 N (a tube hanging in its rack): then what its own outline, 1 mm larger, meets where it is
        got = IH.beside(sess, n, f) if math.hypot(*f) >= IH.ALONE_N else IH.beside(sess, n, [0.0, 0.0, 1.0], less_m=-0.001, by_m=0.0)
        return list(dict.fromkeys(_called(k) for k in got))[:2]
    except Exception:  # noqa: BLE001 - the line stands without it
        return []


def _at(sess, n, where) -> str:
    """The lab's name of the place a thing is at.  12-24: with HOST2_TRUE_SEATS=1 a seat's judge has the seat's own numbers, the lab's location rule still 40 mm: a cuvette on the floor 24 to 39 mm
    beside the photometer's cell (27 of 27 done ones of run4) read "stands upright at hach_dr6000:cell".  Off the step's own seat by those numbers it is told as beside, above or below it."""
    from rua.skills import _facts as F

    try:
        from rua.host2 import true_seat as TS
        to, loc = (sess.ctx.get("plan") or {}).get("to"), where[0]
        if (TS.on() and to and isinstance(loc, dict) and all(loc.get(k) == to.get(k) for k in ("instrument", "slot", "place", "position")) and getattr(getattr(sess, "tongs", None), "TX", None) is None
                and not (len(where) > 2 and isinstance(where[2], dict) and where[2].get("nearest")) and F.item(sess, sess.ctx["container"])["n"] == n):
            from rua.skills import _reward as RW
            t = sess.inner.scene.target(dict(to), sess.ctx["container"])
            q, a, b = TS.limits(sess.inner, n, t, to), RW.base_point(sess.inner, n), [float(c) for c in t.rest_w]      # measured as the judge does (true_seat.check)
            if q:
                side, up = 1e3 * math.dist([float(c) for c in a[:2]], b[:2]), 1e3 * (float(a[2]) - b[2])
                if side > 1e3 * q["side"]:
                    return f"beside {where[1]} ({num(side)} mm from its centre)"
                if abs(up) > 1e3 * q["up"]:
                    return f"{num(abs(up))} mm {'above' if up > 0 else 'below'} {where[1]}"
    except Exception:  # noqa: BLE001 - the lab's own words
        pass
    return F.at_place(where)


def _on(sess, n, where) -> tuple:
    """(words, mm of air): what a thing out of the hand stands or lies on - the lab's own name of the place, else what is straight under it and how
    far down that is."""
    from rua.isaac import checks as CH

    own = bool(where and where[0] is not None and where[1] and "unknown" not in str(where[1]))
    if own and not (len(where) > 2 and isinstance(where[2], dict) and where[2].get("nearest")):
        return _at(sess, n, where), 0.0
    p, q = sess.inner.pose(n)
    low = CH.lowest_z(CH._local_corners(sess.inner, n), p, q)
    s = CH.support_under(sess.inner, n, p, low) if low is not None else None
    if not s or s[1] is None:
        return (_at(sess, n, where) if own else ""), 0.0
    k = sess._key_of_path(s[1]) if hasattr(sess, "_key_of_path") else None
    k = _called(str(k or "/".join(str(s[1]).split("/")[-3:])))
    gap = max(0.0, 1e3 * (float(low) - float(s[0])))
    if own and gap <= CLEAR_MM:
        return _at(sess, n, where), gap
    return "on " + k, gap


def stands_where(sess, n) -> str:
    """(HOST2_TRUE_WORDS, found by an earlier check): "on mt_xpr204e:pan" for a thing that has just left a hand and stands upright on something; "" otherwise.  "the right hand no longer holds X" was the
    line of a good landing too, 264 of run3's 495 placements, with X standing in its place between the fingers."""
    from rua.skills import _facts as F
    from rua.skills import _reward as RW

    if os.environ.get("HOST2_TRUE_WORDS", "0") != "1" or str(n).endswith("_cap"):
        return ""
    try:
        if RW.standing(sess.inner, n) != "up" or float(sess.inner.tilt_deg(sess.inner.pose(n)[1])) >= 3.0:
            return ""
        on, gap = _on(sess, n, F.item(sess, n)["where"])
        return on if on and gap <= CLEAR_MM else ""
    except Exception:  # noqa: BLE001 - the sentence as before
        return ""


def _called(k) -> str:
    """The lab's word for a scene key: a pad's -> the place's own name (analysis_pad:P6), the room's own surfaces, else the key of the thing."""
    from rua.host2.manual import agent_facts
    from rua.skills import _small_column as SC                          # HOST2_SMALL_COLUMN: "right below it rua_rests"

    if (w := SC.named(k)) != str(k):
        return w
    if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" and k.startswith("robot"):        # scene.BODY_KEY: "lies (tilt 90 deg) on robot_twohand" was read as the bench
        return "the robot itself"
    if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" and k.startswith("stub_pad_"):    # "lies on stub_pad_fume_hood" (a cap laid beside Parr's P2)
        return "the pad of the tube ends"
    k = agent_facts("Prop_" + k if k.startswith("pad_") else k)
    return "the bench or a shelf" if "the room's" in k or k.split("/")[0] in ("L6", "Geometry", "Dressing") else k.split("/")[0]


def hands_from(sess, p, body=None) -> list:
    """[{hand, grip, to, on}] of the hands within HAND_NEAR_M of a point p (action frame), the nearest first: grip = the hand's grip
    point (_facts.model_xyz: the hand's xyz in the state), to = p less it, on = [[part of the hand, N]] what of it presses on
    the scene body `body` now."""
    from rua.skills import _facts as F
    from rua.skills import _reward as RW

    ad, bs = getattr(sess, "ad", None), getattr(sess, "bs", None)
    if ad is None or not hasattr(ad, "grasp_w"):
        return []
    o0, out = sess._o0(), []
    for h in ad.hands(bs):
        try:
            g = F.model_xyz(sess, h)                                   # the point the state and every call name; of a closed hand mouth_w lay 30 .. 45 mm beside it
        except Exception:  # noqa: BLE001 - a body that shows no hands' state
            g = F.at(sess, [float(a) - float(b) for a, b in zip((ad.mouth_w if hasattr(ad, "mouth_w") else ad.grasp_w)(bs, h), o0)])
        to = [float(a) - float(b) for a, b in zip(p, g)]
        if math.hypot(*to) <= HAND_NEAR_M:
            out.append({"hand": h, "grip": g, "to": to, "on": []})
    if out and body:
        for c in RW.touches_of(sess)():
            row = next((d for d in out if d["hand"] == c["hand"]), None)
            if row is not None and c.get("item") == body and c.get("link") and float(c.get("n") or 0.0) >= 0.3:             # 0.3 N: the lab's own bound for a digit that presses
                name = re.sub(r"^(left|right)_(hand_)?|_link$", "", str(c["link"])).replace("_", " ")
                old = next((x for x in row["on"] if x[0] == name), None)
                if old is None:
                    row["on"].append([name, float(c["n"])])
                else:
                    old[1] += float(c["n"])
    return sorted(out, key=lambda d: math.hypot(*d["to"]))


def _pick(sess, _r, t):
    from rua.isaac import checks as CH

    from rua.skills import _facts as F

    cid = sess.ctx["container"]
    d = _thing(sess, cid)
    try:                                                               # 12-22: its middle, from where each near hand holds to that, what of the hand touches it
        it = F.item(sess, cid)
        hi = it["cap"]["hi"] if it.get("cap") and it["cap"]["on"] else it["top"]
        d["top"], d["mid"] = F.at(sess, hi), F.at(sess, [0.5 * (float(a) + float(b)) for a, b in zip(it["base"], hi)])
        d["hands"] = hands_from(sess, d["mid"], CH.scene_name(sess.inner, cid))
        d["between"], d["r"] = t.get("between"), float(it["r"])
        d["reach"] = _reach_from_here(sess, d["mid"])
        off = grip_off(sess, d)
        if off:
            d["grip_off"] = off
        from rua.skills import _grip_end as GE
        end = GE.of(d, (sess.ad.observe(sess.bs)["hands"].get(d["hand"]) or {}).get("shape")) if GE.on() and d.get("hand") else None
        if end:
            d["grip_end"] = end
        from rua.skills import _rack_out as RO
        if (k := RO.still(sess, d)) is not None:                       # HOST2_RACK_OUT: it is up in the hand and its foot is still in the rack
            d["still_in"] = k
    except Exception:  # noqa: BLE001 - the rest of the line stands without it
        d.pop("mid", None)
    if getattr(getattr(sess, "tongs", None), "out", None) is not None:       # HOST2_TONGS_TIE: not in the jaws when it left the furnace
        from rua.host2 import tongs_out as TO
        d["not_by_tongs"] = TO.said(sess)
        from rua.host2 import tongs_tie as TT                              # HOST2_TONGS_JAWS: how the hand closes at the handles, where the jaws are
        try:
            d["jaws"] = TT.now(sess)
        except Exception as exc:  # noqa: BLE001 - the rest of the line stands without it
            print(f"[rua] tongs jaws: not said: {exc!r}"[:300], flush=True)
    _spilled(sess, d)
    _next(sess, d, cid)
    return d


def _next(sess, d, cid) -> None:
    """HOST2_NEXT_PLACE_FACT=1: the thing is in a hand now: would that hand be clear where the task sets it down next (_next_place.ask, asked anew when the thing has moved in the hand)."""
    from rua.skills import _next_place as NP

    nx = ((getattr(sess, "ctx", None) or {}).get("plan") or {}).get("next_place") if NP.on(NP.FACT) and d.get("hand") else None
    if not nx:
        return
    try:
        from rua.host2.labtask import scene_port as SP
        from rua.skills import _facts as F

        port, h, it = SP.get(), d["hand"], F.item(sess, cid)
        p, R = sess.bs.hand_pose(h)
        v = R.T @ (__import__("numpy").asarray(F.at(sess, it["base"]), float) - p)
        was = sess.reward_mem.get("next_place") or (None, v, None, 0)
        if was[0] != h or float(__import__("numpy").linalg.norm(v - was[1])) > NP.HELD_M:              # 12-24: asked once a hold, in the quick form; not more than HELD_ASKS times a verb (then nothing is said)
            n = was[3] + 1
            was = sess.reward_mem["next_place"] = (h, v, None, n)
            if n <= NP.HELD_ASKS:
                was = sess.reward_mem["next_place"] = (h, v, NP.ask(port, cid, nx, h, task=(getattr(sess, "step", None) or {}).get("task"), fast=True), n)
        a = was[2]
        if a:
            d["next"] = NP.said(a, h, nx)
    except Exception as exc:  # noqa: BLE001 - the line stands without it
        print(f"[rua] next place: {type(exc).__name__}: {exc}"[:300], flush=True)


def _still_in_words(d) -> str:
    if not d.get("still_in"):
        return ""
    from rua.skills import _rack_out as RO
    return RO.words(d["still_in"])


def _grip_end_words(d) -> str:
    if not d.get("grip_end"):
        return ""
    from rua.skills import _grip_end as GE
    return GE.words(d["grip_end"])


GRIP_TIPS = ("tip", "nip", "pinch", "tripod")                          # the shapes that hold between fingertips


def grip_off(sess, d) -> dict | None:
    """HOST2_GRIP_OFF_FACT=1: how far beside the grip point the axis of a thing held between fingertips runs, and how high on it the point is.  Of 666 vials, tubes and crucibles the trained
    model had picked with OK between fingertips, the next walk lost 28 of 510 whose axis ran less than 5 mm beside the point, 11 of 84 with 5 to 7 mm, 22 of 72 with more."""
    if os.environ.get("HOST2_GRIP_OFF_FACT", "0") != "1" or not d.get("hand") or not d.get("top"):
        return None
    g = next((h["grip"] for h in d.get("hands") or [] if h["hand"] == d["hand"]), None)
    shape = (sess.ad.observe(sess.bs)["hands"].get(d["hand"]) or {}).get("shape")
    ax = [q - p for p, q in zip(d["at"], d["top"])]
    L = math.hypot(*ax)
    if g is None or shape not in GRIP_TIPS or L < 1e-6:
        return None
    v = [q - p for p, q in zip(d["at"], g)]
    along = sum(p * q for p, q in zip(v, ax)) / L
    return {"beside_mm": 1e3 * math.sqrt(max(0.0, sum(c * c for c in v) - along * along)), "over_mm": 1e3 * (along - 0.5 * L)}


def _reach_from_here(sess, p) -> list | None:
    """[(hand, how far forward its grip point gets at the height and side of p)] once the robot stands elsewhere than when the verb began: the facts said it for there
    (the policy drove on and on, "let me check the reach": nothing told it)."""
    from rua.skills import _facts as F

    f = getattr(getattr(sess, "ad", None), "base_xy_yaw", None)
    if f is None:
        return None
    b = [float(c) for c in f(sess.bs)]
    b0 = sess.reward_mem.setdefault(("now0", "base"), b)
    if math.hypot(b[0] - b0[0], b[1] - b0[1]) < 0.03 and abs(b[2] - b0[2]) < 0.05:          # a pressed arm shifts it by a few mm
        return None
    r = [(h, F.reach_here(sess, h, p, F.grip_point(sess))) for h in sess.ad.hands(sess.bs)]
    return [x for x in r if x[1]] or None


def _spilled(sess, d):
    """12-22: an open vessel tilted, now or earlier in the step, so far that what it holds runs out (rua/skills/_spill.py: what the judge reads)."""
    try:
        from rua.skills import _spill as SP
        s = SP.now(sess, sess.ctx["container"])
        if s:
            d["spill"] = s
    except Exception:  # noqa: BLE001 - the line stands without it
        pass


def _place(sess, _r, t):
    from rua.skills import _facts as F

    d = _thing(sess, sess.ctx["container"])
    to = (sess.ctx.get("plan") or {}).get("to")
    tg = sess.inner.scene.target(dict(to), sess.ctx["container"]) if to else None
    if tg is not None and t.get("across_m") is not None:
        to_ = F.at(sess, tg.rest_w)
        d["place"] = {"name": str(tg.key), "at": to_, "side_mm": 1e3 * float(t["across_m"]), "up_mm": 1e3 * float(t["above_m"]),
                      "way": [round(float(a) - float(b), 3) for a, b in zip(to_, d["at"])]}                                     # which way, not only how far
        if os.environ.get("HOST2_LIMIT_WORDS", "0") == "1":                                              # the tolerance the start facts tell (_facts.py place)
            try:
                from rua.skills.place.facts import place_tolerance
                tx = getattr(getattr(sess, "tongs", None), "TX", None)
                q = tx.PLACE_TOL if tx is not None else (place_tolerance(tg.kind, float(F.item(sess, sess.ctx["container"])["spec"].get("radius_m") or 0.03), getattr(tg, "item_rot_w", None) is not None,
                                                                         (getattr(tg, "grasp", None) or {}).get("seat_tol_m")), 0.025)
                from rua.host2 import true_seat as _TS                                                    # (HOST2_TRUE_SEATS=1 only): a seat's own numbers, the judge's
                q = _TS.tighten(sess.inner, F.item(sess, sess.ctx["container"])["n"], tg, float(q[0]), float(q[1]), 15.0, to, tx)
                d["place"]["tol_mm"] = [1e3 * float(q[0]), 1e3 * float(q[1])]
                if tx is not None:                                                                       # (HOST2_FURNACE_PLACE_MM above 8 only): within the wider number but not wholly inside the chamber
                    from rua.host2 import furnace_place as _FP
                    d["place"]["chamber"] = _FP.now_word(sess, d["place"]["side_mm"])
            except Exception:  # noqa: BLE001 - the line as before
                pass
        try:                                                                                             # (HOST2_XRD_STAGE=1 only): how it lies to the MiniFlex stage's clip, by which the judge judges it
            from rua.host2 import xrd_stage as _XG
            w_ = _XG.now_word(sess.inner, F.item(sess, sess.ctx["container"])["n"], to, d["place"]["side_mm"], d["place"]["up_mm"])
            if w_:
                d["place"]["clip"] = w_
        except Exception:  # noqa: BLE001 - the line as before
            pass
        from rua.skills.place.facts import lies_at
        if not lies_at(tg):                                                                              # it has to stand upright there: how far it may lean, and which way it leans now
            from rua.skills.place.reward import UPRIGHT_DEG
            d["place"]["lean_max"] = UPRIGHT_DEG
            from rua.skills import _plain as PL                                                          # HOST2_PLAIN_FACTS: a thing the lab lets lie there too
            if PL.on() and PL.may_lie(sess, tg):
                d["place"]["may_lie"] = True
            try:                                                                                         # (HOST2_FURNACE_PLACE_MM above 8 only): the muffle furnace's judge allows 6 deg, not 15
                from rua.host2 import furnace_place as _FP
                d["place"]["lean_max"] = _FP.lean_deg(sess) or UPRIGHT_DEG
            except Exception:  # noqa: BLE001 - the number as before
                pass
            try:
                from rua.host2 import true_seat as _TS                                                    # (HOST2_TRUE_SEATS=1 only)
                d["place"]["lean_max"] = _TS.tighten(sess.inner, F.item(sess, sess.ctx["container"])["n"], tg, 1.0, 1.0, d["place"]["lean_max"], to, getattr(getattr(sess, "tongs", None), "TX", None))[2]
            except Exception:  # noqa: BLE001 - the number as before
                pass
            if d["place"].get("clip") and os.environ.get("HOST2_TRUE_WORDS", "0") == "1":                # the clip's own rule (3 deg) is the one that counts there, and its words say it
                from rua.host2.xrd_stage import CLIP_TILT_DEG
                d["place"]["lean_max"] = CLIP_TILT_DEG
            try:
                it = F.item(sess, sess.ctx["container"])
                d["top"] = F.at(sess, it["cap"]["hi"] if it.get("cap") and it["cap"]["on"] else it["top"])
                if d.get("hand"):
                    from rua.skills import _upright_fine as UF                                           # HOST2_UPRIGHT_FINE, default 0: from the two points as they are, not rounded
                    e = UF.ends(sess, it["base"], it["cap"]["hi"] if it.get("cap") and it["cap"]["on"] else it["top"])
                    d["upright_at"] = upright_at((sess.ad.observe(sess.bs)["hands"][d["hand"]] or {}).get("quat_xyzw"), *(e or (d["at"], d["top"])))
                    if e:
                        d["upright_axis"] = [round(float(b) - float(a), 6) for a, b in zip(*e)]
            except Exception:  # noqa: BLE001 - the rest of the line stands without it
                pass
    from rua.skills import _hang_reach, _seat_reach                              # HOST2_SEAT_REACH, default 0: from how near the instrument itself takes hold of it there
    if tg is not None and (_seat_reach.on() or _hang_reach.on()):
        try:
            _seat_reach.add(sess, d, F.item(sess, sess.ctx["container"])["n"], tg)
        except Exception:  # noqa: BLE001 - the line without it
            pass
    from rua.skills import _fit_square                                          # HOST2_FIT_SQUARE, default 0: the room a hole that is not round leaves the held thing as it is turned now
    if tg is not None and _fit_square.on() and d.get("place") and d.get("hand"):
        try:
            d["place"]["fit"] = _fit_square.look(sess, F.item(sess, sess.ctx["container"]), [float(c) for c in tg.rest_w])
        except Exception:  # noqa: BLE001 - the line without it
            pass
    from rua.skills import _seat_axis                                            # HOST2_SEAT_AXIS, default 0: a seat where the thing lies along an axis (a syringe's port): the hand's place from that axis
    if tg is not None and _seat_axis.on():
        try:
            _seat_axis.add(sess, d, tg)
        except Exception as exc:  # noqa: BLE001 - the line without it
            print(f"[rua] seat_axis: {exc!r}"[:200], flush=True)
    if os.environ.get("HOST2_PLACE_HAND_AT", "0") == "1" and d.get("place") and d.get("hand") and not d["place"].get("axis_seat"):
        try:
            _place_hand_at(sess, d)
        except Exception:  # noqa: BLE001 - the line as before
            pass
        from rua.skills import _let_go                                       # HOST2_LET_GO_ROOM, default 0: how far that hand can open there
        if _let_go.on():
            try:
                _let_go.add(sess, d)
            except Exception:  # noqa: BLE001 - the line without it
                pass
        from rua.skills import _named_asked                                  # HOST2_NAMED_ASKED, default 0: can the hand be at the place that is named
        if _named_asked.on():
            try:
                _named_asked.add(sess, d)
            except Exception:  # noqa: BLE001 - the line without it
                pass
            from rua.skills import _named_turn                               # HOST2_NAMED_TURN, default 0: it cannot: the start's question again, for the hold as it is now
            if _named_turn.on():
                try:
                    _named_turn.again(sess, d, tg)
                except Exception:  # noqa: BLE001 - the line without it
                    pass
    _spilled(sess, d)
    return d


def _place_hand_at(sess, d) -> None:
    """HOST2_PLACE_HAND_AT=1: the xyz (and, for a thing that leans, the turn) of the hand that holds it with the thing in its place, as the lines of caps, tools and pours say it
    (cap_hand_at, HOST2_TIP_HAND_AT).  Before, only the thing's own base centre and the way of that: run3, first turns: 5 of 38 aimed right without the hand's xyz, 96 of 96 with it; later
    turns: 0 of 44 aimed at it, 7 at the thing's foot.  Nothing within the tolerance the place has."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    p, q = d["place"], (sess.ad.observe(sess.bs)["hands"][d["hand"]] or {}).get("quat_xyzw")
    if p["side_mm"] <= (p.get("tol_mm") or [10.0])[0] and abs(p["up_mm"]) <= (p.get("tol_mm") or [0.0, 10.0])[1]:
        return
    base, at_, fine = d["at"], [float(a) for a in p["at"]], False
    from . import _tenths as TE                                          # HOST2_TENTHS: a place that leaves it less than 3 mm of play
    raw = TE.bases(sess)
    if raw is not None:
        fine, (base, at_) = True, raw
    off, A = [float(a) - float(b) for a, b in zip(base, F.model_xyz(sess, d["hand"]))], HW.rot(q)
    from . import _named_turn as NTU                                     # HOST2_NAMED_TURN: the start's answer, or the one asked for again
    tilt, told_ = float(d.get("tilt") or 0.0), NTU.told(sess)
    if told_ and told_.get("stop"):                                       # held so the hand does not get there: true while the place (the robot) and the thing in the hand are where they were
        # HOST2_STOP_TURN: and the hand is turned so still, within 5 deg: a thing held upright has the same foot under the hand at every turn, and run4 said "held as now .. does not get there" of
        # a hand turned more than 10 deg since, 21 lines in 12 steps; std_zn_1000 at bench_pad:P4: in 5 of 5 steps with that line the same hand, turned so, set it there
        turned_on = bool(told_.get("q")) and sum(x * y for x, y in zip(told_["q"], q)) ** 2 < math.cos(math.radians(2.5)) ** 2
        if told_["hand"] == d["hand"] and math.dist(told_["goal"], at_) < 0.01 and math.dist(told_["from_hand"], off) < 0.01 and not turned_on:
            p["hand_stop"] = told_["stop"]
            up = list(d["upright_at"]) if tilt >= 3.0 and d.get("upright_at") else None
            if TP.there() and (up or tilt < 3.0) and "hand stands clear" not in str(told_["stop"]):                          # HOST2_HAND_THERE: where that hand would be, the thing upright: one that leans in the hand is so at that turn of it; not in front of a place at which it does stand clear (107 of run5's 251 such lines)
                if up:
                    R_, back = HW.rot_ypr(*up), [sum(A[k][i] * off[k] for k in range(3)) for i in range(3)]
                    p["hand_there_turn"] = up
                p["hand_there"] = [round(float(a) - float(b), 3) for a, b in zip(at_, HW.mul(R_, back) if up else off)]
            return
        told_ = None
    axis = HW.unit(d.get("upright_axis") or [float(a) - float(b) for a, b in zip(d["top"], d["at"])]) if d.get("top") else [0.0, 0.0, 1.0] if tilt < 3.0 else None

    def turned(v, ypr):                                                   # v, seen from the hand as it is turned now, after that hand is turned to ypr
        return HW.mul(HW.rot_ypr(*ypr), [sum(A[k][i] * v[k] for k in range(3)) for i in range(3)])
    ypr = None
    if told_ and told_["hand"] == d["hand"] and axis and turned(axis, told_["ypr"])[2] > math.cos(math.radians(5.0)):       # the turn the start facts name, while it still sets the thing upright
        ypr, at_ = told_["ypr"], [a + b for a, b in zip(at_, told_["off"])]
        if told_["off"][2] > 0.0:                                          # (HOST2_PLACE_AIR)
            p["hand_up_mm"] = round(1e3 * told_["off"][2])
        same = sum(x * y for x, y in zip(HW.quat(A), HW.quat(HW.rot_ypr(*ypr)))) ** 2 > math.cos(math.radians(2.5)) ** 2      # it is turned so (within 5 deg): "turned as now"
        ypr = None if same and tilt < 3.0 else ypr
    elif tilt >= 3.0 and d.get("upright_at"):
        ypr = [float(a) for a in d["upright_at"]]
    elif tilt >= 3.0 and p.get("lean_max") is not None:
        return                                                            # it leans and nothing says how the hand sets it upright: no place turned as now
    from . import _fit_upright as FU                                      # HOST2_FIT_UPRIGHT: a hole that lets it lean less than 3 deg
    straight = FU.turn_now(sess, q, ypr) if FU.on() else None
    ypr = straight or ypr
    p["hand_at"] = [round(a - float(b), 4 if fine else 3) for a, b in zip(at_, turned(off, ypr) if ypr else off)]
    if fine:
        p["fine"] = True
    if ypr:
        p["hand_ypr"] = [round(a, 1) for a in ypr] if straight else [round(a) for a in ypr]


def upright_at(q, at, top, digits=0) -> list | None:
    """[yaw, pitch, roll] (the calls' angles) of the hand (its orientation now: q) with which the thing it holds, its axis now from `at` to `top`, stands upright: turned on from
    now by the smallest turn.  Pure (a bottle handed over with the palm down was moved with the palm to the right and hung on its side for eight turns)."""
    from rua.host2 import hand_words as HW

    R, a = HW.rot(q) if q is not None else None, HW.unit([float(y) - float(x) for x, y in zip(at, top)])
    if R is None or a is None:
        return None
    R = HW.mat(HW.carry(a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]), R)
    p = math.asin(max(-1.0, min(1.0, -R[2][0])))
    y, r = (math.atan2(R[1][0], R[0][0]), math.atan2(R[2][1], R[2][2])) if abs(math.cos(p)) > 0.02 else (math.atan2(-R[0][1], R[1][1]), 0.0)
    return [round(math.degrees(v), digits or None) + 0 for v in (y, p, r)]


def _cap(sess, r, t):
    from rua.skills import _facts as F
    from rua.skills import _reward as RW

    if r.get("cap_on") is None or t.get("need_deg") is None:
        return None
    cid = sess.ctx["container"]
    it = F.item(sess, cid)
    c = it["cap"]
    if c is None:
        return None
    closing = sess.step.get("verb_class") == "recap"
    tw = float(t.get("twist_deg") or 0.0)
    d = {"name": cid, "on": bool(r["cap_on"]), "turned": max(0.0, tw), "asked": float(t["need_deg"]), "closing": closing, "at": F.at(sess, c["c"]),
         "hand": F.holder(sess, f"{it['n']}_cap"), "of": _thing(sess, cid)}
    if SHIFT_TOLD and d["of"]["side_mm"] >= MOVED_MM and not (d["of"]["held"] or d["of"]["hand"]):
        mem = sess.reward_mem
        if ("shift_ok", cid) not in mem:
            try:
                mem[("shift_ok", cid)] = _shift_ok(sess, it, mem[("now0", cid)])
            except Exception:  # noqa: BLE001 - the rest of the line stands without it
                mem[("shift_ok", cid)] = None
        from rua.host2 import one_word as OW
        d["of"]["shift_ok_mm"] = None if OW.fallen(d["of"]) else mem[("shift_ok", cid)]      # HOST2_ONE_WORD: "lies (tilt 90 deg) on hood_pad:P1, 10 mm from where it stood (up to 87 mm is no fault)"
    if (nm := _NN.of(sess, r, d["of"])):                             # (HOST2_NAMED_NOW)
        d["of"]["named"] = nm
    if os.environ.get("HOST2_LEAN_SIDE", "0") == "2" and d["of"]["hand"]:      # a vessel in a hand: to which side its top leans, not only how far (what turns it upright again)
        d["of"]["top_to"] = F.way(sess, it["axis"], 3)
    if d["hand"] and r.get("cap_gripped") is False:                  # held, and the thread does not count it (the call's line says why)
        try:
            from rua.skills.uncap.scene import grip_why
            d["uncounted"] = grip_why(sess, it["n"]) is not None
        except Exception:  # noqa: BLE001 - the rest of the line stands without it
            pass
    try:
        d["hands"] = hands_from(sess, d["at"], f"{it['n']}_cap")
    except Exception:  # noqa: BLE001 - the rest of the line stands without it
        d["hands"] = []
    if not d["hand"]:                                                # where the digits of the nearest hand end against the cap when it closes where it is
        try:
            from rua.skills import _levels as LV
            d["ends"] = LV.now_of(sess, it, d["hands"])
        except Exception:  # noqa: BLE001 - the rest of the line stands without it
            pass
    elif d["on"] and (h_ := next((s for s in ("right", "left") if s in str(d["hand"])), None)):          # HOST2_CAP_LOW_TOLD: the ends of the hand that grips it, below the cap's lower edge
        try:
            from rua.skills import _levels as LV
            d["held_low"] = LV.held_low(sess, it, h_)
        except Exception:  # noqa: BLE001 - the rest of the line stands without it
            pass
    if not d["on"]:
        from rua.host2 import cap_thread as CT
        from rua.skills.recap.reward import seat
        s, pr = seat(sess.inner, it["n"])
        d["seat_mm"] = 1e3 * math.dist([float(x) for x in c["p"]], s)
        d["to_seat"] = [x - y for x, y in zip(F.at(sess, s), F.at(sess, [float(x) for x in c["p"]]))]     # which way, not only how far; and its tilt (the thread start asks for both)
        d["tilt"] = math.degrees(math.acos(max(-1.0, min(1.0, float(c["axis"][2])))))
        d["seated"] = d["seat_mm"] < 1e3 * CT.limit_m(sess.inner, it["n"], pr.cfg)      # the recap term's own rule
        if os.environ.get("HOST2_LEAN_SIDE", "0") in ("1", "2") and (d["hand"] or d["seated"]):                 # to which side its top leans, not only how far (on the mouth: against its container)
            a, b = F.way(sess, c["axis"], 3), F.way(sess, it["axis"], 3) if d["seated"] else [0.0, 0.0, 1.0]
            d["top_to"] = [x - y for x, y in zip(a, b)]
        if d["hand"] and not closing:                                # HOST2_CAP_BESIDE: from where on the held cap and its container stand beside each other
            from rua.skills import _cap_beside as CB
            if CB.on() and (b := CB.of(it)):
                d["beside"] = b
        from rua.skills import _cap_over as CO
        if CO.up_said():
            d["lies"] = CO.lies(F.way(sess, c["axis"], 3))
            d["askew"] = math.degrees(math.acos(max(-1.0, min(1.0, sum(float(x) * float(y) for x, y in zip(c["axis"], it["axis"]))))))      # to its container, also on the thread start
            d["top_up"] = not closing and not d["hand"] and d["tilt"] < 5.0             # an uncap that has let go: which way up it lies is said of every cap
            if d["hand"] and not d["seated"] and math.hypot(*d["to_seat"][:2]) > float(c["r"]):      # what a cap falls that is let go here: how far, on what (over its own mouth it falls on that: the seat is said)
                try:
                    on, air = _on(sess, f"{it['n']}_cap", None)
                    d["over"] = (on[3:] if on.startswith("on ") else on, air) if on and air > CLEAR_MM else None
                    from rua.skills import _cap_down as CD
                    if CD.on() and d["over"] and not closing and "robot" not in d["over"][0]:                        # HOST2_CAP_DOWN_AT: the same as the hand's place, which is what a move takes
                        d["over_at"] = CD.place(F.model_xyz(sess, d["hand"]), air)
                        d["over_no"] = CD.no_room(sess, d["hand"], air, d["over"][0])
                except Exception:  # noqa: BLE001 - the rest of the line stands without it
                    pass
        if d["hand"] and not d["seated"]:                            # a loose cap with thumb and finger on it is not yet in the hand
            try:
                d["laid"] = _laid(sess, f"{it['n']}_cap", d["hand"], 2e3 * float(c["r"]))
            except Exception:  # noqa: BLE001 - the rest of the line stands without it
                pass
        if d["hand"] and not d["seated"]:                            # in the hand and already where the thread takes it
            try:
                from rua.skills import _levels as LV
                d["start_z"] = LV.start_z(sess, it, s, pr.cfg)
            except Exception:  # noqa: BLE001 - the rest of the line stands without it
                pass
        if CAP_HAND_AT and closing and d["hand"] and not d["seated"] and d.get("start_z") is None and not (d.get("uncounted") and ((d.get("laid") or {}).get("on") or "off_mouth" in (d.get("laid") or {}))):
            try:
                from rua.skills import _cap_over as CO
                r = CO.hand_at(sess, d["hand"], it["n"], c, it["axis"], s, pr.cfg)                    # HOST2_CAP_OVER=1: looked at by the body, for the cap as it sits in the fingers
                d["hand_at"], d["hand_ypr"] = (r.get("xyz"), r.get("ypr")) if r else cap_hand_at(sess, d["hand"], c, it["axis"], s, pr.cfg) or (None, None)
                d["no_place"] = r if r and "none" in r else None
            except Exception:  # noqa: BLE001 - the rest of the line stands without it
                pass
        if closing and d["hand"] and not d["seated"]:                # HOST2_CAP_TURNED: open side up in the hand, or held from under: where it is top up, where the other hand has room
            from rua.skills import _cap_turned as CU
            if CU.on():
                try:
                    d["turned_over"] = CU.of(sess, d["hand"], it["n"], c)
                    if d["turned_over"] and "under" in d["turned_over"]:                     # (that hand has no place over the mouth)
                        d["hand_at"], d["hand_ypr"], d["no_place"] = None, None, None
                except Exception:  # noqa: BLE001 - the rest of the line stands without it
                    pass
        if not d["hand"] and not d["seated"]:
            d["how"] = RW.standing(sess.inner, f"{it['n']}_cap")
            d["lies_on"], air = ("", 0.0) if d["how"] == "floor" else ("loose on the mouth", 0.0) if r.get("cap_on_mouth") else _on(sess, f"{it['n']}_cap", None)
            if air > CLEAR_MM:                                      # "lies on hood_pad:P1" of a cap that hung on the finger tips 0.1 to 0.2 m over that pad (run3: 5 readings in 3 of 100 verbs)
                d["air_mm"], d["kept_by"] = air, _kept_by(sess, f"{it['n']}_cap") if air_says() else []
                if (r.get("cap_rest") or {}).get("hand"):           # HOST2_CAP_RESTS: the judge counts it as that hand's still
                    d["kept_hand"] = r["cap_rest"]["hand"]
    if CAP_NOW:
        d["asks"] = True
    return d


CAP_HAND_AT = os.environ.get("HOST2_CAP_HAND_AT", "0") == "1"
CAP_NOW = os.environ.get("HOST2_CAP_NOW", "0") == "1"    # the line of uncap and recap puts what the step asks of the cap before what the cap is now: 15 of the 34 failed uncaps of
#   run3's rounds 1-4 were done() with the cap off and still in the hand ("the step is complete").  The same words from the first turn to the last, done or not; nothing of the judge's.  0 = as before.  Read on the host.


def cap_asks(d) -> str:
    """What the step asks of the cap (judge.py of uncap and recap), for the line that says how it is"""
    return (f"asked: on ({d['asked']:g} of {d['asked']:g} deg closed)" if d["closing"] else "asked: off, set down, not on the mouth or the floor") + ", both hands free of cap and container; now: "
CAP_LEAN_MOST, CAP_LEAN_SAID = 20.0, 60.0         # deg: more than this the thread start does not take a cap (the lab's capture_tilt_rad); a cap that lies over or upside down in the hand: no place of this hand is named


def cap_hand_at(sess, h, c, axis, seat, cfg) -> tuple | None:
    """(xyz, ypr or None) of hand h with the loose cap it holds (c: _facts.item's "cap") standing on the thread start, thread_start_m over its seat: turned as now (None), or turned so far that the
    cap is upright when it leans more than the thread takes.  None: the container leans, or the cap lies over in the hand.
    (HOST2_CAP_HAND_AT=1; a fact like the tools' "with the right hand at [..], turned as now"): the line gave the way from the cap to its seat, never the place of the hand, which is what a
    move takes.  Training of 12-22/23: in 59 calls that carried an upright cap onto the mouth's axis the goal was too low, the median 30 mm: 26 times the height of the rim or of the container's
    top as told in the facts, taken for the hand's; 16 of the 59 pushed the container over.  In 247 moves of these records the cap stood where this number says (median 2.8 mm off, 182 within 10)."""
    from rua.skills import _facts as F

    if float(axis[2]) < math.cos(math.radians(CAP_LEAN_MOST)):
        return None
    to, o = (lambda v: F.at(sess, v)), F.at(sess, (0.0, 0.0, 0.0))
    le = lean([float(x) for x in c["axis"]], [float(x) for x in c["axis"]], o, to)
    if le["deg"] > CAP_LEAN_SAID:
        return None
    p, up = to([float(x) for x in c["p"]]), float(getattr(cfg, "thread_start_m", 0.005))
    way = [float(a) - float(b) for a, b in zip(to([float(s) + up * float(a) for s, a in zip(seat, axis)]), p)]
    return hand_for(F.model_xyz(sess, h), ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw"), le, CAP_LEAN_MOST, p, way)


def _laid(sess, cap, h, wide_mm) -> dict | None:
    """What the hand has of a loose cap: {"open_mm", "wide_mm", "on": what still carries it ("" when nothing but the hand does)}.  In the recaps of 12-22 the state said "in the left hand" as
    soon as thumb and a finger pressed on it; of 50 such closings 32 lost the cap at the next move: the digits had closed over it (0 .. 9 mm open on a cap of 12 mm: 14 of 15 lost,
    15 .. 35 mm on one of 58: 6 of 8), and nothing said so."""
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}
    if v.get("opening_m") is None:
        return None
    on, air = ("", 0.0) if v.get("holding") == cap else _on(sess, cap, None)
    if air > CLEAR_MM:                                               # "still on the bench or a shelf" of a cap that leaned on its bottle's rim 90 mm over that bench: _on's gap was dropped
        from rua.skills.uncap.judge import cap_on_mouth             # (run3: 8 of 29 such readings, all of one recap; an earlier version's trip 1 of 2).  What is straight under a thing carries it only when it is there
        try:
            on = "on the mouth" if cap_on_mouth(sess.inner, cap[:-len("_cap")]) else ""
        except Exception:  # noqa: BLE001 - not known what carries it: no word about it
            on = ""
        if on:                                                       # HOST2_CAP_NOT_ON: 57 mm beside the seat, or 50 mm over it, is not on the mouth
            from rua.skills import _cap_sits as CI
            if x := CI.off(sess, cap):
                return {"open_mm": 1e3 * float(v["opening_m"]), "wide_mm": wide_mm, "on": "", **x}
    return {"open_mm": 1e3 * float(v["opening_m"]), "wide_mm": wide_mm, "on": on}


def _press(sess, r, _t):
    from rua.skills import _facts as F

    if not r.get("keys"):
        return None
    d = {"name": str(r.get("instrument")), "keys": list(r["keys"]), "down": list(r.get("keys_pressed") or []), "wrong": list(r.get("other_keys_pressed") or []),
         "hold_s": dict(r.get("hold_s") or {}), "held_s": dict(r.get("held_s") or {}), "resting": list(r.get("keys_resting") or [])}
    left = [k for k in d["keys"] if k not in d["down"]]
    if left:
        from rua.host2.vision import names as N
        try:
            d["at"] = F.at(sess, N.key_faces(sess, r.get("instrument"))[left[0]]["c"])
        except Exception:  # noqa: BLE001 - a panel without a map of faces
            pass
    return d


def _pour(sess, r, t):
    from rua.skills import _facts as F

    if r.get("fill_ml") is None and t.get("want_ml") is None:
        return None
    src = sess.ctx["container"]
    it, lip = F.item(sess, src), None
    try:                                                              # where the lip's lowest point is and which way the receiver's mouth lies from it
        from matterix_tasks.chemlab_embodied import pour_check as PC
        from rua.skills import _reward as RW
        w, sc = sess.ctx["pour_watch"], sess.inner.scene
        p, _th = PC.lip_point(PC.profile(sc.assets[w.src]), *sess.inner.pose(w.src), RW.base_offset(sess.inner, w.src))
        b = F.item(sess, sess.ctx["receiver"])
        a, m = F.at(sess, p), F.at(sess, [float(x) + float(y) * PC.opening(sc.assets[w.tgt])[0] for x, y in zip(b["base"], b["axis"])])
        lip = {"at": a, "way": [round(float(y) - float(x), 3) for x, y in zip(a, m)]}
    except Exception:  # noqa: BLE001 - the rest of the line stands without it
        pass
    try:                                                              # the tilts of what it still holds (slot7 k354: 1.2 of 2 mL were out at 85 deg, the rest needs more than 90; the start facts give the full fill's)
        from rua.skills._levels import tilts_left
        more = tilts_left(sess, r)
    except Exception:  # noqa: BLE001 - the rest of the line stands without it
        more = None
    pf = None
    try:                                                              # (HOST2_POUR_FACTS, HOST2_POUR_ROOM; pour/more.py)
        from rua.skills.pour import more as PM
        pf = PM.now(sess, r, F.hand_of(sess, it)) if PM.on() or PM.room_on() else None
    except Exception as exc:  # noqa: BLE001 - the line as it was
        pf = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    rest = None
    try:                                                              # HOST2_POUR_REST: the judge's own amount while it is short of what is asked
        from rua.skills.pour import more as PM
        rest = PM.short_of(sess, r)
    except Exception:  # noqa: BLE001 - the rounded one
        pass
    from rua.host2 import syringe_plunger as SPL                       # (HOST2_SYRINGE_PLUNGER; None without such a syringe as the source)
    try:
        pl = SPL.pour_now(sess)
    except Exception:  # noqa: BLE001 - the rest of the line stands without it
        pl = None
    from rua.skills.pour import closed as CL
    shut = {k: True for k, v in CL.of(sess).items() if v}                      # HOST2_POUR_CLOSED: a cap that is on
    return {**({"plunger": pl} if pl else {}), **({} if pf is None else {"pf": pf}), **({"closed": shut} if shut else {}), **({"over_ml": r["overflow_ml"], "brim_ml": r["brim_ml"]} if r.get("overflow_ml") else {}), "lip": lip, "more": more, "name": src, "to": sess.ctx.get("receiver"), "into_ml": float(r.get("into_opening_ml") or 0.0) if rest is None else rest[1], **({} if rest is None else {"short": True}), "asked_ml": float(r.get("want_ml") or r.get("fill_ml") or 0.0),
            "spilled_ml": float(r.get("spilled_ml") or 0.0), "band_ml": r.get("band_ml"), "drop_ml": r.get("drop_ml"), "left_ml": r.get("left_in_source_ml"), "hand": F.hand_of(sess, it), **_carry(sess, it["n"], F.hand_of(sess, it)), "tilt": it["tilt"],
            "side_mm": None if t.get("across_m") is None else 1e3 * t["across_m"], "up_mm": None if t.get("above_rim_m") is None else 1e3 * t["above_rim_m"]}


def _tool(sess, r, _t):
    from rua.skills import _facts as F

    tu = getattr(sess, "tooluse", None)
    if tu is None or getattr(tu, "error", None) or not hasattr(tu, "tool_now"):
        if tu is not None and r.get("travel_planned_mm") is not None:                      # the syringe: a plunger drawn in a clamp
            from rua.host2 import syringe_now as SN                                             # HOST2_SYRINGE_NOW: where it is and how it stands, as every other tool
            return {"name": str(r.get("syringe")), "syringe": True, "asked_mm": float(r["travel_planned_mm"]), "part": float(r.get("progress") or 0.0), **(SN.now(sess, tu, r) or {})}
        return None
    grip, work, axis, _R = tu.tool_now()
    h = F.holder(sess, tu.name)
    if tu.verb == "pipette" and h is None:                                                      # HOST2_HELD_ROOM: the same held place as in the start's facts
        from rua.skills import _held_room as HR
        grip = HR.point(sess, tu, grip, work, axis)
    ml = asked_ml(sess)
    d = {"name": tu.name, "verb": tu.verb, "hand": h, **_carry(sess, tu.name, h), "held": bool(r.get("tool_held")), "docked": bool(r.get("tool_docked")), "loaded": bool(tu.loaded), "from": tu.src, "to": tu.dst,
         "done": int(tu.done_strokes), "loads": int(tu.strokes), "spilled": bool(tu.spilled), "off_mm": r.get("tool_off_dock_mm"), "ml": ml, "at": F.at(sess, work),
         "end": F.TOOL_WORDS.get(tu.T.tool_key(tu.tool), ("", "the spoon's centre" if tu.verb == "scrape" else "its working end"))[1]}
    from rua.skills.pipette import level as LV                                                  # HOST2_DRAW_LEVEL: what of the load is in the tip
    if (p := LV.now(tu)) is not None:
        d["part"] = p
    if not d["docked"]:                                                                         # how it stands (drawing and releasing have a largest lean);
                                                                                                # a spatula too: 1 deg of it moves the spoon 3 mm, its stand's hole leaves 4
        d["lean"] = lean([float(a) for a in axis], [float(a) - float(b) for a, b in zip(grip, work)], F.at(sess, (0.0, 0.0, 0.0)), lambda v: F.at(sess, v))
        if h and tu.verb == "scrape" and d["done"] < d["loads"]:                                # HOST2_TOOL_HOLD: on the way out of its stand: the ring its spoon has to come through
            from rua.skills import _tool_hold as TH
            if (k := TH.in_ring(sess, tu, work)) is not None:
                d["in_ring"] = k
    if h and tu.verb == "pipette" and d["off_mm"] is not None and d["off_mm"] < 150.0:          # HOST2_HANDLE_SIDES: a pinch across the edges of the handle's box
        from rua.skills import _handle_sides as HS
        d["beside_flat"] = HS.beside_flat(sess, tu, h) if HS.on() else None
    if h is None and not d["held"]:                                                             # 12-22: the way there from the near hands' grip points
        d["grip_at"] = F.at(sess, grip)
        from rua.skills import _tool_words as TW
        if tu.verb == "pipette" and TW.places_on():                                             # HOST2_HAND_PLACES: the tool stands at another station
            d["grip_far"] = TW.far_of(sess, grip)
        try:
            d["hands"] = hands_from(sess, d["grip_at"], tu.name)
        except Exception:  # noqa: BLE001 - the rest of the line stands without it
            d["hands"] = []
    try:                                                                                        # ... and from its working end to where it has to be next
        if d["done"] >= d["loads"]:
            dp = tuple(float(c) for c in sess.inner._dock_pose(tu.name)[0])
            goal, p0 = F.at(sess, dp), F.at(sess, tuple(float(c) for c in sess.inner._tool_pose(tu.name)[0]))
            d["next"] = {"what": "back", "way": [round(a - b, 3) for a, b in zip(goal, p0)]}
            from rua.skills import _tool_words as TW
            if h and tu.verb == "pipette" and TW.places_on():                                   # HOST2_HAND_PLACES: the one side the stand is open on
                d["next"]["open"] = TW.stand_open(sess, tu)
        else:
            ph = tu.phase(d["done"], "release" if d["loaded"] else "draw")
            if ph is not None:
                c = F._tool_place(sess, tu, ph, d["end"], 0.0, d["done"], d["loads"])[1]
                d["next"] = {"what": "release" if d["loaded"] else "draw", "in": ph.holder.cid, "way": [round(a - b, 3) for a, b in zip(F.at(sess, c), F.at(sess, work))]}
                d["next"]["mouth"] = _mouth(sess, tu, ph, work)
        from rua.skills import _tool_words as TW
        if h and tu.verb == "pipette" and (d.get("next") or {}).get("in") and TW.why_on():       # HOST2_STROKE_WHY: the lab's own check of the place, as the tool stands now
            d["next"]["now"] = TW.off_now(tu, ph, d["next"]["what"], d["end"])
        elif tu.verb == "scrape" and (d.get("next") or {}).get("in") and TW.lying_on():         # HOST2_SCRAPE_LYING: only where the vessel has gone over
            if (o := TW.vessel_now(sess, tu, ph, d["next"]["what"])):
                d["next"]["now"] = o
        if h and d.get("next"):                                                                 # the same place as the xyz of the hand that holds the tool: what a move takes
            n = d["next"]
            m = n.get("mouth") or {}
            n["now_first"] = tu.verb == "pipette" and os.environ.get("HOST2_NOW_FIRST", "0") == "1"       # said by the simulator, so the driver needs no setting
            from rua.skills import _on_rim as OR                     # HOST2_RIM_TRUE: on the glass of the rim is not inside
            n["on_rim"] = OR.at(m, n.get("now"))
            n["over"] = bool(m.get("over")) and (m["off_mm"] > 0.0 or n["on_rim"])               # beside the opening: where the hand is with the tip over it comes first (the wall is between it and the place)
            n["hand_at"], n["hand_ypr"] = hand_for(F.model_xyz(sess, h), ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw"), d.get("lean"),
                                                   _lean_most(sess, tu, n["what"]), p0 if n["what"] == "back" else d["at"], m["over"] if n["over"] else n["way"])
            if TIP_HAND_AT and (tu.verb == "pipette" or tu.verb == "scrape" and os.environ.get("HOST2_RARE_FACTS", "0") == "1"):       # a spatula's hand too (tip_more)
                try:
                    tip_more(sess, tu, h, d, n, work, [float(a) - float(b) for a, b in zip(grip, work)])
                    from rua.skills import _from_u as FR
                    FR.add(sess, tu, h, d, n)                    # HOST2_FROM_U: the next vessel is out of reach: from which places of the wheels this hand gets there
                    from rua.skills import _tool_lean as TL
                    TL.add(sess, tu, h, d, n, work, [float(a) - float(b) for a, b in zip(grip, work)])      # HOST2_TOOL_LEAN: the lean at which a loaded spatula and its hand have room at the release place
                except Exception as exc:  # noqa: BLE001 - the rest of the line stands without it
                    n["more_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    except Exception:  # noqa: BLE001
        if not (d.get("next") or {}).get("way"):
            d.pop("next", None)
    return d


def _mouth(sess, tu, ph, work) -> dict | None:
    """Where the tool's working end is against the opening of the vessel phase ph works in: {up_mm: above its rim (+) or below, off_mm: beside the opening's edge (0 = over / in it)}."""
    try:
        from rua.skills.pipette import reward as PR
        g = PR.work_target(sess.inner, ph)
        rim, r_open = PR.opening(tu, ph, g)
        if rim is None:
            return None
        from rua.skills import _facts as F
        a, b = F.at(sess, (float(g[0]), float(g[1]), float(rim) + OVER_RIM_M)), F.at(sess, tuple(float(c) for c in work))
        from rua.skills import _on_rim as OR
        return OR.add({"up_mm": 1e3 * (float(work[2]) - rim), "off_mm": 1e3 * max(0.0, math.dist([float(c) for c in work[:2]], g[:2]) - r_open), "over": [round(x - y, 3) for x, y in zip(a, b)]}, tu, ph, g, work)
    except Exception:  # noqa: BLE001 - the rest of the line stands without it
        return None


OVER_RIM_M = 0.010
NEAR_RIM_MM = 6.0            # HOST2_WAY_CLEAR=2: a pipette's end less than this over the rim it was just let out at is not clear of it yet


def _way_home_true() -> bool:
    from rua.skills import _tool_words as TW
    return TW.clear_on() == 2


def _cross_more() -> float:
    """HOST2_RARE_SAYS: the height of a spatula's level way over a target that is the higher of the two vessels: 30 mm over its rim, not 10.  By hand from the line's own numbers (lab 3 k 79 and
    k 257, the 308 mm tube): at 10 mm the tube stood 18 and 21 mm aside when the spoon was down, 2 of 3 first loads fell beside it; at 30 mm 0 of 2.  What of the tool touches it is not measured."""
    from rua.skills import _rare

    return 0.020 if _rare.says() else 0.0


def _out_of_reach(sess, tu, h, n, g, low) -> None:
    """HOST2_RARE_SAYS: the height of a spatula's level way is the higher vessel's; straight up over the lower one the arm may not get there (lab 3 k 79, 200 mm of tool, the 308 mm tube beside
    the bottle: 'the model's best is 28 mm' in 3 of 3 plays from the line's own numbers; twice the hand then went across from inside the bottle, and once of those the load fell beside the tube).
    Then n["still"] names the place 10 mm over the own rim (low), what is out of reach (no) and, on the level line, the first place from there that is in reach (from_at)."""
    from rua.skills import _rare
    from rua.skills import _tool_words as TW

    k, x = n["still"], n["hand_at"]
    if not _rare.says() or getattr(sess.ad, "would", None) is None or k["above_mm"] <= 10.0:
        return
    key = ("out_reach", h, tuple(round(float(c), 2) for c in (*g, *k["hand_at"], *x)))
    if sess.reward_mem.get("out_reach", (None,))[0] != key:
        look = lambda p: TW.no_room(sess, {"hand": h, "g": g}, tu.name, p, None, sure=True)      # noqa: E731
        no, at, far = look(k["hand_at"]), None, math.dist(k["hand_at"][:2], x[:2])
        if no.startswith(NO_REACH):
            for i in range(1, int(far / REACH_STEP_M) + 1):
                p = [round(a + (b - a) * i * REACH_STEP_M / far, 3) for a, b in zip(k["hand_at"], x)]
                if not look(p):
                    at = p
                    break
        sess.reward_mem["out_reach"] = (key, no[len("that is "):] if no.startswith(NO_REACH) else "", at)
    _key, no, at = sess.reward_mem["out_reach"]
    if no:
        n["still"] = dict(k, hand_at=[round(float(c), 3) for c in low], above_mm=10.0, high=k["hand_at"][2], no=no, from_at=at)


NO_REACH, REACH_STEP_M = "that is out of the arm's reach", 0.02
DOCK_MM, DOCK_DEG = 25.0, 12.0                                 # a stand takes a tool that is let go so near to its place (the same numbers as in the start facts)
LEAN_MOST = {"draw": 7.0, "release": 45.0, "back": 10.0}      # deg: up to here a tool may lean as it does now at its next place (the lab's bounds are 8, 47 and 12)


def _lean_most(sess, tu, what) -> float:
    most = 45.0 if getattr(tu, "verb", None) == "scrape" and what != "back" else LEAN_MOST.get(what, 7.0)
    if what == "back":
        from rua.skills import _rare as RA                    # HOST2_RING_LEAN: a spatula goes back through a ring
        most = RA.ring_lean(sess, tu, most)
    return most


def hand_for(g, q, lean, most, end, way) -> tuple:
    """(xyz, ypr or None): where the hand that holds a tool is (its grip point g, its orientation q now) when the tool's point `end` is `way` further on: turned as
    now (None), or, when the tool leans more than `most` deg, turned so far that the tool stands upright."""
    from rua.host2 import hand_words as HW

    M = HW.rot(q) if q is not None else None
    if not lean or lean["deg"] <= most or not lean.get("about") or M is None:
        return [round(float(a) + float(b), 3) for a, b in zip(g, way)], None
    u, t = HW.unit(lean["about"]), math.radians(lean["deg"])
    c, s = math.cos(t), math.sin(t)
    K = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]]
    T = [[c * (i == j) + s * K[i][j] + (1.0 - c) * u[i] * u[j] for j in range(3)] for i in range(3)]
    o = HW.mul(T, [float(a) - float(b) for a, b in zip(g, end)])
    return [round(float(e) + float(w) + b, 3) for e, w, b in zip(end, way, o)], [round(a) for a in HW.angles(HW.quat(HW.mat(T, M)))]


TIP_HAND_AT = os.environ.get("HOST2_TIP_HAND_AT", "0") == "1"
FAR_M = 1.5                                                    # a move takes no xyz beyond this (rua/bodies/_twohand/contract.py)
IN_STAND_MM = 100.0                                            # a tool nearer than this to its place still stands among the arms of its stand
TIP_TURNS, LOWER_M = (30, -30, 60, -60, 90, -90), (0.02, 0.04, 0.06, 0.08)


def _station_near(sess, p) -> str | None:
    """Which of the stations of this step the point p (world) is at (its line nearest to it), by the name base() takes."""
    st = getattr(sess.bs, "stations", None) or {}
    names = [k for k in (getattr(sess, "step", None) or {}).get("stations") or [] if k in st]
    if not names:
        return None

    def off(k):
        o, v, (lo, hi) = st[k]["origin_xy"], st[k]["direction_xy"], st[k].get("u_range") or (0.0, 0.0)
        a, b = float(p[0]) - float(o[0]), float(p[1]) - float(o[1])
        u = max(float(lo), min(float(hi), a * float(v[0]) + b * float(v[1])))
        return math.hypot(a - u * float(v[0]), b - u * float(v[1]))
    return min(names, key=off)


def _stands_at(sess, tu, d, n) -> list:
    """Where the vessel of the next place stands (world); an instrument's own vessel (the Parr's cylinder) is no container of the scene: the place's own holder says it."""
    cid = n.get("in")
    try:
        return sess.inner.pose(sess.inner.scene.containers.get(cid, cid))[0]
    except KeyError:
        return tu.phase(d["done"], n["what"]).holder.base_w


def tip_more(sess, tu, h, d, n, work, up) -> None:
    """More about the hand h that holds the pipette, into n (the next place; hand_at, hand_ypr: the hand with the tip over the mouth, or in the place once it is over it):
      in_at     that hand's xyz with the tip in the draw or release place itself, while hand_at is the one over the mouth;
      still     {in, down_mm, hand_at}: the vessel the tip's end is still in (the one just worked in), and the hand's xyz with the tip straight up 10 mm above that rim;
      beside_mm how far beside the place the end comes when the hand goes there turned as now, when the tool leans more than the place takes;
      far       {m, at}: the vessel is beyond what a move takes from here, at that station; no place of the hand is named then;
      room      {why}, {clear: {turn, hand_at, ypr}} or {lower_mm}: move()'s own check (bodies.py would; nothing moves) of that hand at hand_at: what of the body would be inside what, the nearest turn
                about the upright at which it stands clear, else how much lower on its handle it stands clear, turned as now.
    (HOST2_TIP_HAND_AT=1; facts only).  run2's 325 pipettings: the hand's place over the mouth was named and right (0.9 mm off in height), but 53 of the 101 moves to it that were stopped or refused
    met the front of the fume hood with the wrist; with the tip still in the source's bottle the hand sent to the next mouth came there 34 times of 145, with the tip out of it 80 of 118; of 63 that arrived
    with the end beside the mouth 38 leaned as before; the exam's model sent the hand to the height told for the tip in 26 turns.
    HOST2_RARE_FACTS=1: a scrape's spatula too.  The served model drew its load, walked, came over the vessel and let the load go 146 mm below that place, where the wall had stopped it:
    of the hand's two places only the one over the opening was told; and with the vessel at another station it was told as [-11.811, -11.458, 1.246]."""
    import numpy as np

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    from rua.skills._clear_turn import hand_goal
    from rua.skills._tool_room import handle_low

    g, q, le = F.model_xyz(sess, h), ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw"), d.get("lean") or {}
    tip, most, m = d["at"], _lean_most(sess, tu, n["what"]), n.get("mouth") or {}
    n["words"] = True
    if n.get("over"):
        n["in_at"] = hand_for(g, q, le, most, tip, n["way"])[0]
    if n.get("hand_ypr"):
        n["beside_mm"] = round(1e3 * math.dist(g, tip) * math.sin(math.radians(le["deg"])))
    o = tu.phase(d["done"], "draw") if d["loaded"] else tu.phase(d["done"] - 1, "release") if d["done"] else None
    if o is not None and o.holder.cid != n.get("in"):
        k = _mouth(sess, tu, o, work)
        from rua.skills import _on_rim as OR
        if k and k["off_mm"] <= 0.0 and k["up_mm"] < 0.0 and not OR.at(k):
            n["still"] = {"in": o.holder.cid, "down_mm": -k["up_mm"], "hand_at": [round(float(c), 3) for c in (g[0], g[1], float(g[2]) - 1e-3 * k["up_mm"] + OVER_RIM_M)]}
        elif k and k["off_mm"] <= 0.0 and k["up_mm"] < NEAR_RIM_MM and n["what"] == "back" and getattr(tu, "verb", None) == "pipette" and _way_home_true():
            # (sensitiser 214, NMR tube): let out with the tip 0.0 mm over the rim, the first place told was 250 mm aside: the tip slipped into the tube and the pipette was pulled out of the hand
            n["still"] = {"in": o.holder.cid, "down_mm": -k["up_mm"], "over_mm": max(0.0, k["up_mm"]), "hand_at": [round(float(c), 3) for c in (g[0], g[1], float(g[2]) - 1e-3 * k["up_mm"] + OVER_RIM_M)]}
    x, back = n["hand_at"], n["what"] == "back"
    if n.get("still") and getattr(tu, "verb", None) == "scrape" and not back and n.get("over") and not n.get("hand_ypr") and max(abs(x[0]), abs(x[1])) <= FAR_M:
        # both at the higher one's height, so that the spoon crosses level: on the slant between them it met the higher vessel 3 mm under its rim (lab 3 k 79, 16:57: the 308 mm tube
        # leaned 5 deg from then on, its mouth 25 mm aside, and the load let go at the named place fell beside it)
        z, o_at = max(float(x[2]), float(n["still"]["hand_at"][2])), n["still"]["hand_at"]
        z += _cross_more() if float(x[2]) >= float(o_at[2]) else 0.0
        n["still"].update(hand_at=[o_at[0], o_at[1], round(z, 3)], above_mm=10.0 + 1e3 * (z - float(o_at[2])))
        n["above_mm"], n["hand_at"] = 10.0 + 1e3 * (z - float(x[2])), [x[0], x[1], round(z, 3)]
        x = n["hand_at"]
        _out_of_reach(sess, tu, h, n, g, o_at)
    if max(abs(x[0]), abs(x[1])) > FAR_M:
        p = sess.inner._dock_pose(tu.name)[0] if back else _stands_at(sess, tu, d, n)
        n["far"] = {"m": round(math.hypot(x[0], x[1]), 1), "at": _station_near(sess, p)}
        from rua.skills import _far_u as FU
        n["far"] = FU.add(sess, n["far"], p)                 # HOST2_FAR_U: and where along that station's line
        n["hand_at"] = n["hand_ypr"] = n["in_at"] = n["beside_mm"] = None            # not a place for this hand from here; the frame moves with the robot
        return
    if back:
        if getattr(tu, "verb", None) == "scrape":
            from rua.skills import _rare as RA
            try:
                n["ring"] = RA.ring(sess, tu)
                if n["ring"] and RA.ring_lean_on() and n.get("hand_ypr"):
                    n["ring"] = dict(n["ring"], lean_most=round(most, 1))
            except Exception as exc:  # noqa: BLE001 - a fact for the line, never the end of a turn
                n["ring_error"] = f"{type(exc).__name__}: {exc}"[:160]
            from rua.skills import _tool_home as TO                  # HOST2_TOOL_HOME: whether the hand has room at that place
            if TO.on():
                try:
                    n["home"] = TO.room(sess, tu, h, n, tip, work, up)
                except Exception as exc:  # noqa: BLE001
                    n["home_error"] = f"{type(exc).__name__}: {exc}"[:160]
        if n.get("open"):                                    # HOST2_HAND_PLACES: the place in the stand had no look at whether the hand and the tool fit there
            from rua.skills import _tool_words as TW
            if TW.notch_on() and getattr(tu, "verb", None) == "pipette":      # HOST2_STAND_NOTCH: the stand holds it by the shaft, not by the tip
                TW.into_the_stand(sess, tu, h, n, tip, work, up)
            else:
                n["ways"] = TW.stand_ways(sess, tu, h, n)
        return
    from rua.skills import _tool_words as TW
    if TW.way_on() and tu.verb == "pipette" and n.get("over") and o is not None and o.holder.cid != n.get("in"):      # HOST2_WAY_OUT: out, level across, down
        ck = ("way_over", h, n["what"], tuple(round(float(c), 3) for c in (*g, *tip, *x)))
        if sess.reward_mem.get("way_over", (None,))[0] != ck:
            sess.reward_mem["way_over"] = (ck, TW.way_over(sess, tu, h, n, o, g, tip, work))
        n["cross"] = sess.reward_mem["way_over"][1]
    if os.environ.get("HOST2_WAY_FIRST", "0") == "1" and o is None and n.get("over"):         # out of the stand to the first mouth, where something stands between
        from rua.skills import _way_first as WF
        n["first_way"] = WF.of(sess, tu, h, n, d, g, tip)
    ad = sess.ad
    if getattr(ad, "would", None) is None or (d.get("off_mm") is not None and d["off_mm"] < 5.0):
        return
    key = ("tip_room", h, tuple(round(float(c), 3) for c in (*g, *tip, *x)))
    if sess.reward_mem.get("tip_room", (None,))[0] == key:
        n["room"] = sess.reward_mem["tip_room"][1]
        return
    way = np.asarray(m["over"] if n.get("over") else n["way"], float)
    (ph, Rh), a = sess.bs.hand_pose(h), np.asarray(tip, float)
    u = np.asarray([p - c for p, c in zip(F.at(sess, [float(w) + float(v) for w, v in zip(work, up)]), tip)], float)
    pose = lambda t: hand_goal(ph, Rh, a, u, a + way, t)       # noqa: E731
    now = pose(0) if n.get("hand_ypr") else (np.asarray(ph, float) + way, np.asarray(Rh, float))
    with TW.quick(sess.bs):                                  # HOST2_LINE_QUICK: first whether the hand has room there at all; the way there is asked only where its answer is told
        r, room = ad.would(sess.bs, h, *now), None
    if TW.quick_on() and r["free"] and not (n.get("still") or float(d.get("off_mm") or 1e9) < IN_STAND_MM):
        r = ad.would(sess.bs, h, *now)
    if not r["free"] and not (r.get("why") == "in_the_way" and (n.get("still") or float(d.get("off_mm") or 1e9) < IN_STAND_MM)):       # no way found out of a bottle or a stand: that is said, or not yet the point
        room = {"why": {k: r.get(k) for k in ("why", "part", "thing", "mm")}}
        if r.get("why") != "in_the_way":
            clear, M = getattr(ad, "stands_clear", None), HW.rot(q)
            for t in TIP_TURNS:
                p, R = pose(t)
                if clear is not None and not clear(sess.bs, h, p, R, (tu.name,)):
                    continue
                with TW.quick(sess.bs):                      # HOST2_LINE_QUICK: free or not yet, both name this turn
                    w = ad.would(sess.bs, h, p, R)
                if w["free"] or w.get("why") == "in_the_way":
                    y, T = hand_goal(g, M, a, u, a + way, t)
                    room["clear"] = {"turn": t, "hand_at": [round(float(c), 3) for c in y], "ypr": [round(float(c)) for c in HW.angles(HW.quat([[float(c) for c in row] for row in T]))]}
                    break
            else:
                low = handle_low(tu.tool)
                if clear is not None and low is not None and not (os.environ.get("HOST2_LOWER_TRUE", "0") == "1" and tu.name in str(r.get("part") or "")):      # clear() leaves
                    # the tool out: where the tool itself is what stands in something (a balance's shut roof, 7 mm inside), a lower hold was said to help and does not
                    v = next((s for s in LOWER_M if math.dist(g, tip) - s >= low and clear(sess.bs, h, now[0] - np.array([0.0, 0.0, s]), now[1], (tu.name,))), None)
                    room["lower_mm"] = None if v is None else round(1e3 * v)
    n["room"] = room
    sess.reward_mem["tip_room"] = (key, room)


def lean(axis, up, o, to) -> dict | None:
    """How far a tool leans from upright and the turn that would set it upright: {deg, about (a direction in the action frame)}.  axis: its axis, up: from its working
    end to where it is held (world); to: a world point in the action frame (o = the world's origin there)."""
    n = math.sqrt(sum(c * c for c in axis)) or 1.0
    s = 1.0 if sum(a * b for a, b in zip(axis, up)) >= 0 else -1.0
    a = [s * c / n for c in axis]
    h = math.hypot(a[0], a[1])                                               # axis x up = [a_y, -a_x, 0]
    deg = math.degrees(math.atan2(h, a[2]))
    if h < 1e-6:
        return {"deg": round(deg), "about": None}
    w = [c - e for c, e in zip(to((100.0 * a[1] / h, -100.0 * a[0] / h, 0.0)), o)]
    return {"deg": round(deg), "about": [round(c / 100.0, 2) + 0.0 for c in w]}


def asked_ml(sess) -> float | None:
    """The amount a pipetting asks for (mL), from the step's own plan or its instruction ("Pipette 5 mL from ...")."""
    p = dict(sess.step.get("plan") or {}, **((sess.ctx or {}).get("plan") or {}))
    if os.environ.get("HOST2_STROKE_WHY", "0") == "1" and isinstance(p.get("asked_m3"), (int, float)):         # volume_m3 is what this pipette really gives, its error in it ("9 mL" and
        return round(1e6 * float(p["asked_m3"]), 5)                                                           # "0 of 8.97 mL" in one message: 39 of 354, an earlier check): nobody at the bench knows that number
    for k, f in (("volume_ml", 1.0), ("volume_m3", 1e6), ("volume_l", 1e3), ("volume_ul", 1e-3)):
        if isinstance(p.get(k), (int, float)):
            return round(float(p[k]) * f, 5)
    m = re.match(r"\s*\w+ ([\d.]+) ?(uL|µL|mL|L)\b", str(sess.step.get("instruction") or ""))
    return round(float(m.group(1)) * {"mL": 1.0, "L": 1e3}.get(m.group(2), 1e-3), 5) if m else None


def _connect(sess, r, t):
    from rua.skills import _facts as F

    s = r.get("stubs") or {}
    if not r.get("ends"):
        return None
    on = {p: bool((r.get("seated") or {}).get(p)) for p in r["ends"]}
    held = next((n for n, x in s.items() if x["held"]), None)
    from rua.skills import _rare as RA
    return {"ports": on, "held": held, "at": F.at(sess, s[held]["nut_face"]) if held else None, "to_port_mm": None if t.get("to_port_m") is None else 1e3 * t["to_port_m"],
            "wrong": [str(e) for e in r.get("wrong_port") or []], **RA.now_connect(sess, held, next((p for p, x in on.items() if not x), None))}


def _disconnect(_sess, r, _t):
    rows = r.get("unseated") or {}
    from rua.skills import _rare as RA
    return {"ends": {n: {"out_mm": float(x.get("out_mm") or 0.0), "seated": bool(x.get("seated_now")), "held": bool(x.get("held")), "off_mm": float(x.get("home_off_mm") or 0.0), **RA.now_disconnect(_sess, n, x)}
                     for n, x in rows.items()}} if rows else None


def _swirl(sess, r, _t):
    w = sess.ctx.get("swirl_watch")
    if w is None or r.get("revolutions") is None:
        return None
    d = _thing(sess, sess.ctx["container"])
    from rua.skills import _rare as RA
    d.update(RA.now_swirl(sess, sess.ctx["container"], d))
    return dict(d, rounds=float(r["revolutions"]), rounds_asked=float(w.REVS_MIN), span_mm=float(r.get("span_mm") or 0.0), span_asked_mm=float(w.SPAN_MIN_MM),
                max_tilt=float(r.get("max_tilt_deg") or 0.0), tilt_limit=float(w.TILT_MAX_DEG))


def _base(_sess, r, t):
    return {"at": r.get("station"), "asked": r.get("want"), "far_m": t.get("to_station_m")} if r.get("want") else None


_MEASURE = {"joint": _joint, "turn": _turn, "pick": _pick, "place": _place, "uncap": _cap, "recap": _cap, "press": _press, "pour": _pour, "tool": _tool,
            "connect": _connect, "disconnect": _disconnect, "swirl": _swirl, "base": _base}


# ---------------------------------------------------------------------------------------------------------- the text
def _cap_beside(d) -> str:
    from rua.skills import _cap_beside as CB
    return CB.text(d)


def _cap_down(d) -> str:
    from rua.skills import _cap_down as CD
    return CD.said(d)


def num(x, fine=10.0) -> str:
    """12.34 -> '12', 3.21 -> '3.2', 3.0 -> '3', -0.0 -> '0': small amounts keep one decimal, so a small movement is seen."""
    s = f"{float(x):.0f}" if abs(float(x)) >= fine else f"{float(x):.1f}"
    s = s[:-2] if s.endswith(".0") else s
    return "0" if s in ("-0", "") else s


def told(x, limit, upto=False, met=None, show=None) -> str:
    """HOST2_LIMIT_WORDS=1: x told beside the limit it is judged by, as num() (or show) writes it; while the limit is not kept, never a number that reads as if it were:
    "turned 72 of 72 deg" was 71.6, the judge wanted 72, and the model stopped there (exam 12-23, Parr k 99).  limit: x has to reach it, or with upto to stay at or under it.
    met: the judge's own word where there is one (its numbers are rounded already).  Rounding the other way (kept, and told so) stays as it was.  0 = num() / show as before."""
    show = show or num
    s, x, limit = show(x), float(x), float(limit)
    if os.environ.get("HOST2_LIMIT_WORDS", "0") != "1" or (met if met is not None else x <= limit if upto else x >= limit):
        return s
    lim = float(show(limit))
    short = (lambda v: v > lim) if upto else (lambda v: v < lim)
    for k in (None, 1, 2, 3):
        t = s if k is None else f"{(math.ceil(round(x * 10 ** k, 6)) if upto else math.floor(round(x * 10 ** k, 6))) / 10 ** k:.{k}f}"
        if short(float(t)):
            return t
    return f"{lim + (0.1 if upto else -0.1):.1f}"


def told_near(x, goal, tol, k=1.0) -> tuple:
    """(x, goal) times k as texts, for a value that has to end within tol of its goal: outside of tol the two texts are never nearer than tol as it is written."""
    a, b = num(k * x), num(k * goal)
    if os.environ.get("HOST2_LIMIT_WORDS", "0") != "1" or tol is None or abs(x - goal) <= tol:
        return a, b
    t = float(f"{k * tol:.{0 if k * tol >= 2.0 else 1}f}")
    for n in (None, 1, 2, 3):
        a, b = (a, b) if n is None else (f"{k * x:.{n}f}", f"{k * goal:.{n}f}")
        if abs(float(a) - float(b)) > t + 1e-9:
            break
    return a, b


def xyz(p, k=3) -> str:
    return "[" + ", ".join(f"{float(c) + 0.0:.{k}f}" for c in p) + "]"


def vec(p) -> str:
    """A way from one point to another (action frame), signs shown."""
    return "[" + ", ".join(f"{float(c) + 0.0:+.3f}" for c in p) + "]"


def ml(x) -> str:
    x = float(x)
    s = f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 1 else f"{x:.2g}"
    return s[:-2] if s.endswith(".0") else s


def _back(w) -> str:
    from rua.host2 import one_word as OW
    return OW.back(w)


def _in(d) -> str:
    """'in the right hand', or how far it is (HOST2_ONE_WORD: d['carry'], the share of its weight the robot carries while something else touches it)."""
    if not d.get("hand"):
        return "in the hand"
    from rua.host2 import one_word as OW
    return OW.target_words(d["hand"], d.get("carry"))


def _lies(d) -> bool:
    """Its weight is still carried by something else (d['carry'] is only there with HOST2_ONE_WORD=1)."""
    from rua.host2 import one_word as OW
    return d.get("carry") is not None and float(d["carry"]) <= OW.NONE


def _hangs(d, lean) -> str:
    """HOST2_CAP_HANGS: a closed vessel in the air by its cap, as it is: what holds it, by what, what is under it and how far down (d["below"], the very reading of the state line; a host that does not send it: d['gap_mm'], d['on']),
    what else pushes on it, and what the step counts."""
    from rua.host2 import below_it as BI

    air = BI.words(d.get("below"))
    if not air and d.get("gap_mm") is not None:
        on = str(d.get("on") or "")
        air = f", below it {num(d['gap_mm'])} mm of air" + (f", then {on[3:] if on.startswith('on ') else on}" if on else "")
    also = f"; {' and '.join(d['touches'])} still pushes on it ({d['push_n']:.2f} N)" if d.get("touches") and d.get("push_n") is not None else ""
    return (f"hangs by its cap from the {d['hand']} hand, {num(abs(d['up_mm']))} mm {'above' if d['up_mm'] >= 0 else 'below'} where it stood{lean}{air}{also}; that hand grips the cap, not {d['name']} itself, "
            f"and this step counts a grip on {d['name']} itself")


def _stands(d) -> str:
    """How a thing stands: in which hand and how high, or upright / lying / tilted, on what."""
    t = float(d.get("tilt") or 0.0)
    if d.get("hand") or d.get("held"):
        lean = "" if t < 3.0 else f", tilted {t:.0f} deg{_top_to(d)}"      # (its side: only where a host sends it)
        by = "held by its cap " if d.get("by_cap") else ""
        if by and d.get("only_gripped") and d.get("kind") == "pick" and os.environ.get("HOST2_CAP_ONLY", "0") == "1":      # "not in it as this step counts it (last 0.5 s)" sounds as if time
            if os.environ.get("HOST2_CAP_HANGS", "0") == "1":                                    # "so it is not in the hand here" was not so: it hangs from the hand.  40 picks read it, 18 opened the
                return _hangs(d, lean)                                                           # hand up there, 13 things fell
            return (f"held by its cap by the {d['hand']} hand, {num(abs(d['up_mm']))} mm {'above' if d['up_mm'] >= 0 else 'below'} where it stood{lean}; the fingers are on its cap only: "      # would mend it: 24 picks
                    f"this step counts fingers on {d['name']} itself, so it is not in the hand here")                       # ended by done() so (run2 18, run3 5, run4 1), all lost
        if d.get("push_n") is not None:
            b = d.get("touches") or []
            return (f"{by}gripped by the {d['hand'] + ' ' if d.get('hand') else ''}hand, not in it as this step counts it (last 0.5 s), {num(abs(d['up_mm']))} mm "
                    f"{'above' if d['up_mm'] >= 0 else 'below'} where it stood{lean}; still touches: {' or '.join(b) or 'something beside the hand'}"
                    + f" ({d['push_n']:.2f} N)")
        if d.get("only_gripped"):
            return (f"{by}gripped by the {d['hand'] + ' ' if d.get('hand') else ''}hand, not in it as this step counts it (last 0.5 s), {num(abs(d['up_mm']))} mm "
                    f"{'above' if d['up_mm'] >= 0 else 'below'} where it stood{lean}" + _HW.words(d.get("why")))
        if d.get("not_now"):
            return (f"{by}{'gripped by' if d['not_now']['grips'] else 'at the fingers of'} {'the ' + d['hand'] if d.get('hand') else 'a'} hand, {num(abs(d['up_mm']))} mm "
                    f"{'above' if d['up_mm'] >= 0 else 'below'} where it stood{lean}, not in it as this step counts it at this moment: {_not_now_words(d)}")
        t_ = d.get("touch_now")
        if d.get("kind") == "place" and d.get("hand") and os.environ.get("HOST2_TRUE_WORDS", "0") == "1":      # it hung in the hand when the step began: "0 mm above where it stood" (98 of 98)
            return f"{by}{_in(d)}{lean}"
        if t >= 60.0 and _lies(d):                                    # HOST2_ONE_WORD: a bottle lying on the bench with fingers on it read "42 mm above where it stood, tilted 90 deg": its own half width
            return f"{by}{_in(d)}, lying{lean}"
        return (f"{by}{_in(d)}, {num(abs(d['up_mm']))} mm {'above' if d['up_mm'] >= 0 else 'below'} where it stood{lean}"
                + (f"; touches {' and '.join(t_[0]) or 'something beside the hand'} now ({t_[1]:.2f} N)" if t_ else ""))
    s = float(d.get("side_mm") or 0.0)
    far = f", {num(s)} mm from where it stood" if s >= MOVED_MM and not (d.get("kind") == "place" and TP.on()) else ""      # HOST2_TOLD_PLAIN: a place's thing hung in the hand when the step began
    if far and d.get("shift_ok_mm") is not None and s <= d["shift_ok_mm"]:
        far += f" (up to {int(d['shift_ok_mm'])} mm is no fault)"
    far += _NN.text(d)                                               # (HOST2_NAMED_NOW)
    if float(d.get("gap_mm") or 0.0) > CLEAR_MM and d.get("how") != "floor":
        if d.get("kept_by"):                                            # HOST2_AIR_SAYS
            return f"in no hand, {'lying' if t > 60.0 else 'leaning'} on or hanging in {' and '.join(d['kept_by'])}, {num(d['gap_mm'])} mm of air under its lowest point{far}, tilt {t:.0f} deg"
        return f"in no hand, {num(d['gap_mm'])} mm of air between it and what is under it{far}, tilt {t:.0f} deg"
    how = "lies on the floor" if d.get("how") == "floor" else "stands upright" if t < 3.0 else f"lies (tilt {t:.0f} deg)" if d.get("how") == "lying" else f"stands tilted {t:.0f} deg"
    by = f", the {d['leans_on']['hand']} hand against it ({d['leans_on']['n']:.2g} N)" if d.get("leans_on") else ""
    return how + (f" {d['on']}" if d.get("on") else "") + by + far


def text(now) -> str:
    if not isinstance(now, dict) or now.get("kind") not in _TEXT:
        return ""
    s = _TEXT[now["kind"]](now)
    if now.get("band") and s:                                      # (HOST2_GRIP_BAND)
        from rua.skills import _band
        s += _band.text(now)
    if now.get("low_now") and s:                                   # (HOST2_LOW_AS_NOW)
        from rua.skills import _low_now
        s += _low_now.text(now)
    if s and any(isinstance(q, dict) and (q.get("upright") or q.get("ends")) for q in (now, now.get("of"))):      # (HOST2_FALLEN_SAYS)
        from rua.skills import _fallen
        s += _fallen.text(now)
    if s and isinstance(now.get("of"), dict) and (now["of"].get("held_up") or now["of"].get("ran") or now["of"].get("open_most")):      # (HOST2_HELD_UPRIGHT)
        from rua.skills import _held_upright
        s += _held_upright.text(now, ml)
    if s and (now.get("turn_over") or now.get("turn_least")):      # (HOST2_TURN_OVER)
        from rua.skills import _turn_over
        s += _turn_over.text(now)
    if now.get("pose") and s:                                      # (HOST2_HAND_POSE)
        from rua.skills import _pose
        s += _pose.text(now)
    if now.get("not_opened") and s:                                # (HOST2_NOT_OPENED=2)
        from rua.host2 import not_opened as _NO
        s += _NO.line(now)
    return s


def _t_joint(d):
    u, k = ("mm", 1e3) if d["slides"] else ("deg", 180.0 / math.pi)
    v, a = told_near(d["value"], d["asked"], d.get("tol"), k)
    s = f"{d['name']}: now at {v} {u} (asked {a} {u}" + (f", tolerance {k * d['tol']:.{0 if k * d['tol'] >= 2.0 else 1}f} {u})" if d.get("tol") is not None else ")")
    s += f"; {d['what']} centred at {xyz(d['at'])}" if d.get("at") else ""
    if d.get("goes") or d.get("touch") or "wider" in d:
        from rua.skills.door import facts as DF
        s += DF.now_text(d)
    return s


def _t_turn(d):
    way, back = ("counter-clockwise", "clockwise") if d["ccw"] else ("clockwise", "counter-clockwise")
    t, seen = float(d["turned"]), d.get("seen") or "from above"
    if d.get("shut") is not None:
        s = (f"{d['name']}: stands at {told(d['stands'], d['shut'], True, d.get('ok'))} deg (0 = shut; asked: shut, {num(d['shut'])} deg or less, {way} seen {seen}), turned "
             + (f"{num(t)} deg {way} in this step" if t > -0.05 else f"{num(-t)} deg {back} in this step, the wrong way"))
        return s + (f"; its middle at {xyz(d['at'])}" if d.get("at") else "")
    if d.get("knob_band") is not None:
        s = (f"{d['name']}: stands at {d['stands']:.0f} deg = set to {d['set_bar']:.2f} bar (asked: {d['knob_band'][0]} to {d['knob_band'][1]} deg), turned "
             + (f"{num(t)} deg {way}" if t > -0.05 else f"{num(-t)} deg {back}") + f" seen {seen} in this step")
        return s + (f"; its middle at {xyz(d['at'])}" if d.get("at") else "")
    s = f"{d['name']}: turned {told(t, d['asked'], met=d.get('ok'))} of {num(d['asked'])} deg {way} (seen {seen}) in this step" if t > -0.05 else \
        f"{d['name']}: turned {num(-t)} deg {back} in this step (asked: {num(d['asked'])} deg {way}, seen {seen})"
    return s + (f"; its middle at {xyz(d['at'])}" if d.get("at") else "")


def _t_pick(d):
    if not d.get("mid"):
        return f"{d['name']}: {_stands(d)}; base centre at {xyz(d['at'])}"
    from rua.skills import _lean_axis as LX                  # HOST2_LEAN_AXIS: its top too, where that is beside its middle
    s = f"{d['name']}: {_stands(d)}; its middle at {xyz(d['mid'])}"
    s += f" (z {min(d['at'][2], d['top'][2]):.3f} to {max(d['at'][2], d['top'][2]):.3f}{', its top at ' + xyz(d['top']) if not d.get('hand') and LX.top_beside(d['mid'], d['top'], d.get('tilt')) else ''})" if float(d.get("tilt") or 0.0) < 10.0 else f", its ends at {xyz(d['at'])}{' (base)' if d.get('ends') or TP.on() else ''} and {xyz(d['top'])}{' (top)' if d.get('ends') or TP.on() else ''}"
    if d.get("spill"):
        from rua.skills import _spill as SP
        s += SP.said(d["spill"], ml)
    if d.get("not_by_tongs"):
        s += "; " + d["not_by_tongs"]
    if d.get("jaws"):
        s += "; " + d["jaws"]
    if d.get("hand"):
        k = d.get("grip_off")
        return s + (f"; its axis runs {num(k['beside_mm'])} mm beside the hand's grip point, which is {num(abs(k['over_mm']))} mm {'above' if k['over_mm'] >= 0 else 'below'} its middle" if k else "") + _still_in_words(d) + _grip_end_words(d) + (f"; {d['next']}" if d.get("next") else "")
    s += _t_hands(d, "it") + _t_in(d)
    if d.get("hands"):
        s += LX.beside_grip(d["hands"][0]["hand"], d["hands"][0]["grip"], d["at"], d["top"], d.get("tilt"))
    if d.get("reach"):
        s += "; from where the robot stands now, at that height and side the joints take the grip point of " + "; of ".join(f"the {h} hand to {w}" for h, w in d["reach"])
    return s


def _t_in(d) -> str:
    """Whether the nearest hand's grip point is inside the thing (its cylinder between its two ends), else how far outside.  (12-22: with the point 19 mm short of its
    wall the line said "it stands between the thumb and a finger", the policy closed there and the bottle was pushed over.)"""
    if not d.get("hands") or not d.get("r"):
        return ""
    g, a, b = d["hands"][0]["grip"], d["at"], d["top"]
    ax = [q - p for p, q in zip(a, b)]
    L = math.hypot(*ax)
    if L < 1e-6:
        return ""
    v = [q - p for p, q in zip(a, g)]
    along = sum(p * q for p, q in zip(v, ax)) / L
    beside = math.sqrt(max(0.0, sum(c * c for c in v) - along * along)) - d["r"]
    past, end = (along - L, "its top" if float(d.get("tilt") or 0.0) < 45.0 else "its upper end") if along > L else (-along, "its base")
    w = ([f"{num(1e3 * beside)} mm outside its wall"] if beside > 0.0005 else []) + ([f"{num(1e3 * past)} mm past {end}"] if past > 0.0005 else [])
    if w:
        return "; the grip point, where the fingers close, is " + " and ".join(w)          # (27B, 12-22: "30 mm above the middle, exactly where a grasp works", closed 14 mm past the top)
    return "; the grip point is inside it" + (", between the thumb and a finger" if float(d.get("between") or 0.0) >= 0.99 else "")


def _there(p) -> bool:
    """within what its place allows: the way that is left to it ([+0.000, +0.000, +0.000]) says nothing then"""
    return bool(os.environ.get("HOST2_TRUE_WORDS", "0") == "1" and p.get("tol_mm") and p["side_mm"] <= p["tol_mm"][0] and abs(p["up_mm"]) <= p["tol_mm"][1])


def _asked(p, i) -> str:
    """HOST2_TRUE_WORDS: " (asked: at most 24)" beside a distance from the place that is near what the place allows; far away the facts' line alone says it.  run3: "24 mm sideways" with
    "within 24 mm" two pages up: moved on although in place, or let go outside it."""
    if os.environ.get("HOST2_TRUE_WORDS", "0") != "1" or not p.get("tol_mm") or p.get("clip") or max(p["side_mm"] / max(p["tol_mm"][0], 1.0), abs(p["up_mm"]) / max(p["tol_mm"][1], 1.0)) > 3.0:
        return ""
    return f" (asked: at most {num(p['tol_mm'][i])})"


def _t_place(d):
    s, p = f"{d['name']}: {_stands(d)}; base centre at {xyz(d['at'])}" + (f", its top at {xyz(d['top'])}" if d.get("top") and float(d.get("tilt") or 0.0) >= 3.0 else ""), d.get("place")
    if not p:
        return s
    s += f"; that is {num(p['side_mm']) if not p.get('tol_mm') else told(p['side_mm'], p['tol_mm'][0], True)} mm sideways{_asked(p, 0)} and {num(abs(p['up_mm'])) if not p.get('tol_mm') else told(abs(p['up_mm']), p['tol_mm'][1], True)} mm{_asked(p, 1)} {'above' if p['up_mm'] >= 0 else 'below'} its place {p['name']}{f" (its base centre there: {xyz(p['at'])})" if (p.get('hand_at') or p.get('hand_stop')) and d.get('hand') else ', ' + xyz(p['at'])}"
    if d.get("fell_mm"):                                                  # (HOST2_SET_DOWN)
        s += f"; it was let go {d['fell_mm']} mm over what it stands on"
    if p.get("reach"):                                                    # (HOST2_SEAT_REACH)
        from rua.skills import _seat_reach
        s += _seat_reach.text(d)
    if p.get("axis_seat"):                                                # (HOST2_SEAT_AXIS)
        from rua.skills import _seat_axis
        s += _seat_axis.text(d)
    if p.get("fit"):                                                      # (HOST2_FIT_SQUARE)
        from rua.skills import _fit_square
        s += _fit_square.target_words(p["fit"], d["name"])
    if p.get("chamber"):
        s += "; " + p["chamber"]
    if p.get("clip"):
        s += "; " + p["clip"]
    if p.get("lean_max") is not None and float(d.get("tilt") or 0.0) > p["lean_max"] and not (p.get("clip") and os.environ.get("HOST2_TRUE_WORDS", "0") == "1"):             # 12-22: let go at 26 deg "so it settles upright" it fell (27B)
        if p.get("may_lie"):                                              # HOST2_PLAIN_FACTS: a 10 mL syringe on its pad, lying, paid by the rule, was called a fault
            s += f"; it does not stand within {p['lean_max']:.0f} deg of upright; lying within 15 deg of one of its stable lying poses counts at its place too"
        else:
            s += f"; it leans more than the {p['lean_max']:.0f} deg its place allows"
    if d.get("spill"):
        from rua.skills import _spill as SP
        s += SP.said(d["spill"], ml)
    if d.get("upright_at") and float(d.get("tilt") or 0.0) >= 3.0 and not (p.get("hand_ypr") and p.get("hand_at") and d.get("hand")):      # these angles stand with the hand's own place below; next to the place of the base centre the model joined the two (qtube50_2 onto the pan, fallen)
        s += "; it is upright with that hand at yaw_deg {}, pitch_deg {}, roll_deg {}".format(*d["upright_at"])
    s += f"; from its base centre to the place: {vec(p['way'])}" if p.get("way") and not p.get("hand_at") and not p.get("hand_stop") and not p.get("axis_seat") and not _there(p) else ""          # the way of the thing's foot, or the hand's own place: not both
    if p.get("hand_at") and d.get("hand") and p.get("hand_up_mm"):          # HOST2_PLACE_AIR: the hand's place told lies a few mm over the seat
        from rua.skills import _place_air as PA
        s += PA.target_words(d["hand"], p["hand_up_mm"], xyz(p["hand_at"], 4 if p.get("fine") else 3), "yaw_deg {}, pitch_deg {}, roll_deg {}".format(*p["hand_ypr"]) if p.get("hand_ypr") else "turned as now")
    elif p.get("hand_at") and d.get("hand"):                                # (HOST2_PLACE_HAND_AT); the form that is not read as said of now
        s += f"; it is not in its place now: it stands there{', upright,' if p.get('hand_ypr') else ''} once the {d['hand']} hand is at {xyz(p['hand_at'], 4 if p.get('fine') else 3)}, " + (
            "yaw_deg {}, pitch_deg {}, roll_deg {}".format(*p["hand_ypr"]) if p.get("hand_ypr") else "turned as now")
        if p.get("named_stop"):                                           # (HOST2_NAMED_ASKED)
            from rua.skills import _named_asked
            s += _named_asked.text(d)
    elif p.get("hand_stop") and d.get("hand"):
        s += (TP.target(d["hand"], xyz(p["hand_there"]), "yaw_deg {}, pitch_deg {}, roll_deg {}".format(*p["hand_there_turn"]) if p.get("hand_there_turn") else "turned as now") if p.get("hand_there") else "") + f"; it is not in its place now, and held as now the {d['hand']} hand does not get there: {p['hand_stop']}"
    if p.get("opens") or d.get("wall"):                                   # (HOST2_LET_GO_ROOM); wall: an earlier check (value 2)
        from rua.skills import _let_go
        s += _let_go.text(d)
    return s


def _air(d) -> str:
    """a cap in no hand that stands on nothing, in the words _stands has for a container"""
    if d.get("kept_hand"):
        return f"let go but not set down: the {d['kept_hand']} hand still touches it, with {num(d['air_mm'])} mm of air under it"
    if d.get("kept_by"):
        return f"in no hand, lying on or hanging in {' and '.join(d['kept_by'])}, {num(d['air_mm'])} mm of air under its lowest point"
    return f"in no hand, {num(d['air_mm'])} mm of air between it and what is under it"


CAP_WORDS = os.environ.get("HOST2_CAP_WORDS", "0") == "1"
#   12-23 (read by an earlier check in whole messages of run2 and run3): a cap held between the fingers was told with "(that hand is 46 mm open, the cap is 58 mm across)", in 1040 of 1124 such lines a
#   number smaller than the cap in that hand; and "on the thread start, turned 350 of 450 deg closed".  1: the opening only beside a cap the hand does not grip; "on the thread" from the first counted
#   degree on; and cap_thread.py's "from 180 deg on the thread holds the cap" only for a cap that has more than 180 deg to go.  Read on the host.


def _t_cap(d):
    from rua.skills import _cap_over as CO
    from rua.skills._levels import counted
    turned = f"turned {counted(d['turned'], d['asked'])} deg {'closed' if d['closing'] else 'open'}"
    if CO.up_said() and d["closing"] and 1.0 <= d["turned"] < d["asked"]:                # 535 of 540 was let go as "nearly there" and is judged off; no bound changed
        turned += f" ({CO.short_of(d['turned'], d['asked'])} deg short of closed)"
    hand = f"in the {d['hand']} hand" if d.get("hand") else ""
    if d["on"]:
        s = "on" if d["closing"] else f"on, {turned}"
        s += _t_grip(d, hand)
    elif d.get("seated"):
        s = ("off the thread, on the mouth, " if not d["closing"] else "on the thread start, " if not CAP_WORDS or d["turned"] < 1.0 else "on the thread, ") + (f"leaning {num(d['askew'])} deg on it{_top_to(d)}, " if d["closing"] and (d.get("askew") or 0.0) >= 5.0 else "") + (turned if d["closing"] else (hand or "let go"))
        s += _t_grip(d, hand) if d["closing"] else ""
    else:
        far = f", {num(d['seat_mm'])} mm from its seat on the mouth" if d["closing"] else ""
        if far and d.get("to_seat"):
            from rua.host2 import hand_words as HW
            say = HW.beside(d["to_seat"], 0.003)
            far += ", which is [" + ", ".join(f"{x:+.3f}" for x in d["to_seat"]) + "] from where it is" + (f" ({say})" if say else "")
        g = d.get("laid")
        if hand and g:                                               # (_laid): "in the hand" only when nothing else carries it; and how far that hand is closed against what it closed on
            size = f"that hand is {num(g['open_mm'])} mm open, the cap is {num(g['wide_mm'])} mm across"
            hand = (_off_mouth(g, d) if "off_mouth" in g else (hand if not g["on"] else f"still {g['on']}, in the {d['hand']} hand's grip") if CAP_WORDS and not (g["on"] and d.get("uncounted")) else f"{hand} ({size})" if not g["on"] else f"still {g['on']}, the {d['hand']} hand closed on it but not gripping it as the thread counts it ({size})" if d.get("uncounted") else
                    f"still {g['on']}, in the {d['hand']} hand's grip ({size})")
        far = (f", {d['lies']}" + (" (it goes on with its open side down)" if d["closing"] else "") if d.get("lies") else f", tilted {num(d['tilt'])} deg{_top_to(d)}" if (d.get("tilt") or 0.0) >= 5.0 else ", top up" if d.get("top_up") else "") + (f", its lowest point {num(d['over'][1])} mm over {d['over'][0]}{_cap_down(d)}" if d.get("over") else "") + far
        if d.get("start_z") is not None:
            far += f"; inside the bounds of the thread start: let go here it sits on it, centred at z {d['start_z']:.3f}"
        s = "off, " + (hand or ("lies on the floor" if d.get("how") == "floor" else _air(d) if d.get("air_mm") else f"lies {d.get('lies_on') or 'free'}")) + far
    s = (cap_asks(d) if d.get("asks") else "") + s
    return f"cap of {d['name']}: {s}; centred at {xyz(d['at'])}" + _cap_beside(d) + _t_hands(dict(d, hand=None) if d.get("uncounted") else d, "the cap's centre") + _t_ends(d.get("ends")) + _t_hand_at(d, d, *_at_start(d)) + _t_no_place(d) + _t_turned(d) + f"; the container: {_stands(d['of'])}"


def _top_to(d) -> str:
    """" (its top toward [0.97, 0.25, 0], ahead)": the side a held cap leans to; "": not asked, or nearly straight up or down."""
    from rua.host2 import hand_words as HW
    v = d.get("top_to")
    n = math.hypot(v[0], v[1]) if v else 0.0
    return "" if n < 0.05 else f" (its top toward [{v[0] / n + 0.0:.2f}, {v[1] / n + 0.0:.2f}, 0], {HW.word([v[0] / n, v[1] / n, 0.0])})"


def _off_mouth(g, d) -> str:
    from rua.skills import _cap_sits as CI
    return CI.words(g, d["hand"], _called, f" ({num(g['open_mm'])} mm open, the cap is {num(g['wide_mm'])} mm across)" if d.get("uncounted") else None)


def _t_turned(d) -> str:
    from rua.skills import _cap_turned as CU
    return CU.words(d.get("turned_over"), d.get("hand"))


def _t_no_place(d) -> str:
    from rua.skills import _cap_over as CO
    return CO.none_words(d["no_place"], d["hand"]) if d.get("no_place") else ""


def _t_ends(e) -> str:
    from rua.skills import _levels as LV
    return LV.now_text(e)


def _t_grip(d, hand) -> str:
    """How a hand has the cap on the thread.  12-22: 'in the right hand's grip' stood here while the call's line said 'not gripped' (a finger on the cap's top, the thumb at
    its side): the 27B took it for the grip it needed and turned."""
    if not hand:
        return ""
    s = f", {hand}, but not gripped as the thread counts it" if d.get("uncounted") else f", {hand}'s grip"
    if d.get("held_low"):
        from rua.skills import _levels as LV
        s += LV.held_words(d["held_low"])
    return s + (" (on its thread the container goes where that hand goes)" if d["on"] else "")         # the 27B, 3 tries of 6: 'let me reposition', a move with the cap still in its fingers, and the bottle lay on its side


def _t_hands(d, what) -> str:
    """For each near hand that does not grip the thing: how to get from where it holds to the thing's point, and what of it presses there."""
    from rua.host2 import hand_words as HW

    s = ""
    for h in d.get("hands") or []:
        if h["hand"] != d.get("hand"):
            say = HW.beside(h["to"], 0.003)                           # also in words: the policy took '-0.069 along y' for its left
            s += f"; from the {h['hand']} hand's grip point {what} is [" + ", ".join(f"{x:+.3f}" for x in h["to"]) + "]" + (f" ({say})" if say else "")
            s += (f", pressed on by {'' if TP.on() else 'its '}" + ", ".join(f"{TP.own_digit(n)} ({num(f)} N)" for n, f in h["on"])) if h.get("on") else ""
    return s


def _at_start(d) -> tuple:
    """HOST2_CAP_START_AT=1: "it stands on the thread start with the left hand at [..], turned as now" is read as said of now: of 24 first replies of two trained
    policies given that sentence 23 turned the cap where it was, 25 mm over the thread; with "it is not on the thread now: it stands on the thread start once the left hand is at [..]" 11 of 11 went there first."""
    from rua.skills import _facts as F
    w = d.get("to_seat") or (0.0, 0.0, 0.0)
    far = math.hypot(float(w[0]), float(w[1]), float(w[2]) + 0.005) > F.AT_START_M                # (the start is 5 mm above the seat)
    return ("it is not on the thread now: it stands on the thread start", "once the {} hand is at") if F.CAP_START_AT and far else ("it stands on the thread start", "with the {} hand at")


def _once() -> str:
    """HOST2_TRUE_WORDS: "it comes there with the left hand at [..]" is read as said of now (1 of 24 went there; "once the left hand is at": 11 of 11): one form for caps, places, tools, pours."""
    return "once the {} hand is at" if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else "with the {} hand at"


def _t_hand_at(d, n, what, by=None) -> str:
    """The next place as the xyz of the hand that holds the tool."""
    if not (d.get("hand") and n.get("hand_at")):
        return ""
    from rua.skills import _plain as PL                      # HOST2_PLAIN_FACTS: "8 mm above it,, upright,"
    what = what.rstrip(",") if PL.on() and n.get("hand_ypr") else what
    return f"; {what}{', upright,' if n.get('hand_ypr') else ''} {(by or _once()).format(d['hand'])} {xyz(n['hand_at'])}, " + (f"ypr {n['hand_ypr']}" if n.get("hand_ypr") else "turned as now")


def _t_still(d, n) -> str:
    k = n.get("still")
    if k and d.get("hand") and "over_mm" in k:
        return f"; {d['end']} is {num(k['over_mm'])} mm above the rim of {k['in']}; it is {num(k.get('above_mm', 10.0))} mm above that rim, straight up, {_once().format(d['hand'])} {xyz(k['hand_at'])}"
    return "" if not k or not d.get("hand") else (f"; {d['end']} is still in {k['in']}, {num(k['down_mm'])} mm below its rim; it is out of it, {num(k.get('above_mm', 10.0))} mm above that rim, straight up, {_once().format(d['hand'])} "
                                                  f"{xyz(k['hand_at'])}" + _t_no_reach(k, n))


def _t_no_reach(k, n) -> str:
    """_out_of_reach's words."""
    if not k.get("no"):
        return ""
    return f"; straight up from there to z {k['high']:.3f}, the height of the level way to {n['in']}, is {k['no']}" + (f"; on that way the hand is in reach from {xyz(k['from_at'])} on" if k.get("from_at") else "")


def _t_way_in(d, n) -> str:
    from rua.skills import _tool_words as TW                 # (HOST2_STAND_NOTCH)
    return TW.way_in_words(n, d["hand"]) if d.get("hand") and n.get("lift_mm") else ""


def _t_stand(d, n) -> str:
    from rua.skills import _tool_words as TW                 # (HOST2_HAND_PLACES)
    return TW.stand_words(n, d["hand"])


def _t_far(n, what) -> str:
    from rua.skills import _far_u as FU
    f = n.get("far")
    return "" if not f else f"; {what} is {f['m']} m from the robot" + (f", at the station {f['at']}{FU.words(f)}" if f.get("at") else "") + f": a move goes no farther than {FAR_M:g} m from where the robot stands"


def _t_ring(d, n) -> str:
    """HOST2_RARE_FACTS: a spatula goes into its ring from above: over the ring first, then straight down (_rare.ring)."""
    r = n.get("ring")
    if not r or not (d.get("hand") and n.get("hand_at")):
        return ""
    over = [n["hand_at"][0], n["hand_at"][1], round(float(n["hand_at"][2]) + 1e-3 * r["up_mm"], 3)]
    by = _once().format(d["hand"])
    fits = "" if r.get("lean_most") is None else f", which the spoon passes freely up to a lean of {num(r['lean_most'])} deg"      # "within .. 12 deg .. the stand takes it" was the only lean told
    return (f"; its stand holds it in a ring {num(r['across_mm'])} mm across{fits}: its spoon is 10 mm over that ring{', upright,' if n.get('hand_ypr') else ''} {by} {xyz(over)}, "
            + (f"ypr {n['hand_ypr']}" if n.get("hand_ypr") else "turned as now") + f"; from there {num(r['up_mm'])} mm straight down the tool is in its place, {by} {xyz(n['hand_at'])}"
            + _t_home(d, n) + (_t_beside(d, n) if r.get("lean_most") is not None else ""))


def _t_home(d, n) -> str:
    if not n.get("home"):
        return ""
    from rua.skills import _tool_home as TO                  # (HOST2_TOOL_HOME)
    return TO.words(n, d["hand"])


def _down(d, n) -> float | None:
    """HOST2_RARE_FACTS: how far straight down (mm) a spatula's place is from over the opening; None: no such pair of places, or another tool.
    The place over the opening named first, the way out of the other vessel second and the place itself last was read as: to the place, then up over the opening, and let go there, 24 mm above the rim
    (lab 3 k 79, 12-23 16:17: spilled; the same message asked again 5 times: 2 of 5 so, 1 of 5 over it and down; in this order 5 of 5 over it and down)."""
    if d.get("verb") == "pipette" and os.environ.get("HOST2_TIP_DOWN", "0") == "1":             # told as two equal places, straight to the one inside from beside or below: 0 of 16, the vial knocked over in 13
        ok = n.get("over") and n.get("words") and d.get("hand") and n.get("hand_at") and n.get("in_at") and not n.get("cross") and math.dist(n["hand_at"][:2], n["in_at"][:2]) < 0.0025
        return 1e3 * (float(n["hand_at"][2]) - float(n["in_at"][2])) if ok else None
    if d.get("verb") != "scrape" or os.environ.get("HOST2_RARE_FACTS", "0") != "1" or not (n.get("over") and n.get("words") and d.get("hand") and n.get("hand_at") and n.get("in_at")):
        return None
    return 1e3 * (float(n["hand_at"][2]) - float(n["in_at"][2]))


def _t_beside(d, n) -> str:
    return f"; at these places turned as now, not to that ypr, the tool leans on and {d['end']} comes {num(n['beside_mm'])} mm beside" if n.get("beside_mm") else ""


def _t_tip_more(d, n) -> str:
    """HOST2_TIP_HAND_AT (tip_more): nothing without its fields."""
    if n.get("far") and d.get("hand"):
        return _t_still(d, n) + _t_far(n, n.get("in"))
    if not (n.get("words") and d.get("hand") and n.get("hand_at")):
        return ""
    h = d["hand"]
    s = f"; it {'is' if n.get('now') is None else 'comes'} in{'' if n.get('now') is None else 'to'} the {n['what']} place {_once().format(h)} {xyz(n['in_at'])}, turned the same" if n.get("in_at") and not n.get("cross") else ""
    down = _down(d, n)
    if down is not None:
        s = f"; from there {num(down)} mm straight down it is in the {n['what']} place, {_once().format(h)} {xyz(n['in_at'])}"
    s += _t_beside(d, n)
    r = n.get("room") or {}
    w = r.get("why")
    if w:
        at = f"over the opening, turned {'to that ypr' if n.get('hand_ypr') else 'as now'}, " if n.get("over") else ""
        from rua.host2 import one_word as OW                      # HOST2_ONE_WORD: a link in a reader's words
        from . import _way_first as WF                            # the way over what stands between is told in the same line

        part = OW.part_on_host(w.get("part") or "arm")
        s += "; " + at + {"goal_inside": f"the {part} would be {num(w.get('mm') or 0)} mm inside {w.get('thing')}" + _back(w),
                          "in_the_way": ("the hand stands clear; in one move from where it is now no way to it was found" if WF.told(n) else "the hand stands clear, but no way to it was found from where it is now") + (f" (in the way: {w['thing']})" if w.get("thing") else "")
                          }.get(w["why"], "that place is out of the arm's reach" + (f" by {num(w['mm'])} mm" if w.get("mm") else ""))
        c = r.get("clear")
        if c:
            s += f"; turned {abs(c['turn'])} deg about the upright to the {'left' if c['turn'] > 0 else 'right'} the hand stands clear there: at {xyz(c['hand_at'])}, ypr {c['ypr']}"
            if down is not None and d.get("verb") == "pipette":   # HOST2_TIP_DOWN: the place inside was then taken from the other turn (5 of 28, 10 to 29 mm beside)
                s += f", and from there {num(down)} mm straight down it is in the {n['what']} place"
        elif w["why"] != "in_the_way":
            from . import _narrow_no as NN                        # (HOST2_NARROW_NO)
            s += NN.tool_turns() + (
                f"; held {r['lower_mm']} mm lower on its handle, turned as now, {'the hand has room there' if NN.on() else 'it does'}" if r.get("lower_mm") else "")
    if n.get("from_u"):
        from rua.skills import _from_u as FR
        s += "; " + FR.words(n["from_u"]) if FR.words(n["from_u"]) else ""
    if n.get("leaned"):
        from rua.skills import _tool_lean as TL
        s += TL.words(n["leaned"])
    return s if (down is not None and d.get("verb") != "pipette") or n.get("cross") else _t_still(d, n) + s


def _t_press(d):
    def one(k):
        h = d["hold_s"].get(k)
        return k + (f" (held {told(d['held_s'].get(k) or 0.0, h, met=k in d['down'])} of {num(h)} s)" if h else "")
    left = [k for k in d["keys"] if k not in d["down"]]
    pressed = [one(k) for k in d["down"]] + [f"{k} (not asked)" for k in d["wrong"]]
    s = f"keys of {d['name']} pressed so far in this step: {', '.join(pressed) or 'none'}; still asked: {', '.join(one(k) if d['hold_s'].get(k) else k for k in left) or 'none'}"
    s += f", its face centred at {xyz(d['at'])}" if d.get("at") and len(left) == 1 else f" ({left[0]} at {xyz(d['at'])})" if d.get("at") else ""
    # 12-22: the finger that pressed in the step before can still be on its key when this one begins; the panel counts a press when the key goes down
    return s + (f"; still held down from the step before (no press of this step; a press counts when the key goes down anew): {', '.join(d['resting'])}" if d.get("resting") else "")


def _t_pour(d):
    into, band = d["into_ml"], d.get("band_ml")
    into = f"{math.floor(100.0 * into + 1e-6) / 100.0:.2f}" if d.get("short") else ml(into) if band is None else told(into, d["asked_ml"] + band, True, show=ml) if into > d["asked_ml"] + band else told(into, d["asked_ml"] - band, show=ml)
    s = f"{into} of {ml(d['asked_ml'])} mL poured from {d['name']} into {d['to']} so far, {ml(d['spilled_ml']) if d.get('drop_ml') is None else told(d['spilled_ml'], d['drop_ml'], True, show=ml)} mL spilled"
    if d.get("over_ml"):                                              # (HOST2_OVERFLOW)
        from rua.skills.pour import overflow as OV
        s += OV.words(d["over_ml"], d["brim_ml"], d["to"], ml)
    if d.get("plunger"):                                              # a syringe is emptied by its plunger
        from rua.host2 import syringe_plunger as SPL
        return s + SPL.pour_words(d["plunger"], d["name"], d["to"], d.get("hand"))
    pf = d.get("pf") or {}
    if d.get("closed"):
        from rua.skills.pour import closed as CL
        s += "; " + CL.words(d["closed"], d["name"], d["to"])
        if d["closed"].get("src"):                                    # (no tilt at which liquid leaves is told of a closed vessel)
            d, pf = dict(d, more=None), dict(pf, tilts=None)
    if pf.get("facts"):                                               # (HOST2_POUR_FACTS=1)
        from rua.skills.pour import more as PM
        s += f"; now {'in the ' + d['hand'] + ' hand' if d.get('hand') else 'not in a hand'}, {PM.words(pf, d.get('hand'), d['to'], num, xyz)}"
        return s + (f"; {PM.tilt_words(pf['tilts'], d['asked_ml'], ml, pf.get('tilt'))}" if pf.get("tilts") else "") + f"; {PM.place_words(pf, d.get('hand'), d['to'], xyz, vec, num)}"
    s += f"; now {_in(d) if d.get('hand') else 'not in a hand'}, tilted {num(d['tilt'])} deg"
    if d.get("side_mm") is not None:
        s += f", its lip {num(d['side_mm'])} mm sideways from the mouth's axis, {num(abs(d['up_mm']))} mm {'above' if d['up_mm'] >= 0 else 'below'} the rim"
    if d.get("more"):
        s += (f"; the {ml(d['more']['left_ml'])} mL still in it start to leave at a tilt of {num(d['more']['runs_deg'])} deg, " +
              (f"what is missing of the {ml(d['asked_ml'])} mL has left at {num(d['more']['done_deg'])} deg" if d["more"]["part"] else f"all of it has left at {num(d['more']['done_deg'])} deg"))
    if d.get("lip"):
        s += f"; the lip's lowest point is at {xyz(d['lip']['at'])}, from there to the middle of {d['to']}'s mouth: {vec(d['lip']['way'])}"
    if pf.get("room"):
        from rua.skills.pour import more as PM
        s += "; " + PM.room_words(pf["room"], d.get("hand"))
    return s


def _t_tool(d):
    if d.get("syringe"):
        way = f"{told(d['part'] * d['asked_mm'], d['asked_mm'])} of {num(d['asked_mm'])} mm"
        s = f"plunger of {d['name']}: " + (f"the pulling hand has gone {way} so far" if (d.get("is") or {}).get("by_hand") else f"{way} drawn so far")      # 12-25: of a plunger that can stay behind the hand
        if d.get("is"):                                                 # (HOST2_SYRINGE_NOW)
            from rua.host2 import syringe_now as SN
            s += SN.words(d["is"], d["name"])
        return s
    n = d["loads"]
    s = f"{d['done']} of {n} load{'s' if n != 1 else ''}" + (f" ({ml(d['ml'] * d['done'] / max(1, n))} of {ml(d['ml'])} mL)" if d.get("ml") else "") + f" moved from {d['from']} to {d['to']}"
    s += ", a load spilled" if d["spilled"] else ""
    where = _in(d) if d.get("hand") else "in the hand" if d.get("held") else "in its stand" if d.get("docked") else f"out of its stand ({num(d['off_mm'])} mm)" if d.get("off_mm") is not None else "not in a hand"
    if (d.get("hand") or d.get("held")) and d.get("off_mm") is not None and d["off_mm"] < 150.0:      # still among the arms of its stand or out of it
        where += f", {told(d['off_mm'], DOCK_MM, True)} mm from its place in the stand"
    if d.get("beside_flat") is not None:
        where += f", its pinch {num(d['beside_flat'])} deg aslant on the handle's sides (0 = square)"
    s += f"; {d['name']} {where}, {'loaded' if d['loaded'] else _part_words(d.get('part'))}"
    if d.get("docked") and not d.get("held") and d.get("grip_at"):              # while it hangs untouched, where a hand holds it is what counts (the rest stands in the facts)
        return s + (_t_far({"far": d["grip_far"]}, "it") if d.get("grip_far") else f"; its held place at {xyz(d['grip_at'])}" + _t_hands(d, "it"))
    s += f", {d['end']} at {xyz(d['at'])}"
    if d.get("lean"):
        k = d["lean"]
        s += f", leaning {k['deg']} deg" + (f" (upright after a turn of {k['deg']} deg about [{', '.join(f'{c:.2f}' for c in k['about'])}])" if k["deg"] >= 3 and k.get("about") else "")
    if d.get("in_ring"):
        from rua.skills import _tool_hold as TH
        s += TH.ring_words(d["in_ring"])
    n = d.get("next")
    if n and n["what"] == "back":
        # 12-22: 4 of 17 pipettings of run2's first rounds had delivered everything and failed at the stand; two let the tool go 54 mm beside its place, one gave up at 28 mm
        there = d.get("off_mm") is not None and float(d["off_mm"]) <= DOCK_MM and float((d.get("lean") or {}).get("deg") or 0.0) <= DOCK_DEG
        way = "" if d.get("verb") == "scrape" and n.get("far") else f"; from the tool to its place in the stand: {vec(n['way'])}"       # no 12 m of way (HOST2_RARE_FACTS; else a scrape has no "far")
        s += "" if d.get("docked") else (_t_still(d, n) + way + (f"; the stand is open only towards {n['open']}" if n.get("open") else "") + (_t_way_in(d, n) or (_t_ring(d, n) or _t_hand_at(d, n, f"the tool stands right over its place in the stand, {num(n['lift_mm'])} mm above it," if n.get("lift_mm") else "the tool is in its place")) + (_t_stand(d, n) if n.get("ways") else "")) + (_t_far(n, "its stand") if d.get("hand") else "") +
                                         f"; let go within {DOCK_MM:.0f} mm and {DOCK_DEG:.0f} deg of its place the stand takes it{' (it is that near now)' if there else ''}")
    elif n:
        from rua.host2 import hand_words as HW

        say, m, now = HW.beside(n["way"], 0.001), n.get("mouth"), n.get("now")
        if (now or {}).get("fallen"):                                          # HOST2_STROKE_WHY: no place in a vessel that lies on its side
            if now.get("top"):                                                 # (HOST2_SCRAPE_LYING)
                s += f"; {now['fallen']}; its base centre is at {xyz(now['at'])}, its top at {xyz(now['top'])}" + (f", {num(now['side_mm'])} mm from where it stood" if now["side_mm"] >= MOVED_MM else "")
                return s + _t_still(d, n)
            return s + f"; {now['fallen']}" + _t_still(d, n)
        if d.get("verb") == "scrape" and n.get("far") and d.get("hand"):
            return s + f"; the {n['what']} place is in {n['in']}" + _t_tip_more(d, n)
        first = bool(n.get("now_first") and m)
        if first:                                                              # HOST2_NOW_FIRST: how it stands now, then where it goes, in this order: behind "once the left hand is at [..]" the
            s += _t_mouth(d, n, m, now)                                        # words "the tip's end is .. 15 mm above its rim; not in the draw place" were read as what that place gives: 7 of 9 replies (an earlier check,
        s += f"; the middle of the {n['what']} place in {n['in']} is " + (     # it_0014) then sent the hand to the tip's own height, 326 mm lower
            f"{say} {'of it' if os.environ.get('HOST2_TRUE_WORDS', '0') != '1' else 'from it'}" if say else "there") + (
            _t_hand_at(d, n, "it is there" if now is None else "it comes there") if not n.get("over") and (say or n.get("hand_ypr")) else "")
        if m and not first:
            s += f"; {d['end']} is " + (("over its opening" if m["off_mm"] <= 0 else f"{num(m['off_mm'])} mm beside its opening") + f", {num(m['up_mm'])} mm above its rim" if m["up_mm"] >= 0 else
                                        ("inside it" if m["off_mm"] <= 0 else "outside it") + f", {num(-m['up_mm'])} mm below its rim")
        if m:
            down = _down(d, n)
            if down is not None:                                           # a spatula: out of the one vessel, over the other, down into its place, named in this order
                s += _t_still(d, n) + _t_hand_at(d, n, f"{'then ' if n.get('still') else ''}it is over the middle of the opening of {n['in']}, {num(n.get('above_mm', 10.0))} mm above its rim,")
            elif n.get("cross") and d.get("hand"):                         # (HOST2_WAY_OUT)
                from rua.skills import _tool_words as TW
                s += TW.way_words(d, n)
            elif n.get("over"):
                s += _t_hand_at(d, n, f"it {'is' if now is None else 'comes'} over the middle of the opening, 10 mm above the rim")
                if n.get("first_way"):                                     # (HOST2_WAY_FIRST)
                    from rua.skills import _way_first as WF
                    s += WF.words(d, n)
            if not first and now is not None and (now["ok"] or m["off_mm"] <= 0 and m["up_mm"] <= 30.0 and now["why"]):
                s += f"; that is in the {n['what']} place" if now["ok"] else f"; not in the {n['what']} place: " + ", ".join(now["why"])
            s += _t_tip_more(d, n)
    if d.get("grip_at"):
        s += (_t_far({"far": d["grip_far"]}, "it") if d.get("grip_far") else f"; its held place at {xyz(d['grip_at'])}" + _t_hands(d, "it"))
    return s


def _part_words(p) -> str:
    from rua.skills.pipette import level as LV
    return LV.words(p)


def _t_mouth(d, n, m, now) -> str:
    """Where the tool's end is NOW against the vessel of its next place, and whether that is the place (HOST2_NOW_FIRST)."""
    up, off, v = m["up_mm"], m["off_mm"], n["in"]
    if n.get("on_rim"):
        from rua.skills import _on_rim as OR
        return OR.words(m, d["end"], v, num)
    s = f"; now {d['end']} is " + ((f"over the opening of {v}" if off <= 0 else f"{num(off)} mm beside the opening of {v}") + f", {num(up)} mm above its rim" if up >= 0 else
                                   (f"inside {v}" if off <= 0 else f"outside {v}") + f", {num(-up)} mm below its rim")
    if now is not None and (now["ok"] or off <= 0 and up <= 30.0 and now["why"]):
        s += f", in the {n['what']} place" if now["ok"] else f", not in the {n['what']} place: " + ", ".join(now["why"])
    return s


def _t_connect(d):
    s = "ports: " + ", ".join(f"{p} {'connected' if on else 'open'}" for p, on in d["ports"].items())
    if d.get("wrong"):
        s += f"; on a port not asked: {', '.join(d['wrong'])}"
    if d.get("line"):                                          # HOST2_RARE_FACTS: the hand's place first
        return f"{s}; {d['line']}"
    if d.get("held"):
        s += f"; {d['held']} in the hand, its nut's face at {xyz(d['at'])}" + (f", {num(d['to_port_mm'])} mm from the port" if d.get("to_port_mm") is not None else "")
    return s + str(d.get("more") or "")


def _t_disconnect(d):
    return "; ".join(f"{n}: {'on its port' if x['seated'] else 'off its port'}, " + ("" if x.get("lies") else f"drawn out {num(max(0.0, x['out_mm']) if 'more' in x else x['out_mm'])} mm, ")
                     + f"{'in the hand' if x['held'] else 'not in a hand'}, {num(x['off_mm'])} mm from its rest place" + (f" (limit {x['lies']})" if x.get("lies") else "") + str(x.get("more") or "")
                     for n, x in d["ends"].items())


def _over_for_good(d) -> str:
    """HOST2_COLD_READ: the judge keeps the largest lean of the whole step: 8 of 35 swirls of run3 and run4 went over the limit, none was done after it, and 79 turns were played on."""
    return ", passed: the largest tilt of the step counts, it cannot be made good" if os.environ.get("HOST2_COLD_READ", "0") == "1" and d["max_tilt"] >= d["tilt_limit"] else ""


def _t_swirl(d):
    from rua.skills.swirl import beside as _BS               # (HOST2_SWIRL_SIDE)
    return (f"{d['name']}: {told(d['rounds'], d['rounds_asked'])} of {num(d['rounds_asked'])} rounds so far, path {told(d['span_mm'], d['span_asked_mm'])} mm wide (at least {num(d['span_asked_mm'])}), largest tilt "
            f"{told(d['max_tilt'], d['tilt_limit'], True, d['max_tilt'] < d['tilt_limit'])} deg (limit {num(d['tilt_limit'])}{_over_for_good(d)}); {_BS.say(d, _stands(d))}{d.get('more') or ''}")


def _t_base(d):
    return f"robot: at {d['at'] or 'no station'} (asked {d['asked']})" + (f", {float(d['far_m']):.2f} m from its line" if d.get("far_m") and d["at"] != d["asked"] else "")


_TEXT = {"joint": _t_joint, "turn": _t_turn, "pick": _t_pick, "place": _t_place, "uncap": _t_cap, "recap": _t_cap, "press": _t_press, "pour": _t_pour, "tool": _t_tool,
         "connect": _t_connect, "disconnect": _t_disconnect, "swirl": _t_swirl, "base": _t_base}
