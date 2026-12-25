"""12-10 (amendment AR, round 1210_1931): physical facts of one step for the classes added that day (base, valve, regulator, uncap, recap,
pour, part, knob; 12-12 EF: pick, place, door too), read from the scene when the step starts (main thread).  Facts only - where a part is, its axis, size and present
value, how the scene's own models (thread, liquid, joints) behave, and what the read-out compares - never a method or the gold's motion.

    step_facts(sess) -> str | None        (sess = a body's episode, rua.episode.EpisodeBase subclass, after _start)

Shown to the RUA as "FACTS OF THIS STEP" (step episodes: the /rua/reset reply's `facts`; whole-task verbs: the executor's meta facts).

12-17 (skill packs): the facts of each kind of step are written in that pack's folder, rua/skills/<class>/facts.py
(step_facts(sess, ctx, args) -> lines | None); step_facts() below calls it through rua.skills.step_facts.  This module keeps the
helpers several packs share (frames, the hand and wrist, the movable parts of an instrument / furniture, the space around a
container, tongs / tweezers, size_fact).  The names that moved into a pack are still readable here (SF.press_key_lines,
SF.cap_pad_text, ...): module __getattr__ below loads the pack's facts.py on first use.
"""
from __future__ import annotations

import math

import numpy as np

from . import checks as CH
from . import clearance as CL
from . import observe as OB


def _r(v, k=3):
    return [round(float(c), k) for c in v]


def _frames(sess, p_w, d_w=None):
    """(world, action frame) of a point (and of a direction when given)."""
    Ti = np.linalg.inv(OB.T_world_base(sess.inner))
    pb = Ti[:3, :3] @ np.asarray(p_w, dtype=float) + Ti[:3, 3]
    if d_w is None:
        return _r(p_w), _r(pb)
    return _r(p_w), _r(pb), _r(np.asarray(d_w, dtype=float), 3), _r(Ti[:3, :3] @ np.asarray(d_w, dtype=float), 3)


def _env_i(inner) -> int:
    return int(getattr(inner, "env_index", 0) or 0)


def _mm(x) -> str:
    return "%.0f" % (float(x) * 1e3)


# ---------------------------------------------------------------- 12-13 (cap cycle round 1213_1311): hand, seat, rule, wrist facts
def hand_reach_text(pad_len_m: float, tip_beyond_m: float, rule_point_m: float) -> str:
    """The long fingers' pads along the TCP's z (TCP = obs['tcp'] = the IK point): the closed fingertips' end ``tip_beyond_m`` beyond
    the TCP, the pads ``pad_len_m`` long ending there; the scene's own rules (grip windows) measure from the pads' centre, which is
    ``rule_point_m`` behind the TCP.  Pure."""
    back = float(pad_len_m) - float(tip_beyond_m)
    return (f"The hand: the ${{w_finger_pads}} are {pad_len_m * 1e3:.1f} mm long along the ${{w_tcp}}'s z (the approach direction, from the hand toward "
            f"the ${{w_fingertips}}) and end at the ${{w_fingertips}}; the ${{w_fingertips}} reach {tip_beyond_m * 1e3:.1f} mm beyond the ${{w_tcp}} and the ${{w_pads}} "
            f"reach {back * 1e3:.1f} mm behind it (towards the hand). The scene's grip and hold windows are measured from the ${{w_pads}}' "
            f"centre, {rule_point_m * 1e3:.1f} mm behind the ${{w_tcp}} along its z.")


def wrist_text(q7_rad, lo_rad: float, hi_rad: float, name: str = "panda_joint7") -> str:
    """The last arm joint: range (the limits the runtime uses), where it stands, the turn left each way about the TCP's z.  Pure."""
    s = (f"The ${{w_wrist}}: obs['joints'] gives the arm's joint angles (rad). A turn of the hand about the ${{w_tcp}}'s own z axis (the approach "
         f"direction) is made by the last joint, {name}, alone: + = right-hand turn about the ${{w_tcp}}'s z (with the ${{w_fingers}} pointing down: "
         f"clockwise seen from above). Its range is {math.degrees(lo_rad):.1f} .. {math.degrees(hi_rad):.1f} deg ({lo_rad:.4f} .. "
         f"{hi_rad:.4f} rad); where it stands, not the hand's yaw in the action frame, sets how far the hand can still turn each way "
         "(the same yaw can be reached with the joint near either end in another arm posture).")
    if q7_rad is not None:
        q = float(q7_rad)
        s += (f" Now {math.degrees(q):.1f} deg: {math.degrees(hi_rad - q):.0f} deg left in + and {math.degrees(q - lo_rad):.0f} deg "
              "left in -.")
    return s


def _rule_point_m() -> float:
    """How far behind the TCP (obs['tcp'], the IK point) the scene's ee frame (the pads' centre, what ScrewCap / GraspAttach measure) is."""
    try:
        from matterix_tasks.chemlab_embodied.fingers import IK_BODY_OFFSET_EXTRA_M as K

        return float(K)
    except Exception:  # noqa: BLE001
        return 0.0


def _hand_lines(sess) -> list:
    """12-13: the pads and fingertips against the TCP, and the last joint (range from reach.LO / HI, the limits the turn uses)."""
    inner = sess.inner
    L = []
    try:
        from matterix_tasks.chemlab_embodied import gestures as G

        sc = inner.scene
        tip = float(sc.finger_spec.tip)
        L.append(hand_reach_text(tip, float(G.END_BEYOND_IK_M), _rule_point_m()))
    except Exception:  # noqa: BLE001
        pass
    try:
        from matterix_tasks.chemlab_embodied import reach as R

        j = OB.joints(inner)
        q7 = dict(zip(j["names"], j["q"])).get(OB.ARM_JOINTS[-1])
        L.append(wrist_text(q7, float(R.LO[-1]), float(R.HI[-1]), OB.ARM_JOINTS[-1]))
    except Exception:  # noqa: BLE001
        pass
    from rua.skills import _terms as _TM

    return _TM.worded(sess, L)   # 12-19: the hand words in the session's body terms


def size_fact(sp: dict) -> str:
    """How wide a catalogue item is, as its spec states it (lab-physics repair 12-14, part lwsize: facts only).  Without the part's
    fields (max_extent_m / footprint_m absent: overlay pt1213, or EB_PHYS1214 without lwsize) exactly the old wording, with radius_m as
    the spec has it.  With them: radius_m is the body's wall radius; a spout / side arm / flange is named with how far it reaches from
    the axis; a body that is not round is given by its footprint in its own x and y."""
    r = float(sp.get("body_radius_m") or sp.get("radius_m") or 0.0)  # GR-19: a flanged syringe keeps radius_m = its flange; its barrel is body_radius_m
    fp, ext = sp.get("footprint_m"), sp.get("max_extent_m")
    if fp:
        return f"footprint {1e3 * float(fp[0]):.1f} x {1e3 * float(fp[1]):.1f} mm along its own x and y (inside a circle {2e3 * r:.1f} mm across)"
    if ext:
        return f"body {2e3 * r:.1f} mm across, its farthest part (spout, side arm or flange) reaching {1e3 * float(ext):.1f} mm from its axis"
    return f"{2e3 * r:.1f} mm across"


def box_extent_text(sizes_m, axes_action) -> str:
    """'24 mm along [0, 1, 0], 56 mm along [...], ...' (action frame, unit axes).  Pure."""
    return ", ".join(f"{float(s) * 1e3:.0f} mm along {[round(float(c), 3) for c in a]}" for s, a in zip(sizes_m, axes_action))


def standoff_text(proud_m, gap_m) -> str:
    """How the grip stands on the leaf, from grip_proud_m and the gap behind it.  Pure."""
    if proud_m is None:
        return "The grip is the part's main box itself (no separate handle)."
    if float(proud_m) <= 0.0005:
        return f"The grip does not stand out of the leaf's outer face (flush or recessed: {float(proud_m) * 1e3:.0f} mm)."
    t = f"The grip stands {float(proud_m) * 1e3:.0f} mm out of the leaf's outer face"
    if gap_m is None:
        return t + "."
    if float(gap_m) > 0.0005:
        return t + f", with a free gap of {float(gap_m) * 1e3:.0f} mm between the leaf's face and the grip's back face."
    return t + "; its back face lies on the leaf (no gap behind it)."


def _grip_geometry(sess, iid, j, v) -> list:
    """12-13 (S10): the grip box of joint j at value v: centre, each extent with its direction (action frame), how it stands on the leaf."""
    from matterix_tasks.chemlab_embodied import gestures as G

    from ..perception.truth_tools import thickness_along

    runner = sess.inner.attach_gestures().runner
    hb = G.handle_box(iid, j)
    pl = runner.placement(iid)
    bw = G.box_world(iid, hb["link"], hb["xyz"], hb["rpy"], hb["size"], {j: v} if v is not None else {}, pl.origin_w, pl.yaw_w)
    cw, cb = _frames(sess, bw["c"])
    Ti = np.linalg.inv(OB.T_world_base(sess.inner))[:3, :3]
    axes = [Ti @ np.asarray(a, float) for a in bw["ax"]]
    lines = [f"Its grip ({hb.get('how')}, link {hb['link']}) is a box of {box_extent_text(hb['size'], axes)} (action frame, unit "
             f"directions), centred at world {cw}, action frame {cb} at the present joint value."]
    try:
        proud = G.grip_proud_m(iid, j, hb)
        gap = None
        if proud is not None:
            _, links = G._urdf(iid)
            rows = [(ln, r) for ln in G.fixed_subtree(iid, j) for r in links.get(ln, [])]
            ln_m, rm = max(rows, key=lambda t: t[1][2][0] * t[1][2][1] * t[1][2][2])
            bm = G.box_world(iid, ln_m, rm[0], rm[1], rm[2], {}, (0.0, 0.0, 0.0), 0.0)
            b0 = G.box_world(iid, hb["link"], hb["xyz"], hb["rpy"], hb["size"], {}, (0.0, 0.0, 0.0), 0.0)
            k = min(range(3), key=lambda i: bm["h"][i])
            gap = float(proud) - thickness_along(np.asarray(b0["ax"], float).T, b0["h"], np.asarray(bm["ax"][k], float))
        lines.append(standoff_text(proud, gap))
    except Exception:  # noqa: BLE001
        pass
    return lines


MOVABLE_WORDS = ("door", "lid", "sash", "cover", "hatch", "shield", "drawer", "flap", "window")


def open_end(lo, hi) -> str | None:
    """The end of a door / lid / sash travel the scene's enclosure model takes as open (scene_more.open_state: the limit of larger
    magnitude).  Pure."""
    if lo is None or hi is None:
        return None
    return "upper" if abs(float(hi)) >= abs(float(lo)) else "lower"


def _part_lines(sess, iid, j, target=None, tol=None) -> list:
    """The physical facts of one instrument joint: type, limits, value now, the open end (enclosure model), the grip box."""
    from matterix_tasks.chemlab_embodied import gestures as G

    runner = sess.inner.attach_gestures().runner
    v = runner.joint_value(iid, j)
    ji = G.joint_info(iid, j) or {}
    unit = "m" if ji.get("type") == "prismatic" else "rad"
    lo, hi = ji.get("lower"), ji.get("upper")
    oe = open_end(lo, hi)
    kind = ", ".join(x for x in (str(ji.get("type") or ""), "" if lo is None or hi is None else f"limits {lo} .. {hi} {unit}") if x)
    s = (f"{iid}: joint {j}" + (f" ({kind})" if kind else "") + f" reads {'unknown' if v is None else round(v, 4)} {unit} now")
    if oe is not None:
        s += f"; the scene's enclosure model takes its {oe} end ({hi if oe == 'upper' else lo} {unit}) as open"
    if target is not None:
        s += f"; the step asks for {target} {unit} (read-out tolerance {tol} {unit})"
    lines = [s + "."]
    try:
        lines += _grip_geometry(sess, iid, j, v)
    except Exception:  # noqa: BLE001
        pass
    return lines


def _movable_joints(sess, iid) -> list:
    """The instrument's door / lid / cover / sash / drawer / shield joints (by the joint's name), in the articulation's order."""
    try:
        names = list(sess.inner.env.scene[iid].joint_names)
    except Exception:  # noqa: BLE001
        return []
    return [n for n in names if any(w in n.lower() for w in MOVABLE_WORDS)]


def _place_parts(sess, place) -> list:
    """12-13 (wave 2): the movable parts (drawer, door, lid ...) of the furniture a place belongs to, when it is an articulation
    in this scene: each joint's physical facts as they are now.  Nothing when the place has none."""
    js = _movable_joints(sess, place)
    if not js:
        return []
    lines = [f"Movable parts of {place} (each listed by its joint, as they are in the scene now):"]
    for j in js:
        try:
            lines += _part_lines(sess, place, j)
        except Exception as exc:  # noqa: BLE001
            lines.append(f"{place}: joint {j}: not readable ({type(exc).__name__}).")
    return lines


def _around(sess, cid, parts=True) -> list:
    """12-13 (wave 2): for a verb that works ON a standing container (cap, pour receiver, tool target): the free space around it
    and, when it stands in an instrument slot or in furniture with movable parts, those parts' facts (pick / place had them only)."""
    inner = sess.inner
    try:
        n = CH.scene_name(inner, cid)
    except Exception:  # noqa: BLE001
        return []
    if n is None:
        return []
    lines = []
    if parts:
        try:
            loc = inner.where(n)[0]
            if isinstance(loc, dict) and loc.get("instrument"):
                lines += _enclosure(sess, loc["instrument"], loc.get("slot"), cid, rest=False)
            elif isinstance(loc, dict) and loc.get("place"):
                lines += _place_parts(sess, loc["place"])
        except Exception:  # noqa: BLE001
            pass
    return lines + CL.safe(CL.item_lines, sess, n, cid)


def _enclosure(sess, iid, slot, cid, rest=True) -> list:
    """12-13 (S5): a pick from / place into a slot inside an instrument: the slot's rest point and who stands there now, and the physical
    facts of every movable part of that instrument (the same facts door verbs get).  Facts only: which part to move is not said."""
    from .truth import occupants

    inner = sess.inner
    lines = []
    loc = {"instrument": iid, "slot": slot}
    if rest:
        try:
            t = inner.scene.target(dict(loc), cid)
            rw, rb = _frames(sess, [float(c) for c in t.rest_w])
            lines.append(f"The slot {iid}:{slot} (inside the instrument {iid}): a container's base centre rests there at world {rw}, "
                         f"action frame {rb} (scene_graph(['place:{iid}:{slot}']) gives the same point, measured again).")
        except Exception:  # noqa: BLE001
            pass
    occ = occupants(inner, loc, skip=cid)
    lines.append(f"Standing at {iid}:{slot} now: " + (", ".join(occ) if occ else "nothing else") + ".")
    js = _movable_joints(sess, iid)
    if not js:
        lines.append(f"{iid} has no door, lid, cover, sash, shield or drawer joint in this scene.")
        return lines
    lines.append(f"Movable parts of {iid} (each listed by its joint; scene_graph(['{iid}:<joint name without _joint>']) gives the part's "
                 "moving link as a point when a camera sees it):")
    for j in js:
        try:
            lines += _part_lines(sess, iid, j)
        except Exception as exc:  # noqa: BLE001
            lines.append(f"{iid}: joint {j}: not readable ({type(exc).__name__}).")
    return lines


def _tongs_lines(sess) -> list:
    """12-13 (amendment TG): the tongs' facts of a furnace pick / place the scene does with tongs (rua/isaac/tongs_rua.py)."""
    t = getattr(sess, "tongs", None)
    if t is None:
        return []
    try:
        return t.facts(lambda p, d=None: _frames(sess, p, d))
    except Exception as exc:  # noqa: BLE001 - facts are an aid
        return [f"(tongs facts not available: {type(exc).__name__}: {str(exc)[:160]})"]


def _boat_lines(sess) -> list:
    """12-13 (amendment TW): the tweezers' facts of a pick / place whose item the scene moves with the tweezers (rua/isaac/boat_rua.py)."""
    b = getattr(sess, "boat", None)
    if b is None:
        return []
    try:
        return b.facts(lambda p, d=None: _frames(sess, p, d))
    except Exception as exc:  # noqa: BLE001 - facts are an aid
        return [f"(tweezers facts not available: {type(exc).__name__}: {str(exc)[:160]})"]


# 12-17 (skill packs): name -> the pack whose facts.py now holds it
_MOVED = {
    "_cylinder": "valve",
    "_cap": "uncap",
    "cap_pad_text": "uncap",
    "CAP_PAD_NEAR_M": "uncap",
    "cap_pad_lines": "uncap",
    "seat_text": "uncap",
    "cap_rule_behaviour_facts": "uncap",
    "count_rule_facts": "uncap",
    "_thread_facts": "uncap",
    "_held_nowrite": "uncap",
    "_seat_line": "uncap",
    "_ga": "pick",
    "hold_is_cmd": "pick",
    "_hold_facts": "pick",
    "_item_now": "pick",
    "_pick": "pick",
    "lying_clause": "place",
    "place_tolerance": "place",
    "place_query_text": "place",
    "_place": "place",
    "_door": "door",
    "tool_holders": "pipette",
    "_tool_live": "pipette",
    "_pour": "pour",
    "_part": "part",
    "PRESS_TOOL_RULE": "press",
    "press_key_lines": "press",
    "_press": "press",
}


def __getattr__(name):
    """PEP 562: a name that moved into a skill pack's facts.py, loaded from there on first use (old callers keep SF.<name>)."""
    pack = _MOVED.get(name)
    if pack is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"rua.skills.{pack}.facts"), name)


def step_facts(sess) -> str | None:
    cls = sess.step.get("verb_class")
    ctx = sess.ctx or {}
    args = [str(x) for x in (sess.step.get("args") or [])]
    try:
        from rua import skills as SK                     # 12-17: the class's skill pack (rua/skills/<class>/facts.py); None = no facts

        lines = SK.step_facts(cls, sess, ctx, args)
        if lines is None:
            return None
    except Exception as exc:  # noqa: BLE001 - facts are an aid; the step runs without them
        return f"- (facts not available: {type(exc).__name__}: {str(exc)[:200]})"
    return "\n".join("- " + x for x in lines)
