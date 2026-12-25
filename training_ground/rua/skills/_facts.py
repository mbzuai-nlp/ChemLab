"""The step facts as the model of a two-handed body reads them: short lines, every position in the ACTION FRAME (metres,
rounded to mm), the same content for every kind of step - where the things the instruction names are and how big, how much is needed
(angle, distance, force where the lab has one), what stands around them, what the lab's rule compares.  Facts only, never a method.

Used by rua/skills/<class>/facts.py for the bodies whose hold is contact (rua/skills/_terms.py hold_model 'contact'); the parked arm keeps
the longer builders of rua/isaac/step_facts.py.  Everything is read from the scene as it is when the step starts; nothing is written.
A line that cannot be read is left out (safe()), the step runs without it."""
from __future__ import annotations

import math
import os
import re

import numpy as np

from rua.host2 import room_loose as _RL
from rua.host2 import told_plain as _TP

from . import _own_name

_RL.install()                            # HOST2_ROOM_LOOSE, default 0: a loose bottle of the room keeps its own name
_TP.install()                            # HOST2_TOLD_PLAIN, default 0: and so does the glass desiccator
_own_name.install()                      # HOST2_OWN_NAME, default 0: a neighbour whose name begins with the thing's own is a neighbour

MOVABLE = ("door", "lid", "sash", "cover", "hatch", "shield", "drawer", "flap", "window")
SIDE_CLEAR_M, UP_CLEAR_M = 0.40, 0.60


def agent_form(sess) -> bool:
    """True for a live session of a body whose facts are written here: a host2 session (it names its body: sess.ad) whose hold is the contact
    of its hands."""
    from rua.skills import _terms as TM
    try:
        return getattr(sess, "ad", None) is not None and TM.terms_of(sess)["hold_model"] != "attach"
    except Exception:  # noqa: BLE001
        return False


def r3(v, k=3):
    return [round(float(c) + 0.0, k) for c in v]


def at(sess, p_w) -> list:
    """A point (env frame) in the action frame."""
    from rua.isaac.step_facts import _frames
    return [c + 0.0 for c in _frames(sess, [float(x) for x in p_w])[1]]


def way(sess, d_w, k=2) -> list:
    """A direction (env frame) in the action frame."""
    from rua.isaac.step_facts import _frames
    d = np.asarray(d_w, float)
    v = _frames(sess, [0.0, 0.0, 0.0], d / max(1e-9, float(np.linalg.norm(d))))[3]
    return [round(c, k) + 0.0 for c in v]


def _stage_clip_lines(cid, to):
    from rua.host2 import xrd_stage as XG

    return XG.rule_lines(cid, to) or None


def safe(lines, fn, *a, **kw):
    try:
        r = fn(*a, **kw)
    except Exception as exc:  # noqa: BLE001 - facts are an aid
        import os
        if os.environ.get("RUA_FACTS_DEBUG"):
            import traceback
            r = ["(" + traceback.format_exc()[-400:] + ")"]
        else:
            r = None
            sink = globals().setdefault("LAST_ERRORS", [])
            sink.append(f"{getattr(fn, '__name__', fn)}: {type(exc).__name__}: {str(exc)[:200]}")
            del sink[:-20]
            print(f"[facts] a line left out: {sink[-1]}", flush=True)          # the host's log says which one (12-22 review: two lines were missing and nothing said so)
    if r:
        lines += [r] if isinstance(r, str) else [x for x in r if x]
    return lines


def once(lines, fn, *a, **kw):
    """safe(), and a line that is there already is not said again."""
    new = safe([], fn, *a, **kw)
    lines += [x for x in new if x not in lines]
    return lines


# ---------------------------------------------------------------------------------------------------------------- containers
def item(sess, cid) -> dict:
    """{"n", "p", "R", "spec", "base", "axis", "top", "r", "h", "tilt", "held", "where", "cap"} of a container now (env frame)."""
    from rua.isaac import checks as CH
    from rua.isaac import observe as OB
    from matterix_tasks.chemlab_embodied import crosswalk as X

    inner = sess.inner
    if cid not in (getattr(inner.scene, "containers", None) or {}):       # a vessel that is a part of an instrument (no scene body of its own name)
        from rua.host2.room import parts as _RP
        d = _RP.item(sess, cid)
        if d is not None:
            return d
    n = CH.scene_name(inner, cid)
    p, q = inner.pose(n)
    p, q = np.array([float(c) for c in p]), [float(c) for c in q]
    R = OB.qmat(q)
    sp = X.asset_spec(inner.scene.assets[n]) if n in inner.scene.assets else {}
    b, h = float(sp.get("base_offset_m") or 0.0), float(sp.get("height_m") or 0.0)
    ax = R[:, 2]
    d = dict(n=n, p=p, R=R, spec=sp, axis=ax, base=p - ax * b, top=p + ax * (h - b), r=float(sp.get("body_radius_m") or sp.get("radius_m") or 0.0),
             h=h, tilt=float(inner.tilt_deg(q)), held=bool(inner.held(n)), cap=None)
    try:
        d["where"] = inner.where(n)
    except Exception:  # noqa: BLE001
        d["where"] = (None, "unknown", None)
    try:
        cs = X.asset_spec(sp["cap"])
        cp, cq = inner.pose(f"{n}_cap")
        cp, cR = np.array([float(c) for c in cp]), OB.qmat([float(c) for c in cq])
        ch, cb = float(cs.get("height_m") or 0.0), float(cs.get("base_offset_m") or 0.0)
        cap = dict(p=cp, axis=cR[:, 2], r=float(cs.get("radius_m") or 0.0), h=ch, lo=cp - cR[:, 2] * cb, hi=cp + cR[:, 2] * (ch - cb),
                   on=bool(inner.cap_on(n)))
        cap["c"] = 0.5 * (cap["lo"] + cap["hi"])
        d["cap"] = cap
    except Exception:  # noqa: BLE001 - no cap body
        pass
    return d


def at_place(where) -> str:
    """'at hood_pad:P3'; 'beside hood_pad:P3 (105 mm from its centre)' for a thing off every place's tolerance, of which the lab names the nearest place."""
    k = where[2] if len(where) > 2 and isinstance(where[2], dict) else {}
    if k.get("nearest") and k.get("off_centre_mm") is not None:
        return f"beside {where[1]} ({float(k['off_centre_mm']):.0f} mm from its centre)"
    if str(where[1]).startswith("elsewhere"):                    # 12-22: "at elsewhere (16.322, 10.004, 0.939; tilt 93 deg)": the building's coordinates among the action frame's
        return "at none of the lab's places"
    return f"at {where[1]}"


def _back(r) -> str:
    """the way back to clear air behind "N mm inside X" (HOST2_ONE_WORD: only then the host gives it)"""
    from rua.host2 import one_word as OW
    return OW.back(r)


def hand_of(sess, d) -> str | None:
    """Which hand holds the thing now."""
    return holder(sess, d["n"])


def feels_parts(sess) -> bool:
    """Does this body say which part of a hand presses on a thing, and which way (HandBody.part_forces_w)?"""
    from rua.host2.bodies import HandBody
    return getattr(type(sess.ad), "part_forces_w", HandBody.part_forces_w) is not HandBody.part_forces_w


def holder(sess, name) -> str | None:
    """The hand that holds / presses on the body of this scene name."""
    try:
        return next((h for h in ("left", "right") if name in (sess.ad.holding(sess.bs, h), sess.ad.gripped(sess.bs, h))), None)
    except Exception:  # noqa: BLE001
        return None


def size_text(d) -> str:
    sp, r = d["spec"], d["r"]
    fp = sp.get("footprint_m")
    s = (f"{1e3 * float(fp[0]):.0f} x {1e3 * float(fp[1]):.0f} mm wide" if fp else f"{2e3 * r:.0f} mm across")
    ext = sp.get("max_extent_m")
    if ext and not fp and float(ext) > r + 0.002:
        s += f" (a spout or side arm reaches {1e3 * float(ext):.0f} mm from its axis)"
    return s + f", {1e3 * d['h']:.0f} mm tall"


def item_line(sess, cid, d=None, mid=False) -> str:
    """Where a container is now, how big, how it stands or who holds it.  mid: its middle (half way up, cap included) as well."""
    d = d or item(sess, cid)
    top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
    up = d["tilt"] < 3.0
    from . import _flat as FL                                                                              # HOST2_FLAT_FACT: a plate has two sides, not the 61 mm of its corners
    s = f"{cid}: " + (FL.size(sess, d) or _WD.size(sess, d) or _NK.size(sess, d) or size_text(d)) + (" without its cap" if d["cap"] else "") + ". "      # _WD: 12-23 (HOST2_WIDTHS_FACT=1 only)
    if d["held"]:
        h = hand_of(sess, d)
        s += f"It is in the {h + ' ' if h else ''}hand: "
    else:
        s += f"It stands {at_place(d['where'])}: " if up else f"It stands tilted {d['tilt']:.0f} deg {at_place(d['where'])}: " if d["tilt"] < LEANS_IN_DEG else f"It lies or leans {at_place(d['where'])} (tilt {d['tilt']:.0f} deg): "
    s += (f"its middle is at {at(sess, 0.5 * (d['base'] + top))}, " if mid else "") + f"the centre of its base is at {at(sess, d['base'])}, " \
        + (f"its top at z {at(sess, top)[2]:.3f}" if up else f"its top at {at(sess, top)}")
    return s + (" (cap on)." if d["cap"] and d["cap"]["on"] else ".")


def cap_line(sess, cid, d) -> str:
    c = d["cap"]
    if c is None:
        return f"{cid} has no separate cap in this lab."
    from rua.host2 import cell_lid as _LD
    lid = _LD.of_item(sess, d)                       # HOST2_CELL_LID: a loose lid is not screwed on; None for every other cap
    if (pl := _LD.plate(sess, d)) is not None:       # HOST2_LID_TRUE: what of a lid a hand can touch
        return _LD.plate_line(sess, d, pl)
    return (f"Its cap: {2e3 * c['r']:.0f} mm across, {1e3 * c['h']:.0f} mm tall, centred at {at(sess, c['c'])} (z {at(sess, c['lo'])[2]:.3f} to "
            f"{at(sess, c['hi'])[2]:.3f}); it is " + (_LD.cap_words(lid, c["on"]) if lid is not None else "screwed on." if c["on"] else "off the thread."))


def closing(sess):
    """The body's hand-geometry module (rua/bodies/<body>/closing.py: grip_from_point, low_table), or None."""
    import importlib

    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.closing")
    except Exception:  # noqa: BLE001 - a body without one
        return None


def ring_top(sess, d, gap=0.03) -> float | None:
    """The height (action frame z) most of what stands or lies round a standing thing reaches, gap outside its wall: rays straight down at 8 points
    from the level of its top (the bench it stands on, or the rack it stands in)."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    o, sk = np.asarray(OB.env_origin(sess.inner), float), CL._skip(sess.inner, (d["n"], f"{d['n']}_cap"))
    top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
    zs = []
    for w in CL.ring(d["base"] + o, d["r"] + gap, float(top[2]) + float(o[2])):
        h = CL.first_other(CL._rays(w, np.array([0.0, 0.0, -1.0]), float(top[2] - d["base"][2]) + 0.05), sk)
        if h is not None:
            zs.append(float(w[2]) - float(o[2]) - float(h[0]))
    if len(zs) < 4:
        return None
    return at(sess, [float(d["base"][0]), float(d["base"][1]), sorted(zs)[len(zs) // 2]])[2]


STANDS_DEG = 3.0                         # a thing that leans less stands upright in these texts
LEANS_IN_DEG = 12.0                      # ... and one that leans no more than this in what holds it (a tube in the cell of a wire rack) stands there, leaning
RIM_M, RIM_STEP_M, RIM_SIDES = 0.045, 0.002, 16
RIM_NEAR_M, RIM_FINE_M = 0.008, 0.0005


def rim_steps(r) -> np.ndarray:
    """How far from the axis holder_top looks down.  12-23 (HOST2_RIM_FINE=1): every 0.5 mm as well in the first 8 mm outside the thing's wall.  The 50 mL holder of the ICP's sample
    place is a tube with a wall 1.65 mm thick (15.75 to 17.40 mm from the axis); rays at 15.5 and 17.5 mm passed on both sides of it, and the tube in it was told as standing free."""
    out = np.arange(0.5 * r, r + RIM_M, RIM_STEP_M)
    if (os.environ.get("HOST2_RIM_FINE") or "0") in ("0", ""):
        return out
    return np.unique(np.concatenate([out, np.arange(r, r + RIM_NEAR_M, RIM_FINE_M)]))


def holder_top(sess, base, top, r, skip) -> dict | None:
    """12-22: what a thing stands in, or will stand in at a place (a tube rack, a block, an instrument's tube holder), and how high that reaches round it: {"name", "z": height
    in the action frame}.  Rays straight down along 16 level lines, every 2 mm out to 45 mm from the thing's wall: a rack of wire (3.5 mm, cells of 25 mm) was not seen by eight single
    rays, the bench between its wires was, and the lowest height of a hand at a tube was given 6 cm inside the rack.  None: nothing that stands round it reaches over its foot by 10 mm."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    o, sk = np.asarray(OB.env_origin(sess.inner), float), CL._skip(sess.inner, skip)
    zt, zb = float(max(top[2], base[2])) + float(o[2]) + 0.03, float(base[2])
    seen = {}
    for i in range(RIM_SIDES):
        a = 2.0 * math.pi * i / RIM_SIDES
        for s in rim_steps(r):                                                                         # (from under it on: a cap is wider than the cell its tube stands in)
            h = CL.first_other(CL._rays(np.array([float(base[0]) + float(o[0]) + s * math.cos(a), float(base[1]) + float(o[1]) + s * math.sin(a), zt]),
                                        np.array([0.0, 0.0, -1.0]), zt - zb - float(o[2]) + 0.01), sk)
            if h is not None:
                z, n = zt - float(o[2]) - float(h[0]), str(h[1]).split("/")[0]
                seen.setdefault(n, {})[i] = max(seen.get(n, {}).get(i, -9.0), z)
    rim = [(len(v), n, sorted(v.values())[len(v) // 2]) for n, v in ((n, {i: z for i, z in v.items() if z > zb + 0.010}) for n, v in seen.items()) if len(v) >= 0.75 * RIM_SIDES]
    if not rim:
        return None
    _k, n, z = max(rim)
    return {"name": n, "z": float(at(sess, [float(base[0]), float(base[1]), z])[2]), **({"sides": _k, "of": RIM_SIDES, "hi": float(at(sess, [float(base[0]), float(base[1]), max(seen[n].values())])[2])} if os.environ.get("HOST2_BAND_ALONE", "0") == "1" else {})}


def rack_line(sess, d, rest, r, skip) -> str | None:
    """12-22: a place in a rack or a holder: how high what is round it reaches, where the hand is when the thing's foot is over that, how much room the opening leaves.  8 of 9
    tubes went in sideways or askew: the rack's height was in no line."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    top = np.asarray(rest, float) + np.array([0.0, 0.0, d["h"]])
    rim = holder_top(sess, rest, top, r, skip)
    if rim is None:
        return None
    z0 = at(sess, rest)[2]
    s = f"The place is in {rim['name']}, which reaches up to z {rim['z']:.3f} round it, {1e3 * (rim['z'] - z0):.0f} mm over the place"
    m = CL.measure(sess.inner, OB.T_world_base(sess.inner), top, np.array([0.0, 0.0, 1.0]), r, np.asarray(rest, float) + np.array([0.0, 0.0, rim["z"] - z0 - 0.0015]), skip_names=skip)
    gaps = [x[0] + 1e3 * CL.START_GAP_M for _n, x in m["side"] if x is not None and str(x[1]).split("/")[0] == rim["name"] and x[0] <= 25.0]
    if len(gaps) >= 4:
        s += f"; at that height the opening leaves {min(gaps):.0f} mm between it and {d['n']}'s wall"
    h = hand_of(sess, d)
    if h is not None and float(d.get("tilt") or 0.0) < STANDS_DEG:
        up = float(model_xyz(sess, h)[2]) - float(at(sess, d["base"])[2])
        s += f". {d['n']}'s base is higher than that while the {h} hand's xyz, turned as now, has z over {rim['z'] + up:.3f}"
    from rua.host2 import ice_hold as _IH                  # (HOST2_ICE_HOLD=1 only)

    return s + "." + _IH.said(sess, d["n"], rest)


from . import _stage_turn as _ST  # noqa: E402  12-23 (HOST2_STAGE_TURN=1 only)
from . import _place_play as _PP  # noqa: E402  12-23 (HOST2_PLACE_PLAY=1 only)
from . import _band as _GB  # noqa: E402
from . import _cold as CR  # noqa: E402  12-23 (HOST2_COLD_READ)
from . import _apart_grip as _AG  # noqa: E402
from . import _rack_out as _RO  # noqa: E402
from . import _closes_along as _CA  # noqa: E402
from . import _near_ways as _NW  # noqa: E402
from . import _rack_yaw as _RY                            # (HOST2_RACK_YAW=1 only)
from . import _glass_or_cap as _GC  # noqa: E402
from . import _widths as _WD  # noqa: E402  12-23 (HOST2_WIDTHS_FACT=1 only)
from . import _false_no as _FN  # noqa: E402  12-24 (HOST2_FALSE_NO=1 only)
from . import _plain as _PL  # noqa: E402  12-24 (HOST2_PLAIN_FACTS=1 only): five wordings of the first message
from . import _neck as _NK  # noqa: E402  12-24 (HOST2_NECK_FACT=1 only)


def low_line(sess, cid, d) -> str | None:
    """_low_line; 12-23 (HOST2_TOP_WAYS=1): where it names no height below the thing's top, how a hand does stand clear just under that top (_top_ways.py)."""
    from . import _near_ways as NW, _top_ways as TW
    s = _low_line(sess, cid, d)
    from . import _low_now as LN
    LN.keep(sess, d, s)                                                                                   # HOST2_LOW_AS_NOW: for the [target] line
    from . import _low_round as LR
    if LR.on() and (t := LR.behind(sess, cid, d, s)) != s:                                                # HOST2_LOW_ROUND: a watch glass: the heights at which the digits meet its side
        return t
    if NW.near_on() and NW.wanted(s):                                                                     # (HOST2_PICK_TURN_NEAR)
        try:
            s += NW.line(sess, cid, d)
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] near_ways: not asked: {exc!r}"[:300], flush=True)
    from . import _flat as FL
    if TW.on() and TW.wanted(s) and FL.near_top(sess, d):
        try:
            s = s + TW.line(sess, cid, d if FL.across(sess, d) is None else dict(d, r=0.5 * FL.across(sess, d)))
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] top_ways: not asked: {exc!r}"[:300], flush=True)
    if s and _NK.on():                                                                                    # HOST2_NECK_FACT: the narrower part above the widest one, and the holds on it
        try:
            s = _PL.body(s + _NK.line(sess, cid, d))
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] neck: not asked: {exc!r}"[:300], flush=True)
    s = _GC.behind(sess, cid, d, s)                                                                                               # HOST2_GLASS_OR_CAP: glass or cap under the closing digits, bottles wider than 32 mm
    s = s if LN.spanned(s) else _GB.behind(sess, cid, d, s)                                                                     # HOST2_GRIP_BAND: the highest height beside the lowest; a thing that lies
    s = _AG.behind(sess, cid, d, s)                                                                       # HOST2_GRIP_APART: how much higher the finger presses than the thumb
    from . import _press_ways as PW                                                                       # (HOST2_SIDE_PINCH)
    from . import _grip_order as _GO                                                                      # HOST2_GRIP_ORDER: the holds with room, in the order in which they kept such a thing
    from . import _wide_hold as WH                                                                        # HOST2_WIDE_HOLD: where a closed hand holds a thing 80 to 110 mm wide
    s = WH.behind(sess, cid, d, _GO.behind(sess, cid, d, PW.said(s, closing(sess), 2.0 * float((d or {}).get("r") or 0.0))))
    if os.environ.get("HOST2_HANGS_FACT", "0") == "1":                                                 # how things of this size hung in the fingers after this hand's own lifts, by shape
        from . import _hangs
        s = _hangs.behind(sess, cid, d, s)
    return s


def _low_line(sess, cid, d) -> str | None:
    """12-22: how low an open hand's grip point gets where a standing thing stands, per hand shape and way of holding the hand, beside the heights
    the thing itself covers.  Geometry of the hand (measured / its model), no advice."""
    C = closing(sess)
    if C is None or d["held"] or d["tilt"] >= LEANS_IN_DEG:
        return None
    top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
    z0, z1 = at(sess, d["base"])[2], at(sess, top)[2]
    zs = ring_top(sess, d)
    zs = z0 if zs is None or abs(zs - z0) < 0.006 or zs > z1 else zs
    try:
        rim = holder_top(sess, d["base"], top, d["r"], (d["n"], f"{d['n']}_cap")) if d["r"] < 0.03 else None
    except Exception:  # noqa: BLE001 - the line as it was
        rim = None
    if rim is not None and (zs < rim["z"] - 0.006 or part_on()) and rim["z"] < z1 - 0.004:                             # 12-22: it stands in something the eight rays did not see
        s = safe([], low_in_rack, sess, cid, d, C, rim, z0, z1)
        if s and not s[0].startswith("("):
            return s[0]
        zs = rim["z"]
    elif d["tilt"] >= STANDS_DEG:
        return None
    if zs != z0:                                                                                         # HOST2_BAND_ALONE: the heights below are over what stands round it, as if that were a wall all round
        d["_lows_ring"] = dict({"z": zs}, **({"name": rim["name"], "sides": rim["sides"], "of": rim["of"], "z": rim["hi"]} if rim is not None and rim.get("sides") else {}))
    wide = 2e3 * max(d["r"], d["cap"]["r"] if d["cap"] and d["cap"]["on"] else 0.0)
    rt = float(d["cap"]["r"]) if d["cap"] and d["cap"]["on"] else float(d["r"])
    from rua.skills import _boat as _BO
    boat_w = _BO.across(sess, cid)                                                                       # HOST2_BOAT_FACT: a boat is taken across: 17 mm, not the 89 of its corners ("tip and nip not")
    if boat_w is None:
        from . import _flat as FL
        boat_w = FL.across(sess, d)                                                                       # HOST2_FLAT_FACT: the same of a flat plate
    if boat_w is not None:
        wide, rt = 1e3 * boat_w, 0.5 * boat_w
    from . import _flat_ends as FE                                                                       # HOST2_FLAT_ENDS: a plate 2 mm thick: where the digits' ends are, not whether the grip point is in it
    if (ends := FE.line(sess, cid, d, C, zs, z0, z1)) is not None:
        return ends
    T = C.low_table()
    thin = thin_for(C, T, wide / 1e3)                                                                    # left out of the heights below too (lab 4's magnet, read from the running lab)
    fit = {k: r for k, r in T.items() if r["opens_mm"] >= wide + 3.0 and k not in thin}
    if not fit:
        return None
    from . import _low_now as LN
    rows, above, higher, into, side, gap, say = [], [], [], set(), False, hasattr(C, "between_fingers") and C.between_fingers("power", "palm down", 1e-3 * wide), lambda zz: ", ".join(f"{k} {z:.3f}" for z, k in zz)
    for w, *_ in C.WAYS:                                                                                 # by the way the hand is turned: that is what a call says first
        zz = []
        for shape, r in fit.items():
            if _CA.on() and _CA.out(C, shape, C.up_in_hand(*_), 1e-3 * wide, z1 - z0):                            # (HOST2_ALONG_FACT)
                continue
            if gap and C.between_fingers(shape, w, 1e-3 * wide):                                        # live: a pinch on a 23 mm vial from above closed to its end round nothing and the vial fell
                continue
            over = C.under_top(shape, w, rt) if hasattr(C, "under_top") else None                         # the surface, and with the palm down the thing's own top under the fingers
            zz.append((max(zs + 1e-3 * r[w], z1 - over if over is not None else -9.0) + REACHED_M, shape))
            _GC.note(d, shape, w, zz[-1][0])
            _GB.note(d, shape, w, zz[-1][0])                                                             # (HOST2_GRIP_BAND=1 only)
        ok, no = sorted(x for x in zz if x[0] <= z1 - 0.002), sorted(x for x in zz if x[0] > z1 - 0.002)
        into |= {k for _z, k in ok}
        side = side or w == "palm sideways" and any(k in ("power", "pinch") for _z, k in no)
        if ok:
            rows.append((w, (LN.span(sess, C, d, ok, w) or _AG.say(C, d, ok, _, wide) or say(ok)) + (f" ({' and '.join(k for _z, k in no)} not below its top)" if no and LN.over_on() else f" ({say(no)}: not below its top)" if no else "")))
        elif no:
            higher.append((w, LN.over_words(no, z1)))                                                      # HOST2_LOW_OVER: mm over its top, no z of a turn that does not get into it
            rest = [k for _z, k in no[2:]] if os.environ.get("HOST2_LOW_ALL", "0") == "1" else []       # the shapes after the second were left out without a word: tip with the palm left or
            above.append((w, say(no[:2]) + (f" ({' and '.join(rest)} higher still)" if rest else "")))    # right at a 2 mL vial on its pad, which run4's policy tries most
    narrow = [f"{k} ({r['opens_mm']} mm)" for k, r in T.items() if k not in fit]
    # which shapes take a thing this wide comes first: at the end of the line it was not read (27B: 2 ml vials gone at in "open", "power", "pinch" with the palm down)
    if thin:
        which = f"{' and '.join(fit)} close on a thing {wide:.0f} mm across any way round"
    elif gap:
        which = (f"tip and nip close on a thing {wide:.0f} mm across any way round; power and pinch only with the palm left or right: their two fingers stand {1e3 * C.FINGER_GAP_M:.0f} mm apart, side "
                 "by side, and with the palm down or back it goes in between them")
        if LN.gap_on() and rows and side and not into & {"power", "pinch"}:                              # HOST2_GAP_WHOLE: in no way told below; "only with the palm left or right" was read as leave to pinch
            which = f"tip and nip close on a thing {wide:.0f} mm across any way round; {LN.gap_words(1e3 * C.FINGER_GAP_M)}"
    else:
        which = f"{' and '.join(fit)} {CR.wider()} {wide:.0f} mm" + (f", {' and '.join(narrow)} not" if narrow else "")
    which = _CA.said(which, C, [k for k in ("tip", "nip") if k in fit], 1e-3 * wide, z1 - z0) if _CA.on() else which      # HOST2_ALONG_FACT: "any way round" is not true of a thin or a tall slim thing
    # 12-22 18:52 (27B: "descend to the middle of its body", fingers down, tip, the line said 0.941 for a top at 0.932, vial knocked over): first where the grip point does get into the thing, then where not
    def ways(rr):
        out = []
        for n, (w, t) in enumerate(rr):
            out.append(("the same with pitch_deg 15" if w == "pitch 15" and n and rr[n - 1][0] == "palm down" else LOW_WORDS.get(w, w) if w != "pitch 15" else "fingers forward, palm down with pitch_deg 15") + ": " + t)
        return "; ".join(out)
    try:
        turned = low_turned(sess, cid, d) if boat_w is None else None                                    # asked with the grip point ON the thing: over a boat 9 mm tall it never stands there
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        turned = None
        print(f"[rua] low_turned: not asked: {exc!r}"[:300], flush=True)
    if turned:                                                                                           # inside an instrument the heights below hold for no way with the fingers forward
        return f"{cid} and the hand's shapes: {which}. It reaches from z {z0:.3f} to {z1:.3f}. {turned}"
    on, low = "the surface it stands on" if zs == z0 else "what stands round it", "how low an open hand's grip point gets there before the hand itself touches"
    two = LN.span_head(d) if any(LN.two_said(t) for _w, t in rows) else ""           # (HOST2_LOW_RANGE)
    head = f"{cid} and the hand's shapes: {which}. It reaches from z {z0:.3f} to {z1:.3f}; {two}{low} {on} (z {zs:.3f}) or, palm down, its top: "
    if not rows:                                                                                         # "in no shape below its top" five times read as "cannot be taken";
        return head + ways(above) + f". All of these are above its top ({z1:.3f}): what is beside it then is the finger ends, which reach from the grip point down to that surface."      # the caps agent took this very cap with the finger ends
    return head + ways(rows) + (f". Not down into it, the hand is on {'that surface' if zs == z0 else 'what stands round it'} or its top before{', lowest over its top' if LN.over_on() else ''}: {ways(higher if LN.over_on() else above)}" if above else "") + "."



def thin_for(C, shapes, wide_m) -> list:
    """HOST2_THIN_FACT=1: the shapes a thing this thin slips out of (the body's closing.slips, measured).  NMR tubes in the hood: the lowest heights of power and pinch were named
    beside tip's and nip's, 22 of the grips that had the tube (21 of them in the hood) were one of those two, and all 22 lost it.  They are left out of the list, no more is said."""
    import os
    f = getattr(C, "slips", None)
    return [k for k in shapes if f(k, wide_m)] if f is not None and (os.environ.get("HOST2_THIN_FACT") or "0") not in ("0", "") else []


def turned_in(sess, d, h) -> list | None:
    """How hand h stands clear with its grip point at the thing d: _clear_turn.ways_in over its middle, asked once a verb and kept (the refusal of a move says the same again without asking:
    about 5 s of wall time a hand).  None: the body does not say."""
    from rua.host2.session import TwoHandSession as TH

    from . import _clear_turn as CT

    kept = sess.__dict__.setdefault("_turned_in", {})
    capped = d["cap"] and d["cap"]["on"]
    lo, hi = at(sess, d["base"]), at(sess, d["cap"]["hi"] if capped else d["top"])
    mid, was = [0.5 * (p + q) for p, q in zip(lo, hi)], kept.get((d["n"], h), 0)
    if was == 0 or (was and math.dist(mid, was[0]) > 0.010):                                              # not asked yet, or the thing was moved since
        C, pts = closing(sess), shape_points(sess)
        if C is None or not pts or getattr(sess.ad, "low_clear", None) is None:
            return None
        wide = 2.0 * max(d["r"], d["cap"]["r"] if capped else 0.0)
        thin = thin_for(C, C.low_table(), wide)
        from . import _press_ways as PW                                                                   # HOST2_WAYS_PRESS: at a height where thumb and finger both press
        r = PW.ask(PW.limits(sess, d, C, h), lambda press: CT.ways_in(sess.ad, sess.bs, h, C, lambda k: C.of_hand(pts[k], h), mid, wide, (d["n"], f"{d['n']}_cap"), hi[2] - 0.004,
                       lambda *a: [k for k in TH._shapes_for(*a) if k not in thin and not (_CA.on() and _CA.out(C, k, a[2][2], 2.0 * d["r"], math.dist(lo, hi)))], CT.turns_for(sess),
                       **({"fits": _NW.on_thing(sess, d, C, h)} if _NW.up_on() else {}), **({"press": press} if press else {})), sess, (d["n"], h))
        if r == [] and _NK.part_on():                                                                     # HOST2_PART_OPEN_WAYS: a hand open part of the way was not asked
            r = PW.pressing(sess, d, C, h, _NK.part_open(sess, d, h, wide))
        from . import _way_told as WT                                                                     # HOST2_WAY_TOLD: a hold to which move() finds no way from here
        if r and WT.on():
            r = PW.wider(sess, (d["n"], h), r, PW.limits(sess, d, C, h), lambda asked: WT.with_way(sess, d, h, mid, r, lambda: asked(lambda press: CT.ways_in(
                sess.ad, sess.bs, h, C, lambda k: C.of_hand(pts[k], h), mid, wide, (d["n"], f"{d['n']}_cap"), hi[2] - 0.004, lambda *a: [k for k in TH._shapes_for(*a) if k not in thin], CT.TURNS_DEG[1:],
                **({"fits": _NW.on_thing(sess, d, C, h)} if _NW.up_on() else {}), **({"press": press} if press else {})))))
        kept[(d["n"], h)] = None if r is None else (mid, r)
    return kept[(d["n"], h)]


def beside_middle(sess, cid, d) -> str:
    """HOST2_PICK_BESIDE=1: the thing is wide: does a hand stand clear with its grip point beside the middle, open only a little more than the thing (_clear_turn.way_beside)?"""
    from . import _beside_room as BR, _clear_turn as CT

    C, pts = closing(sess), shape_points(sess)
    if not CT.pick_beside_on() or C is None or not pts:
        return ""
    lo, hi, wide, out = at(sess, d["base"]), at(sess, d["top"]), 2.0 * d["r"], []
    thin = thin_for(C, C.low_table(), wide)
    fit = [k for k, r in C.low_table().items() if r["opens_mm"] >= 1e3 * wide + 6.0 and k not in thin]
    mid = [0.5 * (p + q) for p, q in zip(lo, hi)]
    for h in [x for x in ("left", "right") if x in tuple(sess.ad.hands(sess.bs))]:
        if BR.on():                                      # HOST2_BESIDE_ROOM: of all such holds the one with the most air there and on the straight way to it
            w = BR.way(sess.ad, sess.bs, h, lambda k: C.of_hand(pts[k], h), mid, wide, [mid[2] + 0.02, mid[2] + 0.04, mid[2]], fit)
            if w:
                out.append(BR.words(sess.ad, h, w))
                continue
        r = CT.way_beside(sess.ad, sess.bs, h, C, lambda k: C.of_hand(pts[k], h), mid, wide, (d["n"], f"{d['n']}_cap"), [mid[2] + 0.02, mid[2] + 0.04, mid[2]], fit)
        if r:
            ypr, k, v, p = r
            out.append(f"{h} hand, yaw_deg {ypr[0]:.0f}, pitch_deg {ypr[1]:.0f}, roll_deg {ypr[2]:.0f}, {sess.ad.open_words(k, v)}, grip point at [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]")
    if not out:
        return f" Beside its middle, open a little more than its {1e3 * wide:.0f} mm: not either."
    return f" Beside its middle, open a little more than its {1e3 * wide:.0f} mm, it does (the hand and its wrist looked at, not the arm's way there): " + "; ".join(out) + "."


def low_turned(sess, cid, d) -> str | None:
    """HOST2_PICK_TURN=1: how a hand stands clear at a thing in an instrument when none does with the fingers forward: its turns about the vertical, by the check that refuses a
    move (_clear_turn.ways_in).  low_line counts heights alone: at the balance's pan it named seven ways with the fingers forward, each of them with the palm 80 to 135 mm inside the balance
    (training of 12-22/23: 0 of 82 crucibles picked from the pan)."""
    from . import _clear_turn as CT

    if not CT.pick_turn_on() or d["held"] or d["tilt"] >= LEANS_IN_DEG:
        return None
    w = sess.inner.where(d["n"])
    unit = (w[0] if isinstance(w, tuple) else w or {}).get("instrument")
    if not unit:
        return None
    out = []
    for h in [x for x in ("left", "right") if x in tuple(sess.ad.hands(sess.bs))]:
        r = turned_in(sess, d, h)
        if r is None or (r[1] and r[1][0][0] == 0):                                                       # the body does not say, or a way with the fingers forward: the line as it was
            return None
        out.append((h, r[1]))
    from . import _press_ways as PW                                                                       # (HOST2_WAYS_PRESS)
    head = f"{cid} stands in {unit}. With its grip point on {cid} {PW.where(sess, d['n'])} no hand stands clear with the fingers forward (yaw_deg 0), in any of these shapes; "
    if not any(v for _h, v in out):
        return head + f"nor turned about the vertical by {CT.asked_words(CT.turns_for(sess))} deg to either side." + beside_middle(sess, cid, d)
    import os

    if os.environ.get("HOST2_BESIDE_FIRST", "0") != "1":
        return head + "turned about the vertical it does (the hand and its wrist looked at, not the arm's way there): " + ". ".join(
            f"{h.capitalize()} hand: {CT.say_ways(v, None, sess.ad) or f'at none of {CT.asked_words(CT.turns_for(sess), "")} deg to either side'}{PW.higher(sess, d['n'], h) if v else ''}" for h, v in out) + "."
    from . import _beside_first as BF                                                                      # HOST2_BESIDE_FIRST: the hold beside a wide thing's middle, too
    return BF.put(sess, d, out, head + "turned about the vertical it does (the hand and its wrist looked at, not the arm's way there): " + ". ".join(
        f"{h.capitalize()} hand: {CT.say_ways(v, None, sess.ad) or f'at none of {CT.asked_words(CT.turns_for(sess), "")} deg to either side'}{PW.higher(sess, d['n'], h) if v else ''}" for h, v in out) + ".")


def met_ways(sess, d) -> tuple:
    """_levels.met_ways, never the end of a verb's opening"""
    from rua.skills import _levels as LV
    try:
        return LV.met_ways(sess, d)
    except Exception:  # noqa: BLE001 - the line stands as it was without it
        return ()


def low_in_rack(sess, cid, d, C, rim, z0, z1) -> str | None:
    """12-22: low_line for a thing in a wire rack or a holder: the heights by the body's own check of its links at this very place (HandBody.low_clear), the hand open and while it
    closes on the thing.  None: a body that does not say.  (27B: 7 of 23 tubes taken; "tip 0.944" where the thumb is on the rack's top at 1.000.)"""
    from rua.host2 import hand_words as HW

    f, pts = getattr(sess.ad, "low_clear", None), shape_points(sess)
    if f is None or not pts:
        return None
    if (os.environ.get("HOST2_RACK_FACT") or "0") not in ("0", ""):
        return low_by_hand(sess, cid, d, C, rim, z0, z1, f, pts)
    b, wide = at(sess, d["base"]), 2.0 * max(d["r"], d["cap"]["r"] if d["cap"] and d["cap"]["on"] else 0.0)
    b = [0.5 * (p + q) for p, q in zip(b, at(sess, d["top"]))]                                          # (it may lean a little: over its middle)
    gap = getattr(C, "between_fingers", None)
    thin = thin_for(C, C.low_table(), wide)
    fit = [k for k, r in C.low_table().items() if r["opens_mm"] >= 1e3 * wide + 3.0 and k not in thin]
    h = next((x for x in ("left", "right") if x in tuple(sess.ad.hands(sess.bs)) and (x == "left") == (b[1] >= 0.0)), None)
    if h is None or not fit:
        return None
    rows = [(k, w, p, r) for w, p, r in C.ways_of(h) for k in fit if not (gap and gap(k, w, wide)) and not (_CA.on() and _CA.out(C, k, HW.rot_ypr(0.0, p, r)[2], 2.0 * d["r"], z1 - z0))]
    zz = list(np.arange(z1 + 0.030, z0, -0.002))
    low = f(sess.bs, h, b[:2], zz, [(k, C.of_hand(pts[k], h), HW.rot_ypr(0.0, p, r)) for k, _w, p, r in rows], wide, (d["n"], f"{d['n']}_cap"))
    if low is None:
        return None
    from . import _low_now as LN
    say, never, met = [], [], met_ways(sess, d)
    for w, *_x in C.WAYS:
        v = sorted((z, k) for (k, w1, _p, _r), z in zip(rows, low) if w1 == w and z is not None and z <= z1 - 0.006)
        name = LOW_WORDS.get(w, w) if w != "pitch 15" or (say and say[-1][0] == "palm down") else "fingers forward, palm down with pitch_deg 15"
        if v:
            say.append((w, name + ": " + (_AG.say(C, d, v, _x, 1e3 * wide) or ", ".join(f"{k} {z:.3f}" for z, k in v))))
        elif any(w1 == w for _k, w1, *_y in rows) and w not in met:
            never.append(LOW_WORDS.get(w, w) if w != "pitch 15" else "fingers forward, palm down with pitch_deg 15")
    head = (f"{cid} stands in {_PL.stands_in(sess, d['n'], rim['name'])[0]}, which reaches up to z {rim['z']:.3f} round it{_RO.first(sess, cid, rim, z0)}: from z {rim['z']:.3f} to its top at {z1:.3f} {cid} is free, below that {_PL.stands_in(sess, d['n'], rim['name'])[1]} beside it. "
            f"Lowest height of a hand's grip point there, coming straight down, open and while it closes on {CR.across(d, 1e3 * wide)}, before the hand itself touches anything round it: ")
    if not say:
        return head + ("in no shape below its top." if not met else "in no shape more than 6 mm below its top.")
    tail = " (checked for the " + h + " hand, the other is its mirror image" + ("" if thin else LN.gap_tail(any(k in t for _w, t in say for k in ("power ", "pinch ")), met) if gap and gap("power", "palm down", wide) else "") + ")"
    return head + "; ".join(t for _w, t in say) + (f". Not below its top: {'; '.join(never)}" if never else "") + tail + "."


PART_VALUE, PART_ROOM_M, PART_GAIN_M, HANDS_ALIKE_M = -0.3, 0.008, 0.004, 0.004      # the value asked (hand(): an opening of (value + 1) / 2 x the largest), the room it leaves beside the
                                         # thing at least, what makes it worth a word; how far the heights of the two hands may differ and still be said once


def part_on() -> bool:
    """HOST2_PART_OPEN=1 (with HOST2_RACK_FACT=1): the hand only part open too, and the check of the hand's links also where the rays did see the rack."""
    return all((os.environ.get(k) or "0") not in ("0", "") for k in ("HOST2_PART_OPEN", "HOST2_RACK_FACT"))


def low_by_hand(sess, cid, d, C, rim, z0, z1, f, pts) -> str | None:
    """HOST2_RACK_FACT=1: low_in_rack with its two wrong facts mended, seen by hand and read from the running lab 4 (NMR tube in the hood's clamp, top at 1.139):
    "palm down: nip 0.987, tip 0.999": the tube's own top was not counted, the hand stopped on the cap at 1.07 (closing.under_top, the limit low_line has);
    "palm left or right: not below its top (checked for the left hand, the other is its mirror image)": the left hand meets the waste bottle beside it, the right hand gets to 1.04: both hands
    are asked, and said apart where they differ.  In the training 6 of 72 such tubes were taken with the old line, 12 of 22 before it (palm sideways, tip)."""
    from rua.host2 import hand_words as HW

    cap = d["cap"] if d["cap"] and d["cap"]["on"] else None
    wide, rt = 2.0 * max(d["r"], cap["r"] if cap else 0.0), float(cap["r"] if cap else d["r"])
    wide, rt = _WD.free(sess, d, rim, wide, rt)                                                          # (HOST2_WIDTHS_FACT=1 only): the width of the part that is free above the holder
    xy = [0.5 * (p + q) for p, q in zip(at(sess, d["base"]), at(sess, d["top"]))][:2]                   # (it may lean a little: over its middle)
    from . import _lean_axis as _LX                                                                      # (HOST2_LEAN_AXIS=1 only): over its axis at the height a hand grips it
    mid, over = xy, _LX.point(at(sess, d["base"]), at(sess, d["top"]), rim["z"], xy)
    xy = over[:2] if over else xy
    T, gap, thin = C.low_table(), getattr(C, "between_fingers", None), thin_for(C, C.low_table(), wide)
    fit = [k for k, r in T.items() if r["opens_mm"] >= 1e3 * wide + 3.0 and k not in thin]
    hands = [x for x in ("left", "right") if x in tuple(sess.ad.hands(sess.bs))]
    if not fit or not hands:
        return None
    zz, skip = list(np.arange(z1 + 0.030, z0, -0.002)), (d["n"], f"{d['n']}_cap")
    opens = {k: 0.5 * (PART_VALUE + 1.0) * 1e-3 * r["opens_mm"] for k, r in T.items()}

    def asked(h, rows, opens=None):
        q = (sess.bs, h, xy, zz, [(k, C.of_hand(pts[k], h), HW.rot_ypr(0.0, p, r)) for k, _w, p, r in rows], wide, skip)
        try:
            low = f(*q, opens, True) if rows else []
        except TypeError:                                                                                # a body that is asked open all the way and without the thing itself only
            if opens:
                return []
            low = f(*q) if rows else []
        return None if low is None else [z if z is None or not hasattr(C, "under_top") or (o := C.under_top(k, w, rt)) is None else max(z, z1 - o + REACHED_M) for (k, w, _p, _r), z in zip(rows, low)]
    got = {}
    for h in hands:
        rows = [(k, w, p, r) for w, p, r in C.ways_of(h) for k in fit if not (gap and gap(k, w, wide))]
        low = asked(h, rows)
        if low is None:
            return None
        full = {(k, w): z for (k, w, _p, _r), z in zip(rows, low) if z is not None and z <= z1 - 0.006}
        part = {}
        if part_on():
            some = [q for q in rows if wide + PART_ROOM_M <= opens[q[0]] <= wide + 0.03]
            part = {(k, w): z for (k, w, _p, _r), z in zip(some, asked(h, some, opens) or [])
                    if z is not None and z <= z1 - 0.006 and z <= full.get((k, w), 9.0) - PART_GAIN_M}
        along = {(k, w) for k, w, p, r in rows if _CA.out(C, k, HW.rot_ypr(0.0, p, r)[2], 2.0 * d["r"], z1 - z0)}      # (HOST2_ALONG_FACT=1 only): left out where another way remains
        if along and {*full, *part} - along:
            full, part = ({q: z for q, z in t.items() if q not in along} for t in (full, part))
        got[h] = full, part, {w for k, w, _p, _r in rows if (k, w) not in along}
        for (k, w), z in {**full, **part}.items():
            _GB.note(d, k, w, z)                                                                         # (HOST2_GRIP_BAND=1 only)
    alike = len({(frozenset(a), frozenset(b), frozenset(c)) for a, b, c in got.values()}) == 1 and all(
        max(got[h][i][k] for h in hands) - min(got[h][i][k] for h in hands) <= HANDS_ALIKE_M for i in (0, 1) for k in got[hands[0]][i])

    def word(w, before, h):
        if w == "pitch 15":
            return LOW_WORDS[w] if before == "palm down" else "fingers forward, palm down with pitch_deg 15"
        return LOW_WORDS.get(w, w) if h is None or w != "palm sideways" else f"fingers forward, palm {'right' if h == 'left' else 'left'}"

    def ways(tabs, h, only=None):
        out, last = [], None
        for w, *_x in C.WAYS:
            v = sorted((max(t[k] for t in tabs), k[0]) for k in tabs[0] if k[1] == w and (only is None or w in only))
            if v:
                out.append(word(w, last, h) + ": " + (LN.span(sess, C, d, v, w) or _AG.say(C, d, v, _x, 1e3 * wide) or ", ".join(f"{k} {z:.3f}" for z, k in v)))      # span: 12-23 (HOST2_LOW_RANGE)
                last = w
        return "; ".join(out)

    def said(hh, h, only=None):
        full, part, has = [got[x][0] for x in hh], [got[x][1] for x in hh], got[hh[0]][2]
        if only is not None:
            full, part, has = *([{k: z for k, z in t.items() if k[1] in only} for t in T_] for T_ in (full, part)), has & only
        no = [word(w, None, h) for w, *_x in C.WAYS if w in has and w not in met and not any(k[1] == w for k in full[0])]
        s = ways(full, h) + (f". Not below its top: {'; '.join(no)}" if no else "") if full[0] else f"not below its top: {'; '.join(no)}" if only is not None and no else "in no shape below its top" if not met else "in no shape more than 6 mm below its top"
        return s + (f". Open only part of the way down there (value {PART_VALUE:g}: " + ", ".join(f"{k} {1e3 * opens[k]:.0f} mm" for k in sorted({k for k, _w in part[0]}, key=lambda k: -opens[k]))
                    + "): " + ways(part, h) if part[0] else "")
    from . import _low_now as LN
    met = met_ways(sess, d)
    body = said(hands, None) if alike else ". ".join(f"{h.capitalize()} hand: {said([h], h)}" for h in hands)
    if not alike and LN.range_on() and any(full for full, _p, _w in got.values()):                       # HOST2_LOW_RANGE: the turns in which both hands get as low, once
        a, b = (got[h] for h in hands)
        same = {w for w, *_x in C.WAYS if (w in a[2]) == (w in b[2]) and all({k for k in a[i] if k[1] == w} == {k for k in b[i] if k[1] == w} and all(abs(a[i][k] - b[i][k]) <= HANDS_ALIKE_M for k in a[i] if k[1] == w) for i in (0, 1))}
        rest = {w for w, *_x in C.WAYS} - same
        if any(k[1] in same for k in a[0]):
            body = ". ".join([f"Either hand: {said(hands, None, same)}"] + [f"{h.capitalize()} hand{_FN.OTHER if _FN.on() else ''}: {said([h], h, rest)}" for h in hands if got[h][2] & rest])      # _FN: 12-24 (HOST2_FALSE_NO)
    two = LN.span_head(d).capitalize() if LN.two_said(body) else ""
    return (f"{cid} stands in {_PL.stands_in(sess, d['n'], rim['name'])[0]}, which reaches up to z {rim['z']:.3f} round it{_RO.first(sess, cid, rim, z0)}: from z {rim['z']:.3f} to its top at {z1:.3f} {cid} is free, below that {_PL.stands_in(sess, d['n'], rim['name'])[1]} beside it. {_WD.opening(sess, d, rim)}{_LX.say(over, mid)}{two}"
            f"Lowest height of a hand's grip point there, coming straight down, open and while it closes on {CR.across(d, 1e3 * wide)}, before the hand itself touches anything round it or, palm down, "
            f"its top: {body}" + (LN.gap_tail(any(k in ("power", "pinch") for full, part, _w in got.values() for k, _x in (*full, *part)), met)
                                  if not thin and gap and gap("power", "palm down", wide) and {"power", "pinch"} & set(fit) else "")
            + _RY.line(sess, d, C, f, hands, pts, xy, zz, skip, wide, rt, z1, fit, opens, got, PART_VALUE, z1 - z0) + ".")


def two_fingers_line(sess, tall_m) -> str | None:
    """a cap lower than the free space between a hand's two fingers.  With the palm sideways they are one above the other (a closing on a bottle's cap from the side, grip point at
    its middle: the thumb on the cap, the middle finger under it on the bottle, the index finger on nothing).  Geometry of the hand (spec.FINGER_GAP_M), no advice."""
    C = closing(sess)
    gap = getattr(C, "FINGER_GAP_M", None)
    if gap is None or tall_m > gap:
        return None
    off = 0.5e3 * (gap - tall_m)
    return (f"With the palm left or right the two fingers of power and pinch are one above the other with {1e3 * gap:.0f} mm of free space between them, the thumb level with its middle; the cap is "
            f"{1e3 * tall_m:.0f} mm tall: with the grip point at the height of its middle it fits between them, {off:.0f} mm to each, so neither finger is on it there (one is over its top, one beside the container under it). The more the grip point is above that height, the more of the lower "
            "finger is beside the cap; below it, the upper finger. With the palm down or back the two are side by side at one height.")


def digit_ends_line(sess, tall_m, wide_m) -> str | None:
    """how far below the grip point the thumb and the fingers end when a hand with the palm down closes round this cap, beside where the cap ends and the container begins."""
    C, wide = closing(sess), 1e3 * wide_m
    if not hasattr(C, "ends_below"):
        return None
    ok = [k for k, r in C.low_table().items() if r["opens_mm"] >= wide + 3.0 and not C.between_fingers(k, "palm down", wide_m)]
    if not ok:
        return None
    e = {k: C.ends_below(k, round(wide)) for k in ok}
    say = lambda i: ", ".join(f"{k} {e[k][i]} mm" for k in ok)                    # noqa: E731
    return (f"Palm down and closed to the cap's {wide:.0f} mm, the thumb's end is below the grip point by: {say(0)}; the finger's or fingers' ends by: {say(1)}. "
            f"The cap's lower rim is {0.5e3 * tall_m:.0f} mm below its middle, and under it is the container.")


REACHED_M = 0.002                        # the heights are given this much higher than the touch itself
LOW_WORDS = {"palm sideways": "fingers forward, palm left or right", "palm down": "fingers forward, palm down", "pitch 15": "the same with pitch_deg 15",
             "pitch 45": "fingers forward-down, palm down", "pointing down": "fingers down, palm back"}      # the words of the calls


# --------------------------------------------------------------------------------------------------------------- free space
def _say(hits, reach_m) -> str:
    """[(direction, (mm, body) | None)] -> the blocked directions by distance, the rest in one word."""
    from rua.host2.manual import agent_facts
    b = sorted([(r[0], n, agent_facts(r[1])) for n, r in hits if r is not None])
    free = [n for n, r in hits if r is None]
    if not b:
        return f"nothing within {1e3 * reach_m:.0f} mm in any direction"
    s = CR.round_words(b) if CR.on() else ", ".join(f"{n} {mm:.0f} mm ({who})" for mm, n, who in b)                  # (HOST2_COLD_READ)
    return s + (f"; the other directions more than {1e3 * reach_m:.0f} mm" if free else "")


def space(sess, what, top_w, axis_w, r, mid_w, skip, mid_h_mm) -> str:
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.host2.manual import agent_facts
    m = CL.measure(sess.inner, OB.T_world_base(sess.inner), top_w, axis_w, r, mid_w, skip_names=skip)
    up = m["up_c"]
    lvl = f"{mid_h_mm:.0f} mm above its base" if mid_h_mm is not None else "level with its middle"
    from . import _say_all as SA
    more = []
    if SA.on():                                              # HOST2_SAY_ALL: eight lines at one height went by things that stand between them
        near = {} if SA.further_on() else None                 # (HOST2_SAY_FURTHER)
        m["side"], foot = SA.around(sess.inner, OB.T_world_base(sess.inner), top_w, mid_w, r, skip, near)
        more = SA.further(near, m["side"]) if near else []
        lvl = SA.level_words(foot, mid_h_mm, float(np.linalg.norm(np.asarray(top_w, float) - np.asarray(mid_w, float))))
    if CR.on():
        m["side"], up = CR.from_the_wall(m["side"], up, 1e3 * CL.START_GAP_M)
        if more:
            more = CR.from_the_wall(more, None, 1e3 * CL.START_GAP_M)[0]
    s = f"Free space around {what} (x forward, y left; from its wall, {lvl}): " + _say(m["side"], CL.SIDE_REACH_M) + SA.further_words(more) + ". "
    free = f"more than {1e3 * CL.UP_REACH_M:.0f} mm" if up is None else f"{up[0]:.0f} mm to {agent_facts(up[1])}"
    from . import _in_mouth as IM                                                                         # (HOST2_IN_MOUTH)
    s += "Above it: " + (IM.above(sess, skip, free, up, top_w) or free)
    ring = [r_[0] for _n, r_ in m["up_ring"] if r_ is not None]
    if ring and (up is None or min(ring) < up[0] - 15):
        who = next((agent_facts(r_[1]) for _n, r_ in m["up_ring"] if r_ is not None and r_[0] == min(ring)), "")
        if os.environ.get("HOST2_TRUE_WORDS", "0") == "1":        # "only 0 mm" of what?
            s += f"; {m['ring_mm']:.0f} mm beside its middle " + (f"stands {who}, as high as its top or higher" if min(ring) < 1.0 else f"only {min(ring):.0f} mm to {who}")
        else:
            s += f"; {m['ring_mm']:.0f} mm beside its axis only {min(ring):.0f} mm"
    return s + "."


def item_space(sess, cid, d) -> str:
    top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
    share = 0.5
    try:                                                     # an NMR tube in its rack: the rays at half its height went under the rack's handle plate, 35 mm behind its free part; every hand met it there
        rim = holder_top(sess, d["base"], top, d["r"], (d["n"], f"{d['n']}_cap")) if d["r"] < 0.03 and not d["held"] and d["tilt"] < LEANS_IN_DEG else None
        z0, z1 = at(sess, d["base"])[2], at(sess, top)[2]
        if rim is not None and z0 + 0.5 * (z1 - z0) < rim["z"] < z1 - 0.010:
            share = (0.5 * (rim["z"] + z1) - z0) / (z1 - z0)
    except Exception:  # noqa: BLE001 - at half its height, as before
        share = 0.5
    if share == 0.5:
        return space(sess, cid, top, d["axis"], max(d["r"], float(d["spec"].get("max_extent_m") or 0.0)) or 0.03, d["base"] + d["axis"] * 0.5 * d["h"],
                     (d["n"], f"{d['n']}_cap"), 500.0 * d["h"])
    mid = np.asarray(d["base"], float) + share * (np.asarray(top, float) - np.asarray(d["base"], float))
    return space(sess, cid, top, d["axis"], max(d["r"], float(d["spec"].get("max_extent_m") or 0.0)) or 0.03, mid, (d["n"], f"{d['n']}_cap"),
                 1e3 * float(np.linalg.norm(mid - np.asarray(d["base"], float)))).replace(" above its base)", f" above its base, where it is free of {rim['name']})", 1)


# ---------------------------------------------------------------------------------------------- doors, lids, sashes, drawers
def lookups(sess, key, unit=None, joint=""):
    """While it is active the build's asset tables know the moving parts of a cupboard / fridge too (rua/host2/labtask/scene_port.py)."""
    import contextlib
    try:
        from rua.host2.labtask import scene_port as SP
        return SP.facts_context(SP.PORT, {"verb_class": "door", "instrument": key, "unit": unit or key, "gesture": {"joint": joint or ""}}, sess)
    except Exception:  # noqa: BLE001
        return contextlib.nullcontext()


HINGE_NEAR_M = 0.04                      # a box this near the hinge line is a hinge barrel, not a grip


NO_GRIP: list = []
"""HOST2_BALANCE_TOP_FRAME: boxes of a moving part that a hand never takes it by: (asset, link, xyz of the box in its link).  Empty (the default): nothing changes.
With the XPR balance's top frames riding on its side doors the rule below would have named the frame the door's grip (it stands 8 mm out of the glass, the handle 10, and it is longer)."""


def _no_grip(key, ln, row) -> bool:
    return any(a in str(key) and ln == l_ and tuple(round(float(c), 6) for c in row[0]) == x for a, l_, x in NO_GRIP)


def grip_part(key, joint, gone=()) -> dict | None:
    """The box of a moving part a hand takes, and how far it stands out of the leaf: {link, xyz, rpy, size, proud, gap} (proud: from the leaf's
    outer face to the box's outermost face; gap: free room between the box and what is behind it), or None when nothing stands out.  The
    build's gestures.handle_box, except where that is only 'the smallest box of the moving link' (of a bar handle on two posts it names a
    post, of the GC oven door a hinge barrel): then the box that stands farthest out of the leaf's outer side, the longest of those that do.
    gone: links that are not in the scene (door/far.absent): never the grip."""
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied import gestures as G

    hb = G.handle_box(key, joint)
    if hb is None:
        return None
    _, links = G._urdf(key)
    rows = [(ln, r) for ln in G.fixed_subtree(key, joint) for r in links.get(ln, []) if ln not in gone]
    if hb["link"] in gone:                                          # (HOST2_SHUT_PUSH)
        if not rows:
            return None
        hb = dict(hb, how="smallest box of the moving link")
    vol = lambda r: r[2][0] * r[2][1] * r[2][2]  # noqa: E731
    B = [(ln, r, G.box_world(key, ln, r[0], r[1], r[2], {}, (0.0, 0.0, 0.0), 0.0)) for ln, r in rows]
    ln_m, rm, m = max(B, key=lambda t: vol(t[1]))
    if tuple(hb["size"]) == tuple(rm[2]) and hb["link"] == ln_m:
        return dict(hb, proud=None, gap=None)
    k = min(range(3), key=lambda i: m["h"][i])
    n, half, mc = np.asarray(m["ax"][k], float), float(m["h"][k]), np.asarray(m["c"], float)
    e = (G.ARTIC_INDEX() if hasattr(G, "ARTIC_INDEX") else {}).get(X.instrument_asset(key)) or {}
    lo, hi = e.get("bbox_min"), e.get("bbox_max")
    mid = np.array([(x + y) / 2 for x, y in zip(lo, hi)]) if lo and hi else np.zeros(3)
    if float(n @ (mc - mid)) < 0:
        n = -n
    ji = G.joint_info(key, joint) or {}
    fr = G.link_frames(key, {}).get(ji.get("child"))
    hinge = None
    if ji.get("type") == "revolute" and fr is not None:
        a = np.asarray(fr[1], float) @ np.asarray([float(c) for c in ji.get("axis") or (0, 0, 1)])
        hinge = (np.asarray(fr[0], float), a / max(1e-9, float(np.linalg.norm(a))))

    def span(b):                                                    # (inner, outer) face of a box along the leaf's outward normal, from its middle plane
        c = float(n @ (np.asarray(b["c"], float) - mc))
        x = sum(float(b["h"][i]) * abs(float(np.asarray(b["ax"][i], float) @ n)) for i in range(3))
        return c - x, c + x

    def from_hinge(b):
        if hinge is None:
            return 1.0
        d = np.asarray(b["c"], float) - hinge[0]
        return float(np.linalg.norm(d - hinge[1] * float(d @ hinge[1])))
    me = next((t for t in B if t[0] == hb["link"] and tuple(t[1][2]) == tuple(hb["size"]) and tuple(t[1][0]) == tuple(hb["xyz"])), None)
    if hb.get("how") == "smallest box of the moving link":
        out = [t for t in B if t[1] is not rm and not (NO_GRIP and _no_grip(key, t[0], t[1])) and span(t[2])[1] > half + 0.005 and max(t[2]["h"]) >= 0.01 and from_hinge(t[2]) > HINGE_NEAR_M]
        if not out:
            return None
        far = max(span(t[2])[1] for t in out)
        me = max((t for t in out if span(t[2])[1] > far - 0.003), key=lambda t: max(t[2]["h"]))
        hb = {"link": me[0], "xyz": me[1][0], "rpy": me[1][1], "size": me[1][2], "how": "the box standing farthest out of the leaf"}
    if me is None:
        return dict(hb, proud=None, gap=None)
    a, b = span(me[2])
    back = half                                                     # what is behind the grip's middle: the leaf's face or another box of the part
    gc = np.asarray(me[2]["c"], float)
    for t in B:
        if t is me or t[1] is me[1]:
            continue
        d = gc - np.asarray(t[2]["c"], float)
        inside = all(abs(float(d @ np.asarray(t[2]["ax"][i], float))) <= float(t[2]["h"][i]) + 1e-6 for i in range(3)
                     if abs(float(np.asarray(t[2]["ax"][i], float) @ n)) < 0.7)
        if inside and span(t[2])[0] < a - 1e-6:
            back = max(back, min(span(t[2])[1], a))
    return dict(hb, proud=b - half, gap=max(0.0, a - back))


def joint_limits(sess, key, joint) -> tuple:
    try:
        art = sess.inner.env.scene[key]
        x = art.data.joint_pos_limits
        x = x.torch if hasattr(x, "torch") else x
        r = x[0, list(art.joint_names).index(joint)]
        return float(r[0]), float(r[1])
    except Exception:  # noqa: BLE001
        return None, None


def joint_range(ji, sess, key, joint) -> tuple:
    """(lower, upper) of a joint; None, None when nobody knows.  The asset's description, and where that has no range the simulator's own stops: a hinge described as "continuous"
    is read as 0 .. 0, so 0 deg passed for fully open and it is shut (the lids of hach_dr6000, jasco_ftir4700, agilent_hs8697, agilent_hplc1260; 0 .. 90 deg)."""
    lo, hi = ji.get("lower"), ji.get("upper")
    if lo is None or hi is None or float(lo) == float(hi):
        lo, hi = joint_limits(sess, key, joint)
        if lo is None or hi is None or not 1e-6 < hi - lo < 2 * math.pi:             # none there either (PhysX writes it as a huge number)
            return None, None
    return lo, hi


_OFF: dict = {}          # {(articulation, joint): hinge_off}


def hinge_off(inner, iid, joint) -> np.ndarray:
    """Where a part's joint line passes, in the frame of its link at the closed pose (m).  0 as the asset describes it; the physics of the build turns the leaves of two cabinets about
    their front edge (rua/isaac/overlay/pt1214phys/parts/limits: 'hinge'), and the description is not told: 12-23, gas cabinet: line 60 mm, at 52 deg the leaf 53 mm off, and
    "the leaf passes the robot's body" where it met the chassis at 55 deg.  Read from the joint in the scene.  HOST2_TRUE_HINGE=1; 0 = the described line."""
    if os.environ.get("HOST2_TRUE_HINGE", "0") == "0":
        return np.zeros(3)
    try:
        import omni.usd
        root = str(inner.attach_gestures().runner._art(iid).cfg.prim_path).replace("env_.*", "env_0")
        if (root, joint) not in _OFF:
            at = omni.usd.get_context().get_stage().GetPrimAtPath(f"{root}/joints/{joint}").GetAttribute("physics:localPos1")
            p = np.asarray(at.Get(), float) if at and at.Get() is not None else np.zeros(3)
            _OFF[(root, joint)] = p if p.shape == (3,) and np.isfinite(p).all() and float(np.linalg.norm(p)) > 1e-3 else np.zeros(3)
        return _OFF[(root, joint)]
    except Exception:  # noqa: BLE001 - no stage: as the asset describes it
        return np.zeros(3)


def off_line(d, axis, x) -> np.ndarray:
    """How much further a part stands at value x when it turns about a line d beside the one its boxes were turned about."""
    return d - (d * math.cos(x) + np.cross(axis, d) * math.sin(x) + axis * float(axis @ d) * (1 - math.cos(x)))


def part_geometry(sess, iid, joint, v=None, unit=None) -> dict:
    """A moving part: {"type", "v", "lo", "hi", "point", "axis" (env frame; the value grows right-handed about / along it), "grip" {"c",
    "ax", "h"}, "out" (unit, away from the leaf's outer face), "proud", "gap", "at"(value -> grip centre), "leaf"}."""
    from matterix_tasks.chemlab_embodied import gestures as G

    with lookups(sess, iid, unit, joint):
        runner = sess.inner.attach_gestures().runner
        v0 = runner.joint_value(iid, joint)
        v = v0 if v is None else v
        ji = G.joint_info(iid, joint) or {}
        pl = runner.placement(iid)
        O, Y = pl.origin_w, pl.yaw_w
        Rw, o = np.asarray(G.yaw_R(Y), float), np.asarray(O, float)
        st = {joint: float(v or 0.0)}
        lim = joint_range(ji, sess, iid, joint)
        out = dict(type=ji.get("type"), v=v0, lo=lim[0], hi=lim[1])
        fr = G.link_frames(iid, st).get(ji.get("child")) if ji else None
        if fr is not None:
            pos, R = np.asarray(fr[0], float), np.asarray(fr[1], float)
            ax = R @ np.asarray([float(c) for c in ji.get("axis") or (0, 0, 1)])
            out["point"], out["axis"] = o + Rw @ pos, Rw @ ax / max(1e-9, float(np.linalg.norm(ax)))
        off, gone = hinge_off(sess.inner, iid, joint), None
        if fr is not None and off.any() and out["type"] != "prismatic":      # the joint's own line, d from the described one: at value x every box stands d - R(x) d further
            f0 = G.link_frames(iid, {joint: 0.0}).get(ji.get("child"))
            d, a_ = Rw @ np.asarray(f0[1], float) @ off, out["axis"]
            out["point"] = o + Rw @ np.asarray(f0[0], float) + d

            def gone(x):
                return off_line(d, a_, x)
        from rua.skills.door import far as FAR                       # HOST2_SHUT_PUSH: asked shut, a piece that is switched off in the scene is not its grip
        off_ = FAR.absent(sess, iid, joint, out)
        hb, was = grip_part(iid, joint, off_), grip_part(iid, joint) if off_ and FAR.opened(sess, out) else None
        _, links = G._urdf(iid)
        rows = [(ln, r) for ln in G.fixed_subtree(iid, joint) for r in links.get(ln, [])]
        ln_m, rm = max(rows, key=lambda t: t[1][2][0] * t[1][2][1] * t[1][2][2])

        def box(ln, xyz, rpy, size, val):
            b = G.box_world(iid, ln, xyz, rpy, size, {joint: float(val)}, O, Y)
            return {"c": np.asarray(b["c"], float) + (0.0 if gone is None else gone(float(val))), "ax": [np.asarray(a, float) for a in b["ax"]], "h": [float(x) for x in b["h"]]}
        out["leaf"] = box(ln_m, rm[0], rm[1], rm[2], v or 0.0)
        if hb is None and was is not None:                           # the switched-off piece: no grip, but the place where hands have held the part when it is opened (door/facts.no_grip_at)
            out["was"] = box(was["link"], was["xyz"], was["rpy"], was["size"], v or 0.0)
        if hb is not None:
            out["grip"] = box(hb["link"], hb["xyz"], hb["rpy"], hb["size"], v or 0.0)
            out["proud"], out["gap"] = hb["proud"], hb["gap"]
        elif out.get("point") is not None and out["type"] != "prismatic":      # no grip: the leaf's edge away from the hinge
            L, a = out["leaf"], out["axis"]
            k = min(range(3), key=lambda i: L["h"][i])
            w = min((i for i in range(3) if i != k), key=lambda i: abs(float(L["ax"][i] @ a)))
            sg = 1.0 if float((L["c"] - out["point"]) @ L["ax"][w]) >= 0 else -1.0
            other = next(i for i in range(3) if i not in (k, w))
            out["edge"] = {"c": L["c"] + sg * L["ax"][w] * L["h"][w], "along": L["ax"][other], "len": 2 * L["h"][other], "thick": 2 * L["h"][k], "to": sg * L["ax"][w]}
        # the grip at any value: turned / slid about the joint's line (no lookups needed later)
        c0 = out["grip"]["c"] if "grip" in out else out["edge"]["c"] if "edge" in out else out["leaf"]["c"]
        p0, a0, v_, typ = out.get("point"), out.get("axis"), float(v or 0.0), out["type"]

        def at_value(val):
            if a0 is None:
                return c0
            if typ == "prismatic":
                return c0 + a0 * (float(val) - v_)
            r, th = c0 - p0, float(val) - v_
            return p0 + r * math.cos(th) + np.cross(a0, r) * math.sin(th) + a0 * float(a0 @ r) * (1 - math.cos(th))
        out["at"] = at_value
        k = min(range(3), key=lambda i: rm[2][i])
        L0 = box(ln_m, rm[0], rm[1], rm[2], 0.0)
        n0 = L0["ax"][k]
        if hb is not None and hb["proud"] is not None and hb["proud"] > 0.0005:
            side = 1.0 if float(n0 @ (box(hb["link"], hb["xyz"], hb["rpy"], hb["size"], 0.0)["c"] - L0["c"])) >= 0 else -1.0
        else:                                                        # flush: the outer face looks at the robot's side while the part is closed
            from rua.isaac import observe as OB
            rob = np.asarray(OB.T_world_base(sess.inner), float)[:3, 3] + np.array([0.0, 0.0, float(L0["c"][2])])
            side = 1.0 if float(n0 @ (rob - L0["c"])) >= 0 else -1.0
        out["out"] = side * out["leaf"]["ax"][k]
    return out


def _amount(typ, x) -> str:
    return f"{1e3 * x:.0f} mm" if typ == "prismatic" else f"{math.degrees(x):.0f} deg"


def _tol(typ, x) -> str:
    return _amount(typ, x) if typ == "prismatic" or math.degrees(x) >= 2.0 else f"{math.degrees(x):.1f} deg"


def hang_text(sess, g) -> str:
    """HOST2_HANG_FACT=1: a grip that does not stand out of the leaf's outer face and is not inside the leaf either: it reaches behind the
    leaf's inner face or past the leaf's edge (the band of a lid that hangs before the lid's front edge).  Where it is; '' when it is in the leaf or off."""
    L, b, n = g.get("leaf"), g.get("grip"), g.get("out")
    if (os.environ.get("HOST2_HANG_FACT") or "0") in ("0", "") or not L or not b or n is None:
        return ""
    n, d = np.asarray(n, float), np.asarray(b["c"], float) - np.asarray(L["c"], float)

    def ext(u):
        return sum(abs(float(np.asarray(a, float) @ u)) * float(h) for a, h in zip(b["ax"], b["h"]))
    k = min(range(3), key=lambda i: L["h"][i])
    behind = float(-n @ d) + ext(n) - float(L["h"][k])
    past, to = max(((abs(float(np.asarray(a, float) @ d)) + ext(np.asarray(a, float)) - float(L["h"][j]), (1.0 if float(np.asarray(a, float) @ d) >= 0 else -1.0) * np.asarray(a, float))
                    for j, a in enumerate(L["ax"]) if j != k), key=lambda x: x[0])
    parts = ([f"{1e3 * behind:.0f} mm behind the leaf's inner face"] if behind > 0.002 else []) + ([f"{1e3 * past:.0f} mm past the leaf's edge toward {way(sess, to)}"] if past > 0.002 else [])
    return (", not on the leaf's outer face: it reaches " + " and ".join(parts)) if parts else ""


def grip_line(sess, g, name="Its grip") -> str:
    b = g.get("grip")
    if not b:
        return ""
    k = sorted(range(3), key=lambda i: -b["h"][i])
    s = f"{name}: a box of " + " x ".join(f"{2e3 * b['h'][i]:.0f}" for i in k) + f" mm centred at {at(sess, b['c'])}, its long side along {way(sess, b['ax'][k[0]])}"
    if g.get("out") is not None:
        s += f"; it faces {way(sess, g['out'])}"
        p, gap = g.get("proud"), g.get("gap")
        if p is not None and p > 0.0005:
            s += f", standing {1e3 * p:.0f} mm out of the leaf" + (f" with {1e3 * gap:.0f} mm of free room behind it" if gap is not None and gap > 0.0005 else " (no room behind it)")
        elif p is not None:
            s += hang_text(sess, g) or ", flush with the leaf's outer face (or set into it)"
    return s + "."


def hinge_text(sess, g, dv) -> str:
    """How far and which way: about the hinge line, or along the slide."""
    ax = np.asarray(g["axis"], float) * (1.0 if dv >= 0 else -1.0)
    if g["type"] == "prismatic":
        return f"it has to slide {1e3 * abs(dv):.0f} mm along {way(sess, ax)}"
    return f"it has to turn {math.degrees(abs(dv)):.0f} deg, right-handed about the axis {way(sess, ax)} through the hinge point {at(sess, g['point'])}"


def door_lines(sess, iid, joint, target, tol, label, g) -> list:
    t, v = g["type"], float(g["v"] or 0.0)
    lo, hi = g["lo"], g["hi"]
    L = [f"{label}: a {'sliding' if t == 'prismatic' else 'hinged'} part, now at {_amount(t, v)}{f' (its range {_amount(t, lo)} to {_amount(t, hi)})' if lo is not None and hi is not None else ''}. "
         f"Asked: {_amount(t, float(target))} (tolerance {_tol(t, float(tol))}): {hinge_text(sess, g, float(target) - v)}."]
    if g.get("edge"):
        e = g["edge"]
        L.append(f"It has no handle. Its edge away from the hinge: {1e3 * e['len']:.0f} mm long along {way(sess, e['along'])}, the leaf {1e3 * e['thick']:.0f} mm thick there, centred at "
                 f"{at(sess, e['c'])}, the hinge on its {way(sess, -np.asarray(e['to'], float))} side; at the asked opening it is at {at(sess, g['at'](float(target)))}.")
    if g.get("grip"):
        L.append(grip_line(sess, g))
        from rua.skills import _low_grip as LG                 # HOST2_LOW_GRIP=1, default 0: a knob 10 mm high on a level leaf: where a closed hand stands beside it
        safe(L, LG.line, sess, g)
        from rua.skills.door import held_on as HO              # HOST2_HELD_ON=1, default 0: the leaf's free edge beside the grip, and room past it
        safe(L, HO.line, sess, g)
        r = None
        if t != "prismatic" and g.get("point") is not None:
            d = g["grip"]["c"] - g["point"]
            r = float(np.linalg.norm(d - g["axis"] * float(d @ g["axis"])))
        L.append(f"At the asked opening the grip is at {at(sess, g['at'](float(target)))}" + (f"; it stands {1e3 * r:.0f} mm from the hinge line." if r else ".") + arc_text(sess, g, v, float(target), r))
    leaf = g.get("leaf")
    if leaf:
        k = sorted(range(3), key=lambda i: -leaf["h"][i])[:2]
        L.append(f"The leaf: {2e3 * leaf['h'][k[0]]:.0f} mm along {way(sess, leaf['ax'][k[0]])}, {2e3 * leaf['h'][k[1]]:.0f} mm along {way(sess, leaf['ax'][k[1]])}, "
                 f"centred at {at(sess, leaf['c'])} now.")
    f = part_force(sess, iid, joint, g)
    if f:
        L.append(f)
    return L


def arc_text(sess, g, v, target, r) -> str:
    """of a hinged part's grip only its place now and at the asked opening were given; the 27B pulled along the straight line between them (6 of 16 pulls after a good grip), that is 40 deg off the way
    the grip can go there, and the bar left the hand.  Where the grip is on the way: ' On its way there ..', '' for a slide or a short way."""
    if not r or abs(target - v) < math.radians(30.0):
        return ""
    P = [(v + f * (target - v)) for f in (0.25, 0.5, 0.75)]
    a, b = np.asarray(g["at"](v), float), np.asarray(g["at"](target), float)
    off = r * (1.0 - math.cos(0.5 * abs(target - v)))
    return (" On its way it runs on an arc about that line: " + ", ".join(f"at {_amount(g['type'], p)} it is at {at(sess, g['at'](p))}" for p in P)
            + (f"; the straight line between its place now and that at the asked opening passes {1e3 * off:.0f} mm inside this arc." if np.linalg.norm(b - a) > 0.05 else "."))


def part_force(sess, iid, joint, g) -> str:
    """The force at the grip that keeps the part moving slowly, from the joint's own friction in the scene; '' when it has none."""
    art = sess.inner.env.scene[iid]
    j = list(art.joint_names).index(joint)
    d = art.data

    def val(*names):
        for nm in names:
            x = getattr(d, nm, None)
            if x is None:
                continue
            x = x.torch if hasattr(x, "torch") else x
            try:
                return float(x[0, j])
            except Exception:  # noqa: BLE001
                continue
        return None
    fr = val("joint_friction_coeff", "joint_friction")
    if not fr or fr < 1e-4:
        return ""
    if g["type"] == "prismatic":
        return f"Its slide has {fr:.1f} N of friction."
    pt = g.get("grip") or g.get("edge")
    if pt is None or g.get("point") is None:
        return ""
    def far(p):
        c = np.asarray(p, float) - g["point"]
        return float(np.linalg.norm(c - g["axis"] * float(c @ g["axis"])))
    p, end = off_hinge(g, far)
    r = far(p)
    if r < ON_HINGE_M:
        return ""
    return f"Its hinge has {fr:.2f} N m of friction: about {fr / r:.1f} N at {'the end of ' if end else ''}{'the grip' if g.get('grip') else 'that edge'}."


ON_HINGE_M = 0.003


def off_hinge(g, radius) -> tuple:
    """(point, is it an end): the middle of a part's grip (its free edge, its leaf); where that lies on the hinge line (a handle that turns about its own middle), the end of its long
    side that stands farther from that line.  12-23: the vent handle of the parr_4591 was said to need "about 120.0 N at the grip" (0.12 N m over a radius of 0, taken as 1 mm)."""
    b = g.get("grip") or g.get("edge") or g["leaf"]
    c = np.asarray(b["c"], float)
    if radius(c) >= ON_HINGE_M:
        return c, False
    ends = [c + s * np.asarray(a, float) * float(h) for a, h in (zip(b["ax"], b["h"]) if "ax" in b else ((b["along"], 0.5 * b["len"]),)) for s in (1.0, -1.0)]
    e = max(ends, key=radius)
    return (e, True) if radius(e) >= ON_HINGE_M else (c, False)


def parts_of(sess, key, name) -> list:
    """The movable parts of an instrument / a cupboard a thing stands in: how far each is open now, and its grip."""
    try:
        js = [str(j) for j in sess.inner.env.scene[key].joint_names if any(w in str(j).lower() for w in MOVABLE)]
    except Exception:  # noqa: BLE001
        return []
    L = []
    for j in js[:6]:
        g = part_geometry(sess, key, j, unit=name)
        lo, hi = float(g["lo"] or 0.0), float(g["hi"] or 0.0)
        v = float(g["v"] or 0.0)
        full = hi if abs(hi) >= abs(lo) else lo
        s = f"{j[:-6] if j.endswith('_joint') else j} of {name}: at {_amount(g['type'], v)} now" + (f" (fully open = {_amount(g['type'], full)})" if abs(full) > 1e-6 else "")      # (its range is not known: not said - an earlier check, a lid "fully open = 0 deg")
        if g.get("grip"):
            s += f", its grip at {at(sess, g['grip']['c'])}"
        L.append(s + ".")
    return L


def container_place(sess, d, name_of=None) -> list:
    """The instrument slot or cupboard a container stands in: its movable parts."""
    loc = d["where"][0]
    if not isinstance(loc, dict):
        return []
    key = loc.get("instrument") or loc.get("place")
    if not key:
        return []
    k = scene_key(key)
    return parts_of(sess, k, key)


def scene_key(name):
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X
        if name in (getattr(X, "PLACE_FURNITURE", None) or {}):
            return X.furniture_id(name)
    except Exception:  # noqa: BLE001
        pass
    return name


# ------------------------------------------------------------------------------------------ the body and the place (standing)
def reach_table(sess) -> dict | None:
    """The body's measured reach (rua/bodies/<body>/reach_table.json, made by its checks/reach_table.py on the robot model alone)."""
    import json
    from pathlib import Path

    from rua.skills import _terms as TM
    b = TM.body_of(sess)
    C = globals().setdefault("_REACH", {})
    if b not in C:
        p = Path(__file__).resolve().parents[1] / "bodies" / b / "reach_table.json"
        C[b] = json.loads(p.read_text()) if p.is_file() else None
    return C[b]


def reach_x(tab, kind, y_own, z, which="max_x_m") -> float | None:
    """Bilinear in the table; outside its heights / sides, or beside a cell the model cannot reach: the nearest cell inside, None when that
    has no reach either.  Pure."""
    if which not in tab:
        return None
    Z, Y, M = tab["z_m"], tab["y_own_side_m"], tab[which][kind]

    def cell(v, g):
        v = min(max(v, g[0]), g[-1])
        i = max(0, min(len(g) - 2, next((k for k in range(len(g) - 1) if v <= g[k + 1]), len(g) - 2)))
        return i, (v - g[i]) / (g[i + 1] - g[i])
    if not (Z[0] - 0.05 <= z <= Z[-1] + 0.05 and Y[0] - 0.05 <= y_own <= Y[-1] + 0.05):
        return None
    (i, a), (j, b) = cell(z, Z), cell(y_own, Y)
    pts = [(M[i][j], (1 - a) * (1 - b)), (M[i][j + 1], (1 - a) * b), (M[i + 1][j], a * (1 - b)), (M[i + 1][j + 1], a * b)]
    if any(v is None and w > 0.5 for v, w in pts):
        return None
    pts = [(v, w) for v, w in pts if v is not None and w > 0]
    return round(sum(v * w for v, w in pts) / sum(w for _v, w in pts), 2) if pts else None


WAYS = (("side", "palm sideways"), ("palm_down", "palm down"), ("fingers_down", "pointing down"))
# 12-22: the table is of the grasp point (the palm's); a thing between the fingers is at the grip point, some 7 cm to the palm's side of it.  The grip
# point from the grasp point in the action frame (x, own side, z) for each way, from its place g in the hand frame:
GRIP_OF_WAY = {"side": lambda g: (g[0], g[2], 0.0), "palm_down": lambda g: (g[0], 0.0, g[2]), "fingers_down": lambda g: (g[2], 0.0, -g[0])}


def reach_grip(tab, kind, y_own, z, g=None, which="max_x_m") -> float | None:
    """reach_x for the grip point (g = its place in the hand frame, None: the grasp point as in the table).  Pure."""
    if g is None:
        return reach_x(tab, kind, y_own, z, which)
    dx, dy, dz = GRIP_OF_WAY[kind](g)
    v = reach_x(tab, kind, y_own - dy, z - dz, which)
    return None if v is None else round(v + dx, 2)


def grip_point(sess):
    """The pinch's grip point in the hand frame (the body's closing.py), or None: the reach facts then speak of the grasp point."""
    C = closing(sess)
    return None if C is None else C.grip_from_point("pinch")


# the ways in the words of the call (12-22; before: 'palm sideways (roll 90)'), and as the call's angles (pitch, roll)
WAY_SAY = {"side": {"left": "palm right", "right": "palm left"}, "palm_down": {"left": "palm down", "right": "palm down"}, "fingers_down": {"left": "fingers down", "right": "fingers down"}}
WAY_PR = {"side": {"left": (0.0, -90.0), "right": (0.0, 90.0)}, "palm_down": {"left": (0.0, 0.0), "right": (0.0, 0.0)}, "fingers_down": {"left": (90.0, 0.0), "right": (90.0, 0.0)}}
TURNS = (-45.0, 45.0, -90.0, 90.0)


def said_ways(words) -> str:
    """'fingers forward with palm right or palm down; fingers down': the ways of a list, the fingers' direction said with each (12-22: 'palm right; palm
    down' alone was read as: fingers down)."""
    p = [w for w in words if w.startswith("palm ")]
    return "; ".join(([f"fingers forward with {' or '.join(p)}"] if p else []) + [w for w in words if w not in p])


def turned_ways(sess, hand, grip, q, g, turns=TURNS) -> list | None:
    """The turns of the hand about the vertical (deg) with which its joints bring its grip point to `grip` (action frame), started from the orientation q; g: the
    grip point's place in this hand's frame.  Asked of the body's own solver; None: the body does not say."""
    from rua.host2 import hand_words as HW
    f, out = getattr(getattr(sess, "ad", None), "reaches", None), []
    for d in turns if f is not None else ():
        q1 = HW.quat(HW.mat(HW.rot_ypr(d, 0, 0), HW.rot(q)))
        ok = f(sess.bs, hand, HW.shift(grip, q1, g, -1.0), HW.rot(q1))
        if ok is None:
            return None
        if ok:
            out.append((d, HW.facing(q1)))
    return out if f is not None else None


def way_here(sess, hand, k, p, g) -> str | None:
    """How a way whose table says yes really gets the grip point to p: 'palm left', or 'fingers forward-right, palm left' when it does not with the fingers straight
    ahead; None: with none of the turns."""
    from rua.host2 import hand_words as HW
    q = HW.quat(HW.rot_ypr(0.0, *WAY_PR[k][hand]))
    g = [0.0, 0.0, 0.0] if g is None else [g[0], g[1] if hand == "left" else -g[1], g[2]]
    for turns in ((0.0,), TURNS[:2], TURNS[2:]):
        r = turned_ways(sess, hand, p, q, g, turns)
        if r is None:
            return WAY_SAY[k][hand]
        if r:
            return WAY_SAY[k][hand] if turns == (0.0,) else " or ".join(w for _d, w in r)
    return None


def reach_here(sess, hand, xyz, g=None) -> str | None:
    """'x 0.75 palm left, ...': how far forward this hand's grip point (g = its place in the hand frame; None: the grasp point) gets at the height
    and side of xyz (action frame), by the robot model alone (the table of reach_line); for the feedback of a refused move."""
    tab = reach_table(sess)
    if tab is None or hand not in ("left", "right"):
        return None
    y = float(xyz[1]) if hand == "left" else -float(xyz[1])
    z = float(xyz[2]) + lowered(sess)[0]
    r = [(reach_grip(tab, k, y, z, g), reach_grip(tab, k, y, z, g, "min_x_m") if tab.get("min_x_m") else None, WAY_SAY[k][hand]) for k, _n in WAYS]
    say = lambda v, lo: "nowhere" if v is None else (f"{lo:.2f} .. " if lo is not None and float(xyz[0]) < lo + 0.02 else "") + f"{v:.2f}"      # noqa: E731 - asked nearer than the hand gets
    r[1] = (*r[1][:2], r[1][2] + " (both fingers forward)")
    return "x " + ", ".join(f"{say(v, lo)} {n}" for v, lo, n in r) if any(v is not None for v, *_ in r) else "nowhere, " + ", ".join(n for *_v, n in r)


def lowered(sess) -> tuple:
    """(how much lower than in its reach table the body stands now, how much lower its posture can take it), m; (0, 0) for a body whose moves
    change its height by themselves (the table counts that already)."""
    f = getattr(getattr(sess, "ad", None), "reach_lower", None)
    try:
        return f(sess.bs) if f is not None else (0.0, 0.0)
    except Exception:  # noqa: BLE001
        return (0.0, 0.0)


def lower_line(tab, p, d0, most, g=None) -> str:
    """The same for the body further down (5 cm steps): the least lowering that adds a way of holding the hand that reaches the thing; '' when none does. Pure."""
    def ways(d):
        return {(h, k): v for h, sg in (("left", 1.0), ("right", -1.0)) for k, _n in WAYS if (v := reach_grip(tab, k, sg * p[1], p[2] + d, g)) is not None and v >= p[0]}
    have, d = ways(d0), d0 + 0.05
    while d <= most + 1e-9:
        now = ways(d)
        new = {k: v for k, v in now.items() if k not in have}
        if new:
            return f" With the body {100 * d:.0f} cm lower than upright (posture height_m) also: " + ", ".join(f"the {h} hand {WAY_SAY[k][h]} to x {v:.2f}" for (h, k), v in new.items()) + "."
        d += 0.05
    return ""


def reach_line(sess, p_w, what, grip=True, ways=None) -> str | None:
    """Where the thing is for the body as it stands now, how far forward each hand gets at that height and side, and whether that is far
    enough: the robot model alone, nothing in the way counted.  A fact of the body, not where to stand.  grip: the reach of the point between the
    fingers (what is to be held), else of the grasp point (a push with the hand).  ways: the ones of WAYS that count (None: all): those in which a hand's digits meet the thing."""
    tab, W = reach_table(sess), [w for w in WAYS if ways is None or w[0] in ways]
    those = "these three ways" if ways is None else "that way" if len(W) == 1 else "these ways"
    g = grip_point(sess) if grip and tab is not None else None
    p = at(sess, p_w)
    front = getattr(getattr(sess, "ad", None), "front_x", None) or front_x(sess)
    if math.hypot(p[0], p[1]) > 3.0:
        return f"{what[0].upper() + what[1:]} is {math.hypot(p[0], p[1]):.1f} m from the robot (x {p[0]:.2f}, y {p[1]:.2f}): out of reach of both hands from where it stands."
    s = f"From where the robot stands {what} is " + ((f"{abs(p[0] - front):.2f} m {'ahead of' if p[0] >= front else 'behind'} {getattr(getattr(sess, 'ad', None), 'front_name', None) or 'the chassis front'}" if front else f"{p[0]:.2f} m ahead")
        + (f", {abs(p[1]):.2f} m to the {'left' if p[1] > 0 else 'right'}" if abs(p[1]) >= 0.005 else ", straight ahead") + f" (x {p[0]:.2f}, y {p[1]:.2f})")
    if tab is None:
        return s + "."
    rows, can, past = [], [], False
    d0, most = lowered(sess)
    z, more = p[2] + d0, (lower_line(tab, p, d0, most, g) if most else "")
    for h, sg in (("left", 1.0), ("right", -1.0)):
        r = [(reach_grip(tab, k, sg * p[1], z, g), reach_grip(tab, k, sg * p[1], z, g, "min_x_m"), _PL.pitched([WAY_SAY[k][h]], ways)[0], k) for k, _n in W]
        near = [v is not None and lo is not None and p[0] < lo - 0.02 for v, lo, _n, _k in r]        # the thing is nearer than the hand gets there
        rows.append(f"the {h} hand " + ("to x " + ", ".join(("nowhere" if v is None else (f"{lo:.2f} .. " if nr else "") + f"{v:.2f}") + f" {n}" + (" (both fingers forward)" if k == "palm_down" and n == WAY_SAY[k][h] else "") for (v, lo, n, k), nr in zip(r, near))
                                        if any(v is not None for v, *_ in r) else "nowhere"))
        ok = [w for (v, _lo, _n, k), nr in zip(r, near) if v is not None and v >= p[0] and not nr and (w := way_here(sess, h, k, p, g))]
        past = past or any(v is not None and v >= p[0] for v, *_ in r)
        if ok:
            can.append(f"the {h} hand" + ("" if ways is None and ok == [WAY_SAY[k][h] for k, _n in WAYS] else f" ({said_ways(_PL.pitched(ok, ways))})"))
    s += f". At that height and side the joints alone (nothing in the way counted, each at its best yaw{'' if ways is None else '; only the ways in which thumb and finger meet its side'}) take {'' if g is None else 'the grip point of '}{'; '.join(rows)}: "
    if can:
        return s + "within reach of " + " and of ".join(can) + "." + more
    if past:                                                 # (12-22 review: "x nowhere, 0.59 ..: further than either hand gets" of a point at x 0.14)
        nearer = ", though it lies nearer to the robot than the farthest of these" if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else ""      # 12-23: a fridge door's grip at x 0.24, "farthest 0.59"
        return s + f"but to that point itself neither hand gets in {those} from here{nearer}: the joints have no solution there." + more
    far = max(((v, sg * y) for sg in (1.0, -1.0) for y in tab["y_own_side_m"] if (v := reach_grip(tab, W[0][0], y, z, g)) is not None), default=None)
    return s + f"further than either hand's {'grasp' if g is None else 'grip'} point gets in {those} from here" + (f"; at that height it gets furthest at y {far[1]:+.2f}: x {far[0]:.2f}" if far else "") + "." + more


def front_x(sess):
    try:
        import importlib

        from rua.skills import _terms as TM
        return float(importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.spec").CHASSIS_FRONT_X_M)
    except Exception:  # noqa: BLE001
        return getattr(getattr(sess, "ad", None), "front_x", None)          # a body without a chassis: its adapter says what stands foremost


def front_profile(sess, p_w, top_z, skip=(), x0=0.0) -> list:
    """[(x where it starts, height of the surface, body)] along the straight line from the chassis front to the thing, in the action frame's x at
    the thing's y: the highest surface under the level of the thing's top (rays straight down)."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner = sess.inner
    T = np.asarray(OB.T_world_base(inner), float)
    o = np.asarray(OB.env_origin(inner), float)
    p = at(sess, p_w)
    sk = CL._skip(inner, skip)
    z0 = float(top_z) + 0.02
    rows, x = [], x0

    def look(x) -> tuple:
        w = T[:3, :3] @ np.array([x, p[1], z0]) + T[:3, 3]
        hit = CL.first_other(CL._rays(w + o, np.array([0.0, 0.0, -1.0]), z0 + 0.2), sk)
        return (0.0, "floor") if hit is None else (float("inf") if float(hit[0]) < 1e-3 else z0 - float(hit[0]), hit[1])
    from rua.skills import _holder_wall as HW                                    # HOST2_HOLDER_WALL: a rack by its top, not by the bottom of its bores
    while x <= p[0] + 1e-6:
        h, who = look(x)
        if not rows or not (h == rows[-1][1] or abs(h - rows[-1][1]) <= 0.012) or (HW.on() and HW.other(rows[-1][2], who)):
            rows.append([x, h, who, 1])
        else:
            rows[-1][3] += 1
        x += 0.01
    if HW.on():
        rows = HW.tops(rows, look, float(p[0]))
    return [r for r in rows if r[3] >= 2 or r is rows[-1]]


def low_hands(sess, R) -> str | None:
    """The hands that are in front of the first raised surface of front_profile and lower than it, as the step starts."""
    up = [(x, h) for x, h, _w, _n in R if 0.02 <= h < float("inf")]
    if not up:
        return None
    x0, top = up[0][0], max(h for _x, h in up)
    H = {h: model_xyz(sess, h) for h in sess.ad.observe(sess.bs)["hands"]}         # 12-22 review: the point the state names (the body's own xyz stood up to 8 cm off it)
    low = [h for h in ("left", "right") if h in H and H[h][2] < top and H[h][0] < x0]
    if not low:
        return None
    zs = " and ".join(f"{H[h][2]:.2f}" for h in low)
    return f"{'Both hands are' if len(low) == 2 else f'The {low[0]} hand is'} in front of that and lower now: at z {zs}, the surfaces reach up to z {top:.2f}."


def robot_root(sess) -> list:
    """[the scene path the robot's own links lie under] (a bottle lying under the hand "reached" 448 mm up: the arm above it was counted as part of it)."""
    import os

    try:
        r = os.path.commonpath([str(p) for h in sess.ad.hands(sess.bs) for p in sess.ad.hand_link_paths(sess.bs, h)])
        return [r + "/"] if r.count("/") >= 3 else []
    except Exception:  # noqa: BLE001 - without it the rays see the robot as before
        return []


def tool_axis_points(sess, name) -> list | None:
    """Points along the axis of the step's tool, from its working end to 110 mm beyond where it is held (world); None when `name` is not that tool."""
    tu = getattr(sess, "tooluse", None)
    if tu is None or getattr(tu, "name", None) != name or not hasattr(tu, "tool_now"):
        return None
    grip, work = (np.asarray([float(c) for c in v], float) for v in tu.tool_now()[:2])
    n = float(np.linalg.norm(grip - work))
    return None if n < 1e-3 else [work + (grip - work) / n * t for t in np.linspace(0.0, n + 0.11, 28)]


def held_met(sess, name, near=0.006) -> dict:
    """What a thing in a hand presses against now: {"contact_with": the scene body that comes within `near` of most of its outline, "contact_at": the middle of that stretch
    (action frame)}.  12-22: a place that ended with "the left arm met something (largest force on: held vial)" named neither the thing nor the spot."""
    from omni.physx import get_physx_scene_query_interface

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.skills import _reward as RW

    b = RW.item_box(sess.inner, name)
    tool_ = None if b is not None else tool_axis_points(sess, name)       # a tool in the hand (no container: points along its axis, 20 mm round each)
    if b is None and tool_ is None:
        return {}
    boxes = [b] if b is not None else []
    try:                                                                  # the cap is a body of its own above the bound (11 mm on a 90 mm jar): what the cap met was not found
        k = RW.item_box(sess.inner, f"{name}_cap") if boxes else None
        if k is not None and float(np.linalg.norm(k[0] - b[0])) < float(b[2][2]) + float(k[2][2]) + 0.01:       # it rides on it
            boxes.append(k)
    except Exception:  # noqa: BLE001 - a container without a cap
        pass
    o, own, q, on = np.asarray(OB.env_origin(sess.inner), float), CL._skip(sess.inner, (name, f"{name}_cap")) + robot_root(sess), get_physx_scene_query_interface(), {}
    pts = [(math.cos(a), math.sin(a), z) for z in (-1.0, -0.5, 0.0, 0.5, 1.0) for a in (k * math.pi / 6 for k in range(12))] + [(0.0, 0.0, -1.0), (0.0, 0.0, 1.0)]
    for p in tool_ if tool_ is not None else [c + R @ (np.array(u) * h) for c, R, h in boxes for u in pts]:
        def rep(hit, p=p):
            path = str(hit.rigid_body or hit.collision)
            if not any(path.startswith(k) or str(hit.collision).startswith(k) for k in own):
                on.setdefault(path, []).append(p)
            return True
        q.overlap_sphere(near if tool_ is None else 0.02, tuple(float(v) for v in p + o), rep, False)
    if not on:
        return {}
    path = max(on, key=lambda k: len(on[k]))
    say = getattr(sess.bs, "_name", None) or getattr(sess, "_key_of_path", None) or str
    return {"contact_with": str(say(path) or path), "contact_at": at(sess, np.mean(on[path], axis=0))}


def contact_top(sess, p) -> float | None:
    """How high the thing met at p (action frame) reaches there: rays straight down at the point and 15 mm to each side of it (a contact with a
    front face lies on its very edge); surfaces less than 40 mm above each other are one thing.  None: p is on its top, or nothing is there."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner = sess.inner
    T, o = np.asarray(OB.T_world_base(inner), float), np.asarray(OB.env_origin(inner), float)
    held = [n for h in ("left", "right") for n in (sess.ad.holding(sess.bs, h), sess.ad.gripped(sess.bs, h)) if n]
    sk, best = CL._skip(inner, list(dict.fromkeys(held))) + robot_root(sess), None
    for dx, dy in ((0.0, 0.0), (0.015, 0.0), (-0.015, 0.0), (0.0, 0.015), (0.0, -0.015)):
        z0 = float(p[2]) + 0.5
        w = T[:3, :3] @ np.array([p[0] + dx, p[1] + dy, z0]) + T[:3, 3] + o
        hs = sorted(z0 - d for d, b, c in CL._rays(w, np.array([0.0, 0.0, -1.0]), 0.504) if CL.first_other([(d, b, c)], sk) is not None)
        if hs and hs[0] - float(p[2]) >= 0.04 and not any(d < 1e-3 and CL.first_other([(d, b, c)], sk) is not None
                                                          for d, b, c in CL._rays(w - np.array([0.0, 0.0, 0.488]), np.array([0.0, 0.0, -1.0]), 0.004)):
            continue                 # a thing that only hangs above there (the hood's raised sash over the front edge of its bench) is not what was met
        z = None
        for h in hs:
            if z is None or h - z < 0.04:
                z = h
            else:
                break
        if z is not None:
            best = z if best is None else max(best, z)
    return None if best is None or best < float(p[2]) + 0.005 else round(best, 3)


def small_parts(cells: dict, step: float) -> list:
    """{(i, j): top z} -> [(i0, i1, j0, j1, top)]: neighbouring cells whose tops differ by less than 15 mm are one part, the nearest to (0, 0) first.  Pure."""
    left, out = dict(cells), []
    while left:
        k = next(iter(left))
        part, todo = {k: left.pop(k)}, [k]
        while todo:
            i, j = todo.pop()
            for n in ((i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
                if n in left and abs(left[n] - cells[(i, j)]) < 0.015:
                    part[n] = left.pop(n)
                    todo.append(n)
        I, J = [q[0] for q in part], [q[1] for q in part]
        out.append((min(I), max(I), min(J), max(J), max(part.values())))
    return sorted(out, key=lambda b: max(b[0], -b[1], 0) ** 2 + max(b[2], -b[3], 0) ** 2)


def around_line(sess, c_w, r_in, r_out, low, what, skip=()) -> str | None:
    """The small parts that stand round a thing (a wheel, a knob), seen from above: rays straight down on a 10 mm grid between the thing's own
    radius r_in and r_out; what ends higher than `low` under its middle.  Free-space rays in eight directions pass between such parts."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner, step = sess.inner, 0.010
    T, o = np.asarray(OB.T_world_base(inner), float), np.asarray(OB.env_origin(inner), float)
    c, sk, n = at(sess, c_w), CL._skip(inner, list(skip)), int(r_out / step)
    cells, names = {}, {}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if not (r_in + 0.5 * step < step * math.hypot(i, j) <= r_out):
                continue
            z0 = float(c[2]) + 0.12
            w = T[:3, :3] @ np.array([c[0] + i * step, c[1] + j * step, z0]) + T[:3, 3] + o
            h = CL.first_other(CL._rays(w, np.array([0.0, 0.0, -1.0]), 0.12 + low), sk)
            if h is not None:
                cells[(i, j)], names[(i, j)] = z0 - float(h[0]), h[1]
    parts = [b for b in small_parts(cells, step) if (b[1] - b[0] + 1) * (b[3] - b[2] + 1) >= 2]
    if not parts:
        return None
    return (f"Standing round {what}, within {1e3 * r_out:.0f} mm of its middle, seen from above (x range, y range, top): "
            + "; ".join(f"x {c[0] + (b[0] - 0.5) * step:.3f} .. {c[0] + (b[1] + 0.5) * step:.3f}, y {c[1] + (b[2] - 0.5) * step:.3f} .. {c[1] + (b[3] + 0.5) * step:.3f}, z {b[4]:.3f}" + CR.whose_box(b, cells, names)
                        for b in parts[:8]) + ".")


def way_in(sess, p_w, skip=()) -> list:
    """[(side, body, where it starts (m, action frame), x from, x to)]: what frames the straight way from the chassis front to a point, at the point's own side and height
    (in 3 of 4 pipettings at the hood the arm ran into the sash's edge or the side frame, which no fact named): rays up to 0.6 m up and 0.5 m to both
    sides every 20 mm of the way; per side the nearest two bodies."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner, p, front = sess.inner, at(sess, p_w), front_x(sess) or 0.0
    if not front + 0.10 < p[0] <= front + 1.5:
        return []
    T, o, sk = np.asarray(OB.T_world_base(inner), float), np.asarray(OB.env_origin(inner), float), CL._skip(inner, list(skip))
    seen = {"above it": {}, "on its left": {}, "on its right": {}}
    for x in np.arange(front + 0.01, p[0] - 0.05, 0.02):
        w = T[:3, :3] @ np.array([x, p[1], p[2]]) + T[:3, 3] + o
        for side, d, far in (("above it", (0, 0, 1), 0.6), ("on its left", (0, 1, 0), 0.5), ("on its right", (0, -1, 0), 0.5)):
            h = CL.first_other(CL._rays(w, T[:3, :3] @ np.array(d, float), far), sk)
            if h is not None:
                seen[side].setdefault(h[1].split("/")[0].removeprefix("Prop_"), []).append((float(h[0]), float(x)))
    def on_line(n):                                                                  # its edge is on the line itself on all three sides: it stands in the way
        return all(n in r and min(r[n])[0] < (0.004 if s == "above it" else 0.011) for s, r in seen.items())

    vessels = (getattr(getattr(inner, "scene", None), "containers", None) or {}) if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else {}

    def inside(n):                                                                   # (Parr's bottle before hood_pad:P5): a vessel is hollow for the rays; begun in it they meet its wall on both
        return sorted({x for _h, x in seen["on its left"].get(n, ())} & {x for _h, x in seen["on its right"].get(n, ())}) if n in vessels else []      # sides: "from y 0.44 on" and "from y 0.40 on"

    out = []
    for side, rows in seen.items():
        for n, v in sorted(rows.items(), key=lambda kv: min(kv[1])[0])[:2]:
            m = min(v)[0]
            if not on_line(n) and (xs := inside(n)):
                if not any(q[:2] == ("in the way", n) for q in out):
                    out.append(("in the way", n, 0.0, xs[0], xs[-1]))
                continue
            if on_line(n):
                if not any(q[:2] == ("in the way", n) for q in out):
                    xs = [x for h, x in v if h < 0.011]
                    out.append(("in the way", n, 0.0, min(xs), max(xs)))
                continue
            xs = [x for h, x in v if h < m + 0.03]
            out.append((side, n, p[2] + m if side == "above it" else p[1] + (m if side == "on its left" else -m), min(xs), max(xs)))
    return out


def way_in_line(sess, places, skip=()) -> str | None:
    """One line about the ways in from the front to one or several places [(what, p_w)]; an edge named for an earlier place is not said again."""
    from rua.host2.manual import agent_facts
    named, out = [], []
    for what, p_w in places:
        new = [r for r in way_in(sess, p_w, skip) if not any(r[:2] == q[:2] and abs(r[2] - q[2]) < 0.03 for q in named)]
        named += new
        if new:
            p = at(sess, p_w)
            new.sort(key=lambda r: r[0] != "in the way")
            out.append(f"to {what} (y {p[1]:.2f}, z {p[2]:.2f}): " + ", ".join(
                f"in the way itself {agent_facts(n)} (at x {a:.2f} to {b:.2f})" if side == "in the way" else
                f"{side} {agent_facts(n)} from {'z' if side == 'above it' else 'y'} {c:.2f} on (at x {a:.2f} to {b:.2f})" for side, n, c, a, b in new))
    return "The way in from the front, straight along x " + "; ".join(out) + "." if out else None


def opening(free, lo, hi, step=0.010) -> tuple | None:
    """(x from, x to, z from, z to), offsets from the thing's middle: the part of a wall plane round the middle through which free(dx, dz) sees no wall.  lo, hi: (x, z) how
    far the room round the thing goes.  The middle itself may be shut (None).  First along x and along z through the middle, then drawn in until its edges are free too."""
    if not free(0.0, 0.0):
        return None

    def reach(ax, sg, end):
        k = 0
        while (k + 1) * step <= end + 1e-9 and free(*((sg * (k + 1) * step, 0.0) if ax == 0 else (0.0, sg * (k + 1) * step))):
            k += 1
        return k
    a, b, c, d = reach(0, -1, -lo[0]), reach(0, 1, hi[0]), reach(1, -1, -lo[1]), reach(1, 1, hi[1])
    for _ in range(60):
        rows = {"a": [(-a, k) for k in range(-c, d + 1)], "b": [(b, k) for k in range(-c, d + 1)], "c": [(i, -c) for i in range(-a, b + 1)], "d": [(i, d) for i in range(-a, b + 1)]}
        bad = {n: sum(not free(i * step, k * step) for i, k in r) / len(r) for n, r in rows.items()}
        n = max(bad, key=bad.get)
        if bad[n] == 0.0 or (a, b, c, d)["abcd".index(n)] == 0:
            break
        a, b, c, d = a - (n == "a"), b - (n == "b"), c - (n == "c"), d - (n == "d")
    return -a * step, b * step, -c * step, d * step


def other_ways(sess, p_w, base_z, top_z, what, skip=()) -> str | None:
    """said only where the instrument itself stands in the straight way from the front (a balance's pan behind the front glass: all 10 verbs of the exam there
    failed, and no fact named the open sides): the same measure to the left, to the right and from above - what shuts it, or how wide and high it is open."""
    from rua.host2.manual import agent_facts
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner = sess.inner
    T, o, sk, p = np.asarray(OB.T_world_base(inner), float), np.asarray(OB.env_origin(inner), float), CL._skip(inner, list(skip)), at(sess, p_w)
    mid = np.array([p[0], p[1], 0.5 * (base_z + top_z)])
    high = np.array([p[0], p[1], max(mid[2], top_z - 0.015)])

    def first(q, d, far):
        return CL.first_other(CL._rays(T[:3, :3] @ np.asarray(q, float) + T[:3, 3] + o, T[:3, :3] @ np.asarray(d, float), far), sk)

    def gap(d, far=0.30, at_=None):
        h = first(mid if at_ is None else at_, d, far)
        return far if h is None else float(h[0])
    lo, hi = (-gap((-1, 0, 0)), -gap((0, 0, -1))), (gap((1, 0, 0)), gap((0, 0, 1)))
    out, open_ = [], []
    for side, sg in (("from its left", 1.0), ("from its right", -1.0)):
        w = opening(lambda dx, dz, sg=sg: first(mid + np.array([dx, 0.0, dz]), (0, sg, 0), CL.SIDE_REACH_M) is None, lo, hi)
        if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" and high[2] > mid[2]:      # a tube in the balance's holder, whose rim is as high as the tube's middle: "an opening from x 0.69 to 0.70" beside a door 150 mm open.  Asked from near its top too: the larger one
            lh, hh = (-gap((-1, 0, 0), at_=high), -gap((0, 0, -1), at_=high)), (gap((1, 0, 0), at_=high), gap((0, 0, 1), at_=high))
            w2 = opening(lambda dx, dz, sg=sg: first(high + np.array([dx, 0.0, dz]), (0, sg, 0), CL.SIDE_REACH_M) is None, lh, hh)
            if w2 is not None and (w is None or (w2[1] - w2[0]) * (w2[3] - w2[2]) > (w[1] - w[0]) * (w[3] - w[2])):
                u = high[2] - mid[2]
                w = (w2[0], w2[1], w2[2] + u, w2[3] + u)
        if w is None:
            h = first(mid, (0, sg, 0), CL.SIDE_REACH_M)
            out.append(f"{side} shut by {agent_facts(h[1])} (at y {mid[1] + sg * float(h[0]):.2f})")
        else:
            out.append(f"{side} free over {1e3 * CL.SIDE_REACH_M:.0f} mm, through an opening from x {mid[0] + w[0]:.2f} to {mid[0] + w[1]:.2f} and from z {mid[2] + w[2]:.2f} to {mid[2] + w[3]:.2f}")
            open_.append((side, sg, mid[2] + w[3]))
    h = first(mid, (0, 0, 1), CL.UP_REACH_M)
    out.append("from above " + (f"free over {1e3 * CL.UP_REACH_M:.0f} mm" if h is None else f"shut by {agent_facts(h[1])} (at z {mid[2] + float(h[0]):.2f})"))
    return f"The other straight ways to {what}: " + "; ".join(out) + "." + (safe_text(side_edge, first, p, base_z, open_) if what == "the place" and os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else "")


def safe_text(fn, *a) -> str:
    try:
        return fn(*a) or ""
    except Exception:  # noqa: BLE001 - the line stands without it
        return ""


def side_edge(first, p, base_z, sides, out_m=0.15, step=0.0025) -> str:
    """(HOST2_TRUE_WORDS; found by an earlier check): what lies highest under the open side ways, and how far out from the place it goes.  A crucible brought in from the side as high as its base
    stands on the balance's pan met the pan's own edge (17 of 34 done); the openings are measured at the thing's middle and say nothing of its foot.  first(point, direction, length) -> (m, name) or None."""
    rows = []
    for side, sg, top in sides:
        z0, H = min(top, base_z + 0.15) - 0.005, []
        for k in range(int(round(out_m / step)) + 1):
            hs = [first(np.array([p[0] + dx, p[1] + sg * k * step, z0]), (0, 0, -1), 0.6) for dx in (-0.012, 0.0, 0.012)]
            H.append(max((z0 - float(h[0]) for h in hs if h is not None), default=z0 - 0.6))
        hi = max(H)
        k = max(i for i, h in enumerate(H) if h >= hi - 0.004)
        if hi < base_z - 0.004 or k + 1 >= len(H):                      # nothing as high as the base comes to stand, or as high as that all the way out: no edge
            continue
        rows.append((side.split()[-1], hi, k * step, hi - max(H[k + 1:])))
    if not rows:
        return ""
    z = lambda h: f"z {h:.3f} (" + ("as high as its base stands there" if h - base_z < 0.004 else f"{1e3 * (h - base_z):.0f} mm higher than its base stands there") + ")"      # noqa: E731
    low = f"; further out it is {1e3 * min(r[3] for r in rows):.0f} mm lower or more."
    if max(r[1] for r in rows) - min(r[1] for r in rows) < 0.004:
        return f" Highest under a thing that comes from the side: {z(max(r[1] for r in rows))}, out to " + " and ".join(f"{1e3 * r[2]:.0f} mm to the {r[0]}" for r in rows) + " of that point" + low
    return " Highest under a thing that comes from the side: " + "; ".join(f"from the {r[0]} {z(r[1])}, out to {1e3 * r[2]:.0f} mm from that point" for r in rows) + low


def front_line(sess, p_w, top_z, what, skip=(), parts=True, base_z=None) -> list:
    """What lies between the robot and the thing: where the bench top begins, how high it is, what reaches higher than the thing; and how
    far open the doors / sashes of what stands there are."""
    from rua.host2.manual import agent_facts
    front = front_x(sess) or 0.0
    p = at(sess, p_w)
    if p[0] <= front + 0.02 or p[0] > front + 1.5:
        return []
    R = front_profile(sess, p_w, top_z, skip, x0=front + 0.01)
    if not R:
        return []
    out = []
    for x, h, who, _n in R[:6]:
        out.append(f"from x {x:.2f} " + ("the floor" if h < 0.02 else f"{agent_facts(who)} higher than its top" if h == float("inf") else f"z {h:.3f} ({agent_facts(who)})"))
    L = [f"Between the robot and {what} (along y {p[1]:.2f}; heights of what lies there up to its top): " + ", ".join(out) + "."]
    safe(L, low_hands, sess, R)
    safe(L, way_in_line, sess, [(what, np.asarray(p_w, float) + np.array([0.0, 0.0, float(top_z) - p[2]]))], skip)
    m = re.search(r"in the way itself (\S+) ", L[-1])
    if m and m.group(1) not in (getattr(sess.inner.scene, "containers", None) or {}):             # not another vessel standing before it: that is gone round
        safe(L, other_ways, sess, p_w, base_z if base_z is not None else p[2], top_z, what, skip)
    if parts:
        for k in dict.fromkeys(str(r[2]).split("/")[0] for r in R):
            safe(L, parts_of, sess, k, k)
    return L


# ------------------------------------------------------------------------------------------------------------ the classes
def _of_step(sess, ctx):
    return (ctx or {}).get("container")


def screwed_line(sess, d) -> list:
    """HOST2_GLASS_SCREWED=1: the reflux tube screwed on its flask, as the hold rule has it (room/fitted.py); [] without the switch."""
    from rua.host2.room import fitted as FI
    return FI.said(sess.inner, d["n"])


def next_line(sess, ctx, cid) -> str | None:
    """HOST2_NEXT_PLACE_FACT=1: where the task sets the thing down next (labtask/host_side.py writes it into the pick's plan)."""
    from . import _next_place as NP

    nx = ((ctx or {}).get("plan") or {}).get("next_place") if NP.on(NP.FACT) else None
    if not nx:
        return None
    here = nx.get("station") == (getattr(sess, "step", None) or {}).get("station")
    return f"In this task {cid} is set down next at {nx['place']}" + (", where it lies (not upright)" if NP.lies(cid, nx) else ", upright") + (", at this station." if here else f", at the station {nx['station']}.")


def pick(sess, ctx, args):
    cid = _of_step(sess, ctx)
    if not cid:
        return None
    from rua.isaac.step_facts import _boat_lines, _tongs_lines
    from rua.skills import _boat as _BO
    d = item(sess, cid)
    c = d["base"] + 0.5 * (d["top"] - d["base"])
    top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
    L = [item_line(sess, cid, d, mid=True)]
    from rua.skills import _small_column as SC                                  # HOST2_SMALL_COLUMN: the plate stands on a column of 20 x 20 mm
    safe(L, SC.line, sess, SC.here(d.get("where")), d["n"])
    from rua.skills import _spill as SP
    safe(L, SP.line, sess, ctx, d["n"])
    safe(L, screwed_line, sess, d)
    safe(L, low_line, sess, cid, d)
    safe(L, next_line, sess, ctx, cid)
    safe(L, reach_line, sess, c, "its middle")
    safe(L, front_line, sess, c, at(sess, top)[2], cid, (d["n"], f"{d['n']}_cap"))
    safe(L, item_space, sess, cid, d)
    once(L, container_place, sess, d)
    safe(L, _BO.lines, sess, _boat_lines)                                       # HOST2_BOAT_FACT
    safe(L, _tongs_lines, sess)
    safe(L, furnace_hook, sess, (d.get("where") or (None,))[0])
    return L


def shape_points(sess) -> dict | None:
    """{shape: its grip point} the body's short manual serves for this kind of step (left hand, hand frame), or None: a body without them."""
    import importlib

    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.manual").points((getattr(sess, "step", None) or {}).get("verb_class"))
    except Exception:  # noqa: BLE001
        return None


def model_xyz(sess, hand) -> list:
    """A hand's xyz as the model reads it in the state (action frame): the grip point of the shape the hand has (rua/host2/hand_words.py, the points of the
    body's short manual); a body that serves none: its grasp point."""
    import importlib

    from rua.host2 import hand_words as HW
    v = sess.ad.observe(sess.bs)["hands"][hand]
    pts = shape_points(sess)
    return [float(c) for c in HW.shift(v["xyz"], v.get("quat_xyzw"), HW.offset(pts, hand, v))]


def held_line(sess, cid, d, foot="its base centre") -> str | None:
    """How a thing that is in a hand sits there (every step with something held): how that hand is turned, how the thing stands at this turn, what keeps it so,
    where its foot is from that hand's xyz, in the action frame."""
    h = hand_of(sess, d)
    if h is None:
        return None
    from rua.host2 import hand_words as HW

    g = np.asarray(model_xyz(sess, h), float)
    b = np.asarray(at(sess, d["base"]), float)
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}
    how = f"{HW.facing(v['quat_xyzw'])}" if v.get("quat_xyzw") else "as it is"
    t = float(d.get("tilt") or 0.0)
    # 12-22: 9 of the 27B's first 10 places named another direction in their first move and leaned the thing by 26 .. 91 deg; a bottle handed over with the palm
    # down was "moved with the palm right": it lay on its side in the hand, 104 mm over its place
    return (f"{cid} is held in the {h} hand and turns with it. That hand is turned now: {how}; at this turn {cid} {'is ' + d['lies'] if d.get('lies') else 'stands upright' if t < 5.0 else f'leans {t:.0f} deg'}. A move that names no "
            f"fingers, palm or angle, or these same words, keeps this turn; a turn about the vertical does not change how it leans; every other turn leans it by as much. "
            f"{foot[0].upper() + foot[1:]} is [{', '.join(f'{float(c):+.3f}' for c in b - g)}] from that hand's xyz {r3(g)} now.")


def clear_turn(sess, d, h, goal_w, told=None, turns=None):
    """HOST2_PLACE_TURN=1: (turn about the upright axis in deg, None) at which hand_at names the point: 0 as the hand is turned, else the nearest turn that move()'s own
    check finds clear, with a way to it; (None, (what stops it, [turns whose pose is clear but to which no way was found])) when there is none.  _clear_turn.py; nothing moves.  Setting off, or a body that cannot be asked: (0, None).
    Why: at the balance's pan the point was named with the fingers forward, there the wrist is 85 to 125 mm inside the balance (training of 12-22/23: 1 of 83 crucibles placed)."""
    import os

    if (os.environ.get("HOST2_PLACE_TURN") or "0") in ("0", "") or getattr(sess.ad, "would", None) is None:
        return 0, None
    from . import _clear_turn as CT

    kw = {**({} if told is None else {"told": told}), **({} if turns is None else {"turns": turns})}      # turns: these only (_next_place.quick)
    rows = CT.ask_body(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], **kw)
    if rows and not rows[-1]["free"] and turns is None and os.environ.get("HOST2_PLACE_TURN_FINE", "0") == "1":      # the windows between the asked turns (the XPR pan: right hand near -75 deg only; 14 of 68 never-clear placings)
        rows += CT.ask_body(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], **kw, turns=CT.FINE_DEG)
    if rows and not rows[-1]["free"] and turns is None and os.environ.get("HOST2_PLACE_HAND_AT", "0") == "1":      # a hand that points back (yaw 110 to 160): the turn that points it forward is 150 deg away: 12 starts of run2 + run3, 0 done
        rows += CT.ask_body(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], **kw, turns=CT.FURTHER_DEG)
    if told is not None:
        sess._as_said_rows = rows
    if not rows or rows[-1]["free"]:
        return (rows[-1]["turn"] if rows else 0), None
    sess._place_rows = rows                                               # HOST2_PLACE_AIR: what every turn met at the seat itself
    r = rows[0]
    from rua.host2 import one_word as OW                                  # HOST2_ONE_WORD: "the right wrist", "root of the right middle finger"
    part = OW.part_on_host(r.get("part") or "")
    from rua.bodies._twohand.worldcontact import said

    r = said(r)                                                           # a cabinet's wall by the cabinet's name
    why = {"goal_inside": f"the {part} would be {r.get('mm')} mm inside {r.get('thing')}" + _back(r), "in_the_way": "the hand stands clear, but no way to it was found from where it is now"
           + (f" (in the way: {r['thing']})" if r.get("thing") else "")}.get(r.get("why"), "out of the arm's reach" + (f" by {float(r['mm']):.0f} mm" if r.get("mm") else ""))
    return None, (why, [q["turn"] for q in rows[1:] if q.get("why") == "in_the_way"])


def beside_there(sess, d, h, goal_w, side) -> dict | None:
    """No turn of the hand is clear with the foot of the thing at goal_w: the same turns with it half of `side` (what the judge takes) beside it, as hand_at asks; below 30 mm of play only with HOST2_PLACE_PLAY."""
    from . import _clear_turn as CT

    goal = [float(c) for c in goal_w]
    if side >= 0.03:
        return CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, goal, own_offs(sess, d, goal, [(0.5 * side * x, 0.5 * side * y) for (x, y), _w in BESIDE]))
    return _PP.beside(sess, d["n"], h, goal, side)


def room_there(sess, d, h, goal_w, side=0.0, at=True, beside=True) -> tuple:
    """(turn, stops, beside): clear_turn's answer for the foot of the thing at goal_w and, where no turn is clear at the point itself, beside_there's (side: a number, or a function asked only then).
    hand_at's own two questions, asked by the helper before it hands a thing over (_next_place.py); at / beside False: that half is not asked."""
    turn, stops = clear_turn(sess, d, h, goal_w) if at else (0, ("", False))
    if not stops or not beside:
        return turn, stops, None
    return turn, stops, beside_there(sess, d, h, goal_w, float(side() if callable(side) else side))


def open_side(sess, t, cid, d, rest, side) -> float:
    """How far beside its point a thing may stand at the place t (m), 0 where a seat, a hole or a rack's cell takes it at that point alone."""
    from rua.isaac import clearance as CL
    from rua.skills.place.facts import seat_of

    if seat_of(sess.inner, d["n"], t) is not None:
        return 0.0
    n = []
    safe(n, hole_line, sess, cid, rest, CL.outer_radius(d["spec"]), d["h"], (d["n"], f"{d['n']}_cap"))
    from . import _play_rack as PR                                                                           # HOST2_PLAY_RACK: inside a holder's rim no more than its opening leaves
    return 0.0 if n or stands_on_nothing(sess, d, rest) else PR.play(sess, d, rest, side)


def stands_on_nothing(sess, d, foot) -> bool:
    """HOST2_BESIDE_SEAT=1: nothing is under the thing's foot there (a frame-local point; asked of the room, 30 mm down).  At a place: something further up holds it, as the
    port of an Autosorb holds its tube by the glass shoulder; let go 20 mm beside the port, as the text offered, the tube fell 325 mm (0 of 5 by hand)."""
    from rua.isaac import clearance as CL

    if os.environ.get("HOST2_BESIDE_SEAT", "0") != "1":
        return False
    try:
        o, own = [float(c) for c in sess.inner.env.scene.env_origins[int(getattr(sess.inner, "env_index", 0))]], [p for p in (CL._prim_path(sess.inner, m) for m in (d["n"], f"{d['n']}_cap")) if p]
        wide = float(CL.outer_radius(d["spec"]) or 0.0) if d.get("spec") is not None else 0.0
        rings = [0.006] + [f * wide for f in (0.5, 0.85) if f * wide > 0.008]       # the whole foot: a desiccator's plate is full of holes
        return not any(not any(b.startswith(q) or c.startswith(q) for q in own) and "robot" not in b.lower()
                       for x, y in [(0.0, 0.0)] + [(r * math.cos(k * math.pi / 4), r * math.sin(k * math.pi / 4)) for r in rings for k in range(8)]
                       for _r, b, c in CL._rays((o[0] + float(foot[0]) + x, o[1] + float(foot[1]) + y, o[2] + float(foot[2]) + 0.02), (0.0, 0.0, -1.0), 0.05))
    except Exception as exc:  # noqa: BLE001 - as before then
        print(f"[rua] stands_on_nothing: {exc!r}"[:200], flush=True)
        return False


def turned_pose(sess, d, h, v, turn, fine=False) -> tuple | None:
    """((yaw, pitch, roll), v turned) of the hand h that holds d with the thing upright and the hand turned by turn deg about the upright axis; v: the hand's point from the thing's foot now."""
    from rua.host2 import hand_words as HW
    from rua.skills._now import upright_at
    from . import _tenths as TE                              # HOST2_FIT_UPRIGHT: fine = from its ends unrounded, the angles in tenths of a degree
    at_, k = (TE.fine, 1) if fine else (at, 0)
    from . import _upright_fine as UF                        # HOST2_UPRIGHT_FINE, default 0: the ends unrounded for every thing; the angles in whole degrees as before
    (a, b), q = (None if fine else UF.ends(sess, d["base"], d["top"])) or (at_(sess, d["base"]), at_(sess, d["top"])), ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw")
    up, ax = upright_at(q, a, b, *([k] if k else [])), HW.unit([float(y) - float(x) for x, y in zip(a, b)])
    if up is None or ax is None:
        return None
    g = np.asarray(HW.mul(HW.carry(ax, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]), v), float)
    if turn:
        c, n = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        g, up = np.array([c * g[0] - n * g[1], n * g[0] + c * g[1], g[2]]), (round((up[0] + turn + 180.0) % 360.0 - 180.0, k or None), *up[1:])
    return up, g


BESIDE = (((-1, 0), "nearer to the robot than"), ((1, 0), "further from the robot than"), ((0, 1), "to the left of"), ((0, -1), "to the right of"))


OWN_M = 0.005      # a spot beside a place stays this far on its own side of the middle between it and the next place


def own_offs(sess, d, goal, offs) -> list:
    """HOST2_BESIDE_OWN=1 (0): the spots beside a place (offs: action frame) no farther than the place's own ground goes: what stands there counts at the place NEAREST to it (place_beside).
    Lab 5's reactor room, vial_2ml_1 to hood_pad:P4: the text named the hand 35 mm to the left of it, 20 mm from hood_pad:P6; it was done to the millimetre and judged MISPLACED (k 22).
    Farther than half the way to a neighbour less OWN_M: drawn in to that; under 10 mm: left out."""
    if os.environ.get("HOST2_BESIDE_OWN", "0") != "1":
        return offs
    try:
        g = np.asarray(at(sess, [float(c) for c in goal]), float)
        rest = [np.asarray(at(sess, [float(q) for q in c.rest_w]), float) - g for c in sess.inner._candidate_targets(d["n"])]
        rest = [r[:2] for r in rest if abs(r[2]) <= 0.025 and math.hypot(*r[:2]) > 0.003]
        out = []
        for o in offs:
            far = math.hypot(*o[:2])
            u = np.asarray(o[:2], float) / far
            to = min([far] + [float(r @ r) / (2.0 * float(u @ r)) - OWN_M for r in rest if float(u @ r) > 1e-6])
            if to >= 0.010:
                out.append(o if to == far else (round(float(u[0]) * to, 4), round(float(u[1]) * to, 4)))
        return out
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] own_offs: the places beside it were not asked: {exc!r}"[:200], flush=True)
        return offs


def _off_mm(b, side) -> float:
    """How far (mm) beside the point the sentence says the spot is: the true distance once own_offs may have drawn it in."""
    return 1e3 * math.hypot(*b["off"][:2]) if os.environ.get("HOST2_BESIDE_OWN", "0") == "1" and not b.get("play") else _PP.apart(b, side)


def _drawn_in(sess, d, goal, side) -> str:
    """", to the left 22 mm: farther there it is nearer to another place": the sides that were asked less far than half the play (own_offs)."""
    full = [((0.5 * side * x, 0.5 * side * y), w) for (x, y), w in BESIDE]
    if os.environ.get("HOST2_BESIDE_OWN", "0") != "1":
        return ""
    got = [(w, next((math.hypot(*o) for o in own_offs(sess, d, goal, [f])), 0.0)) for f, w in full]
    less = [f"{w.removesuffix(' than').removesuffix(' of')} {1e3 * m:.0f} mm" for w, m in got if m < 0.5 * side - 1e-6]
    return (" (" + ", ".join(less) + ": farther there it is nearer to another place)") if less else ""


def hand_at(sess, d, goal_w, side=0.0) -> str | None:
    """Where the foot of a held thing belongs, as the xyz of the hand that holds it (turned as now): the same place in the numbers a move takes.  side: how far beside it the judge accepts
    (a number, or a function that is asked only when it is needed; 0: not given); where no turn is clear at the point itself the hand is asked for half as far beside it too (_clear_turn.beside), and the sentence says which spot the pose belongs to."""
    h = hand_of(sess, d)
    if h is None:
        return None
    v = np.asarray(model_xyz(sess, h), float) - np.asarray(at(sess, d["base"]), float)
    from . import _tenths as TE                                                                              # HOST2_TENTHS: a place that leaves it less than 3 mm of play
    fine = TE.tight(sess, d, goal_w)
    if fine:
        v = np.asarray(model_xyz(sess, h), float) - np.asarray(TE.fine(sess, d["base"]), float)
    there_at, xyz_of = (TE.fine if fine else at), (TE.told if fine else r3)
    from . import _fit_square as FQ                                                                         # HOST2_FIT_SQUARE, default 0: a hole that is not round, a thing that is not either
    if FQ.on() and (sq := FQ.told(sess, d, h, v, goal_w, there_at, xyz_of)):
        return sq
    try:
        from . import _as_said as AS                                                                         # HOST2_POSE_AS_SAID: a pose is named when the numbers printed have a way too
        told = None if fine else AS.asker(sess, d, h, v, goal_w)
        turn, stops = clear_turn(sess, d, h, goal_w) if told is None else clear_turn(sess, d, h, goal_w, told)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        turn, stops, told = 0, None, None
        print(f"[rua] hand_at: the turns at the place were not asked: {exc!r}"[:300], flush=True)
    look = False
    if stops and told is not None and (near := AS.passed_over(sess._as_said_rows)) is not None:                # an exact pose had a way, its printed numbers none: the play first, else that pose as before
        side = float(side() if callable(side) else side)
        look = _PP.beside(sess, d["n"], h, [float(c) for c in goal_w], side, told) if side < 0.03 else None
        if not (look and look["free"]):
            turn, stops = near, None
    if stops is None and turn is not None:
        from . import _loose_too as LT                                        # HOST2_LOOSE_TOO, default 0: the hand there against what stands loose too (a rack)
        if LT.on():
            turn, over = LT.told(sess, d, h, v, goal_w, turn, there_at, xyz_of)
            if over:
                return over
    if stops:
        from . import _clear_turn as CT

        why, clear, side = *stops, float(side() if callable(side) else side)
        b = CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], own_offs(sess, d, goal_w, [(0.5 * side * x, 0.5 * side * y) for (x, y), _w in BESIDE])) if side >= 0.03 else (look if look is not False else _PP.beside(sess, d["n"], h, [float(c) for c in goal_w], side))      # below 30 mm of play: only with HOST2_PLACE_PLAY
        if b and os.environ.get("HOST2_BESIDE_SEAT", "0") == "1":                  # the same of that spot: over the edge of a shelf, off a holder's top (off: action frame; the room is asked in its own)
            g = np.asarray([float(c) for c in goal_w])
            turn_w = np.array([np.asarray(at(sess, g + e), float) - np.asarray(at(sess, g), float) for e in np.eye(3)])
            if stands_on_nothing(sess, d, g + turn_w @ np.array([b["off"][0], b["off"][1], 0.0])):
                b, side = None, 0.0
        if _FN.on() and not (b and b["free"]) and (seat := _FN.own_seat(sess, d, h, v, goal_w, there_at, xyz_of)):      # HOST2_FALSE_NO: only the held thing itself meets something there, what it stands in
            return seat
        from . import _place_air as PA                                      # HOST2_PLACE_AIR=1, default 0: a few mm over the seat a turn is clear where at the seat itself, and beside it, none is
        air = PA.said(sess, d, h, v, goal_w, why, there_at, xyz_of) if PA.on() and not (b and b["free"]) else None
        if air:
            return air
        if b:
            pose, spot = turned_pose(sess, d, h, v, b["turn"]), np.asarray(at(sess, goal_w), float) + np.array([*b["off"], 0.0][:3])
            if pose is not None:
                (yaw, pitch, roll), g = pose
                _turn_told(sess, h, pose[0], [*b["off"], 0.0][:3])
                word = _PP.where(b) if b.get("play") else next(w for (x, y), w in BESIDE if (x > 0) == (b["off"][0] > 0) and (x < 0) == (b["off"][0] < 0) and (y > 0) == (b["off"][1] > 0))
                return (f"It stands upright with the {h} hand at yaw_deg {yaw}, pitch_deg {pitch}, roll_deg {roll}; turned so, its base centre is {_off_mm(b, side):.0f} mm {word} that point, at {r3(spot)}, "
                        f"when that hand's xyz is {r3(g + spot)}" + ("" if b["free"] else "; the hand stands clear there, but no way to it was found from where it is now") + ".")
        # over the point: a cuvette goes into the photometer's cell from 20 mm above it, there no turn is clear at the point itself (6 of 10 done in the training, all let go from there)
        a, over = CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], [(0.0, 0.0, u) for u in CT.ABOVE_M], (0,)), ""
        if os.environ.get("HOST2_ABOVE_TURNS", "0") == "1" and not (a and a["free"]):         # the same heights for the turns the line lists, not only for the hand as it is held
            b = CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], [(0.0, 0.0, u) for u in CT.ABOVE_M], CT.TURNS_DEG[1:])
            a = b if b and (b["free"] or not a) else a
        pose = turned_pose(sess, d, h, v, a["turn"]) if a else None
        if pose is not None:
            leans = float(d.get("tilt") or 0.0) >= STANDS_DEG or a["turn"] != 0
            g = (pose[1] if leans else v) + np.asarray(at(sess, goal_w), float) + np.array(a["off"], float)
            over = (f" With its base centre {1e3 * a['off'][2]:.0f} mm above that point the hand stands clear " + (f"at yaw_deg {pose[0][0]}, pitch_deg {pose[0][1]}, roll_deg {pose[0][2]}" if leans else "as it is turned now")
                    + f": that hand's xyz is then {r3(g)}" + ("" if a["free"] else " (no way to it was found from where it is now)") + _rim_beside(sess, d, goal_w, 1e3 * a["off"][2]) + ".")
            from . import _above_not_place as AN                                   # (HOST2_ABOVE_NOT_PLACE, default 0: the words as before)

            _turn_stopped(sess, h, v, goal_w, why, AN.words(f"{1e3 * a['off'][2]:.0f}", h, '[' + ', '.join(f'{float(c):.3f}' for c in g) + ']',
                                                            f"yaw_deg {pose[0][0]}, pitch_deg {pose[0][1]}, roll_deg {pose[0][2]}" if leans else "turned as now", _no_way(a)), a["off"][2])
        # the turn at which it does stand clear, in the numbers a move takes (its angles were computed and not said: "by -30, -60 deg: it stands clear")
        there = turned_pose(sess, d, h, v, clear[0]) if clear and os.environ.get("HOST2_PLACE_HAND_AT", "0") == "1" else None
        there = there and f"yaw_deg {there[0][0]}, pitch_deg {there[0][1]}, roll_deg {there[0][2]} and its xyz {r3(there[1] + np.asarray(at(sess, goal_w), float))}"
        if pose is None:
            _turn_stopped(sess, h, v, goal_w, why, f"; {'that hand' if CR.on() else 'it'} stands clear there with {there}, but no way to that was found from where it is now" if there else "")
        say = lambda tt: ", ".join(str(t) for t in tt)                                                    # noqa: E731
        no = [t for t in CT.TURNS_DEG[1:] + (CT.FINE_DEG if os.environ.get("HOST2_PLACE_TURN_FINE", "0") == "1" else ()) + (CT.FURTHER_DEG if os.environ.get("HOST2_PLACE_HAND_AT", "0") == "1" else ()) if t not in clear]
        return (f"Its base centre at exactly that point, upright in the {h} hand as it is held now: {why}. That hand turned about the upright axis (from where the robot stands, that exact point only)"
                + (f" by {say(clear)} deg: it stands clear, but no way to it was found from where it is now" + (f" (by {clear[0]} deg: {there})" if there else "") if clear else "") + (";" if clear and no else "")
                + (f" by {say(no)} deg: not clear either" if no else "") + (f"; nor {500.0 * side:.0f} mm to any side of it" + _drawn_in(sess, d, goal_w, side) if side >= 0.03 and hasattr(sess.ad, "stands_clear") else "") + "." + over)
    from . import _fit_upright as FU                                                                       # HOST2_FIT_UPRIGHT: a hole that lets it lean less than that
    askew = FU.too_much(sess, d, goal_w)
    if turn or askew or float(d.get("tilt") or 0.0) >= STANDS_DEG:
        # 12-22: a vial handed over leaning 15 deg: "with that hand turned as now it is there when ..." led to setting it down leaning, let go it fell (lab 5 k 138).  The
        # same numbers for the turn at which it stands upright, the one the target line names
        pose = turned_pose(sess, d, h, v, turn, fine=askew is not None or FU.limit(sess, d, goal_w) is not None)
        if pose is None:
            return None
        up, g = pose[0], pose[1] + np.asarray(there_at(sess, goal_w), float)
        _turn_told(sess, h, up)
        return (f"It stands upright with the {h} hand at yaw_deg {up[0]}, pitch_deg {up[1]}, roll_deg {up[2]}; turned so, its base centre is there when that hand's xyz is {xyz_of(g)}."
                + (FU.words(d["n"] if not d.get("cid") else d["cid"], askew) if askew else ""))
    g = v + np.asarray(there_at(sess, goal_w), float)
    return f"With the {h} hand turned as now it is there when that hand's xyz is {xyz_of(g)}."


def _no_way(a) -> str:
    """HOST2_SAY_ALL: the [target] line names this place of the hand too, without what the facts add in brackets"""
    from . import _say_all as SA
    return SA.NO_WAY if SA.on() and not a["free"] else ""


def _turn_stopped(sess, h, v, goal_w, why, more="", up_m=None) -> None:
    """HOST2_PLACE_HAND_AT: held as it is now the hand would be inside something at the place, or it is out of reach: the [target] line says that and offers no xyz of the hand (run3: 4 of
    24 such places done, 155 of 193 others; the hand was sent there all the same and opened).  Not when only the way there was not found: then the hand's place is right."""
    if isinstance(getattr(sess, "ctx", None), dict) and not why.startswith("the hand stands clear"):
        sess.ctx["place_turn"] = {"hand": h, "stop": why + more, "goal": [float(c) for c in at(sess, goal_w)], "from_hand": [-float(c) for c in v]}
        if up_m is not None:                                                     # (HOST2_SET_DOWN, rua/host2/let_fall.py): how far over the point the same line says the hand stands clear
            sess.ctx["place_turn"]["up_m"] = float(up_m)
        if os.environ.get("HOST2_STOP_TURN", "0") == "1":                       # said of the hand as it is turned now (_now.py)
            try:
                sess.ctx["place_turn"]["q"] = [float(c) for c in sess.ad.observe(sess.bs)["hands"][h]["quat_xyzw"]]
            except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening: without it the line stays as before
                print(f"[rua] _turn_stopped: the hand's turn was not read: {exc!r}"[:300], flush=True)


def _turn_told(sess, h, ypr, off=(0.0, 0.0, 0.0)) -> None:
    """HOST2_PLACE_HAND_AT: the turn of the hand (and how far beside the point) that the start facts name: the [target] line names the same one (rua/skills/_now.py _place_hand_at),
    not "turned as now", at which the hand does not stand clear there."""
    if isinstance(getattr(sess, "ctx", None), dict):
        sess.ctx["place_turn"] = {"hand": h, "ypr": [float(a) for a in ypr], "off": [float(c) for c in off]}


def place_beside(sess, t, d, tol_m) -> str | None:
    """a place so near another one that the tolerance said is not all this place's (fridge_4c:S2-01 and S2-06 lie 15 mm apart, both within 50 mm): where a thing
    stands is the place NEAREST to it (executor.where), so 20 mm off on that side it stands at the other one."""
    rest, near = np.asarray([float(c) for c in t.rest_w], float), None
    for c in sess.inner._candidate_targets(d["n"]):
        if c.key == t.key or abs(float(c.rest_w[2]) - rest[2]) > 0.025:
            continue
        m = math.hypot(float(c.rest_w[0]) - rest[0], float(c.rest_w[1]) - rest[1])
        if 0.003 < m < 2.0 * tol_m and (near is None or m < near[0]):
            near = (m, c)
    if near is None:
        return None
    p = at(sess, [float(q) for q in near[1].rest_w])
    return f"Another place, {near[1].key}, is {1e3 * near[0]:.0f} mm from it, at x {p[0]:.3f}, y {p[1]:.3f}: a thing counts as standing at the one of the two its base centre is nearer to."


def place(sess, ctx, args):
    cid = _of_step(sess, ctx)
    if not cid:
        return None
    from matterix_tasks.chemlab_embodied import crosswalk as X  # noqa: F401  (the scene's catalogue has to be importable)
    from rua.isaac import clearance as CL
    from rua.isaac.step_facts import _boat_lines, _tongs_lines
    from rua.skills import _boat as _BO
    from rua.skills.place.facts import lies_at, lying_clause, place_tolerance

    to = (ctx.get("plan") or {}).get("to")
    d = item(sess, cid)
    from rua.skills import _place_loose as _PLO                                 # (HOST2_PLACE_LOOSE=1 only): it is in no hand: a pick's lines on it where it is now
    loose_ = _PLO.of(sess, d)
    L = [item_line(sess, cid, d, **({"mid": True} if loose_ else {}))]
    safe(L, screwed_line, sess, d)
    safe(L, held_line, sess, cid, d)
    L += _PLO.lines(sess, cid, d) if loose_ else []                             # (the next line is in them)
    from rua.skills import _clear_turn as _CT                                   # (HOST2_LOOSE_TURN=1 only): it stands in no hand: how a hand stands clear at it, as at a pick
    safe(L, lambda: low_turned(sess, cid, d) if not loose_ and _CT.loose(sess) else None)
    from rua.skills import _spill as SP
    safe(L, SP.line, sess, ctx, d["n"])
    t = sess.inner.scene.target(dict(to or {}), cid) if to else None
    if t is None:
        return L + [f"The target {to} has no rest point in this scene."]
    rest = np.asarray([float(c) for c in t.rest_w], float)
    rot, lies = getattr(t, "item_rot_w", None) is not None, lies_at(t)          # (a place can have an orientation of its own and be upright: tube racks)
    tol = place_tolerance(t.kind, float(d["spec"].get("radius_m") or 0.03), rot, (getattr(t, "grasp", None) or {}).get("seat_tol_m"))
    tg = getattr(getattr(sess, "tongs", None), "TX", None)                      # a furnace slot is checked finer (tongs_rua: 8 mm, 4 mm, 6 deg), and the line said 40, 25, 15
    side, up, lean = tg.PLACE_TOL if tg is not None else (tol, 0.025, 15.0)
    from rua.host2 import true_seat as _TS                                      # (HOST2_TRUE_SEATS=1 only): a seat's own numbers, the judge's
    side, up, lean = _TS.tighten(sess.inner, d["n"], t, side, up, lean, to, tg)
    clip = bool(_stage_clip_lines(cid, to))
    port = _PL.on() and lies and tg is None and bool(port_line(sess, t, cid, d, rest))          # HOST2_PLAIN_FACTS: a port decides by its own numbers, the next line
    s = (f"The place {t.key}: {cid}'s base centre belongs at {at(sess, rest)}, " + (f"within {1e3 * side:.0f} mm sideways and {1e3 * up:.0f} mm in height, " if not clip and not port else "")      # (the stage's clip has its own rule, the next line)
         + ("in the orientation it rests with there (it does not stand upright); how near it has to be stands in the next line" if port else f"in the orientation it rests with there (within {lean:.0f} deg; it does not stand upright)" if lies else "as the stage's clip takes it (its rule below)" if clip and os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else f"tilted less than {lean:.0f} deg"))
    try:
        from matterix_tasks.chemlab_embodied import rest_pose as RP
        if not rot and lying_clause(RP, t.kind, sess.inner.scene.assets.get(d["n"])):
            s += " (or lying within 15 deg of one of its stable lying poses)"
    except Exception:  # noqa: BLE001
        pass
    L.append(s + ".")
    from rua.skills import _small_column as SC                                  # (HOST2_SMALL_COLUMN)
    safe(L, SC.line, sess, t.key, d["n"], True)
    if tg is not None:                                                          # (HOST2_FURNACE_PLACE_MM above 8 only): the chamber rule that goes with the muffle furnace's wider number
        from rua.host2 import furnace_place as _FP

        safe(L, lambda: _FP.lines(sess, cid))
    safe(L, _stage_clip_lines, cid, to)                                         # (HOST2_XRD_STAGE=1 only): the MiniFlex stage's clip, in the judge's own words
    safe(L, lambda: None if tg is not None else _TS.words(sess.inner, d["n"], t, cid, to))
    safe(L, seat_line, sess, t, cid, d, rest)
    safe(L, port_line, sess, t, cid, d, rest)                                   # a Luer port's own, finer test and its seat point
    from rua.skills import _cell_port as _CP                                    # (HOST2_AUTOSORB_PORT_FIT=1 only): the analyser's port takes a cell by its top, in the holder's own numbers
    safe(L, _CP.line, sess, t, cid, d, rest, at)
    from rua.skills import _hang_reach as _HR                                   # (HOST2_HANG_REACH=1 only): the Ignite's tube clips, in the holder's own numbers
    safe(L, _HR.line, sess, t, cid, d, rest, at)
    safe(L, place_beside, sess, t, d, side)
    if lies:
        safe(L, rest_way, sess, t, cid)
    elif clip and (here := safe([], _ST.at_stage, sess, d, rest)):            # HOST2_STAGE_TURN: the X-ray stage's channel takes the plate lengthwise only: that turn, not steps from the hand's own
        L += here
    else:
        beside_ = lambda t=t, side=side: 0.0 if (tg is not None and not _PP.furnace_on()) or _stage_clip_lines(cid, to) else open_side(sess, t, cid, d, rest, side)      # noqa: E731
        from . import _named_turn as _NTU                                      # HOST2_NAMED_TURN: the [target] line may ask the same later
        _NTU.keep_side(sess, beside_)
        safe(L, hand_at, sess, d, rest, beside_)      # the stage's clip takes the plate at its point alone (3 mm): 20 mm beside it was named, 3 of 3 MISPLACED
    if "clamp" in str((to or {}).get("place", "")):
        from rua.host2 import clamp_reach as _CR                               # (HOST2_CLAMP_TRUE=1 only): from where its jaws close
        n0 = len(L)
        safe(L, lambda: _CR.line(sess.inner, d["n"], t, cid))
        if len(L) == n0:
            L.append("This place is a clamp: a container the clamp holds is at the clamp's place by the clamp's own record.")
    safe(L, standing_there, sess, to, t, cid)
    mid = rest + np.array([0.0, 0.0, 0.5 * d["h"]])
    r = CL.outer_radius(d["spec"])
    from rua.skills import _lies_there as _LT                                   # HOST2_LIES_THERE: a syringe in its port: its own middle and top, not an upright one's
    from rua.skills.place.facts import rest_axis
    lt = _LT.of(rest_axis(t), rest, d["h"], r) if lies else None
    mid, high, round_ = lt or (mid, d["h"], True)
    safe(L, reach_line, sess, mid, f"the middle of {cid} {'lying' if lt else 'standing'} there")
    safe(L, front_line, sess, rest, at(sess, rest)[2] + high, "the place", (d["n"], f"{d['n']}_cap"))
    if not lies:
        n0 = len(L)
        safe(L, hole_line, sess, cid, rest, r, d["h"], (d["n"], f"{d['n']}_cap"))
        if len(L) == n0:
            safe(L, rack_line, sess, d, rest, r, (d["n"], f"{d['n']}_cap"))
        else:
            safe(L, _rack_over_hole, sess, d, rest, r, (d["n"], f"{d['n']}_cap"))
    if round_:
        safe(L, space, sess, f"{cid} standing there", rest + np.array([0.0, 0.0, d["h"]]), np.array([0.0, 0.0, 1.0]), r, rest + np.array([0.0, 0.0, 0.5 * d["h"]]), (d["n"], f"{d['n']}_cap"), 500.0 * d["h"])
    key = (to or {}).get("instrument") or (to or {}).get("place")
    if key:
        once(L, parts_of, sess, scene_key(key), key)
    safe(L, _BO.lines, sess, _boat_lines)                                       # HOST2_BOAT_FACT
    safe(L, furnace_slot, sess, cid)
    safe(L, furnace_hook, sess, to)
    return L


def furnace_hook(sess, loc) -> list:
    """the tube furnace's hook (rua/host2/furnace_hook.py) in a step at a slot of that furnace: what it is and where it lies now.  [] without one."""
    from rua.host2 import furnace_hook as FH
    from rua.isaac import observe as OB

    iid = loc.get("instrument") if isinstance(loc, dict) else None
    if not iid or not FH.STATE.get("report"):
        return []
    o = np.asarray(OB.env_origin(sess.inner), float)
    return FH.facts(lambda p: [round(float(c), 3) for c in at(sess, np.asarray(p, float) - o)], iid)


def furnace_slot(sess, cid) -> str | None:
    """A furnace's slot the lab's own arm serves with tongs (sess.tongs, rua/isaac/tongs_rua.py): what the judge asks there beyond the place itself.  12-22: the tongs' own lines
    stood here, thirteen of them: that the hand does not fit the opening (it does, the furnace was filled by hand, judged OK), a hand-over point and hand turns in the coordinates of the
    building, points no locate() knows, and the real tolerance last, after a wrong one.  In the exam one try gave the straight way up for the tongs, one drove the hand to that point and
    turned the crucible over."""
    t = getattr(sess, "tongs", None)
    if t is None:
        return None
    st = t.tongs_state() or {}
    where = "in the hand" if st.get("tongs_held") else "there now" if st.get("tongs_docked") else "not there now"
    return (f"At the end {cid} is in no hand and the furnace's tongs ({t.tg}) lie on their rack, where the check looks for them: they are {where}. "
            f"With what it is set down does not count: tongs or bare hand.")


def hole_line(sess, cid, rest, r, h, skip) -> str | None:
    """A place that is a hole (a vial's nest in a block, a tray's bore): how far its wall stands from the item's and how deep it is."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    up, gaps, top = np.array([0.0, 0.0, 1.0]), None, None
    for mm in (5, 10, 15, 20, 30, 40, 60, 80):
        if mm > 1e3 * h:
            break
        m = CL.measure(sess.inner, OB.T_world_base(sess.inner), rest + up * h, up, r, rest + up * 1e-3 * mm, skip_names=skip)
        near = [x[0] for _n, x in m["side"] if x is not None and x[0] <= 25.0]
        if len(near) < 6:
            break
        gaps, top = (near if gaps is None else gaps), mm
    if gaps is None:
        return None
    from . import _fit_square as FQ                                      # (HOST2_FIT_SQUARE, default 0)

    if fits := FQ.hole_words(sess, cid, rest):
        return (f"The place is a hole: {fits}; it is at least {top} mm deep (to z {at(sess, rest + up * 1e-3 * top)[2]:.3f})." + _rim_words(sess, cid, rest, r, h, skip))
    return (f"The place is a hole: just above its floor the wall stands {' to '.join(dict.fromkeys(f'{g:.0f}' for g in (min(gaps), max(gaps))))} mm from {cid}'s all round; it is at least {top} mm deep "
            f"(to z {at(sess, rest + up * 1e-3 * top)[2]:.3f})." + _rim_words(sess, cid, rest, r, h, skip))


def _rim_words(sess, cid, rest, r, h, skip) -> str:
    """HOST2_HOLE_RIM=1: where the hole's rim is (_hole_rim)."""
    from . import _hole_rim as HR

    if not HR.on():
        return ""
    try:
        return HR.words(HR.of(sess, rest, r, h, skip), lambda mm: at(sess, rest + np.array([0.0, 0.0, 1e-3 * mm]))[2])
    except Exception as exc:  # noqa: BLE001 - the line stands without it
        print(f"[rua] hole_rim: {exc!r}"[:300], flush=True)
        return ""


def _rim_beside(sess, d, goal_w, up_mm) -> str:
    """HOST2_HOLE_RIM=1: the thing's foot against the rim of the hole at goal_w, up_mm over its place."""
    from . import _hole_rim as HR

    if not HR.on():
        return ""
    try:
        from rua.isaac import clearance as CL

        return HR.beside_rim(HR.of(sess, goal_w, CL.outer_radius(d["spec"]), d["h"], (d["n"], f"{d['n']}_cap")), up_mm)
    except Exception as exc:  # noqa: BLE001
        print(f"[rua] hole_rim: {exc!r}"[:300], flush=True)
        return ""


def _rack_over_hole(sess, d, rest, r, skip) -> str | None:
    """HOST2_HOLE_RIM=1: hole_line has named the hole the place itself is; a holder that reaches higher up round it (the NMR rack's upper deck over its wells) by rack_line, as where there is no such hole."""
    from . import _hole_rim as HR

    if not HR.on():
        return None
    rest = np.asarray([float(c) for c in rest])
    rim, top = HR.of(sess, rest, r, d["h"], skip), holder_top(sess, rest, rest + np.array([0.0, 0.0, d["h"]]), r, skip)
    if rim is None or top is None or 1e3 * (top["z"] - at(sess, rest)[2]) <= rim + HR.OVER_MM:
        return None
    return rack_line(sess, d, rest, r, skip)


def seat_line(sess, t, cid, d, rest) -> str | None:
    """A place that is an instrument's own seat (place/facts.py seat_of): from how near it takes hold of the item, and how far there is nothing under it."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.skills.place.facts import seat_of

    if getattr(sess, "tongs", None) is not None:                                # a furnace slot: its own finer numbers stand in the place's line
        return None
    q = seat_of(sess.inner, d["n"], t)
    if q is None:
        return None
    s = (f"What holds {cid} there is the instrument: once the hand lets go it takes hold of a thing within {1e3 * q['across']:.0f} mm sideways, {1e3 * q['along']:.0f} mm in height and "
         f"{q['deg']:.0f} deg of {'that' if q['off'] < 0.002 else 'its own point, base centre at %s' % at(sess, q['at'])}, and of nothing further off")
    sk, o = CL._skip(sess.inner, (d["n"], f"{d['n']}_cap")) + robot_root(sess), np.asarray(OB.env_origin(sess.inner), float)
    r, far = float(d["spec"].get("radius_m") or 0.01), []
    for dx, dy in ((0.0, 0.0), (0.7, 0.0), (-0.7, 0.0), (0.0, 0.7), (0.0, -0.7)):
        w = rest + o + np.array([dx * r, dy * r, 0.002])
        hs = [h for h, b, c in CL._rays(w, np.array([0.0, 0.0, -1.0]), 0.6) if CL.first_other([(h, b, c)], sk) is not None]
        far.append(min(hs) if hs else 0.6)
    if min(far) > 0.015:
        s += f"; under it there is nothing for {1e3 * min(far):.0f} mm" if min(far) < 0.6 else "; under it there is nothing for more than 600 mm"
    return s + "."


def port_line(sess, t, cid, d, rest) -> str | None:
    """a port that takes the item along its own axis (a syringe's tip in a Luer cone) counts it as there by its own, finer test (the build's mount
    test hang_judge._mount_offsets, which rua/host2/room/bores.py puts in the place of where()'s 40 mm): the place line said 40 mm, 25 mm, 15 deg, and its point is
    where the tip enters the cone, not where it is seated (lab 2: 6.8 mm apart; a syringe let go at the stated point fell).  None: not such a port."""
    from matterix_tasks.chemlab_embodied import hang_judge as HJ, skills_mount as MNT
    from rua.isaac import observe as OB

    if getattr(t, "item_rot_w", None) is None or not HJ.MOUNT_AXIS:
        return None
    mi = MNT.mount_info(sess.inner.scene, t, d["n"])
    if mi is None:
        return None
    up = np.asarray([float(c) for c in mi["up"]], float)
    ax = np.asarray(OB.qmat([float(c) for c in t.item_rot_w]), float)[:, 2]
    short = float((rest + ax * float(mi["mouth_h"]) - np.asarray([float(c) for c in mi["seat"]], float)) @ up)       # the stated point against the seat, along the port
    tol_along, tol_across = MNT._seat_tols(mi)
    return (f"It counts as placed there only when its tip is seated in the port ({mi['data'].get('joint')}): its base centre at {at(sess, rest - short * up)}"
            + (f", {abs(1e3 * short):.1f} mm {'further' if short < 0 else 'back'} along {way(sess, up)} than the point above" if abs(short) > 5e-4 else "")
            + f"; no more than {1e3 * tol_across:.1f} mm beside the port's axis, {1e3 * tol_along:.1f} mm short of that point or {1e3 * HJ.ALONG_UP_M:.0f} mm past it, its axis within "
            f"{HJ.TILT_DEG:.0f} deg of the port's. Seated, the port holds it (a friction fit) and goes on holding when the hand lets go; a later grip takes it out again. "
            "Let go anywhere else it is not in the port.")


def rest_way(sess, t, cid) -> str:
    from rua.isaac import observe as OB
    R = OB.qmat([float(c) for c in t.item_rot_w])
    return f"There its axis (base to top) points along {way(sess, np.asarray(R, float)[:, 2])}."


def standing_there(sess, to, t, cid) -> str | None:
    from rua.isaac.truth import occupants
    occ = occupants(sess.inner, dict(to or {}), skip=cid)
    return f"Standing at {t.key} now: " + (", ".join(occ) if occ else "nothing") + "."


CAP_START_AT = os.environ.get("HOST2_CAP_START_AT", "0") == "1"
AT_START_M = 0.004                                              # nearer than this to its thread start a cap is not said to have a way to go


def start_at_line(sess, d, cfg) -> str | None:
    """HOST2_CAP_START_AT=1, default 0: a recap that begins with its cap in a hand: the xyz of that hand with the cap on the thread start, as the target line says it after every turn
    (HOST2_CAP_HAND_AT, _now.py cap_hand_at).  The first message had no such line: 17 of 18 first moves of run3 took the rim's place for the hand's, 34 mm (median) too low."""
    from rua.skills import _now as NW
    from rua.skills.recap.reward import seat

    c, h = d["cap"], holder(sess, f"{d['n']}_cap")
    if h is None or c["on"]:
        return None
    s, _pr = seat(sess.inner, d["n"])
    from rua.skills import _cap_over as CO
    r = CO.hand_at(sess, h, d["n"], c, d["axis"], s, cfg)                         # (HOST2_CAP_OVER=1)
    if r and "none" in r:
        return "The cap is not on the thread now" + CO.none_words(r, h) + "."
    at_, ypr = (r["xyz"], r["ypr"]) if r else NW.cap_hand_at(sess, h, c, d["axis"], s, cfg) or (None, None)
    if at_ is None:
        return None
    way_ = [float(a) - float(b) for a, b in zip(at_, model_xyz(sess, h))]
    if ypr is None and math.hypot(*way_) <= AT_START_M:
        return None
    return (f"The cap is not on the thread now: it stands on the thread start{', upright,' if ypr else ''} once the {h} hand is at {r3(at_)}, {f'ypr {ypr}' if ypr else 'turned as now'}, "
            f"which is [{', '.join(f'{x + 0.0:+.3f}' for x in way_)}] from where that hand is.")


def cap(sess, ctx, cls):
    """uncap / recap: the container, the cap, the thread as the lab counts it, what is around."""
    cid = _of_step(sess, ctx)
    if not cid:
        return None
    from rua.isaac import observe as OB
    d = item(sess, cid)
    L = [item_line(sess, cid, d)]
    c = d["cap"]
    if c is None:
        return L + [cap_line(sess, cid, d)]
    L.append(cap_line(sess, cid, d) + ("" if c["on"] else _cap_where(sess, d)))
    if not c["on"]:
        from rua.skills import _cap_over as CO
        safe(L, held_line, sess, "The cap", dict(n=f"{d['n']}_cap", base=c["lo"], lies=CO.lies(way(sess, c["axis"], 3)) if CO.up_said() else "", tilt=math.degrees(math.acos(max(-1.0, min(1.0, float(c["axis"][2])))))), "the centre of its open end")
    safe(L, held_line, sess, cid, d)
    if (ctx or {}).get("stood"):                             # HOST2_CAP_PAIR: the step begins with it in a hand: where the read-out asks it to stand again
        L.append(f"{cid} stood {at_place(ctx['stood']['where'])} before it was taken up, the centre of its base at {at(sess, ctx['stood']['base'])}: 'where it stood' means this place.")
    pr = sess.inner.P(f"{d['n']}/ScrewCap")
    cfg = getattr(pr, "cfg", None)
    if cfg is not None:
        if cls == "recap" and CAP_START_AT:
            safe(L, start_at_line, sess, d, cfg)
        safe(L, thread_lines, sess, d, pr, cfg, cls)
    goal = c["c"]
    if cls == "recap" and cfg is not None:
        q = sess.inner.pose(d["n"])[1]
        goal = d["p"] + OB.qmat([float(x) for x in q]) @ np.asarray([float(x) for x in cfg.seat_pos]) + d["axis"] * (0.5 * c["h"])
        if not c["on"] and not holder(sess, f"{d['n']}_cap"):                       # the loose cap is what a hand goes to first
            own = (f"{d['n']}_cap",)
            safe(L, reach_line, sess, c["c"], "the loose cap", True, grip_kinds(sess, d))
            from rua.skills import _cap_upper as CU                         # HOST2_CAP_UPPER_END: open side up, its own top lies underneath
            end, up_ = CU.ends(c)
            safe(L, front_line, sess, c["c"], float(at(sess, end)[2]), "the loose cap", own, False)
            safe(L, space, sess, "the loose cap", end, up_, c["r"], c["c"], own, None)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(c["axis"][2]))))))
            at_height(L, sess, d, "the loose cap") or safe(L, low_line, sess, "The loose cap", dict(n=f"{d['n']}_cap", base=c["lo"] if c["lo"][2] <= c["hi"][2] else c["hi"], top=c["hi"] if c["lo"][2] <= c["hi"][2] else c["lo"],
                                                          r=c["r"], cap=None, held=False, tilt=tilt if tilt >= 15.0 else 0.0))
            safe(L, _cap_room, sess, d)
    safe(L, reach_line, sess, goal, "the cap" if cls == "uncap" else "the cap's place on the mouth", True, grip_kinds(sess, d) if cls == "uncap" else None)
    if cls == "recap" and not c["on"]:
        from rua.skills import _seat_levels as SV           # HOST2_SEAT_HEIGHTS=1, default 0: the heights of the cap's own line, for the cap once it is on the mouth, and how much of its side lies between the digits
        safe(L, SV.line, sess, d)
        from rua.skills import _mouth_room as MO            # HOST2_MOUTH_ROOM=1, default 0: in which turns a hand has room at the cap's place on the mouth, as the container stands now
        safe(L, MO.line, sess, d)
    top = c["hi"] if c["on"] else d["top"]
    safe(L, front_line, sess, d["base"], at(sess, top)[2], cid, (d["n"], f"{d['n']}_cap"))
    safe(L, item_space, sess, cid, d)
    once(L, container_place, sess, d)
    if cls == "uncap":
        safe(L, CR.at_cap, sess, f"{cid} with its cap", dict(d, r=c["r"]))          # how low the hand gets where the cap is (a 2 ml vial's is 25 mm up)
        if not at_height(L, sess, d, "the cap"):
            safe(L, two_fingers_line, sess, c["h"])
            safe(L, digit_ends_line, sess, c["h"], 2.0 * c["r"])
        safe(L, cap_places, sess)
        safe(L, _cap_spots, sess, d)
        from rua.skills import _surface_ends as SE              # HOST2_SURFACE_ENDS=1, default 0: the cap is set down where the policy likes: where that bench ends
        safe(L, SE.line, sess, cid, d)
    from rua.skills import _wall as WL                     # HOST2_WALL_FREE=1, default 0: where its own wall is free, which hand gets there, whether both hands have room at once
    safe(L, WL.line, sess, cid, d)
    return L


def grip_kinds(sess, d) -> tuple | None:
    """_levels.grip_kinds, never the end of a verb's opening."""
    from rua.skills import _levels as LV
    try:
        return LV.grip_kinds(sess, d)
    except Exception as exc:  # noqa: BLE001 - the line as it was
        print(f"[rua] reach line: the ways that hold the cap were not worked out: {exc!r}"[:300], flush=True)
        return None


def _cap_room(sess, d):
    """HOST2_CAP_ROOM: in which turns a hand has room round the loose cap of a recap."""
    from rua.skills import _cap_room as CO
    return CO.line(sess, d)


def _cap_spots(sess, d):
    """HOST2_CAP_SPOTS: free spots for the cap of an uncap."""
    from rua.skills import _cap_spots as CS
    return CS.line(sess, d)


def at_height(L, sess, d, what) -> bool:
    """12-22: the heights of the grip point at which thumb and fingers end on the cap's side (rua/skills/_levels.py); False: nothing said."""
    from rua.skills import _levels as LV
    s = [x for x in safe([], LV.line, sess, d, what) if not x.startswith("(")]
    L += s
    return bool(s)


def _cap_where(sess, d) -> str:
    n = d["n"]
    h = holder(sess, f"{n}_cap")
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(d["cap"]["axis"][2])))))
    from rua.skills import _cap_over as CO                                       # HOST2_CAP_UP_SAID=1: which way up it is, in words
    if CO.up_said() and (w := CO.start_words(way(sess, d["cap"]["axis"], 3), h)):
        return w
    return (f" It is in the {h} hand." if h else " It lies free.") + ((" Its top is up." if CR.on() else "") if tilt < 5 else f" Its top points along {way(sess, d['cap']['axis'])} (tilt {tilt:.0f} deg).")


def thread_lines(sess, d, pr, cfg, cls) -> list:
    """The thread as the lab counts it, with this cap's numbers (Matterix caps.ScrewCapCfg, read; the bridged rule of a two-handed body:
    rua/host2/session.py CapHand)."""
    from rua.isaac import observe as OB
    from rua.skills.uncap.facts import _env_i

    from rua.host2 import cell_lid as _LD
    if _LD.of(pr) is not None:                       # HOST2_CELL_LID: a lid that lies in its cell's mouth has no thread; its own lines
        return _LD.fact_lines(sess, d, pr, cls)
    c, e = d["cap"], _env_i(sess.inner)
    free, seat = math.degrees(float(cfg.unscrew_rad)), math.degrees(float(cfg.screw_rad))
    try:
        tw = math.degrees(float(pr.twist[e]))
    except Exception:  # noqa: BLE001
        tw = 0.0
    g = c["p"] + c["axis"] * float(getattr(cfg, "cap_grasp_m", 0.0))
    rad = getattr(cfg, "grasp_radial_m", None)
    win = (f"within {1e3 * float(cfg.grasp_radius_m):.0f} mm along and {1e3 * float(rad):.0f} mm across the cap's axis of" if rad is not None else
           f"within {1e3 * float(cfg.grasp_radius_m):.0f} mm of")
    drag = " The thread drags the container round with the cap when nothing keeps it from turning." if getattr(cfg, "thread_torque_nm", None) is not None else ""
    from rua.host2 import cap_thread as _CT, cap_true as _TT, turn_to_closed as _TC, turn_to_free as _TF, turn_words as _TW
    from rua.host2.session import CapHand
    how = ("thumb and one more digit press on the cap, and two parts of the hand, digits or palm, press on it from sides 90 deg or more apart round its axis" if CapHand.AT_CONTACT and feels_parts(sess)
           else f"thumb and one more digit press on the cap; the hand's grip point was {win} {at(sess, g)} when the grip began")
    grip = (f"The lab counts a hand's turn on the cap while that hand grips it ({how}): the hand's turn about the cap's axis, less what the "
            f"container itself turns.{drag} "
            "The count stays when the hand opens, turns back and grips again. "
            + ("Putting a cap on, only the net turn in the closing direction (clockwise seen from above) counts: what the hand turns back while it grips the cap is taken off again. " if CapHand.TWO_WAY else "") + "Outcomes show it as cap_count_deg, cap_gripped.")
    going_on = (f"The lab counts the cap's turn while a hand grips it ({how}).{drag} The count stays when the hand opens, turns back{' clear of the cap' if _TT.net() else ''} and grips again. {_TT.words()}Outcomes show it as cap_count_deg, cap_gripped."
                if _TT.on() else grip)                      # (HOST2_CAP_TRUE_TURN)
    L = []
    if c["on"]:
        L.append(f"Thread: counter-clockwise seen from above{_TW.way(True)} opens; {max(0.0, tw):.0f} of {free:.0f} deg are counted so far, then the cap is free and stays with the hand "
                 "that grips it until that grip ends. The cap does not rise while it turns." + _TF.words())
        L.append(grip)
    if cls == "recap" or not c["on"]:
        q = sess.inner.pose(d["n"])[1]
        s_w = d["p"] + OB.qmat([float(x) for x in q]) @ np.asarray([float(x) for x in cfg.seat_pos])
        lo = float(c["p"] @ c["axis"] - c["lo"] @ c["axis"])                     # the cap body's origin over its lower rim
        far = (f"within {1e3 * float(cfg.capture_radial_m):.0f} mm of the axis through {at(sess, s_w - d['axis'] * lo)} (the rim's place when the cap is on), from 5 mm "
               f"under to {1e3 * float(cfg.capture_axial_m):.0f} mm above it, tilted less than {math.degrees(float(cfg.capture_tilt_rad)):.0f} deg")
        rest = f"its lower rim then about {1e3 * float(getattr(cfg, 'thread_start_m', 0.005)):.0f} mm above that place, wherever in this zone the hand opened"
        count = f"Thread: clockwise seen from above{_TW.way(False)} closes; {max(0.0, -tw):.0f} of {seat:.0f} deg are counted so far." + _TC.words(d["n"])
        from rua.skills import _levels as _LV
        if not _LV.promises_seat():                      # HOST2_CAP_SIT_NEAR: where a cap stands and where its count ends; not that one let go there gets there (11 of 21)
            stands = (f"On the thread start the cap stands upright on the mouth, its lower rim about {1e3 * float(getattr(cfg, 'thread_start_m', 0.005)):.0f} mm above {at(sess, s_w - d['axis'] * lo)} "
                      f"(the rim's place when the cap is on). A cap whose lower rim leaves the zone within {1e3 * float(cfg.capture_radial_m):.0f} mm of the axis through that place, from 5 mm under to "
                      f"{1e3 * float(cfg.capture_axial_m):.0f} mm above it, or that tilts {math.degrees(float(cfg.capture_tilt_rad)):.0f} deg or more, starts again at 0.")
            turns = (f" The turn counts from where the cap sits on the thread, {1e3 * _CT.limit_m(sess.inner, d['n'], cfg):.0f} mm or less above its seat; higher it touches no thread and no turn counts."
                     if _CT.on() else "")
            L.append(f"{count}{turns} {_CT.hold_words(seat, cfg).strip()}{' ' * bool(_CT.hold_words(seat, cfg))}{stands}")
        elif _CT.on():                                   # (HOST2_CAP_THREAD)
            L.append(f"{count} The turn counts from where the cap sits on the thread, {1e3 * _CT.limit_m(sess.inner, d['n'], cfg):.0f} mm or less above its seat; higher it touches no thread and no "
                     f"turn counts. {_CT.hold_words(seat, cfg)}A cap let go upright over the mouth, its lower rim {far}, sinks onto the thread start ({rest}) and keeps its count; a cap that leaves this zone starts again at 0.")
        else:
            L.append(f"{count} On the thread start the cap is upright over the mouth: its lower rim {far}. A cap let go there sinks onto "
                     f"the thread start ({rest}) and keeps its count; a cap that leaves it starts again at 0.{' ' * bool(_CT.hold_words(seat, cfg))}{_CT.hold_words(seat, cfg).strip()}")
        L.append(going_on)
    return L


def cap_places(sess) -> str | None:
    """The free places for a cap near the robot (the station's small trays)."""
    inner, rows = sess.inner, []
    names = [k for k in inner.env.scene.keys() if "cap_pad" in str(k)]
    try:
        names += [getattr(q, "scene_obj", q) for q in inner.scene.cap_pads(getattr(inner, "station", None))]
    except Exception:  # noqa: BLE001 - a room's station is not one of the build's own
        pass
    for o in dict.fromkeys(str(n) for n in names):
        try:
            a = at(sess, inner.pose(o)[0])
        except Exception:  # noqa: BLE001
            continue
        if math.hypot(a[0], a[1]) <= 1.5:
            rows.append((math.hypot(a[0], a[1]), o, a))
    if not rows:
        return None
    return "Small trays for caps near the robot: " + "; ".join(f"{o} at {a}" for _r, o, a in sorted(rows)[:3]) + "."


def door(sess, ctx, args):
    g = sess.step.get("gesture")
    if not g:
        return None
    iid, j = sess.step.get("instrument"), g.get("joint")
    from rua.skills.door import judge as DJ
    tol = DJ.tolerance(g)                                            # the judge's own number
    part = str(g.get("part") or (j[:-6] if str(j).endswith("_joint") else j))
    unit = g.get("unit") or iid
    q = part_geometry(sess, iid, j, unit=unit)
    L = door_lines(sess, iid, j, float(g.get("target")), float(tol or 0.0), f"The {part} of {unit}", q)
    from rua.skills.door import wide as WD
    if WD.counts(g, iid):                                            # 12-23 (HOST2_DOOR_WIDER)
        L.append(WD.RULE)
        safe(L, WD.rests, sess, iid, j, g)                           # HOST2_LEAF_RESTS: from where on it stands against the room
    if not DJ.shuts(g) and abs(float(q["v"] or 0.0)) >= abs(float(g.get("target"))) - tol:      # 12-22: the judge's NOT_OPENED
        L.append("It stands as far open as asked already, or further. The step counts only when it is moved toward open in this step.")
    from rua.skills.door import latch
    safe(L, latch.lines, sess, iid, j)
    if any("holds it shut now" in x for x in L):
        from rua.host2.vision import names as N
        safe(L, reach_line, sess, N.key_faces(sess, iid)[latch.DOORS[j]["button"][:-6]]["c"], "that button", grip=False)
    if q.get("grip") or q.get("edge"):
        w = "its grip" if q.get("grip") else "that edge"
        safe(L, reach_line, sess, (q.get("grip") or q["edge"])["c"], w)
        safe(L, reach_line, sess, q["at"](float(g.get("target"))), f"{w} at the asked opening")
    return L


def valve(sess, ctx, args):
    if not args:
        return None
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH
    from matterix_tasks.chemlab_embodied import scene_more as SMO
    from rua.skills.valve import judge as VJ

    from rua.host2 import turn_words as _TW                                  # 12-23 an earlier check
    cid, sc = args[0], sess.inner.scene
    asset = (getattr(sc, "cylinders", {}) or {}).get(cid, (None,))[0]
    if asset is None:
        return [f"{cid} is not a hosted gas cylinder of this scene: it has no valve head to turn."]
    o, yaw = sc.cylinder_pose(cid)
    c, s = math.cos(yaw), math.sin(yaw)
    pc = np.asarray(o, float) + np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(SMO.cylinder_parts(asset)["handwheel"], float)
    v = CVH.joint_value(sess.inner, cid, "handwheel")
    rd, rt = SMO.cylinder_wheel_rim(asset)
    up = (ctx or {}).get("sense", 1) > 0
    L = [f"The handwheel on top of {cid}: {1e3 * rd:.0f} mm across, {1e3 * rt:.0f} mm thick, centred at {at(sess, pc)}; it turns about the vertical through that point. Under it "
         f"the valve block (50 x 50 mm), its top {1e3 * (CVH.RIM_CENTRE_M - CVH.VALVE_BODY_TOP_M):.0f} mm below the wheel's middle.",
         f"It stands at {'an unknown angle' if v is None else '%.0f deg' % math.degrees(v)} now (0 = shut, 720 = fully open). "
         + (f"Asked: at least 72 deg counter-clockwise seen from above{_TW.way(True)} (opening), counted from the start of the step. " if up else
            f"Asked: shut, that is turned clockwise seen from above{_TW.way(False)} until it stands at {math.degrees(VJ.SHUT_RAD):.0f} deg or less. ")
         + "No spring: it stays where it is left and turns only as far as something turns it."]
    safe(L, around_line, sess, pc, 0.5 * rd, 0.15, 0.045, "the wheel")
    safe(L, reach_line, sess, pc, "the wheel's middle")
    safe(L, front_line, sess, pc, at(sess, pc)[2] + 0.5 * rt, "the wheel", ())
    safe(L, space, sess, "the wheel", pc + np.array([0.0, 0.0, 0.5 * rt]), np.array([0.0, 0.0, 1.0]), 0.5 * rd, pc, (), None)
    return L


def held_amount(v0, plan) -> str:
    """'947.0 mL', '0.013 mL (58 mg of solid)'.  Pure."""
    g = plan.get("src_solid_g_before")
    return (f"{v0:.1f} mL" if v0 >= 0.2 else f"{v0:.2g} mL") + (f" ({f'{g:.3g} g' if g >= 1.0 else f'{1e3 * g:.3g} mg'} of solid)" if plan.get("solid") and g else "")


def pour(sess, ctx, args):
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.isaac import checks as CH

    inner, sc = sess.inner, sess.inner.scene
    src, tgt = ctx.get("container"), ctx.get("receiver")
    a, b = item(sess, src), item(sess, tgt)
    pr, op = PC.profile(sc.assets[a["n"]]), PC.opening(sc.assets[b["n"]])
    v0, _basis = ctx.get("fill0") or (None, "")
    L = [item_line(sess, src, a)]
    safe(L, held_line, sess, src, a)
    from . import _two_points as _TP                                  # HOST2_TWO_POINTS: held by two finger ends: what the vessel weighs, how far from them, how often such a hold turned
    safe(L, _TP.line, sess, src, a)
    if pr is not None:
        L.append(f"Its mouth: inner lip radius {1e3 * pr['r_lip']:.0f} mm, {1e3 * pr['z_lip']:.0f} mm above its base, now centred at {at(sess, a['base'] + a['axis'] * pr['z_lip'])}. "
                 f"It holds {'an unknown amount' if v0 is None else held_amount(v0, ctx.get('plan') or {})}.")
    L.append(item_line(sess, tgt, b))
    if op is not None:
        from rua.skills.pour import more as _PM
        L.append(f"The mouth of {tgt}: opening radius {_PM.radius_words(1e3 * op[1], lambda x: f'{x:.0f}')} mm, its rim centred at {at(sess, b['base'] + b['axis'] * op[0])}.")
    from rua.skills.pour import overflow as OV
    if OV.on():                                                       # (HOST2_OVERFLOW)
        safe(L, OV.fact, PC, ctx.get("plan") or {}, sc.assets[b["n"]], tgt, v0)
    ak = PC.asked_of(ctx.get("plan") or {}, ctx.get("args"), v0, getattr(inner, "world", None), src) if v0 is not None else {}
    from rua.skills.pour import more as PM
    r0 = ctx["pour_watch"].readout(ctx) if (PM.on() or PM.room_on()) and pr is not None and op is not None and v0 is not None and ctx.get("pour_watch") is not None else None
    if r0 is not None and PM.on():                                    # HOST2_POUR_FACTS=1: the tilts of every pour, as finely as the accepted amount asks for
        L.append(f"Asked: {ak['asked_ml']:.1f} mL, accepted +- {PC.band_ml(ak['asked_ml'], ak['sd']):.1f} mL." if ak.get("asked_ml") is not None else f"Asked: {ak.get('kind', 'unknown')} ({ak.get('basis', 'no fill known')}).")
        safe(L, lambda s, r: None if PM.first_line() or (d := PM.of(s, r)) is None else L.append(L.pop() + PM.first_words(d)), sess, r0)
    elif ak.get("asked_ml") is not None:
        s = f"Asked: {ak['asked_ml']:.1f} mL, accepted +- {PC.band_ml(ak['asked_ml'], ak['sd']):.1f} mL."
        try:
            keep_all = PC.tilt_for(pr, v0 * 1e-6, 1e-7)[0]
            th = PC.tilt_for(pr, v0 * 1e-6, ak["asked_ml"] * 1e-6 if ak["asked_ml"] < 0.98 * v0 else None)[0]
            s += f" With this fill and shape the first liquid leaves at a tilt of {math.degrees(keep_all):.0f} deg; the asked amount has left at {math.degrees(th):.0f} deg."
        except Exception:  # noqa: BLE001
            pass
        L.append(s)
    else:
        L.append(f"Asked: {ak.get('kind', 'unknown')} ({ak.get('basis', 'no fill known')}).")
    from rua.skills.pour.judge import lies_words
    solid = bool((ctx.get("plan") or {}).get("solid"))
    L.append(("How the lab counts a dry solid: " + lies_words(src) if solid else "How the lab counts liquid: ")
             + "whenever the source reaches a new largest tilt, what lies above the level of the lowest point of its lip leaves it. It is poured in when that "
             f"lip point is above the receiver's rim and within its opening radius (sideways from its axis), else spilled. {'First powder' if solid else 'First liquid'} leaving more than "
             f"{PC.LIP_MAX_MM:.0f} mm above the rim fails. Tilting back takes nothing back. The source must be in the hand at the end.")
    if r0 is not None and not PM.first_line():
        safe(L, PM.start_line, sess, r0, hand_of(sess, a), src, tgt)
    safe(L, reach_line, sess, b["top"], f"the mouth of {tgt}")
    safe(L, _PL.leans, sess, a)                                                 # HOST2_PLAIN_FACTS: what those turns do to the vessel in the hand
    safe(L, front_line, sess, b["base"], at(sess, b["top"])[2], tgt, (a["n"], f"{a['n']}_cap", b["n"], f"{b['n']}_cap"))
    safe(L, space, sess, tgt, b["top"], b["axis"], b["r"] or 0.03, b["base"] + b["axis"] * 0.5 * b["h"], (a["n"], f"{a['n']}_cap", b["n"], f"{b['n']}_cap"), 500.0 * b["h"])
    once(L, container_place, sess, b)
    return L


TOOL_WORDS = {"pipette": ("a pipette", "the tip's end"), "pipette10": ("a 10 mL pipette", "the tip's end"),
              "pipette200": ("a 20-200 uL pipette with a long thin tip", "the tip's end")}


def reach_ways(sess, p_w) -> tuple | None:
    """({hand: [ways]}, the furthest x any of them gets) for the grip point of a hand to be at p_w from where the robot stands: the rule of reach_line, as
    data.  None without a reach table."""
    tab = reach_table(sess)
    if tab is None:
        return None
    g, p, d0 = grip_point(sess), at(sess, p_w), lowered(sess)[0]
    out, far = {}, None
    for h, sg in (("left", 1.0), ("right", -1.0)):
        out[h] = []
        for k, _n in WAYS:
            v, lo = (reach_grip(tab, k, sg * p[1], p[2] + d0, g, w) for w in ("max_x_m", "min_x_m"))
            far = v if far is None or (v is not None and v > far) else far
            if v is not None and v >= p[0] and not (lo is not None and p[0] < lo - 0.02) and (w := way_here(sess, h, k, p, g)):
                out[h].append(w)
    return out, far


def reach_rows(sess, rows) -> str | None:
    """One line for several places [(what, point)]: the hands that get there from where the robot stands and in which ways (12-22: the long line of
    reach_line stood three times in a pipetting's facts)."""
    said = []
    for what, p_w in rows:
        r = reach_ways(sess, p_w)
        if r is None:
            return None
        ways, far = r
        can = [f"{h} hand ({said_ways(w)})" for h, w in ways.items() if w]
        said.append((f"{what} {at(sess, p_w)}", ", ".join(can) if can else f"no hand (at that height and side they get to x {far:.2f})" if far is not None else "no hand"))
    return ("From where the robot stands a hand's grip point gets (joints alone, nothing in the way counted; tried: fingers forward with the palm to the robot's middle or down, fingers down) to "
            + " | ".join(f"{w}: {h}" for w, h in (CR.same_reach(said) if CR.on() else said)) + ".")


def free_shapes(sess) -> tuple:
    """The closing shapes a pipette's and a flask's place are asked with: pinch and power, and tripod on a hand that has it (12-23: the five-fingered hand holds a pipette
    with thumb and two fingers, and the line said "not in either shape" where that grip stands clear)."""
    return ("pinch", "power") + (("tripod",) if "tripod" in (getattr(sess.ad, "TRIED_MM", None) or {}) else ())


def tried_mm(sess, word="", shapes=("pinch", "power")) -> str:
    """'pinch 40 to 126 mm, power 60 to 177 mm': the openings the body's own check tries (bodies.HandBody.openings, TRIED_MM); word: put between shape and numbers."""
    t = getattr(sess.ad, "TRIED_MM", None) or {"pinch": (40, 126), "power": (60, 177)}
    return ", ".join(f"{s} {word}{t[s][0]} to {t[s][-1]} mm" for s in shapes if t.get(s))


def clear_open_line(sess, p_w, what) -> str | None:
    """With which openings of its closing shapes a hand stands clear of everything with its grip point at p_w, for the hands and ways that get there (the body's own check of its links
    against the room: bodies.HandBody.openings).  None: a body that does not say, or nothing stands so near that it matters."""
    import re

    from rua.host2 import hand_words as HW
    C, pts, r = closing(sess), shape_points(sess), reach_ways(sess, p_w)
    if C is None or not pts or r is None or not hasattr(sess.ad, "openings"):
        return None
    p, said, narrow, shapes = at(sess, p_w), {}, False, [s for s in free_shapes(sess) if s in pts]
    stands = []                                              # (HOST2_STAND_WAY)
    for h, ways in r[0].items():
        for w in ways:
            m = re.match(r"(?:fingers ([\w-]+))?(?:, )?(?:palm ([\w-]+))?$", w)
            if not m or not m[2]:
                continue
            q = HW.orientation({"fingers": m[1] or "forward", "palm": m[2]}, [0.0, 0.0, 0.0, 1.0])
            o = sess.ad.openings(sess.bs, h, {s: (HW.shift(p, q, C.of_hand(pts[s], h), -1.0), HW.rot(q)) for s in shapes})
            if o is None:
                return None
            if not o:
                continue
            stands.append((h, w, HW.rot(q), {s: HW.shift(p, q, C.of_hand(pts[s], h), -1.0) for s in shapes}, o))
            tried = getattr(sess.ad, "TRIED_MM", {})
            narrow = narrow or any(len(v) < len(tried.get(s, v)) for s, v in o.items())
            fits = [sess.ad.open_words(s, v) if hasattr(sess.ad, "open_words") else f"{s} open {1e3 * min(v):.0f}" + (f" to {1e3 * max(v):.0f}" if len(v) > 1 else "") + " mm" for s, v in o.items() if v]
            said.setdefault(" or ".join(fits) if fits else "not in either shape" if len(shapes) == 2 else "in none of these shapes", {}).setdefault(h, []).append(w)
    if not said or not narrow:
        return None
    return (f"Openings at which a hand with its grip point at {what} touches nothing there (tried: {tried_mm(sess, shapes=shapes)}): "
            + "; ".join(", ".join(f"{h} hand ({said_ways(w)})" for h, w in who.items()) + f": {f}" for f, who in said.items()) + "." + _stand_way(sess, stands))


def _stand_way(sess, stands) -> str:
    """HOST2_STAND_WAY: the place was looked at, not the way to it."""
    from . import _stand_way as SW
    try:
        return SW.line(sess, stands) if SW.on() else ""
    except Exception:  # noqa: BLE001 - a fact more, never the line itself lost
        return ""


def tool_parts(tool_, up_z=None) -> str:
    """'its handle (30 x 26 mm) from 280 to 395 mm above the tip's end, its shaft (20 mm across) from 175 to 280 mm': the parts of the tool's shape a hand can
    be round, along its axis from its working end.  '' for a tool whose shape has no such parts."""
    rows = []
    for n in ("handle", "shaft"):
        p = (tool_.spec.get("parts") or {}).get(n)
        if p is None:
            continue
        kind, c, s = p
        long_, across = (float(s[1]), f"{2e3 * float(s[0]):.0f} mm across") if kind == "cyl" else (float(s[2]), f"{1e3 * float(s[0]):.0f} x {1e3 * float(s[1]):.0f} mm")
        z0, z1 = float(c[2]) - 0.5 * long_, float(c[2]) + 0.5 * long_
        rows.append(f"its {n} ({across}) from " + (f"{1e3 * z0:.0f} to {1e3 * z1:.0f} mm" if up_z is None else f"z {up_z + z0:.3f} to {up_z + z1:.3f}"))
    return ", ".join(rows)


def in_words(v) -> str:
    """A direction of the action frame in the words the call takes ('right-back')."""
    from rua.host2 import hand_words as HW
    return HW.word([float(c) for c in v])


def stand_line(sess, tu, grip_w, work_w) -> str | None:
    """What carries a tool that stands in its stand: the heights at which something is round it, the side that is open there (level rays from the tool's axis
    every 8 mm of its height, 24 directions), and the other tools beside it.  Measured on the bodies as they stand."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner, near, far = sess.inner, 0.03, 0.08
    o, sk = np.asarray(OB.env_origin(inner), float), CL._skip(inner, [tu.name])
    T = np.asarray(OB.T_world_base(inner), float)[:3, :3]
    u = grip_w - work_w
    zs, open_, who = [], np.zeros(3), {}
    dirs = [T @ np.array([math.cos(a), math.sin(a), 0.0]) for a in (math.radians(15.0 * k) for k in range(24))]
    for s in np.arange(0.4, 1.15, 0.008 / max(0.05, float(np.linalg.norm(u)))):
        hits = [CL.first_other(CL._rays(work_w + s * u + o, d, far), sk) for d in dirs]
        close = [h for h in hits if h is not None and h[0] < near]
        if len(close) < 12:
            continue
        zs.append(at(sess, work_w + s * u)[2])
        for h in close:
            n = h[1].split("/")[0].removeprefix("Prop_")
            who[n] = who.get(n, 0) + 1
        for d, h in zip(dirs, hits):
            open_ += d if h is None else 0.0
    L = []
    if zs:
        L.append(f"the stand {max(who, key=who.get)} is round it from z {min(zs):.3f} to {max(zs):.3f} and carries it there"
                 + (f"; the shaft can leave it only towards {way(sess, open_)} ({in_words(way(sess, open_))}{'; back = toward the robot' if 'back' in in_words(way(sess, open_)) else ''})" if float(np.linalg.norm(open_)) > 1e-6 else "; no side is open there"))
    others = []
    for n in getattr(inner, "tool_list", None) or []:
        if n == tu.name or n not in inner.scene.tool_objs:
            continue
        p, R = inner._tool_pose(n)
        g = np.asarray(tu.T.add(p, tu.T.mat_vec(R, tu.T.TOOLS[inner.scene.tool_objs[n][1]].tcp_local)), float)
        d = float(np.linalg.norm((g - grip_w)[:2]))
        if d < 0.2:
            others.append((d, f"{n} (its held place at {at(sess, g)})"))
    if others:
        L.append("beside it stand " + ", ".join(t for _d, t in sorted(others)))
    s = "; ".join(L)
    return (s[0].upper() + s[1:] + ".") if s else None


def tool(sess, ctx, args):
    """A verb done with a tool of a stand (pipette, scrape): the tool, where its working end has to be for every stroke, what a stroke does."""
    tu = sess.tooluse
    if getattr(tu, "error", None):
        return ["The containers of this step are not in this scene; nothing physical is asked: done()." if getattr(tu, "not_hosted", False)
                else "This step's tool cannot be used in this scene: " + str(tu.error).split(" {'")[0].rstrip(". ") + "."]
    T, tool_ = tu.T, tu.tool
    grip, work, axis, _R = tu.tool_now()
    grip, work = np.asarray(grip, float), np.asarray(work, float)
    if tu.verb == "pipette":                                               # HOST2_HELD_ROOM: the held place is one from which the arm gets through the step
        from rua.skills import _held_room as HR
        grip = HR.point(sess, tu, grip, work, axis, holder(sess, tu.name))
    kind, end = TOOL_WORDS.get(T.tool_key(tool_), (f"a {str(tool_.name).replace('_', ' ')}", "the spoon's centre" if tu.verb == "scrape" else "its working end"))
    long_m, upright = float(np.linalg.norm(grip - work)), float(axis[2]) > 0.98
    h = holder(sess, tu.name)
    from rua.skills import _tool_words as TW
    H = TW.held(sess, tu, h, grip, work, axis) if h and tu.verb == "pipette" and TW.places_on() else None      # HOST2_HAND_PLACES: the places of the hand that holds it
    parts = tool_parts(tool_, at(sess, work)[2] if upright else None)
    L = [f"The tool: {tu.name}, {kind}; it {('is in the ' + h + ' hand') if h else 'stands in its stand' if tu.docked0 else 'lies out of its stand'}" + (", upright" if upright else f", pointing along {way(sess, axis)}")
         + f". {end[0].upper() + end[1:]} is at {at(sess, work)}" + (TW.grip_words(tu, H) if H else
           f"; its held place (the point of it that a hand is planned to hold) is at {at(sess, grip)}, {1e3 * long_m:.0f} mm from there")
         + (f"; {parts}." if parts else f", {1e3 * tool_.grip_width_m:.0f} mm across.")]
    if not h and tu.docked0:
        safe(L, stand_line, sess, tu, grip, work)
        from rua.skills import _handle_sides as HS                         # (HOST2_HANDLE_SIDES)
        if HS.on():
            safe(L, HS.line, sess, tu, grip)
    if not h and tu.verb == "pipette" and TW.places_on():                   # (HOST2_HAND_PLACES)
        safe(L, TW.far_line, sess, tu, grip)
    if h:
        safe(L, held_line, sess, tu.name, dict(n=tu.name, base=work, tilt=math.degrees(math.acos(max(-1.0, min(1.0, float(axis[2])))))), end)
    draw, rel = ("takes up one load of liquid", "lets it out") if tu.verb == "pipette" else ("fills the spoon", "empties it")
    n = int(tu.strokes)
    L.append(f"The step needs {n} load{'s' if n != 1 else ''} from {tu.src} to {tu.dst}. actuate(hand, '{tu.name}', 'draw') {draw}, 'release' {rel}: 0.5 s each with the arm still, only with the tool in "
             f"that hand and {end} in these places (a load released anywhere else is spilled: the step fails):")
    seen, rows, over = [], [] if h else [("the held place now", grip)], []
    for k, tp in enumerate(tu.plans):
        if tp is None:
            L.append(f"Load {k + 1}: the level in {tu.src} is out of this tool's reach.")
            continue
        for ph in tp.phases:
            s, c = _tool_place(sess, tu, ph, end, 0.0 if H else long_m, k, n)
            L.append(s)
            if c is not None and ph.holder.cid not in seen:
                seen.append(ph.holder.cid)
                o = over_opening(sess, tu, ph) if tu.verb == "pipette" else None
                if o is not None:                                                        # 12-22: named before the place in the vessel: the 27B went straight to that one, through the bottle's side
                    over.append((f"the held place of the upright tool with {end} over the opening of {ph.holder.cid}, 10 mm above its rim", o + np.array([0.0, 0.0, long_m]), len(rows)))
                rows.append((f"the held place of the upright tool with {end} in {ph.holder.cid}", c + np.array([0.0, 0.0, long_m])))
    shut_, roof_line = set(), None
    if CR.on():                                                        # the lines below look at the hand; under a balance's shut roof the tool itself does not stand
        try:
            shut_, roof_line = CR.roofs(sess, tu.name, tool_, long_m, [(w.split(" over the opening of ")[1].split(",")[0], p - np.array([0.0, 0.0, long_m])) for w, p, _k in over])
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] roofs: not asked: {exc!r}"[:200], flush=True)
    both = list(rows)
    for w, p, k in reversed(over):
        both.insert(k, (w, p))
    if H:
        both = []
        safe(L, TW.places_line, sess, tu, H, end, both)
    else:
        safe(L, reach_rows, sess, both)
    L += [roof_line] if roof_line else []
    if shut_:
        both = [r for r in both if not any(f" {c}," in f"{r[0]}," for c in shut_)]
    safe(L, way_in_line, sess, both, (tu.name,))                       # over the opening too (k 14, 3 of 3 tries stuck there: the hood's sash is in the way at that height)
    if not h:
        safe(L, clear_open_line, sess, grip, "the held place now")
        from rua.skills import _tool_room as TR
        if TR.on() and tu.verb == "pipette":                           # HOST2_TIP_HAND_AT: said while the grip can still be chosen
            safe(L, TR.over_line, sess, long_m, [(w.split(" over the opening of ")[1].split(",")[0], p) for w, p, _k in over if w.split(" over the opening of ")[1].split(",")[0] not in shut_], end, at(sess, work)[2] if upright else None, TR.handle_low(tool_), at(sess, work) if upright and TR.at_stand() else None)
    L.append(f"At the end the tool is back in its stand and out of the hand (the stand takes it when it is let go within 25 mm and 12 deg of {'its place there' if h and os.environ.get('HOST2_TRUE_WORDS', '0') == '1' else 'where it stands' + (' now' if tu.docked0 and not h else '')}), nothing "
             "spilled, no other container knocked.")
    for c in seen:
        d = item(sess, c)
        safe(L, space, sess, c, d["top"], d["axis"], d["r"] or 0.03, d["base"] + d["axis"] * 0.5 * d["h"], (d["n"], f"{d['n']}_cap", tu.name), 500.0 * d["h"])
        if CR.on():
            once(L, container_place, sess, d)
    return L


def over_opening(sess, tu, ph):
    """The middle of the opening of the vessel a stroke works in, 10 mm above its rim (env frame); None: no such opening is known."""
    try:
        from rua.skills.pipette import reward as PR
        g = PR.work_target(sess.inner, ph)
        rim = PR.opening(tu, ph, g)[0]
        return None if rim is None else np.array([float(g[0]), float(g[1]), float(rim) + 0.010])
    except Exception:  # noqa: BLE001 - the facts stand without it
        return None


def lean(q) -> np.ndarray:
    """The axis of a standing vessel, a unit vector (env frame); one that lies (more than 60 deg) counts as upright."""
    from rua.isaac import observe as OB
    try:
        u = np.asarray(OB.qmat([float(c) for c in q]))[:, 2]
    except Exception:  # noqa: BLE001 - no pose of that form: as if upright
        return np.array([0.0, 0.0, 1.0])
    return u if u[2] > 0.5 else np.array([0.0, 0.0, 1.0])


def above_floor(z0, z1, floor, spec) -> tuple:
    """12-22: the heights a scoop is accepted at (z0 to z1 round the top of the solid) that the middle of a spoon can have: its end stands on the floor when it is half a
    spoon's length above it, and the lab takes it up to 4 mm above that (skills_tools._work_check).  On a watch glass the range said lay 1 .. 17 mm below that: pushed on down there
    the hand slid along the spatula and lost it.  Pure."""
    low = floor + float(spec.get("spoon_half_len_m") or 0.0)
    return max(z0, low), max(z1, low + 0.004)


def over_the_floor(z0, z1, floor, spec) -> tuple:
    """HOST2_RARE_SAYS: the lab counts a release from 20 mm below the rim on; in a sample holder 2 mm deep on its post most of that lies in the post, and the middle that was told too (lab 3
    k 232: "15 mm inside", refused; let go 5 mm over the rim it counted).  The middle of an upright spoon is half a spoon over the floor at least; the lab's upper bound stays.  Pure."""
    return min(max(z0, floor + float(spec.get("spoon_half_len_m") or 0.0)), z1), z1


def _tip_thick(tu, ph, inn) -> str:
    """(HOST2_TIP_THICK=1; default 0): into a mouth under 6 mm across, how thick the tip's end is: "within 2 mm of its axis" and "4 mm across" leave out that the tip itself takes 1.8 of them
    (by hand: 0.6 mm beside the axis was in the place by the line and on the glass in the lab)."""
    r = (getattr(tu.tool, "spec", None) or {}).get("tip_end_r_m")
    if os.environ.get("HOST2_TIP_THICK", "0") != "1" or ph.name != "dispense" or not r or inn.box or inn.mouth_r() >= 0.003:
        return ""
    return f", the tip's end {2e3 * float(r):.1f} mm thick"


def _tool_place(sess, tu, ph, end, long_m, k, n) -> tuple:
    """One stroke's place: (the line, the point in the middle of the accepted range on the container's axis - env frame)."""
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied import skills_tools as STL

    inner, hold = sess.inner, ph.holder
    obj = inner.scene.containers.get(hold.cid)
    if obj is not None:
        p, q = inner.pose(obj)
        base = np.array([float(p[0]), float(p[1]), float(p[2]) - float(X.asset_spec(inner.scene.assets[obj]).get("base_offset_m", 0.0))])
        up = lean(q)
    else:
        base, up = np.asarray([float(c) for c in hold.base_w]), np.array([0.0, 0.0, 1.0])
    inn = tu.T.interior(hold.type_id)
    lo, hi = STL.WORK_TOL[ph.name]
    rim = base[2] + inn.top
    lev = None if ph.level_z is None else base[2] + float(ph.level_z) - float(hold.base_w[2])
    ref = lev if lev is not None and ph.name in ("aspirate", "scoop") else base[2] + inn.floor if ph.name == "scoop" else rim
    z0, z1 = ref - hi, ref - lo
    if ph.name == "aspirate":
        z0 = max(z0, base[2] + inn.floor)
    if ph.name == "scoop":
        z0, z1 = above_floor(z0, z1, base[2] + inn.floor, tu.tool.spec)
    from rua.skills import _rare as RA
    if ph.name == "tip" and RA.says():
        z0, z1 = over_the_floor(z0, z1, base[2] + inn.floor, tu.tool.spec)
    mid = 0.5 * (z0 + z1)
    b = [1e3 * float(c) for c in inn.box] if inn.box else None
    r = 1e3 * (inn.r_in(min(max(mid - base[2], inn.floor), inn.top)) if ph.name in ("aspirate", "scoop") else inn.mouth_r() + (0.0 if ph.name == "dispense" else 0.002)) if not b else min(b)
    if ph.name == "aspirate" and not b and os.environ.get("HOST2_HAND_PLACES", "0") not in ("", "0"):        # the lab counts a draw anywhere on the liquid's surface, but the tip gets there
        r = min(r, 1e3 * inn.mouth_r())                                                                     # through the neck: "within 63 mm of its axis" stood beside "its narrowest inside 28 mm"
    on = (lambda z: base + up * ((z - base[2]) / up[2])) if ph.name == "aspirate" else (lambda z: base + up * (z - base[2]))       # on its axis: a tube leans in its rack (its mouth up to 18 mm beside its foot)
    c = on(mid)
    zz = [at(sess, on(z))[2] for z in (z0, z1, rim)]
    a = at(sess, c)
    what = {"aspirate": f"{1e3 * lo:.0f} to {1e3 * hi:.1f} mm under the liquid's surface", "scoop": "at the top of the solid"}.get(
        ph.name, f"between {1e3 * hi:.0f} mm below the rim and {-1e3 * lo:.0f} mm above it")
    from rua.skills import _tool_words as TW
    if (up_ := TW.press_up(ph)):                                     # HOST2_PRESS_ROOM: the place as it has to be before the press
        zz[1] = at(sess, on(z1 - 1e-3 * up_))[2]
        what = f"between {1e3 * hi:.0f} mm below the rim and " + ("the rim itself" if abs(up_ + 1e3 * lo) < 0.05 else f"{-1e3 * lo - up_:.0f} mm above it") + f" before the press ({TW.press_words(up_)})"
    tilt = {"aspirate": "; the tool within 8 deg of upright", "dispense": "; the tool within 47 deg of upright"}.get(ph.name, "")
    s = (f"{'Load %d, ' % (k + 1) if n > 1 else ''}{'draw' if ph.name in ('aspirate', 'scoop') else 'release'}: {end} in {hold.cid}, {what}, that is z {zz[0]:.3f} to {zz[1]:.3f}, within {r:.0f} mm "
         f"of its axis at x {a[0]:.3f}, y {a[1]:.3f}{tilt}. Its rim is at z {zz[2]:.3f}" + (f" (an upright tool's end is over it while the held place is above z {zz[2] + long_m:.3f})" if long_m > 0.05 else "")
         + ", " + (f"its opening {2 * b[0]:.0f} x {2 * b[1]:.0f} mm." if b else f"its narrowest inside {2e3 * inn.mouth_r():.0f} mm across{_tip_thick(tu, ph, inn)}."))
    if ph.name == "aspirate":
        from rua.skills.pipette import level as LV                   # (HOST2_DRAW_LEVEL)
        s += LV.fact(tu, ph)
    from rua.skills import _in_mouth as IM                           # (HOST2_IN_MOUTH)
    s += IM.tool(sess, obj, long_m)
    return s, c


def press(sess, ctx, args):
    if not sess.step.get("gesture"):
        return None
    from rua.host2.vision import names as N
    from rua.skills.press.facts import _press

    g, iid = sess.step["gesture"], sess.step.get("instrument")
    L = _press(sess, g, iid)
    keys = [k for k in (g.get("keys") or [g.get("key")]) if k]
    try:
        f = N.key_faces(sess, iid)[keys[0]]
    except Exception:  # noqa: BLE001
        return L
    safe(L, reach_line, sess, f["c"], "the key" if len(keys) == 1 else f"key {keys[0]}", grip=False)
    safe(L, front_line, sess, f["c"], at(sess, f["c"])[2] + 0.02, "the key")
    return L
