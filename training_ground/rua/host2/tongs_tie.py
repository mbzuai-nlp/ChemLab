"""The furnace's one-piece tongs with a hand that is not the build's own gripper.  Setting HOST2_TONGS_TIE=1; default 0 = as before.

What was wrong (our fault, not the hand's; played by hand 12-23 an earlier check try t8):
  the tie       actuate 'draw' ties the vessel with a fixed joint to the build's gripper (tools_extra._tongs_joint_on: the link panda_hand).  With another body in the room that gripper is parked
                about 30 m away, so the vessel stayed where it was while the tongs went off: 0 of 7 whole steps.  The build tied it to the gripper because its gripper writes the tongs' pose every
                step; here the tongs are held by the fingers, a body like any other.  Now: the tie is to the tongs' own body, at the poses the two have at that moment.
  the place     the hand-over point stood in the build's row of benches, 34 m from the robot.  It is the open flap door of the furnace: it goes where the furnace went in this room.
  the words     "the opening, which the hand does not fit" (it does), "the scene's own way", a truth point without a number, "the door is closed" beside "the door stands at 90 deg", and not a word that no
                hand opens or closes these tongs.  Now: facts only, in the action frame, and that the lab closes the jaws.
  the blink     round a rod the closed fingers' grip reads empty for a single look now and then (host2/session.py _bridge_stand: 3 of 26 grips); the stand waits 0.2 s before it believes that, the jaws let the vessel
                fall at the first empty look.  Now: the same 0.2 s.
  the thumb     'draw' pressed the thumb on the handle once before the check: these tongs have no part that moves, the push only shifts them.  Now the hand stays still.

The judge (rua/isaac/tongs_rua.tongs_code), the 4 mm of the jaws, the rack's 25 mm and 12 deg, the tongs, the furnace: untouched.  No file of rua/isaac or of the build is edited.  A pair of tongs that is a true pair
HOST2_TONGS_HINGE holds by contact and is left alone."""
from __future__ import annotations

import dataclasses
import os

import numpy as np

ENV = "HOST2_TONGS_TIE"
CALLS = 90                                      # robot calls of a pick with the tongs, not 60: by hand 57 and 45 for k 13 and 17 of the calcination, 33 without one slip (three grips, two ways to the furnace's front and
#                                                 back); the same number api.VERB_CALLS gives the other kinds that took a person's hands more than 45
LEAF = {"nabertherm_l9": ((-0.1975, 0.1975), (-0.5025, -0.2075), (0.190, 0.2925))}   # the open door with its bar, m in the furnace's own frame (across, to the back, up): the asset's boxes, hinge at y -0.2075, z 0.235


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def tie(inner) -> None:
    """The vessel in the closed jaws is tied to the tongs' body, not to the build's gripper (both named by _hand_link while the joint is made)."""
    if getattr(inner._tongs_joint_on, "_to_tongs", False):
        return
    made = inner._tongs_joint_on

    def joint_on(tg, obj):
        path = str(inner._tool_body_path(tg))

        def link():
            p, q = inner.pose(tg)
            return path, tuple(float(c) for c in p), tuple(float(c) for c in q)
        inner._hand_link = link
        try:
            return made(tg, obj)
        finally:
            inner.__dict__.pop("_hand_link", None)
    joint_on._to_tongs = True
    inner._tongs_joint_on = joint_on


def moved(tp, kit, entry_T):
    """The tongs' place with the hand-over point where its furnace stands in this room; unchanged when the room did not move it.  entry_T: {thing of the build: rigid transform with p()} (room/place.py)."""
    on_unit = str((getattr(kit, "rest", None) or {}).get("handover_on") or "").startswith(str(kit.instrument))
    Tk = (entry_T or {}).get(kit.instrument if on_unit else f"tool_tongs_rest_{tp.station}")
    if Tk is None:
        return tp
    return dataclasses.replace(tp, handover_w=tuple(float(c) for c in Tk.p(np.asarray(tp.handover_w, float))))


def _at(o, R, local):
    return np.asarray(o, float) + np.asarray(R, float) @ np.asarray(local, float)


def beside_door(t, grip, frames) -> str:
    """Where the open door is, seen from the tongs' place on their rack (played 12-24: a right shoulder brought forward by a trunk turned 58 deg met it 71 mm over the rack; with 0 to 23 deg the arm went down)."""
    from . import furnace_place as FP

    if t.kit.instrument not in LEAF:
        return ""
    (x0, x1), (y0, y1), (z0, z1) = LEAF[t.kit.instrument]
    o, ex, ey = FP.frame(t.inner)
    c = [frames(tuple(float(o[i]) + x * float(ex[i]) + y * float(ey[i]) if i < 2 else float(o[2]) + z1 for i in range(3)))[1] for x in (x0, x1) for y in (y0, y1)]
    u, _v, w = FP.in_furnace(t.inner, grip)
    lo, hi = [min(float(q[i]) for q in c) for i in (0, 1)], [max(float(q[i]) for q in c) for i in (0, 1, 2)]
    return (f" Open, that door takes up x {lo[0]:.2f} to {hi[0]:.2f}, y {lo[1]:.2f} to {hi[1]:.2f}, z {hi[2] - z1 + z0:.2f} to {hi[2]:.2f}: the tongs' handles on the rack lie {1e3 * max(u - x1, x0 - u, 0.0):.0f} mm "
            f"beside it and {1e3 * (z0 - w):.0f} mm lower. The shoulder and upper arm of a hand that goes down there pass it; how near depends on the trunk's turn, which stays as the last motion left it.")


HOLD_ENV = "HOST2_TONGS_HOLD"
SHAPES = ("nip", "tip", "pinch")
LEVEL = 0.1                                     # the handles lie: they rise or fall less than this of their length


def along(C) -> list:
    """The shapes whose thumb and fingers close along the line the fingers point.  nip and tip: as rua/skills/_band.py lying_words says of every hand; another shape only when the body's own pads show it."""
    out = list(SHAPES[:2])
    for s in SHAPES[2:]:
        try:
            d = sum(np.asarray(C._pad(s, 0.2, f), float) - np.asarray(C._pad(s, 0.2, "thumb"), float) for f in C.S.OPPOSING.get(s, ("index", "middle")))
        except Exception:  # noqa: BLE001 - a body that does not tell where its pads are
            continue
        if abs(np.degrees(np.arctan2(d[1], d[0]))) < 5.0:
            out.append(s)
    order = list(getattr(getattr(C, "S", None), "SHAPES", None) or ())             # 12-25: named in the order of the hand's own table, as every other line names them (was: nip, tip, then the rest)
    return sorted(out, key=lambda s: order.index(s) if s in order else len(order)) if os.environ.get(WAYS_ENV, "0") == "1" else out


def one_finger(C, shape) -> bool:
    """This shape has one finger against the thumb, not two (spec.OPPOSING; left out there: index and middle)."""
    return len((getattr(getattr(C, "S", None), "OPPOSING", None) or {}).get(shape, ("index", "middle"))) < 2


def fingers_line(C, mass_kg, lever_mm) -> str:
    """HOST2_TONGS_WAYS=1: with how many fingers the shapes hold the handles.  Calcination k 13, an earlier version: the model took the tongs across the handles with nip and lost them on the way, 3 of 3; by hand
    nip and tip lost them within the first 100 mm (0 of 3: the jaws swung down onto the rack or the bench), pinch carried them (4 of 4).  Their weight, where it acts, and the hand's own fingers; which to take is not said."""
    if os.environ.get(WAYS_ENV, "0") != "1" or C is None:
        return ""
    v = along(C)
    a, b = [s for s in v if one_finger(C, s)], [s for s in v if not one_finger(C, s)]
    if not a or not b:
        return ""
    return f" Their middle of weight lies {lever_mm:.0f} mm from that place toward the jaws. {' and '.join(a).capitalize()} {'has' if len(a) == 1 else 'have'} the thumb and one finger on the handles, {' and '.join(b)} the thumb and two."


def handles_line(C, at, bars, wide_mm, high_mm) -> str:
    """HOST2_TONGS_HOLD=1: how the two handles lie, in the words _band.py has for a thing that lies: how wide, how high, which way.  From the tongs' pose, their measures and the hand's shape; nothing from a try.
    The text named the place on the handles and not which way they run: the model held them along their length (an earlier version: 0 of 4 steps, k 13, 17, 104, 108).
    at: the place on the handles; bars: from there to the jaws; both in the action frame.  "" when they do not lie level."""
    flat = float(np.hypot(bars[0], bars[1]))
    if os.environ.get(HOLD_ENV, "0") != "1" or flat < 1e-6 or abs(float(bars[2])) > LEVEL * flat:
        return ""
    yaw = (float(np.degrees(np.arctan2(bars[1], bars[0]))) + 90.0) % 180.0 - 90.0          # a line, not an arrow: -90 .. 90
    turn = yaw - 90.0 if yaw > 0.0 else yaw + 90.0
    say = lambda d: f"{round(d) + 0:d}"  # noqa: E731
    v = along(C)
    return (f" The two handles lie side by side: {wide_mm:.0f} mm across both, {high_mm:.1f} mm high, their axis at z {float(at[2]):.3f}, their length along yaw_deg {say(yaw)}. {', '.join(v[:-1]).capitalize()} and {v[-1]} close along the line "
            f"the fingers point: with yaw_deg {say(yaw)} toward their two ends, with yaw_deg {say(turn)} (or {say(turn - 180.0 if turn > 0 else turn + 180.0)}) across them.")


JAWS_ENV = "HOST2_TONGS_JAWS"
AS_NOW_DEG = 6.0                                # the way home: tongs that sit less than this otherwise in the hand than they lay are not told to be turned: "turned as now" (their rack takes 12 deg)


def _xyz(p) -> str:
    return "[" + ", ".join(f"{float(c) + 0.0:.3f}" for c in p) + "]"


def jaws_words(k) -> str:
    """HOST2_TONGS_JAWS=1, pure: where the middle of the jaws is now and where the hand that holds the tongs is when it, or the crucible in it, is at its place.  The same line a spatula's and a pipette's
    end have.  k: hand, xyz (that hand's), jaws, runs (from the hand to the jaws), cid, and one of: take (where the jaws take it), stand (its base now, its place outside), home (the jaws on the rack; hand; ypr or None).
    Why: an earlier check, calcination k 13: the tongs in the hand for the first time, and then the grip point sent to the crucible ten times: the text named the jaws only as "294 mm from there", on the rack."""
    from rua.skills import _now as N

    once = N._once().format(k["hand"])                         # "once the right hand is" (HOST2_TRUE_WORDS=1): "with the right hand at" is read as said of now
    g, j = [np.asarray(k[n], float) for n in ("xyz", "jaws")]
    to = lambda a, b: _xyz(g + np.asarray(b, float) - np.asarray(a, float))  # noqa: E731
    far = lambda a, b: f"{1e3 * float(np.linalg.norm(np.asarray(b, float) - np.asarray(a, float))):.0f} mm"  # noqa: E731
    r = np.asarray(k["runs"], float)
    s = f"the middle of the tongs' jaws is at {_xyz(j)}, from the {k['hand']} hand along yaw_deg {round(float(np.degrees(np.arctan2(r[1], r[0])))) + 0:d}"
    slope = float(np.degrees(np.arctan2(r[2], np.hypot(r[0], r[1]))))
    s += f", {abs(slope):.0f} deg {'up' if slope > 0 else 'down'}" if abs(slope) >= 1.0 else ", level"
    if k.get("take") is not None:
        return s + f"; the jaws take {k['cid']} with it at {_xyz(k['take'])}, {far(j, k['take'])} from there; it is there {once} {to(j, k['take'])}, turned as now"
    if k.get("stand") is not None:
        b, p = k["stand"]
        return s + f"; {k['cid']} is in the jaws, the centre of its base at {_xyz(b)}; it is at its place outside, {_xyz(p)}, {once} {to(b, p)}, turned as now"
    q, x, ypr = k["home"]
    return s + f"; on their rack it is at {_xyz(q)}; it is there {once} {_xyz(x)}, " + (f"yaw_deg {ypr[0]}, pitch_deg {ypr[1]}, roll_deg {ypr[2]}" if ypr else "turned as now")


def _ends(sess, t):
    """The two ends of the handles' middle line (frame of the calls), while the tongs are on their rack or no further from it than it takes them back; else None."""
    from rua.isaac import tongs_rua as TG
    from rua.skills import _facts as F

    off = t.tongs_state().get("tongs_off_dock_mm")
    if off is None:
        return None
    o, R = t.inner._tool_pose(t.tg)
    if off > 1e3 * TG.dock_capture()[0] and (os.environ.get(WAYS_ENV, "0") != "1" or t.inner.held(t.tg) or abs(float(np.asarray(R, float)[2][0])) > LEVEL):          # fallen or put down: where they lie level it is the same
        return None
    parts = [(float(c[0]) - 0.5 * float(z[0]), float(c[0]) + 0.5 * float(z[0])) for n, (_k, c, z) in (t.kit.spec.get("parts") or {}).items() if n.startswith("handle")]
    return [F.at(sess, _at(o, R, (x, 0.0, 0.0))) for x in (min(q[0] for q in parts), max(q[1] for q in parts))] if parts else None


def closes_now(sess, t) -> str:
    """While the tongs are on their rack, or no further from it than it takes them back: how the hand next to the handles closes, in _band.py's words for a thing that lies (text()).
    calcination k 17: ten grips with the fingers along the handles, each told as a grip that carries 16 to 34 % of their weight, and the lift left them there."""
    from rua.skills import _band as B, _facts as F

    ends = _ends(sess, t)
    if ends is None:
        return ""
    names, best = along(F.closing(sess)), None
    for h, H in (sess.ad.observe(sess.bs).get("hands") or {}).items():
        p = F.model_xyz(sess, h)
        side = B._beside(ends[0], ends[1], p)
        if H.get("shape") in names and side <= B.NEAR_M and p[2] <= max(ends[0][2], ends[1][2]) + B.OVER_M and (best is None or side < best[0]):
            best = (side, h, H.get("quat_xyzw"))
    M = B._rot(best[2]) if best else None
    a = B.angle(ends, [M[0][0], M[1][0]]) if M is not None else None
    return "" if a is None else f"the {best[1]} hand as it is turned now closes {a:.0f} deg from the length of the tongs' handles (90: across them, 0: toward their ends)"


def now(sess) -> str:
    """For the line of every turn of a pick with these tongs: how the hand at the handles closes, then where the jaws are; "" with the setting off."""
    t = getattr(sess, "tongs", None)
    if os.environ.get(JAWS_ENV, "0") != "1" or getattr(t, "out", None) is None:
        return ""
    return "; ".join(x for x in (lies_now(sess, t), closes_now(sess, t), jaws_now(sess)) if x)


def lies_now(sess, t) -> str:
    """HOST2_TONGS_WAYS=1: tongs in no hand and off their rack: where they are.  an earlier check, calcination k 17: they fell on the way (turn 7), the line of every turn went on without a word of them and the facts of the
    start named their place on the rack: 29 turns of looking for them."""
    from rua.isaac import tongs_rua as TG
    from rua.skills import _facts as F

    off = t.tongs_state().get("tongs_off_dock_mm")
    if os.environ.get(WAYS_ENV, "0") != "1" or off is None or off <= 1e3 * TG.dock_capture()[0] or t.inner.held(t.tg):
        return ""
    o, R = t.inner._tool_pose(t.tg)
    jaws, grip = (np.asarray(F.at(sess, _at(o, R, c)), float) for c in (t.tool.work_local, t.tool.tcp_local))
    d = jaws - grip
    down = float(np.degrees(np.arctan2(-d[2], np.hypot(d[0], d[1]))))
    lie = f"their length along yaw_deg {round(float(np.degrees(np.arctan2(d[1], d[0])))) + 0}" + ("" if abs(down) < 3.0 else f", {abs(down):.0f} deg {'down' if down > 0 else 'up'}")
    return f"the tongs are in no hand and off their rack: the place on their handles is at {_xyz(grip)}, the middle of their jaws at {_xyz(jaws)}, {lie}"


def jaws_now(sess) -> str:
    """For the line of every turn of a pick with these tongs; "" with the setting off and while no hand holds them."""
    t = getattr(sess, "tongs", None)
    if os.environ.get(JAWS_ENV, "0") != "1" or getattr(t, "out", None) is None or not t.inner.held(t.tg):
        return ""
    from rua.skills import _facts as F, _now as N

    inner, at = t.inner, lambda p: np.asarray(F.at(sess, p), float)
    h = F.holder(sess, t.tg)
    if h is None:
        return ""
    o, R = inner._tool_pose(t.tg)
    jaws, grip = at(_at(o, R, t.tool.work_local)), at(_at(o, R, t.tool.tcp_local))
    v = np.asarray([float(c) for c in inner.pose(t.obj)[0]])
    k = {"hand": h, "xyz": F.model_xyz(sess, h), "jaws": jaws, "runs": jaws - grip, "cid": t.cid}
    if t.obj in (inner.__dict__.get("tongs_hold") or {}):
        k["stand"] = (at(v), at(t.tp.handover_w))
    elif t.out.in_chamber():
        k["take"] = at(v + [0.0, 0.0, float(t.zg)])
    else:
        o_d, R_d = inner._tool_dock_now(t.tg)
        axes = lambda a, B: np.stack([at(np.asarray(a, float) + np.asarray(B, float)[:, i]) - at(a) for i in range(3)], axis=1)  # noqa: E731
        T = axes(o_d, R_d) @ axes(o, R).T                       # the turn from how they are held to how they lay, in the action frame
        w = np.array([T[2, 1] - T[1, 2], T[0, 2] - T[2, 0], T[1, 0] - T[0, 1]])
        deg = float(np.degrees(np.arctan2(np.linalg.norm(w), np.trace(T) - 1.0)))
        q = ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw")
        home = at(_at(o_d, R_d, t.tool.work_local))
        x, ypr = N.hand_for(k["xyz"], q, {"deg": deg, "about": [float(c) for c in w] if np.linalg.norm(w) > 1e-6 else None}, AS_NOW_DEG, jaws, home - jaws)
        k["home"] = (home, x, ypr)
    to = k["take"] if "take" in k else k["stand"][1] + (jaws - k["stand"][0]) if "stand" in k else None
    return jaws_words(k) + (room_words(sess, t, h, to - jaws, k["xyz"], to, jaws - grip if "take" in k else None) if to is not None else "")


STANDS_M = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)       # so much further back the robot is asked for, the nearest first
SLOPES_DEG = (5, 10, 15)                              # and so far sloping down to their jaws the tongs, the least first


def room_at(sess, t, h, x, R, shape, open_m) -> tuple:
    """Has hand h room with its grasp point at x, turned R (action frame, as the robot stands now)?  -> (the body's answer (stands_so), None | how much further back (m) the robot has room for it, the stands looked at without room (m)).  The body's own look at a goal; for the
    other stands inside HandBody.as_if.  Nothing moves."""
    ad, bs = sess.ad, sess.bs
    ask = lambda x_, R_: ad.stands_so(bs, h, [float(c) for c in x_], R_, shape, float(open_m))      # noqa: E731
    RA, oA, x, R = np.array(bs.RA, float), np.array(bs.oA, float), np.asarray(x, float), np.asarray(R, float)
    key = (h, shape) + tuple(int(round(100.0 * float(c))) for c in (*(oA + RA @ x), *oA)) + tuple(int(round(20.0 * float(c))) for c in (RA @ R).ravel())
    kept = sess.__dict__.setdefault("_tongs_room", {})
    if key not in kept:
        r, back, looked = ask(x, R), None, []
        if not r["room"] and hasattr(ad, "as_if"):
            paths = {n: str(t.inner.env.scene[n].cfg.prim_path).replace("env_.*", f"env_{int(getattr(t.inner, 'env_index', 0))}") for n in (t.tg, *((t.obj,) if t.obj in (t.inner.__dict__.get("tongs_hold") or {}) else ()))}
            yaw = float(np.arctan2(RA[1, 0], RA[0, 0]))
            for d in STANDS_M:
                o = oA + RA @ np.array([-d, 0.0, 0.0])
                with ad.as_if(bs, t.inner, t.tg, paths, at=(float(o[0]), float(o[1]), yaw)) as ok:
                    if not ok:                                              # a body that cannot be asked from there: nothing is said of that stand
                        continue
                    if ask(np.asarray(bs.RA, float).T @ (oA + RA @ x - np.asarray(bs.oA, float)), np.asarray(bs.RA, float).T @ RA @ R)["room"]:
                        back = d
                        break
                    looked.append(d)
        kept[key] = (r, back, looked)
    return kept[key]


HEADING_DEG = 20.0


def _off_heading(t, sess, runs) -> float:
    """How far (deg, seen from above) the tongs point beside the way they lie on their rack."""
    from rua.skills import _facts as F

    o, R = t.inner._tool_dock_now(t.tg)
    d = np.asarray(F.at(sess, _at(o, R, t.tool.work_local)), float) - np.asarray(F.at(sess, _at(o, R, t.tool.tcp_local)), float)
    a = float(np.degrees(np.arctan2(float(runs[1]), float(runs[0])) - np.arctan2(d[1], d[0])))
    return (a + 180.0) % 360.0 - 180.0


def room_words(sess, t, h, by, xyz, to, runs) -> str:
    """HOST2_TONGS_WAYS=1: has the hand room at the place just named, as the robot stands now; where not, the nearest stand further back from which it has, or, before the vessel is taken, the least slope of the
    tongs with which it has.  an earlier check, calcination k 17 (an earlier version, slot 66): the crucible was in the jaws and out of the chamber; the hand's place for setting it down was 62 mm inside the robot's own torso, asked for seven
    times, then the 36 turns were over; before that 20 turns for the last 13 mm down onto the crucible: with level tongs the fingers stand 15 mm inside the open door, from any stand.
    by: from where the hand is to that place; xyz: the hand now, as the text names it; to: the jaws' place; runs: from the place on the handles to the jaws, None: the tongs are not to be turned (all in the action frame)."""
    if os.environ.get(WAYS_ENV, "0") != "1" or not hasattr(sess.ad, "stands_so"):
        return ""
    from rua.host2 import hand_words as HW

    O = sess.ad.observe(sess.bs)
    H, v = O["hands"][h], (O.get("base") or {}).get("v_m")
    x, R = np.asarray(H["xyz"], float) + np.asarray(by, float), np.asarray(HW.rot(H["quat_xyzw"]), float)
    look = lambda x_, R_: room_at(sess, t, h, x_, R_, H["shape"], H["opening_m"])      # noqa: E731
    off = _off_heading(t, sess, runs) if runs is not None else 0.0        # the tongs do not point as they lie on their rack (a drive tucks the arms in: yaw_deg 136): so they do not go into the chamber
    r, back, looked = look(x, R) if abs(off) <= HEADING_DEG else (sess.ad.stands_so(sess.bs, h, [float(c) for c in x], R, H["shape"], float(H["opening_m"])), None, [])
    if r["room"]:
        return ""
    from rua.host2 import one_word as OW
    from rua.host2.step_session import thing

    stand = lambda b: "" if v is None or b is None else f"with the robot's v_m at {float(v) + b:.2f}"      # noqa: E731
    why = f"the {OW.link_words(str(r['part']))} would be {float(r.get('mm') or 0.0):.0f} mm inside {thing(r['thing'])}" if r.get("part") and r.get("thing") else "the joints do not get it there"
    said = f"; as the robot stands now that hand has no room there: {why}"
    none = f"from none of v_m {float(v) + looked[0]:.2f} to {float(v) + looked[-1]:.2f} either" if v is not None and len(looked) == len(STANDS_M) else ""
    # the place as the robot will count it there (straight back, the heading kept: what stands still is that much further ahead).  an earlier check, k 13: the line gave the place as counted now beside the stand further back; the
    # model drove there and sent the hand to the old numbers, 252 mm short and 58 mm inside the robot's torso; tongs and crucible fell
    there = lambda q, b: _xyz(np.asarray(q, float) + np.array([b, 0.0, 0.0]))      # noqa: E731
    if back is not None and v is not None:
        return f"{said}; {stand(back)} it has: the {h} hand's place, counted from the robot there, is {there(np.asarray(xyz, float) + np.asarray(by, float), back)}"
    flat, Z, turned = np.array([float(runs[0]), float(runs[1]), 0.0]) if runs is not None else np.zeros(3), np.eye(3), ""
    if abs(off) > HEADING_DEG and np.linalg.norm(flat) > 1e-6:
        c = np.radians(-off)
        Z = np.array([[np.cos(c), -np.sin(c), 0.0], [np.sin(c), np.cos(c), 0.0], [0.0, 0.0, 1.0]])
        flat = Z @ flat
        turned = f"pointing along yaw_deg {round(float(np.degrees(np.arctan2(flat[1], flat[0])))) + 0}, as they lie on their rack, and "
    if np.linalg.norm(flat) > 1e-6:
        now_ = float(np.degrees(np.arctan2(-float(runs[2]), np.linalg.norm(flat))))
        a = np.cross([0.0, 0.0, 1.0], flat / np.linalg.norm(flat))
        K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        for deg in SLOPES_DEG:
            c = np.radians(deg - now_)
            if c <= 0.0:
                if not turned:
                    continue
                c, deg = 0.0, max(0, round(now_))
            D = (np.eye(3) + np.sin(c) * K + (1.0 - np.cos(c)) * K @ K) @ Z                 # about the jaws: the hand goes up
            r2, b2, _l = look(to + D @ (x - to), D @ R)
            if r2["room"] or b2 is not None:
                y, pi, ro = (int(round(q)) + 0 for q in HW.angles(HW.quat((D @ R).tolist())))
                far = b2 is not None and v is not None
                return (f"{said}{', ' + none if none else ''}; with the tongs {turned}sloping {deg} deg down to their jaws (the least of {', '.join(str(d) for d in SLOPES_DEG[:-1])} and {SLOPES_DEG[-1]} that has room){' and ' + stand(b2) if far else ''} it has: "
                        f"the {h} hand then at {there(to + D @ (np.asarray(xyz, float) + np.asarray(by, float) - to), b2 if far else 0.0)}{' (counted from the robot there)' if far else ''}, yaw_deg {y}, pitch_deg {pi}, roll_deg {ro}")
    return said + (", " + none if none else "")


def weight_mm(t) -> float:
    """From the place on the handles to the tongs' centre of mass, along them (mm): the body's own."""
    c = t.inner.env.scene[t.tg].data.com_pos_b if hasattr(t.inner, "env") else None
    x = float(c.reshape(-1, 3)[int(getattr(t.inner, "env_index", 0)) if c.reshape(-1, 3).shape[0] > 1 else 0][0]) if c is not None else 0.5 * (float(t.tool.tcp_local[0]) + float(t.tool.work_local[0]))
    return 1e3 * abs(float(t.tool.tcp_local[0]) - x)


def lines(t, frames) -> list:
    """The step's lines on the tongs for a pick: what they are, where they are, what 'draw' does, where the vessel can stand outside, what the check asks.  Facts only."""
    from rua.isaac import tongs_rua as TG

    say = lambda p: [round(float(c), 3) for c in frames(tuple(float(c) for c in p))[1]]  # noqa: E731
    inner, k, cid, tg = t.inner, t.kit, t.cid, t.tg
    sp, st, tol = k.spec, t.tongs_state(), 1e3 * float(t.TX.JAW_TOL_M)
    o, R = inner._tool_pose(tg)
    v = np.asarray([float(c) for c in inner.pose(t.obj)[0]])
    where = "in a hand" if st["tongs_held"] else "on their rack" if st["tongs_docked"] else "off their rack, in no hand"
    grip, jaws = _at(o, R, t.tool.tcp_local), _at(o, R, t.tool.work_local)
    cap, door = TG.dock_capture(), beside_door(t, grip, frames) if st["tongs_docked"] else ""
    L = [f"The furnace's tongs {tg}: {k.label}, {1e3 * float(sp.get('length_m', 0.0)):.0f} mm long, {1e3 * float(sp.get('mass_kg', 0.0)):.0f} g, {where} now. The place on their two handles where a hand holds them "
         f"is at {say(grip)}, {1e3 * float(t.tool.grip_width_m):.0f} mm across both; the middle of their jaws is at {say(jaws)}, {1e3 * float(np.linalg.norm(jaws - grip)):.0f} mm from there.",
         f"The tongs are one stiff piece: no hand opens or closes them, the lab does. actuate with tool '{tg}' and action 'draw': the lab closes the jaws, no finger moves. {cid} is in them when the middle of the jaws is "
         f"within {tol:.0f} mm of its axis and within {tol:.0f} mm of the height {1e3 * t.zg:.0f} mm over its base, now {say(v + [0.0, 0.0, t.zg])}; it is then fixed to the tongs as it stands and goes where they go. Else "
         f"they closed on nothing. Action 'release': the lab opens the jaws and {cid} is free where it is. It is free too when no hand holds the tongs any more."]
    if k.instrument in LEAF and not st["tongs_held"]:
        act = lambda p: np.asarray(frames(tuple(float(c) for c in p))[1], float)  # noqa: E731
        L[0] += handles_line(getattr(t, "hand_shape", None), act(grip), act(jaws) - act(grip), 1e3 * float(t.tool.grip_width_m), 1e3 * float(sp.get("bar_m", 0.0065)))
        L[0] += fingers_line(getattr(t, "hand_shape", None), float(sp.get("mass_kg", 0.0)), weight_mm(t))
    on_ = str((getattr(k, "rest", None) or {}).get("handover_on") or "")
    L.append((f"Outside the chamber {cid} can stand on the furnace's open door, a work platform: " if "door" in on_ else f"Outside the furnace {cid} can stand beside it: ")
             + f"the centre of its base is then at {say(t.tp.handover_w)}." + door)
    L.append(("The check asks: " + (f"{cid} comes out of the chamber in the closed jaws, not in a hand; " if getattr(t, "out", None) is not None else "the tongs were in a hand during this step; ")) + f"at the end {cid} is in a bare hand, not in the jaws, and the tongs lie on their rack, in no hand. They go back onto it when let go within "
             f"{1e3 * cap[0]:.0f} mm and {cap[1]:.0f} deg of how they lay.")
    return L


def patient(sess, t, sample0):
    """The episode's sample(): the vessel in the jaws is let go when no hand has held the tongs for as long as the stand waits (session.TOOL_OFF_S), not at the first empty reading."""
    seen = {"at": float("-inf")}
    t.empty_looks = 0

    def sample():
        now = float(sess.sim_s)
        if t.inner.held(t.tg):
            seen["at"] = now
        elif t.obj in (t.inner.__dict__.get("tongs_hold") or {}) and now - seen["at"] < float(sess.TOOL_OFF_S):
            t.empty_looks += 1
            return
        sample0()
    return sample


def wrap(sess, tongs, cls=None):
    """rua/skills/pick/scene.py and place/scene.py, after the step's tongs episode is made.  Returns the episode; unchanged with the setting off, without an episode, with a true pair.  Never raises."""
    if tongs is None or not on() or getattr(tongs, "error", None) or getattr(tongs, "no_stroke", False):
        return tongs
    try:
        from rua.host2.room import place as PL

        tie(tongs.inner)
        tongs.tp = moved(tongs.tp, tongs.kit, PL.STATE.get("entry_T"))
        tongs.no_stroke = True
        tongs.sample = patient(sess, tongs, tongs.sample)
        if cls == "pick":
            if hasattr(sess, "max_prims"):
                sess.max_prims = max(int(sess.max_prims), CALLS)
            from . import tongs_out as TO                   # it comes out in the jaws, not in a hand

            try:
                TO.watch(tongs)
            except Exception as exc:  # noqa: BLE001 - told loudly: without it a bare hand is paid for the tongs' work
                sess.__dict__["tongs_out_error"] = f"{type(exc).__name__}: {exc}"[:300]
                print(f"[host2] tongs_out: {sess.tongs_out_error}", flush=True)
            if os.environ.get(HOLD_ENV, "0") == "1":
                from rua.skills import _facts as F

                tongs.hand_shape = F.closing(sess)
            facts0 = tongs.facts

            def facts(frames):
                try:
                    return lines(tongs, frames)
                except Exception:  # noqa: BLE001 - facts are an aid: the old ones
                    return facts0(frames)
            tongs.facts = facts
    except Exception as exc:  # noqa: BLE001
        sess.__dict__["tongs_tie_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return tongs


WAYS_ENV = "HOST2_TONGS_WAYS"
HERE_M, UNDER_M, OVER_M = 0.025, 0.020, 0.050   # a grip point this near beside the handles' middle line, no lower and no higher than that, is meant for them
ACROSS_DEG = 60.0                               # from here on a hand is said to close across them
SAID = {True: 2, False: 1}                      # so many turns are named that close across the handles, so many others: the nearest to the turn asked for


def _closes(ends, q):
    from rua.host2 import hand_words as HW
    from rua.skills import _band as B

    M = HW.rot(q)
    return B.angle(ends, [M[0][0], M[1][0]])


def _on_handles(sess, p):
    """The handles' ends when the grip point p (frame of the calls) of a refused move is meant for them; else None.  Off, another step, tongs off their rack: None."""
    from rua.skills import _band as B

    t = getattr(sess, "tongs", None)
    if os.environ.get(WAYS_ENV, "0") != "1" or getattr(t, "out", None) is None or t.inner.held(t.tg):
        return None
    e = _ends(sess, t)
    if e is None or B._beside(e[0], e[1], p) > HERE_M or not min(e[0][2], e[1][2]) - UNDER_M <= p[2] <= max(e[0][2], e[1][2]) + OVER_M:
        return None
    return e


def refused(sess, hand, p, asked):
    """HOST2_TONGS_WAYS=1: a move to the tongs' handles was refused: {"ways": [[the turn in the words of the calls, [(shape, openings m)]]], "asked": how the turn asked for closes (deg), "across": one that
    closes across them is clear}.  None: the grip point is not at the handles.  The look before took the crucible's width and no turn about the vertical, at a place 415 mm from the crucible: the one pose it named closes along
    the handles; the model took it eight times in 21 turns, no grip lifted them (calcination k 13, an earlier version).  Looked at: the ways a hand takes things with (closing.ways_of), along the handles and across them, from
    both sides each; asked of the body as the refused move was.  Each named with the angle it closes at.  Measured places and turns; which to take is not said."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _tube_ways as TW, _ways_looked as WL

    e = _on_handles(sess, p)
    if e is None:
        return None
    C, pts = F.closing(sess), F.shape_points(sess) or {}
    names = [s for s in along(C) if s in C.low_table()]
    yaw = float(np.degrees(np.arctan2(e[1][1] - e[0][1], e[1][0] - e[0][0])))
    Q = [HW.quat(HW.rot_ypr((yaw + d + 180.0) % 360.0 - 180.0, pi, ro)) for d in (0.0, 90.0, 180.0, -90.0) for _w, pi, ro in C.ways_of(hand)]
    Q = [(q, a) for q, a in ((q, _closes(e, q)) for q in Q) if a is not None]                          # (fingers straight down close neither along nor across)
    if asked is not None:
        Q = sorted((x for x in Q if TW.apart_deg(x[0], asked) > 3.0), key=lambda x: TW.apart_deg(x[0], asked))
    ways, n = [], {True: 0, False: 0}
    for q, a in Q:
        k = a >= ACROSS_DEG
        if n[k] >= SAID[k]:
            continue
        at = {s: (HW.shift(p, q, C.of_hand(pts.get(s) or C.grip_from_point(s), hand), -1.0), HW.rot(q)) for s in names}
        r = sess.ad.openings(sess.bs, hand, at) or {}
        fit = [s for s in names if r.get(s) and _room(sess, hand, at[s], s, r[s])]
        if fit:
            y, pi, ro = (int(round(c)) + 0 for c in HW.angles(q))
            w = f"yaw_deg {y}, pitch_deg {pi}, roll_deg {ro} (closing {a:.0f} deg from the length of the tongs' handles)"
            WL.keep(sess, w, at, r, fit)
            ways.append([w, [(s, r[s]) for s in fit]])
            n[k] += 1
    return {"ways": ways, "asked": None if asked is None else _closes(e, asked), "across": n[True] > 0}


def asked_only(sess, p, asked):
    """As refused() where the turn asked for itself is clear with another opening: no other turn is looked at."""
    e = _on_handles(sess, p)
    return None if e is None else {"ways": [], "asked": _closes(e, asked), "across": True}


def _room(sess, hand, at, shape, opens) -> bool:
    """The look that refuses a move has room there too (arms, trunk, head): _tube_ways._whole for any shape."""
    return not hasattr(sess.ad, "stands_so") or bool(sess.ad.stands_so(sess.bs, hand, at[0], at[1], shape, float(max(opens)))["room"])


def asked_words(d) -> str:
    """Behind the ways: how the turn asked for closes, and that none across the handles is clear."""
    a = "" if d["asked"] is None else f"the turn asked for closes {d['asked']:.0f} deg from the length of the tongs' handles (90: across them, 0: toward their ends)"
    return "; ".join(x for x in (a, "" if d["across"] else "of the turns looked at that close across the handles none stands clear from where the robot stands") if x)
