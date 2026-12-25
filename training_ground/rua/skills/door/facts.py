"""A door / drawer / lid step's facts: the joint and its value now, the asked value and tolerance, the grip box now and at both ends
of the travel, and the direction the grip moves as the value grows.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import os

import numpy as np

from rua.isaac.step_facts import _frames
from rua.skills.part.facts import _part


def _door(sess, g, iid) -> list:
    """12-12 (EF-3e): a door / drawer / lid verb's part facts from the live scene (every task; no place map needed): the joint and its
    value now, the asked value and tolerance, the grip box at the present value, at both ends of the travel and the direction the
    grip moves as the value grows."""
    lines = _part(sess, g, iid)
    from matterix_tasks.chemlab_embodied import gestures as G

    runner = sess.inner.attach_gestures().runner
    j = g.get("joint")
    v = runner.joint_value(iid, j)
    ji = G.joint_info(iid, j) or {}
    try:
        hb = G.handle_box(iid, j)
        pl = runner.placement(iid)

        def c_at(val):
            return np.asarray(G.box_world(iid, hb["link"], hb["xyz"], hb["rpy"], hb["size"], {j: val}, pl.origin_w, pl.yaw_w)["c"], float)

        from rua.skills import _facts as AF
        lo, hi = AF.joint_range(ji, sess, iid, j)
        unit = "m" if ji.get("type") == "prismatic" else "rad"
        if v is not None:
            dv = 0.005 if unit == "m" else 0.02
            d = c_at(v + dv) - c_at(v)
            if float(np.linalg.norm(d)) > 1e-9:
                d = d / float(np.linalg.norm(d))
                _w, _b, dw, db = _frames(sess, c_at(v), d)
                lines.append(f"As {j} grows from its present value the grip moves along world {dw}, action frame {db} (unit).")
        for name, val in (("lower", lo), ("upper", hi), ("asked", g.get("target"))):
            if val is None:
                continue
            cw, cb = _frames(sess, c_at(float(val)))
            lines.append(f"At {j} = {round(float(val), 4)} {unit} ({name}) the grip centre is at world {cw}, action frame {cb}.")
    except Exception:  # noqa: BLE001
        pass
    lines.append(f"scene_graph(['{iid}:{j[:-6] if str(j).endswith('_joint') else j}']) gives the part's moving link as a point "
                 "(when a camera sees it).")
    return lines


def step_facts(sess, ctx, args):
    # 12-12 (EF-3e)
    if not sess.step.get("gesture"):
        return None
    from .judge import tolerance
    lines = _door(sess, dict(sess.step["gesture"], tol=tolerance(sess.step["gesture"])), sess.step.get("instrument"))
    return lines + rider_lines(sess, ctx)


def rider_lines(sess, ctx=None) -> list:
    """what sits in the part and goes with it (riders.py); [] without the setting or without such a thing."""
    from . import riders as RD

    s = RD.line(sess.inner, ctx) or RD.line(sess.inner, getattr(sess, "ctx", None))
    return [s] if s else []


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py), and which way the part
    starts to go, which side of the leaf the robot is on and whether its body stands in the leaf's way."""
    from rua.skills import _facts as AF
    L = AF.door(sess, ctx, args)
    if L:
        AF.safe(L, way_lines, sess)
        AF.safe(L, rider_lines, sess, ctx)
    return L


# ---------------------------------------------------------------- 12-22: the part on its way (swing.py)
def moving(sess):
    """(Part, unit's name, part's name, joint value now, asked value) of the door this step works; None: not such a step, or no description."""
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    g = (sess.step or {}).get("gesture") or {}
    iid, j = (sess.step or {}).get("instrument"), g.get("joint")
    if sess.step.get("verb_class") != "door" or not (iid and j) or g.get("target") is None:
        return None
    if getattr(sess, "_swing", None) is None:
        sess._swing = SW.load(sess.inner, iid, j, RW._lookups(sess))
        if sess._swing is not None and os.environ.get("HOST2_FITS_SHUT") == "2":
            from rua.skills.door import shutfits as SF

            SF.mark(sess, sess._swing, iid, j, g.get("unit"))
    v = sess.inner.attach_gestures().runner.joint_value(iid, j)
    if sess._swing is None or v is None:
        return None
    return sess._swing, g.get("unit") or iid, str(g.get("part") or (j[:-6] if str(j).endswith("_joint") else j)), float(v), float(g["target"])


def outward(P, v):
    """Unit vector out of the leaf's outer face: the side that comes forward as a hinged leaf opens; where that says nothing (a sash slides in its own plane) the side its
    bar or ledge stands on.  (12-22 review: the way it opens first - a column oven's door has a piece on its inner side that stands farther out than its handle.)"""
    c, R, h = P.leaf(v)
    k = int(np.argmin(h))
    n = R[:, k]
    t = P.toward(c, P.opening(v))
    if t is not None and abs(float(n @ t)) > 0.3:
        return n if float(n @ t) > 0 else -n
    if getattr(P, "grip_i", None) is not None:           # HOST2_FITS_SHUT=2: the side the grip that is named stands on (a reactor's lid hangs 94 mm into its box, its ledge stands 12 mm up)
        d = float((P.boxes(v)[P.grip_i][0] - c) @ n)
        if abs(d) > h[k]:
            return n if d > 0 else -n
    off = [float((b[0] - c) @ n) for b in P.boxes(v) if float(np.prod(b[2])) < 0.5 * float(np.prod(h)) and abs(float((b[0] - c) @ n)) > h[k]]
    return (n if max(off, key=abs) > 0 else -n) if off else n


def sides(sess, st, c_w, n, d) -> str:
    """'On its outer side now: the left hand; on its inner side: the right hand and the robot's body.'  (d: what is measured already, m in front of the outer side)"""
    c = np.asarray(sess.ad.to_action(sess.bs, c_w), float)
    na = np.asarray(sess.ad.to_action(sess.bs, c_w + n), float) - c
    at = {f"the {k} hand": float((np.asarray(h["xyz"], float) - c) @ na) for k, h in sorted((st.get("hands") or {}).items()) if h.get("xyz")}
    at.update(d)
    out = []
    for name, sg in (("outer", 1.0), ("inner", -1.0)):
        w = [k for k, q in at.items() if q * sg > 0.0]
        if w:
            out.append(f"on its {name} side: " + (", ".join(w[:-1]) + " and " + w[-1] if len(w) > 1 else w[0]))
    return "Now " + "; ".join(out) + "."


def near_grips(sess, P, v, mine, near=0.25) -> list:
    """The grip of another door / drawer of the same instrument that stands within a hand's width or so of this one's."""
    from rua.skills import _now as NW

    def bar(Q, x):
        B = Q.boxes(x)
        big = max(range(len(B)), key=lambda e: float(np.prod(B[e][2])))
        from rua.skills import _cold as CR
        if CR.on():                                                                          # HOST2_COLD_READ: the grip that the other lines tell
            from rua.host2.labtask.stand_clear import grip_index
            i = grip_index(Q)
            return None if i == big else B[i]
        r = [b for k, b in enumerate(B) if k != big]
        return max(r, key=lambda b: float(np.prod(b[2]))) if r else None
    a, out = bar(P, v), []
    if a is None:
        return out
    for name, j, Q in others(sess):
        w = other_name(name, mine)
        b = bar(Q, float(sess.inner.attach_gestures().runner.joint_value(sess.step["instrument"], j) or 0.0)) if "other" in w else None
        if b is None:
            continue
        gap = float(np.linalg.norm(b[0] - a[0]))
        if gap < near:
            size = sorted((2e3 * float(x) for x in b[2]), reverse=True)
            out.append(f"{1e3 * gap:.0f} mm from its grip stands the grip of {w}, a box of {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm centred at "
                       f"{NW.xyz(np.asarray(sess.ad.to_action(sess.bs, b[0] + np.asarray(sess._o0(), float)), float))}.")
    return out


FITS = (("forward", "left"), ("forward", "right"), ("forward", "down"), ("left", "forward"), ("right", "forward"), ("up", "forward"), ("down", "forward"))     # (fingers, palm) tried at a grip


def fits_line(sess, P, v, seen=None, opens=None, poses=None) -> list:
    """With which hand poses and openings a hand has its grip point at the middle of the part's grip and touches nothing else there: the body's own check of its hand against
    the room (bodies.HandBody.openings), only poses the arm gets to.  (12-22: a cupboard's bar stands 27 mm out of the leaf: with the fingers forward no hand has it at its grip
    point, the 27B tried that 5 times in 12 turns and was told that nothing fits; across it, the palm to the leaf, a pinch closes round it and the leaf follows the hand.)"""
    from rua.host2.labtask.stand_clear import grip_index

    B = P.boxes(v)
    i = grip_index(P)
    if i == max(range(len(B)), key=lambda k: float(np.prod(B[k][2]))):
        return []                                        # no grip of its own: the leaf itself
    at = no_grip_at(sess, P, v, B[i][0]) if i in (getattr(P, "hidden", None) or ()) else None      # HOST2_SHUT_PUSH: the piece is not in the scene; the place is
    if at is not None:
        return fits_at(sess, np.asarray(B[i][0], float), at, seen=seen) if at else []
    kw = {**({} if opens is None else {"opens": opens}), **({} if poses is None else {"poses": poses})}
    from rua.skills.door import near as NR                # HOST2_FITS_NEAR: a bar close to its leaf: no hand has room at its middle, a few mm in front of it one has
    if not NR.on():
        return fits_at(sess, np.asarray(B[i][0], float), "the middle of its grip", seen=seen, **kw)
    mine = []
    L = fits_at(sess, np.asarray(B[i][0], float), "the middle of its grip", seen=mine, **kw)
    if L and not mine:
        L = L + NR.lines(sess, B[i], outward(P, v), mine)
    if seen is not None:
        seen += mine
    return L


def _mid(w) -> float:
    """The opening in the middle of the clear ones; HOST2_OPEN_GAPS=1: the clear one nearest to it (between two clear ones may lie one that touches)."""
    m = 0.5 * (min(w) + max(w))
    return min(w, key=lambda o: (round(abs(o - m), 4), o)) if os.environ.get("HOST2_OPEN_GAPS", "0") == "1" else m


def no_grip_at(sess, P, v, c) -> str | None:
    """'[0.607, 0.101, 1.223], 3 mm over its outer side,' for the place of a piece of the leaf that is not in the scene (its modelled cartridge); None: that piece still counts as its grip; '': it is
    another piece than the one the part was held at (shutfits.mark, HOST2_FITS_SHUT=2, is off)."""
    from rua.skills import _facts as AF

    g = sess.step["gesture"]
    q = AF.part_geometry(sess, sess.step["instrument"], g["joint"], unit=g.get("unit"))
    if q.get("grip"):
        return None
    if q.get("was") and float(np.linalg.norm(np.asarray(q["was"]["c"], float) - np.asarray(c, float))) > 0.02:
        return ""
    n, (lc, lR, lh) = np.asarray(outward(P, v), float), P.leaf(v)[:3]
    over = 1e3 * (float((np.asarray(c, float) - np.asarray(lc, float)) @ n) - float(sum(abs(float(np.asarray(lR, float)[:, k] @ n)) * float(lh[k]) for k in range(3))))
    return f"{AF.at(sess, c)}, {abs(over):.0f} mm {'over' if over >= 0.0 else 'under'} its outer side,"


def fits_at(sess, p_w, where, poses=FITS, seen=None, opens=None) -> list:
    """The same for any fixed part a hand closes round: where = how the line calls the point p_w (env frame).  12-22: at a regulator's knob and a valve's wheel the 27B
    stood with its hand in 26 tries, most turns, and got no hold (0 done); nothing said how a hand gets round them."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF

    C, pts = AF.closing(sess), AF.shape_points(sess)
    if C is None or not pts or not hasattr(sess.ad, "openings"):
        return []
    p, fit, tried = [float(q) for q in sess.ad.to_action(sess.bs, np.asarray(p_w, float) + np.asarray(sess._o0(), float))], {}, set()
    for h in sess.ad.hands(sess.bs):
        for f, m in poses:
            q = HW.orientation({"fingers": f, "palm": m}, [0.0, 0.0, 0.0, 1.0])
            o = sess.ad.openings(sess.bs, h, {s: (HW.shift(p, q, C.of_hand(pts.get(s) or C.grip_from_point(s), h), -1.0), HW.rot(q)) for s in ("pinch", "power")})
            if o:                                        # (no entry: the arm does not get there)
                tried.add((f, m))
            if seen is not None:                         # which hands stand clear there, for far.held_lines: (hand, fingers, palm, grasp point, quaternion, shape, open m)
                seen += [(h, f, m, HW.shift(p, q, C.of_hand(pts.get(s) or C.grip_from_point(s), h), -1.0), q, s, _mid(w)) for s, w in (o or {}).items() if w][:1]
            if opens is not None and any((o or {}).values()):      # {(hand, fingers, palm): {shape: [openings (m)]}}, for hold_ends.lines
                opens[h, f, m] = {s: list(w) for s, w in o.items() if w}
            t = " or ".join(sess.ad.open_words(s, w) if hasattr(sess.ad, "open_words") else f"{s} open {1e3 * min(w):.0f}" + (f" to {1e3 * max(w):.0f}" if len(w) > 1 else "") + " mm"
                            for s, w in (o or {}).items() if w)
            if t:
                fit.setdefault((t, m), {}).setdefault(h, []).append(f)
    if not tried:
        return []
    said, used = [], set()
    for (t, m), who in fit.items():
        same = {}
        for h, fs in who.items():
            same.setdefault(tuple(fs), []).append(h)
            used.update((f, m) for f in fs)
        said += [f"fingers {' or '.join(fs)}, palm {m} ({' or '.join(hs)} hand): {t}" for fs, hs in same.items()]
    rest = {}
    for f, m in poses:
        if (f, m) in tried - used:
            rest.setdefault(m, []).append(f)
    rest = "; ".join(f"fingers {' or '.join(fs)}, palm {m}" for m, fs in rest.items())
    how = f"(tried: {AF.tried_mm(sess, 'open ')})"
    return [(f"With its grip point at {where} a hand touches nothing else there when it is turned so: " + "; ".join(said) + (f". Turned so it does touch something, however far open: {rest}" if rest else "")
             if said else f"With its grip point at {where} a hand touches something else there, however far open: {rest}") + f" {how}."]


def recess_lines(sess, P, v) -> list:
    """Where the housing leaves room for fingertips behind the shut leaf (the ion chromatograph's finger recess)."""
    from rua.skills import _facts as AF

    if not P.pulls(v) or float(np.linalg.norm(free_edge(P, v) - free_edge(P, P.shut))) > 1e-3 * OPEN_MM:
        return []                                        # none, or it stands open: its whole inner side is free
    L = []
    for c, R, h, room in P.pulls(v):
        s = 1.0 if P.radius(c + R[:, 1] * h[1]) > P.radius(c - R[:, 1] * h[1]) else -1.0
        e = c + s * R[:, 1] * h[1]
        L.append(f"Behind the leaf's free edge the housing has a recess for fingers: {2e3 * h[2]:.0f} mm along {AF.way(sess, R[:, 2])}, its middle at {AF.at(sess, e)}; it is open toward "
                 f"{AF.way(sess, s * R[:, 1])}, goes {2e3 * h[1]:.0f} mm in behind the leaf and leaves {1e3 * room:.0f} mm between the leaf's inner side and its floor.")
    return L


def way_lines(sess) -> list:
    from rua.skills import _facts as AF
    from rua.skills.door import far as FAR
    from rua.skills.door import swing as SW

    m = moving(sess)
    if m is None:
        return []
    st = (sess.observe() or {}).get("state") or {}
    b = st.get("base") or {}
    at = [] if b.get("v_m") is None else [f"The robot stands at u_m {b.get('u_m') or 0.0:.2f}, v_m {b['v_m']:.2f} of the station: its front {b['v_m']:.2f} m from the station's front line."]
    P, _unit, _name, v, goal = m
    at += near_grips(sess, P, v, _name)
    if P.slide or (goal - v) * P.opening(v) > 0.0:       # what is slid or opened is held or hooked at first; what is shut is pushed
        at += recess_lines(sess, P, v)
        try:
            seen = [] if FAR.on() else None
            bare = FAR.on() and P.slide and not AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit")).get("grip")
            from rua.skills.door import hold_ends as HE          # HOST2_HOLD_ENDS: what a hand ends on when it closes in those ways
            from rua.skills.door import slide_run as SR           # HOST2_SLIDE_RUN: a low knob on a leaf that slides: along which line a closing hand's digits run
            knob = SR.on() and SR.level_knob(sess, P)
            opens = {} if HE.on() or knob else None
            fits = [] if bare else fits_line(sess, P, v, seen, *([opens] if HE.on() or knob else []), **({"poses": FITS + SR.ACROSS} if knob else {}))       # (bare: a cup, a drawer without a handle: the line named the middle of one of its pieces "its grip")
            at += fits
            at += HE.lines(sess, P, v, opens) if HE.on() and len(fits) == 1 else []
            at += SR.lines(sess, P, v, opens) if knob else []
            ends = []
            if seen and P.slide:                         # HOST2_FITS_GOAL: the same holds where the asked value takes the grip
                from rua.skills.door import fits_goal as FG
                g = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit")).get("grip") if FG.on() else None
                at += (ends := FG.lines(sess, P, v, goal, seen, 2.0 * float(sorted(g["h"])[1])) if g else [])
            if FAR.on() and (bare or (fits and not seen) or len(fits) > 1 or ends):   # no closing hold stands clear at the grip (or only in front of it: near.py), or there is none
                at += FAR.push_lines(sess, P, v, goal)
            if FAR.on():
                q = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit"))
                at += FAR.held_lines(sess, P, v, goal, seen, 2.0 * float(min(q["grip"]["h"])) if q.get("grip") else None)
                at += FAR.start_lines(sess, P, v, goal, float((q.get("grip") or q.get("edge") or q["leaf"])["c"][2]))
        except Exception:  # noqa: BLE001 - a body that cannot say it: the other lines stay
            pass
    from rua.skills.door import shutfits as SF           # HOST2_FITS_SHUT: the same for a part that is asked shut, and for a grip that is its own leaf or stands little out of it
    if SF.on():
        try:
            at += SF.lines(sess, P, v, goal)
            at = SF.pushed(sess, P, v, goal, at)         # (HOST2_FITS_SHUT=2)
        except Exception:  # noqa: BLE001
            pass
    from rua.skills.door import over_edge as OE          # HOST2_OVER_EDGE: a leaf on a lying hinge that is asked shut: an open hand over its free edge
    if OE.on():
        try:
            over = OE.lines(sess, P, v, goal)
            if over:                                     # HOST2_SHUT_PUSH: one place on that side is enough, and this one names a hand's room
                from rua.skills.door import far as FAR
                at = [x for x in at if not (FAR.shutting(P, v, goal) and x.startswith(SF.PUSH))]
            at += over
        except Exception:  # noqa: BLE001
            pass
    if P.slide:
        return at
    sign = 1.0 if goal >= v else -1.0
    q = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit"))
    pt, end = AF.off_hinge(q, P.radius)
    w = "the grip" if q.get("grip") else "that edge"
    if end:                                              # a handle that turns about its own middle (a reactor's vent): its middle goes nowhere, and this line raised: all lines here were lost (run3: 22 of 22 tries)
        w = f"the end of {w} at {AF.at(sess, pt)}"
    L = [f"Toward the asked value {w} starts to move along {AF.way(sess, P.toward(pt, sign))} and arrives moving along {AF.way(sess, P.toward(P.move(pt, goal - v), sign))}."
         + (" Its other end goes the opposite way." if end else "")] if P.toward(pt, sign) is not None else []
    n = outward(P, v)
    c = P.leaf(v)[0]
    x, y, _yaw = sess.ad.base_xy_yaw(sess.bs)
    o0 = np.asarray(sess._o0(), float)
    d = {"the robot's body": float((np.array([x, y, 0.0]) - o0 - c)[:2] @ n[:2])}
    L.append(f"The leaf's outer side looks along {AF.way(sess, n)} now, its inner side the other way. {sides(sess, st, c + o0, n, d)}")
    share, met_at, what = SW.free_way(P, v, goal, SW.body_hits(sess))
    if share is not None:
        L.append("On its whole way to the asked value the leaf passes the robot's body where it stands now without meeting it." if share >= 1.0 else
                 f"The robot's body stands in the leaf's way: turned to {np.degrees(met_at):.0f} deg the leaf would meet it ({str(what).replace('_', ' ')}).")
        from rua.skills import _say_all as SA
        if SA.on():                                          # HOST2_SAY_ALL: arms and hands are left out of that sentence, and it did not say so
            L[-1] += SA.limbs_line(P, v, goal, SW.body_hits(sess, ()), SW.NOT_BODY, share >= 1.0)
            if not P.slide and " it would meet the " in L[-1] and getattr(sess.ad, "idle_arm_comes_in", bool)():          # (HOST2_IDLE_ARM)
                L[-1] += " When a turn of a hand that has hold of the leaf would bring it to the other arm, and that hand is empty, that arm comes in first by itself (as tuck does)."
    return L + at


def others(sess) -> list:
    """[(name, joint, Part)] of the other moving parts of the instrument this step works on (12-22: a cupboard's two doors have their grips 10 cm apart; a hand sent to
    one met the other, was told "its fixed body, not its door", and the model spoke of a shelf in the way)."""
    from rua.skills import _facts as AF
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    if getattr(sess, "_swing_others", None) is None:
        sess._swing_others = []
        g, iid = sess.step["gesture"], sess.step["instrument"]
        try:
            from matterix_tasks.chemlab_embodied import gestures as G

            with AF.lookups(sess, iid, g.get("unit"), g.get("joint")):
                js = [ji["name"] for ji in (G._urdf(iid)[0] or {}).values() if ji.get("type") in ("revolute", "prismatic", "continuous") and ji.get("name") != g.get("joint")]
            for j in js[:60]:
                P = SW.load(sess.inner, iid, j, RW._lookups(sess))
                if P is not None:
                    sess._swing_others.append((j[:-6] if j.endswith("_joint") else j, j, P))
        except Exception:  # noqa: BLE001 - an asset that does not describe them: they are not told apart
            pass
    return sess._swing_others


def other_name(name, mine) -> str:
    """'its other door (door_right)' beside a door, else 'its detector_cover'."""
    a, b = str(name), str(mine)
    kind = next((k for k in ("door", "lid", "drawer", "sash") if k in a and k in b), None)
    return f"its other {kind} ({a})" if kind else f"its {a}"


def other_piece(sess, p, mine) -> str | None:
    """The other moving part of the instrument a point (env) lies on, in words, or None."""
    best = (0.02, None)
    for name, j, P in others(sess):
        v = sess.inner.attach_gestures().runner.joint_value(sess.step["instrument"], j)
        B = P.boxes(float(v or 0.0))
        big = max(range(len(B)), key=lambda e: float(np.prod(B[e][2])))
        for k, (c, R, h) in enumerate(B):
            d = float(np.linalg.norm(np.maximum(np.abs((p - c) @ R) - h, 0.0)))
            if d < best[0]:
                w = other_name(name, mine)
                best = (d, f"the grip of {w}, not its {mine}" if k != big and "other" in w else f"{w}, not its {mine}")
    return best[1]


def met(sess, p_env, m=None, own=False) -> str | None:
    """Which piece of the instrument is at a point where something was met: the leaf (which side), its grip, or the part that does not move.  own: it is known to be the leaf (touched())."""
    from rua.skills import _facts as AF

    m = m or moving(sess)
    if m is None:
        return None
    P, _unit, name, v, goal = m
    p, B = np.asarray(p_env, float), P.boxes(v)
    L = [(c, R, h, (p - c) @ R) for c, R, h in B]
    d = [float(np.linalg.norm(np.maximum(np.abs(x) - h, 0.0))) for _c, _R, h, x in L]
    i = int(np.argmin(d))
    if d[i] > 0.02 and not own:
        return other_piece(sess, p, name) or f"its fixed body, not its {name}"
    c, R, h, x = L[i]
    k = int(np.argmax(np.abs(x) / np.maximum(h, 1e-6)))
    n = R[:, k] * (1.0 if x[k] >= 0 else -1.0)
    t = P.toward(p, 1.0 if goal >= v else -1.0)
    push = 0.0 if t is None else -float(n @ t)
    to = " (a push on it there moves it " + ("toward" if push > 0 else "away from") + " the asked value)" if abs(push) > 0.3 else ""
    g = getattr(sess, "_swing_grip", None)
    if g is None:
        from rua.skills import _reward as RW
        q = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit")).get("grip")
        g = sess._swing_grip = (P.move(q["c"], P.v0 - v), None) if q else (None, None)
        del RW
    g = None if g[0] is None else P.move(g[0], v - P.v0)
    big = max(range(len(B)), key=lambda e: float(np.prod(B[e][2])))
    if i != big and g is not None and float(np.linalg.norm(c - g)) < 0.02:
        return f"its {name}'s grip{to}"
    if i != big and g is not None:
        return f"a post of its {name}'s grip{to}"
    if g is not None and os.environ.get("HOST2_COLD_READ", "0") == "1" and P.radius(g) < AF.ON_HINGE_M:              # a bar that turns about its own middle has no outer side
        return f"its {name}, {1e3 * float(np.linalg.norm(p - g)):.0f} mm from the grip's middle{to}"
    o = float(n @ outward(P, v))
    side = "outer side" if o > 0.7 else "inner side" if o < -0.7 else "edge"
    return f"its {name}, {side}" + (f", {1e3 * float(np.linalg.norm(p - g)):.0f} mm from the grip's middle" if g is not None else "") + to


EDGE_MM = 40.0       # a leaf without a grip whose free edge stands this far from its shut place: once, which hand has its grip point there and touches nothing else (now_of).  12-22 22:30
#                      an earlier check: a popped oven door stands at 11 deg; the 27B went to its edge with the hand wide open (177 mm), was told "goal_inside" and stayed at 11 .. 13 deg
EDGE = (("forward", "left"), ("forward", "right"), ("left", "forward"), ("right", "forward"))
OPEN_MM = 15.0       # a leaf whose free edge stands this far from its shut place: there is room behind it


def now_of(sess) -> dict:
    """The part after a turn, for the driver's [target] line (rua/skills/_now.py): which way its grip goes from here toward the asked value, where the leaf's free
    edge is and how far that stands from its shut place, and which part of which hand presses on which piece of it.  Positions in the action frame."""
    from rua.skills import _facts as AF
    from rua.skills import _now as NW
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    m = moving(sess)
    if m is None:
        return {}
    P, _unit, _name, v, goal = m
    q, sign, d = sess.reward_mem.get("now_part") or {}, 1.0 if goal >= v else -1.0, {}
    pt = np.asarray(q["at"](v), float) if q.get("grip") or q.get("edge") else P.leaf(v)[0]
    t = P.toward(pt, sign)
    if t is not None:
        d["goes"] = AF.way(sess, t)
        from rua.skills.door import beside as BS             # (HOST2_HINGE_BESIDE=2)
        if (r := BS.goes_round(sess, P, sign, pt)):
            d["round"] = r
    if not P.slide:
        if os.environ.get("HOST2_BASE_KEEP", "0") == "1" and abs(float(P.axis[2])) > 0.9:        # the robot may have moved since the start named it
            d["hinge"] = AF.at(sess, np.array([P.point[0], P.point[1], float(pt[2])]))
        e = free_edge(P, v, float(pt[2]))
        d["edge"], d["gap_mm"] = AF.at(sess, e), 1e3 * float(np.linalg.norm(e - free_edge(P, P.shut, float(pt[2]))))
        if os.environ.get("HOST2_COLD_READ", "0") == "1" and AF.off_hinge(q, P.radius)[1]:      # a bar that turns about its own middle has no free edge ("5 mm from the hinge, 25 mm from where it shuts")
            d.pop("edge")
        if d["gap_mm"] < OPEN_MM and os.environ.get("HOST2_ROOM_AT_GOAL", "0") == "1":      # pushed shut again: how a hand gets round its edge is said anew when it stands open the next time
            sess.reward_mem.pop("edge_said", None)
        if d["gap_mm"] >= OPEN_MM:                       # it stands open: both its sides can be got at
            c, n = P.leaf(v)[0], outward(P, v)
            t = P.toward(c, sign)
            if t is not None and abs(float(n @ t)) > 0.3:
                d["side"], d["there"] = "inner" if float(n @ t) > 0 else "outer", []
                d["faced"] = _faced()                        # these are the hands in front of the leaf, not all on that side of its plane
                o0 = np.asarray(sess._o0(), float)
                ca = np.asarray(sess.ad.to_action(sess.bs, c + o0), float)
                na = np.asarray(sess.ad.to_action(sess.bs, c + o0 + n), float) - ca
                from rua.skills.door import far as FAR
                for k, h in sorted((((sess.observe() or {}).get("state") or {}).get("hands") or {}).items()):
                    if h.get("xyz") and (float((np.asarray(h["xyz"], float) - ca) @ na) < 0) == (d["side"] == "inner") and (not FAR.on() or FAR.before(sess, P, v, h["xyz"])):
                        d["there"].append(k)
                        g_ = FAR.off_leaf(sess, P, v, k)
                        if g_ is not None:
                            d.setdefault("off_leaf", {})[k] = g_
                if d["gap_mm"] >= EDGE_MM and not q.get("grip") and not sess.reward_mem.get("edge_said"):
                    sess.reward_mem["edge_said"] = True
                    try:
                        d["fits"] = fits_at(sess, e, "that free edge", EDGE)
                    except Exception:  # noqa: BLE001 - a body that cannot say it: the rest of the line stays
                        pass
                if FAR.on():                             # an open hand on its inner side: where it has room, how far round it gets
                    try:
                        d["flat"] = FAR.now_words(sess, P, v, goal, float(pt[2]))
                    except Exception:  # noqa: BLE001 - a body that cannot say it: the rest of the line stays
                        pass
    d["hands"] = [dict(h, on=[]) for h in NW.hands_from(sess, AF.at(sess, pt))]
    root, links = RW.part_links(sess.inner, {"mem": sess.reward_mem, "lookups": RW._lookups(sess)}, sess.step["instrument"], sess.step["gesture"]["joint"])
    on: dict = {}
    for c in RW.touches_of(sess)():
        if SW.on_part(c.get("prim"), root, links) and c.get("at") is not None and float(c.get("n") or 0.0) > 0.5:
            k = (c["hand"], str(c.get("link") or "").replace(c["hand"] + "_", "", 1).replace("hand_", "", 1).replace("_link", "").replace("_", " "), str(touched(sess, c.get("prim"), c["at"], m)).split(" (")[0])
            on[k] = on.get(k, 0.0) + float(c["n"])
    d["touch"] = [[*k, round(n, 1)] for k, n in sorted(on.items(), key=lambda x: -x[1])[:4]]
    return d


def free_edge(P, v, z=None):
    """The middle of the leaf's edge away from the hinge line, at height z (env frame)."""
    c, R, h = P.leaf(v)
    a = P.axis / max(float(np.linalg.norm(P.axis)), 1e-9)
    k = int(np.argmin(h))
    w = min((i for i in range(3) if i != k), key=lambda i: abs(float(R[:, i] @ a)))
    e = c + R[:, w] * h[w] * (1.0 if float((c - P.point) @ R[:, w]) >= 0 else -1.0)
    if z is not None and abs(float(a[2])) > 0.9:
        e = np.array([e[0], e[1], min(max(z, c[2] - float(np.abs(R[2]) @ h)), c[2] + float(np.abs(R[2]) @ h))])
    return e


def _digit(h, n) -> str:
    """"the right hand's middle 1" -> "the end of the right middle finger" (HOST2_ONE_WORD: these numbers are explained nowhere; run4, 16,866 turns: 568 such names in this one line)."""
    from rua.host2 import one_word as OW

    was = f"{h} hand {n}"
    said = OW.part_on_host(was)
    return f"the {h} hand's {n}" if said == was else f"the {said}"


def _faced() -> bool:
    from rua.skills.door import far as FAR

    return bool(FAR.on())


def now_text(d) -> str:
    """The words for now_of's values.  Pure."""
    from rua.skills import _now as NW
    from rua.skills.door import far as FAR

    s = ""
    if "wider" in d:
        from rua.skills.door import wide as WD
        s += ", " + WD.words(d["wider"])
    if d.get("goes"):
        s += ", from here moving along [" + ", ".join(f"{x:+.2f}" for x in d["goes"]) + "] toward the asked value"
        if d.get("value") is not None and d.get("asked") is not None:          # (12-22: "now at 87.5 deg (asked 0 deg)" was read as "87.5 deg closed, 2.5 deg remaining")
            s += f", {NW.num((1e3 if d.get('slides') else 180.0 / np.pi) * abs(d['asked'] - d['value']))} {'mm' if d.get('slides') else 'deg'} to go"
            s += FAR.inside(d)
        if d.get("round"):                                   # (HOST2_HINGE_BESIDE=2)
            from rua.skills.door import beside as BS
            s += BS.round_words(d["round"])
    if d.get("hinge") and not d.get("round"):
        s += f"; its hinge line goes through {NW.xyz(d['hinge'])}"
    if d.get("edge"):
        s += f"; the leaf's free edge at {NW.xyz(d['edge'])}, {NW.num(d['gap_mm'])} mm from where it shuts"
    if d.get("side"):
        w = d.get("there") or []
        s += (f"; a push on its {d['side']} side moves it toward the asked value, one on its {'outer' if d['side'] == 'inner' else 'inner'} side away from it; {'in front of' if d.get('faced') else 'on'} its {d['side']} side now: "
              + ("no hand" if not w else "both hands" if len(w) > 1 and not d.get("off_leaf") else
                 " and ".join(f"the {h} hand" + (f" ({d['off_leaf'][h]} mm from the leaf)" if h in (d.get("off_leaf") or {}) else "") for h in w)))
    if d.get("fits"):
        s += "; " + d["fits"][0][:1].lower() + d["fits"][0][1:].rstrip(".")
    if d.get("flat"):
        s += "; " + d["flat"]
    from rua.skills.door import push_room as PR              # HOST2_PUSH_ROOM: a part with neither grip nor edge (the Parr's vessel): the middle of it was called its grip
    s += NW._t_hands(d, d.get("what") or ("its middle" if PR.on() else "its grip"))
    if d.get("touch"):
        s += "; on it now: " + ", ".join(f"{_digit(h, n)} on {w} ({NW.num(f)} N)" for h, n, w, f in d["touch"])
    return s


def part_now(sess):
    """The joint's value before a call (rua/host2/session.py act), or None."""
    m = moving(sess)
    return None if m is None else m[3]


def action_closes(out) -> bool:
    """The call that ended with the fingers stopped, thumb and another one."""
    f = out.get("fingers_stopped") or {}
    return bool(f.get("thumb")) and any(v for k, v in f.items() if k != "thumb")


def _against(F) -> bool:
    """{"thumb": the force on it, "finger": the force on the fingers}: more than 120 deg apart, so what they touch is clamped, whichever piece of the part each one is on."""
    a, b = (F or {}).get("thumb"), (F or {}).get("finger")
    if a is None or b is None:
        return False
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return min(float(np.linalg.norm(a)), float(np.linalg.norm(b))) >= 0.3 and float(a @ b) < -0.5 * n


HEAD = {"handwheel": "the handwheel", "regulator_knob": "the adjusting knob"}      # the moved links of a gas cylinder's valve head (the lab's asset gas_cylinder_valve_head.usda)


def head_piece(c) -> str | None:
    """HOST2_PART_TOUCHED=1: the piece of a cylinder's valve head that a contact is on; None: not a valve head."""
    p = str(c.get("prim") or "").split("/")
    return None if not str(c.get("item") or p[0]).startswith("valvehead") else next((HEAD[x] for x in p if x in HEAD), "the valve's fixed body")


def digit(link) -> str | None:
    """"thumb" | "finger" | None for a link of a hand (every finger the body has; a hand with five pulls a bar with the ring and the little one too)."""
    return "thumb" if "thumb" in link else "finger" if any(f in link for f in ("index", "middle", "_ring_", "_pinky_")) else None


def on_head(sess) -> dict:
    """on_hands for a valve or regulator step, told by what the digits touch and not by what the step asks for.  The hand stood on the handwheel, 142 mm behind the adjusting knob,
    and was told "the adjusting knob is between its thumb and its fingers": it turned the wheel for 7 turns (exam 12-23, Parr k 111).  The reward has always asked the link."""
    from rua.skills import _reward as RW

    mine, by = "the handwheel" if sess.step.get("verb_class") == "valve" else "the adjusting knob", {}
    for c in RW.touches_of(sess)():
        k, w = str(c.get("link")), head_piece(c)
        f = digit(k)
        if f is not None and w is not None and c.get("at") is not None and float(c.get("n") or 0.0) >= 0.3:
            by.setdefault(c["hand"], {}).setdefault(f, set()).add(w)
    out = {}
    for h, v in by.items():
        first = lambda ws: mine if mine in ws else sorted(ws)[0]            # the step's own part before another
        both = v.get("thumb", set()) & v.get("finger", set())
        if both:
            out[h] = {"between": first(both)}
        else:
            q = [f for f, ws in v.items() if mine in ws]
            if q or len(v) == 1:
                q = q[0] if q else next(iter(v))
                out[h] = {"one_side": ["thumb" if q == "thumb" else "fingers", first(v[q])]}
            else:                                                           # the thumb on one piece, the fingers on another, none of them the step's
                out[h] = {"each_on": [first(v["thumb"]), first(v["finger"])]}
    return out


def between(sess) -> dict:
    """{hand: the fixed thing between its thumb and its fingers now} (on_hands)."""
    return {h: v["between"] for h, v in on_hands(sess).items() if "between" in v}


def on_hands(sess) -> dict:
    """{hand: {"between": the fixed thing its thumb and a finger press on now}}: the door's grip, the leaf (thumb on one side, a finger on the other), a valve's or a regulator's knob.
    with the door's bar between its fingers the state said "holding nothing" (72 of 72 times): the 27B closed again, let go, or took it for missed."""
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    m, by, F = moving(sess), {}, {}
    if m is None and os.environ.get("HOST2_PART_TOUCHED", "0") == "1" and sess.step.get("verb_class") in ("valve", "regulator"):
        return on_head(sess)
    if m is not None:
        root, links = RW.part_links(sess.inner, {"mem": sess.reward_mem, "lookups": RW._lookups(sess)}, sess.step["instrument"], sess.step["gesture"]["joint"])
    for c in RW.touches_of(sess)():
        k = str(c.get("link"))
        f = digit(k)
        if f is None or c.get("at") is None or float(c.get("n") or 0.0) < 0.3 or m is not None and not SW.on_part(c.get("prim"), root, links):
            continue
        w = str(touched(sess, c.get("prim"), c["at"], m)).split(" (")[0].split(", ") if m is not None else [str(c.get("item") or "")]
        by.setdefault(c["hand"], {}).setdefault(f, set()).add("grip" if "'s grip" in w[0] else w[1].split(" ")[0] if len(w) > 1 else w[0])
        if c.get("f") is not None:
            G = F.setdefault(c["hand"], {})
            G[f] = G.get(f, 0.0) + np.asarray(c["f"], float)
    out, one = {}, {}
    knob = f"the {'handwheel' if sess.step.get('verb_class') == 'valve' else 'adjusting knob'}"
    for h, v in by.items():
        # 12-22 21:50: a pull after which only one side still pressed on the bar (18 .. 62 N, the bar 2 .. 24 mm from the grip point) read "no longer between its thumb and its fingers", as if it had slipped out (4 of 16)
        q = [f for f, w in v.items() if ("grip" in w if m is not None else any(x.startswith("valvehead") for x in w))]
        if len(q) == 1:
            one[h] = ["thumb" if q[0] == "thumb" else "fingers", f"its {m[2]}'s grip" if m is not None else knob]
        if set(v) == {"thumb", "finger"}:
            if m is None:
                same = sorted(v["thumb"] & v["finger"])
                if same and same[0].startswith("valvehead"):
                    out[h] = knob
            elif "grip" in v["thumb"] and "grip" in v["finger"]:
                out[h] = f"its {m[2]}'s grip"
            elif {"outer", "inner"} <= v["thumb"] | v["finger"]:
                out[h] = f"the leaf of its {m[2]}"
            elif "grip" in v["thumb"] | v["finger"] and _against(F.get(h)):
                # 12-22 21:28: the fingers behind the bar, the thumb on the leaf's edge beside it: 21 of 29 grips in the training's talks after 21:14 read "holding nothing", one of them then turned the door 72 deg
                o = sorted((v["thumb"] | v["finger"]) - {"grip"})
                out[h] = f"its {m[2]}'s grip with the leaf's {o[0] + (' side' if o[0] in ('outer', 'inner') else '')}"
    return {**{h: {"one_side": x} for h, x in one.items()}, **{h: {"between": x} for h, x in out.items()}}


def pushed(sess, m, hand) -> dict:
    """{"n", "along", "goes"}: how hard and which way a hand that was stopped by the part presses on it, when that is more than 45 deg off the way the part can go there.
    in the simulator a thumb hooked on a door's bar pressed 88 N along the leaf and the door stood still; "met its door's grip with 88 N" was all a
    hand was told (the 27B stood on a door with 150 to 2729 N in 9 tries, not told which way it pressed).  A person feels which way it does not give."""
    from rua.skills import _facts as AF
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    P, _unit, _name, v, goal = m
    root, links = RW.part_links(sess.inner, {"mem": sess.reward_mem, "lookups": RW._lookups(sess)}, sess.step["instrument"], sess.step["gesture"]["joint"])
    F, at, n = np.zeros(3), np.zeros(3), 0.0
    for c in RW.touches_of(sess)():
        if c.get("hand") == hand and c.get("f") is not None and c.get("at") is not None and SW.on_part(c.get("prim"), root, links):
            f = -np.asarray(c["f"], float)
            k = float(np.linalg.norm(f))
            F, at, n = F + f, at + k * np.asarray(c["at"], float), n + k
    N = float(np.linalg.norm(F))
    t = P.toward(at / n, 1.0 if goal >= v else -1.0) if N > 5.0 else None
    if t is None or abs(float(F @ t)) > 0.7 * N:
        return {}
    return {"n": round(N), "along": AF.way(sess, F), "goes": AF.way(sess, t)}


def own_link(sess) -> str | None:
    """The link the step's joint moves (its child, without what rides on it)."""
    from rua.skills import _reward as RW

    k = sess.reward_mem.get("own_link")
    if k is None:
        from matterix_tasks.chemlab_embodied import gestures as G

        with RW._lookups(sess)():
            k = sess.reward_mem["own_link"] = str((G.joint_info(sess.step["instrument"], sess.step["gesture"]["joint"]) or {}).get("child") or "")
    return k or None


def touched(sess, prim, p_env, m) -> str | None:
    """(HOST2_MET_BODY=1, default 0 = met()): which piece of the instrument is touched, by the body the simulator's contact report names (prim), not by what is near.
    met() goes by the distance to the leaf's boxes, 20 mm: run3 + run4: a rail or pane right beside the leaf was told as the leaf (balance's top door: 103 stops, 42 of them with "a push on
    it there moves it toward the asked value": the hand pressed on glass that does not move), and the stem of a vent handle, 20 mm from the bar's boxes, as "its lid, not its vent_handle"."""
    w = met(sess, p_env, m)
    link = str(prim or "").rsplit("/", 1)[-1]
    if os.environ.get("HOST2_MET_BODY", "0") != "1" or not link or w is None:
        return w
    name, other, mine = m[2], f"not its {m[2]}" in w, own_link(sess)
    if mine is None:                                                               # (an asset that does not say which link it is: as before)
        return w
    if link == mine:
        return met(sess, p_env, m, own=True) if other else w
    if link == "base_link":
        return f"its fixed body, not its {name}"
    link = link[:-5] if link.endswith("_link") else link
    return w if other and link in w else f"{other_name(link, name)}, not its {name}"


def hit_prim(sess, out) -> str | None:
    """The body the link that ended the motion has the most force on (contact report), None: not known."""
    if out.get("contact_by") not in ("left", "right"):
        return None
    on = str(out.get("contact_on"))                                                # (the G1-D's words leave the hand's name out, the H2 Plus gives the link)
    H = [h for h in out.get("hit") or sess._hits(skip_floor=True) if h.get("body_link") in (on, f"{on}_link", f"{out['contact_by']}_{on}_link")
         and str(h.get("other") or "").split("/")[0] == str(sess.step.get("instrument"))]
    return max(H, key=lambda h: h["force_n"]).get("other_prim") if H else None


def after_call(sess, v0, out) -> dict:
    """What one call did to the part and which piece of it was met, for the feedback line (step_session.say):
    {"part": {name, was, now, unit}, "contact_part": .., "fingers_on": ..}."""
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    m = moving(sess)
    if m is None:
        return {}
    P, unit, name, v, _goal = m
    k, u = (1e3, "mm") if P.slide else (180.0 / np.pi, "deg")
    r = {"part": {"name": f"{unit}'s {name}", "was": round(k * float(v0), 1), "now": round(k * v, 1), "unit": u}} if v0 is not None else {}
    if out.get("control") == "turn":
        from rua.skills.door import far as FAR

        r.update(FAR.turn_line(sess, m, getattr(sess, "_call_now", None)))
    if out.get("contact_at") is not None and str(out.get("contact_with") or "").split("/")[0] == str(sess.step.get("instrument")):
        p = np.asarray(sess.ad.from_action(sess.bs, out["contact_at"]), float) - np.asarray(sess._o0(), float)
        r["contact_part"] = touched(sess, hit_prim(sess, out), p, m) if os.environ.get("HOST2_MET_BODY", "0") == "1" else met(sess, p, m)
        if out.get("reason") == "contact" and out.get("contact_by") in ("left", "right"):
            q = pushed(sess, m, out["contact_by"])
            if q:
                r["push_off"] = q
    if out.get("control") in ("hand", "fingers"):
        root, links = RW.part_links(sess.inner, {"mem": sess.reward_mem, "lookups": RW._lookups(sess)}, sess.step["instrument"], sess.step["gesture"]["joint"])
        by = [("thumb" if "thumb" in str(c.get("link")) else "finger", str(touched(sess, c.get("prim"), c["at"], m))) for c in RW.touches_of(sess)() if SW.on_part(c.get("prim"), root, links)
              and c.get("at") is not None and c.get("hand") == out.get("hand", c.get("hand"))]
        on = sorted({w for _f, w in by})
        if on:
            r["fingers_on"] = "; ".join(on[:2])
        if {f for f, w in by if "'s grip" in w} == {"thumb", "finger"} and action_closes(out):      # it is between them: nothing that is carried, but not nothing either
            r["between"] = f"its {name}'s grip"
        elif action_closes(out) and between(sess).get(out.get("hand")):                             # the bar at the fingers and the leaf's edge at the thumb: the same words as in the state
            r["between"] = between(sess)[out["hand"]]
        if r.get("between"):
            from rua.skills.door import held_on as HO                                               # HOST2_HELD_ON: which digit is on what, how wide the grip itself is

            r = HO.add(sess, m, out, r)
            from rua.skills.door import far as FAR                                                  # HOST2_HELD_ASKED: how far it goes round from the joints as they are now
            if FAR.asked() and r.get("between"):
                try:
                    r["between_on"] = (r.get("between_on") or "") + FAR.held_now(sess, m, out["hand"])
                except Exception:  # noqa: BLE001
                    pass
    return r
