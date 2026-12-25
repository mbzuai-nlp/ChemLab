"""An uncap step's facts: the container and its cap now, the cap's size, the scene's thread model (grip, counted turn, capture zone,
seat) with the live numbers, the cap pads near the robot, the free space around the container, and what the read-out compares.
The recap pack uses the same builder.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import math

import numpy as np

from rua.host2 import cap_thread as _CT, cap_true as _TT
from rua.isaac import checks as CH
from rua.isaac import observe as OB
from rua.isaac.step_facts import _around, _env_i, _frames, _mm, _rule_point_m
from rua.skills import _terms as TM

FRANKA_AGENT = "robot"       # the scene key of the Franka arm (matterix chemlab_embodied ROBOT; ScrewCapCfg.agent's default)


def _hand_lines(sess) -> list:
    """The older packs' lines about the acting hand (rua/isaac/step_facts.py); none when a two-handed body acts (host2: sess.ad): those numbers
    are the build's own parked arm's (its joint ranges, its fingertips)."""
    if getattr(sess, "ad", None) is not None:
        return []
    from rua.isaac.step_facts import _hand_lines as own

    return own(sess)


def _cap(sess, cid):
    inner = sess.inner
    n = CH.scene_name(inner, cid)
    lines = []
    p, q = inner.pose(n)
    pw, pb = _frames(sess, [float(x) for x in p])
    loc, text, _ = inner.where(n)
    lines.append(f"{cid}: body origin now world {pw}, action frame {pb}; tilt {inner.tilt_deg(q):.1f} deg; it stands at {text}.")
    try:
        cp, cq = inner.pose(f"{n}_cap")
        cw, cb = _frames(sess, [float(x) for x in cp])
        lines.append(f"Its cap is its own rigid body {n}_cap; its origin now: world {cw}, action frame {cb}; on the thread now: {inner.cap_on(n)}.")
    except Exception:  # noqa: BLE001
        lines.append(f"{cid} has no separate cap body in this scene.")
    try:                                     # 12-10 (amendment CL): the cap's own size (catalog) and the pads-on-the-cap rule
        from matterix_tasks.chemlab_embodied import crosswalk as X

        spec = X.asset_spec(inner.scene.assets[n])
        cs = X.asset_spec(spec["cap"])
        cp_, _cq = inner.pose(f"{n}_cap")
        ch = float(cs.get("height_m") or 0.0)
        top_w = [float(cp_[0]), float(cp_[1]), float(cp_[2]) + ch - float(cs.get("base_offset_m") or 0.0)]
        tw_, tb_ = _frames(sess, top_w)
        lines.append(f"The cap: {2e3 * float(cs['radius_m']):.1f} mm across, {ch * 1e3:.1f} mm tall; its top centre now world {tw_}, action "
                     f"frame {tb_}. The container's body is {2e3 * float(spec.get('radius_m') or 0.0):.1f} mm across.")
    except Exception:  # noqa: BLE001
        pass
    lines += _hand_lines(sess)
    pr = inner.P(f"{n}/ScrewCap")
    cfg = getattr(pr, "cfg", None)
    if cfg is not None:
        lines += _thread_facts(sess, n, pr, cfg)
        lines.append(f"scene_graph(['cap_rule:{cid}']) returns the same count at any moment: a point at the cap's origin whose label "
                     "states the count, what is needed, on / off the thread and the rule's grip.")
    # 12-13 (round 1213_1404, IKA C 6012): every cap pad of the station (scene.cap_pads: the station's own and the scene-only ones next
    # to tray blocks / instruments whose caps cannot reach it), not only the first - the operator had no reachable pad stated
    try:
        st = getattr(inner, "station", None)
        pads = list(inner.scene.cap_pads(st)) if hasattr(inner.scene, "cap_pads") else [inner.scene.cap_pad(st)]
    except Exception:  # noqa: BLE001
        pads = []
    seen, rows = set(), []
    for pad in pads:
        try:
            if pad is None:
                continue
            obj = pad if isinstance(pad, str) else getattr(pad, "scene_obj", pad)
            if obj in seen:
                continue
            seen.add(obj)
            try:
                pp, _ = inner.pose(obj)
            except Exception:  # noqa: BLE001  (a pad with no body of its own: the place's rest point)
                pp = getattr(pad, "rest_w", None)
            if pp is None:
                continue
            ppw, ppb = _frames(sess, [float(x) for x in pp])
            rows.append((str(obj), ppw, ppb))
        except Exception:  # noqa: BLE001
            continue
    lines += cap_pad_lines(rows)
    clamps = sorted({k for k in (getattr(inner.scene, "places", {}) or {}) if "clamp" in str(k)}) if hasattr(inner.scene, "places") else []
    if clamps:
        lines.append("Clamp places of this scene: " + ", ".join(clamps[:8]) + ".")
    return lines


def cap_pad_text(obj: str, world, action, nth: int = 1) -> str:
    """One cap pad of the station as a fact.  Pure."""
    return (f"This station has {'a' if nth == 1 else 'another'} cap pad ({obj}): origin world {list(world)}, action frame "
            f"{list(action)}.")


CAP_PAD_NEAR_M = 1.5


def cap_pad_lines(rows, near_m: float = CAP_PAD_NEAR_M) -> list:
    """rows = [(scene object, world xyz, action-frame xyz)] of the station's cap pads -> fact lines: the pads within near_m of the
    robot's base now (nearest first), and how many more there are (round 1213_1440: the analysis station has 13 pads along 100 m of
    bench; the one stated before was 44.6 m from the base, the one 0.33 m away was not stated).  Pure."""
    def d(r):
        return math.hypot(float(r[2][0]), float(r[2][1]))

    near = sorted([r for r in rows if d(r) <= near_m], key=d)
    out = [cap_pad_text(r[0], r[1], r[2], i + 1) for i, r in enumerate(near)]
    far = len(rows) - len(near)
    if far:
        out.append(f"{far} {'more ' if near else ''}cap pad{'s' if far != 1 else ''} of this station {'are' if far != 1 else 'is'} "
                   f"further than {near_m:g} m from the robot's base now"
                   + ("." if near else " (none is nearer)."))
    return out


def seat_text(cid: str, seat_w, seat_b, below_top_m: float, on: bool) -> str:
    """Where a container's cap seat is (the cap's origin when it is on), world and action frame, and its height against the
    container's truth top (z_top of scene_graph / the truth object).  Pure."""
    rel = (f"{abs(below_top_m) * 1e3:.0f} mm {'under' if below_top_m < 0 else 'over'} the container's top (z_top in the scene graph "
           f"and truth objects{', the cap off' if not on else ''})")
    return (f"{cid}'s cap seat (where the cap's origin is when the cap is on the thread; the thread rule's capture zone is measured "
            f"from it along the container's axis): world {list(seat_w)}, action frame {list(seat_b)}; {rel}.")


def cap_rule_behaviour_facts(gripper_closed_m: float, tilt_deg: float, held_nowrite: bool, thread_start_m: float) -> list:
    """The thread rule's placement behaviour (caps.py ScrewCap.step, _ARMED_HELD_NOWRITE) as facts.  Pure."""
    L = []
    if held_nowrite:
        L.append(f"While the rule's grip on a cap is on, the rule does not place that cap: it is where the fingers carry it (it is not "
                 f"set on the container's axis nor onto the thread start); that grip lasts until the finger opening is "
                 f"{gripper_closed_m * 1e3:.0f} mm or more. An ungripped cap in the capture zone is set upright on the container's axis "
                 f"at the thread height ({thread_start_m * 1e3:.0f} mm over the seat at no count, lower in proportion to the count) "
                 "or higher if it is higher.")
    else:
        L.append(f"A cap in the capture zone is set upright on the container's axis at the thread height ({thread_start_m * 1e3:.0f} mm "
                 f"over the seat at no count) or higher if it is higher, gripped or not; the rule's grip lasts until the finger opening "
                 f"is {gripper_closed_m * 1e3:.0f} mm or more.")
    L.append(f"A cap off the thread whose axis is tilted {tilt_deg:.0f} deg or more from the container's axis is not in the capture "
             "zone, wherever it is: it is not set on the thread, no turn counts, and a count kept so far goes back to 0.")
    return L


_OFF_TRUE = ("the count is the turn of the CAP itself against the container, while it is gripped: clockwise adds, counter-clockwise takes off, not below 0 "       # (HOST2_CAP_TRUE_TURN)
             "(what the hand slips over the cap and what the container turns along with it count nothing)")


def count_rule_facts(unscrew_deg: float, screw_deg: float, gate: list, friction: bool) -> list:
    """12-13: the thread model's count as the rule computes it (Matterix chemsim/caps.py ScrewCap.step, with the scene's gate
    grip_force.gate_caps listed in ``gate``), as physical facts of this simulation.  Pure."""
    # 12-13 (round 1213_1252, gate trace): the hand's yaw is measured against the CONTAINER's own reference direction (caps.py
    # ScrewCap.step: _yaw_about(ee_q, axis, ref) with axis / ref from the seat pose).  The text before said the opposite ("when the
    # container turns together with the hand, the hand's turn still counts in full"): a 20 mL vial standing free turned 150 deg
    # with a 158 deg stroke and the count moved 7 deg.
    L = [("Counted turn (this simulation's thread rule): the count is the HAND's rotation about the container's axis measured "
          "RELATIVE TO THE CONTAINER - per physics step, the change of the hand's angle about that axis against the container's own "
          "reference direction - added in every physics step in which the cap is gripped (the grip above) in that step and in the "
          "step before" + ((", except in a step in which " + "; or ".join(gate)) if gate else "") + ". "
          "The cap body's own angle does not enter. When the container turns about its axis together with the hand, that part of the "
          "hand's turn does not count (a container that turns fully with the hand counts nothing); while the hand does not grip the "
          "cap, nothing counts."),
         (f"On the thread: counter-clockwise seen from above adds, clockwise subtracts, and the count never goes below 0; at "
          f"{unscrew_deg:.0f} deg the cap leaves the thread and is a free body. The count survives opening the hand, turning the open "
          "hand back and gripping again."),
         (f"Off the thread, {'sitting on it' if _CT.on() else 'held in the capture zone over the mouth (below)'}: {_OFF_TRUE + _TT.more() if _TT.on() else 'only clockwise turns of the gripping hand count (turning back takes nothing off)'}; "
          f"at {screw_deg:.0f} deg the cap is seated on the thread. The count is kept while the cap stays in the "
          "capture zone (also across release and re-grip) and goes back to 0 when the cap leaves it."),
         "The outcome of every turn and gripper primitive reports this count as the rule holds it: cap_count_deg (in the sense that counts "
         "now: cap_count_sense), cap_needed_deg, cap_gripped (the rule's grip on the cap); a turn also reports "
         "cap_container_turned_deg, how far the container itself turned about the vertical during that turn."]
    if friction:
        L.append("The thread's friction drags the container about its axis while the gripped cap turns on it (a container that nothing "
                 "holds against turning may turn with the cap, and what it turns is not counted).")
    return L


def _thread_facts(sess, n, pr, cfg) -> list:
    """12-12 (EF-3a/b): the thread model as the live scene has it: the grip-start rule with the scene's own numbers (ScrewCapCfg), the
    per-step gate of the counted turn (grip_force.gate_caps when installed on this cap), the count so far and what of it a camera sees."""
    inner = sess.inner
    e = _env_i(inner)
    gc = float(getattr(cfg, "gripper_closed_m", 0.075))
    un = float(getattr(cfg, "unscrew_rad", 2 * math.pi))
    sc_ = float(getattr(cfg, "screw_rad", un))
    L = []
    try:
        cp, cq = inner.pose(f"{n}_cap")
        ax = OB.qmat([float(c) for c in cq])[:, 2]
        g_w = np.asarray([float(c) for c in cp]) + ax * float(getattr(cfg, "cap_grasp_m", 0.0))
        gw, gb = _frames(sess, g_w)
        where_g = f"the cap's grasp point ({float(getattr(cfg, 'cap_grasp_m', 0.0)) * 1e3:.0f} mm above the cap's origin along its axis; now world {gw}, action frame {gb})"
    except Exception:  # noqa: BLE001
        where_g = "the cap's grasp point"
    rad = getattr(cfg, "grasp_radial_m", None)
    near = (f"within {_mm(cfg.grasp_radius_m)} mm along and {_mm(rad)} mm across the cap's axis of {where_g}" if rad is not None else
            f"within {_mm(cfg.grasp_radius_m)} mm of {where_g}")
    rp = _rule_point_m()
    T = TM.terms_of(sess)
    # 12-19 (body terms): caps.ScrewCap reads its grip from scene[cfg.agent] (its ee frame and finger joints).  For a body that is not
    # that arm (host2: the Franka is parked off the lab floor, no bridge), the grip rule below is not this body's: it is told that the
    # rule does not read its hands - only while the cfg names the Franka; any other agent is not established here and says nothing
    other_arm = T["thread_grip"] != "franka"
    agent = str(getattr(cfg, "agent", FRANKA_AGENT))
    if other_arm:
        if agent == FRANKA_AGENT:
            L.append(T["thread_grip"].format(agent=agent))
    else:
        L.append(f"The scene's thread model (ScrewCap) - grip: the finger opening (the two finger joints summed; {_mm(gc)} mm is this scene's "
                 f"threshold) must drop from {_mm(gc)} mm or more to under {_mm(gc)} mm in a physics step in which the pads' centre "
                 f"({rp * 1e3:.1f} mm behind the TCP along its z) is {near}; only "
                 f"then is the cap gripped, and the grip lasts until the opening is {_mm(gc)} mm or more again. Fingers that are already under "
                 f"{_mm(gc)} mm when the TCP comes to the cap, or that close while the TCP is elsewhere, start no grip.")
    gate = []
    if getattr(pr, "_eb_held_gate", False):
        try:
            from matterix_tasks.chemlab_embodied import grip_force as GF

            gate.append("the container itself is held by the scene's hold (its GraspAttach)")
            if GF.CAP_OPEN_GATE:
                gate.append("the fingers are commanded wider than they are open (an opening command)")
                if GF.CAP_SQUEEZE_GATE:
                    gate.append(f"the finger command is neither shut (under {GF.CAP_SQUEEZE_CMD_M * 1e3:.0f} mm) nor at least "
                                f"{GF.CAP_SQUEEZE_CMD_M * 1e3:.0f} mm narrower than the present opening")
                w = getattr(pr, "_eb_cap_w", None)
                gate.append(f"the fingers have closed more than {GF.CAP_OFF_M * 1e3:.0f} mm past the opening at which they first stopped "
                            "in this grip")
                if w:
                    gate.append(f"they first stopped at an opening under {GF.CAP_TOUCH_FRAC:.0%} of the cap's gripped width "
                                f"({float(w) * 1e3:.1f} mm; closed over the cap)")
            gate.append("not both finger pads are in contact with the cap's own collider (the scene's contact test)")
        except Exception:  # noqa: BLE001
            gate = []
    L += count_rule_facts(math.degrees(un), math.degrees(sc_), gate, getattr(cfg, "thread_torque_nm", None) is not None)
    try:
        on = bool(pr.on[e])
        tw = math.degrees(float(pr.twist[e]))
    except Exception:  # noqa: BLE001
        on, tw = None, None
    if on is not None:
        sr = [float(c) for c in getattr(cfg, "seat_rot", (0.0, 0.0, 0.0, 1.0))]
        off = math.degrees(math.atan2(2 * (sr[3] * sr[2] + sr[0] * sr[1]), 1 - 2 * (sr[1] ** 2 + sr[2] ** 2)))
        if on:
            L.append(f"The cap is on the thread now, {tw:.0f} deg of the {math.degrees(un):.0f} deg counted so far (the count this scene "
                     "keeps of the turns made on this cap). While it is on, the scene writes the cap onto the container's seat turned by "
                     "the count about the container's axis: in the scene graph the cap's yaw_deg minus the container's yaw_deg (both "
                     f"upright) is the count{'' if abs(off) < 0.5 else ' plus %.0f deg' % off} modulo 360 deg; the cap does not rise "
                     "on the thread as it is unscrewed.")
        else:
            L.append(f"The cap is off the thread now. Turning it back on: a cap held within {_mm(cfg.capture_radial_m)} mm of the "
                     f"container's axis, from 5 mm under to {_mm(cfg.capture_axial_m)} mm above its seat and tilted less than "
                     f"{math.degrees(float(cfg.capture_tilt_rad)):.0f} deg is on the thread start (just unscrewed, it must leave that zone "
                     f"once first); while it is gripped there{f' and {1e3 * _CT.limit_m(inner, n, cfg):.0f} mm or less above its seat, where it sits on the thread,' if _CT.on() else ''} {'the clockwise turn of the cap itself counts, net' if _TT.on() else 'only clockwise turns count'}, and at {math.degrees(sc_):.0f} deg in total it "
                     f"is seated. A cap resting there ungripped sits {float(cfg.thread_start_m) * 1e3:.0f} mm above its seat at no count "
                     "and lower in proportion to the count (on the seat at the full count). Counted so far: "
                     f"{max(0.0, -tw):.0f} deg clockwise.")
    try:                                     # 12-13: where the seat is (the cap's origin when on), against the container's truth top
        L.append(_seat_line(sess, n, cfg, on))
    except Exception:  # noqa: BLE001
        pass
    beh = cap_rule_behaviour_facts(gc, math.degrees(float(getattr(cfg, "capture_tilt_rad", math.radians(20.0)))), _held_nowrite(pr),
                                   float(getattr(cfg, "thread_start_m", 0.0)))
    if other_arm:                   # the rule's grip never holds the cap for this body: only the ungripped placement is its rule
        beh[0] = (free_cap_text(float(getattr(cfg, "thread_start_m", 0.0))) if agent == FRANKA_AGENT else None)
    L += [x for x in beh if x]
    return L


def free_cap_text(thread_start_m: float) -> str:
    """12-19: where the thread rule puts a cap in its capture zone that its grip does not hold (caps.py ScrewCap.step: armed and not
    held -> written at max(its height along the axis, thread_start x (1 - count / screw)), upright, on the axis).  Pure."""
    return (f"A cap in the capture zone that the rule's grip does not hold is set upright on the container's axis at the thread height "
            f"({thread_start_m * 1e3:.0f} mm over the seat at no count, lower in proportion to the count) or higher if it is higher.")


def _held_nowrite(pr) -> bool:
    """caps.py _ARMED_HELD_NOWRITE of the module the live ScrewCap comes from (the rule does not place a gripped cap)."""
    import sys

    mod = sys.modules.get(type(pr).__module__)
    return bool(getattr(mod, "_ARMED_HELD_NOWRITE", False))


def _seat_line(sess, n, cfg, on) -> str:
    """The seat from the live container pose and the rule's cfg seat_pos (caps.py seat_pose_w), its height against the truth top."""
    from rua.isaac import truth as TR
    from matterix_tasks.chemlab_embodied import crosswalk as X

    inner = sess.inner
    p, q = inner.pose(n)
    pw = np.asarray([float(c) for c in p])
    qw = [float(c) for c in q]
    seat_w = pw + OB.qmat(qw) @ np.asarray([float(c) for c in cfg.seat_pos])
    sw, sb = _frames(sess, seat_w)
    asset = inner.scene.assets.get(n, "")
    Tbw = np.linalg.inv(OB.T_world_base(inner))
    g = TR.body_geometry(pw.tolist(), qw, TR.shape_spec(asset, X.asset_spec(asset)), Tbw)
    cid = (getattr(inner.scene, "cid_of", {}) or {}).get(n, n)
    return seat_text(cid, sw, sb, float(sb[2]) - float(g["z_top"]), bool(on))


def _cap_step(sess, ctx, cls):
    """The uncap / recap branch of the old dispatcher (cls = 'uncap' or 'recap'): the lines, with the read-out."""
    lines = _cap(sess, ctx.get("container"))
    if ctx.get("container"):
        lines += _around(sess, ctx["container"])
        lines.append(f"scene_graph(['{ctx.get('container')}_cap']) gives the cap body when a camera sees it (its centre, size, "
                     "z_top, yaw_deg).")
    lines.append("Read-out: " + ("the cap is off the thread, out of the hand, not on the floor and not on the mouth any more; the container still stands where it "
                                 "stood, upright and out of the hand." if cls == "uncap" else
                                 "the cap is on the thread; the container still stands where it stood, upright and out of the hand."))
    return lines


def step_facts(sess, ctx, args):
    return _cap_step(sess, ctx, "uncap")


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF
    from rua.isaac import checks as CH
    from rua.skills import _spill as SP
    L = AF.cap(sess, ctx, "uncap")
    if SP.UNCAP:                                    # HOST2_UNCAP_SPILL: the judge's own limit
        AF.safe(L, SP.line_closed, sess, ctx, CH.scene_name(sess.inner, ctx["container"]))
    return L
