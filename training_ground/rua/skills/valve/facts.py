"""A valve step's facts: where the gas cylinder's valve handwheel is, its axis, size and present reading, how its joint behaves, the
hand's reach and wrist range, and what the read-out compares.  The regulator pack uses the same builder for the regulator knob.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import math

import numpy as np

from rua.isaac.step_facts import _frames
from rua.skills.uncap.facts import _hand_lines
from rua.skills import _terms as TM


def _cylinder(sess, cid, part):
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH
    from matterix_tasks.chemlab_embodied import scene_more as SMO

    inner = sess.inner
    T = TM.terms_of(sess)
    sc = inner.scene
    asset = (getattr(sc, "cylinders", {}) or {}).get(cid, (None,))[0]
    if asset is None:
        return [f"{cid} is not a hosted gas cylinder of this scene: it has no valve head to turn."]
    o, yaw = sc.cylinder_pose(cid)
    parts = SMO.cylinder_parts(asset)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    key = "handwheel" if part == "handwheel" else "knob"
    pc = np.asarray(o, dtype=float) + Rz @ np.asarray(parts[key], dtype=float)
    ax = np.array([0.0, 0.0, 1.0]) if part == "handwheel" else Rz @ np.asarray(parts["knob_axis"], dtype=float)
    pw, pb, aw, ab = _frames(sess, pc, ax)
    v = CVH.joint_value(inner, cid, part)
    what = "valve handwheel" if part == "handwheel" else "regulator adjusting knob"
    lines = [f"The {what} of {cid}: a {CVH.DIAMETER_M[part] * 1e3:.0f} mm cylinder; its centre now: world {pw}, action frame {pb}; its axis "
             f"(pointing out of the valve head): world {aw}, action frame {ab}."]
    if part == "handwheel":
        lines.append("handwheel_joint (revolute about that axis, 0 .. 720 deg): positive = counter-clockwise seen from above = opening. "
                     f"It reads {'unknown' if v is None else '%.1f deg' % math.degrees(v)} now. No spring: viscous damping only, it stays "
                     "where the hand leaves it; it turns only when something turns it.")
    else:
        lines.append("regulator_knob_joint (revolute, 0 .. 1800 deg): positive = clockwise seen from the front (looking against the axis "
                     f"above) = outlet pressure up. It reads {'unknown' if v is None else '%.1f deg' % math.degrees(v)} now. No spring: "
                     "viscous damping only.")
    if part == "handwheel":
        rd, rt = SMO.cylinder_wheel_rim(asset)
        lines.append(f"The handwheel's rim: {rd * 1e3:.0f} mm across, {rt * 1e3:.0f} mm thick, its mid-height = the centre above. Under it the "
                     f"valve block (50 x 50 mm): the block's top is {(CVH.RIM_CENTRE_M - CVH.VALVE_BODY_TOP_M) * 1e3:.0f} mm under the rim's "
                     "mid-height" + T["valve_block_tail"])
    else:
        lines.append(f"The knob is the front-most part of the regulator; the regulator body ({'gauges, outlet'}) sits behind it along the axis.")
    # 12-13: the TCP is the IK point (the pads' centre + IK_BODY_OFFSET_EXTRA_M along its z), not the pads' centre: the reach from the
    # scene's own numbers (gestures.END_BEYOND_IK_M, the finger spec), plus the last joint's range and position
    hl = _hand_lines(sess)
    lines += hl + ([T["fingers_open"]] if T["fingers_open"] else [])
    lines.append(f"scene_graph(['{cid}:{part}']) gives this part (when a camera sees it); its yaw_deg is its turn about its own axis "
                 "from its zero mark NOW, in degrees (the joint reading above, measured again).")
    lines.append(f"The cylinder body and the valve head are fixed in the cylinder stand / cabinet (seat {sc.cylinders[cid][1]}). "
                 + T["valve_turns"])
    return lines


def _cylinder_step(sess, ctx, args, cls):
    """The valve / regulator branch of the old dispatcher (cls = 'valve' or 'regulator'): the lines, with the read-out."""
    lines = _cylinder(sess, args[0], "handwheel" if cls == "valve" else "knob")
    if cls == "valve" and ctx.get("sense", 1) < 0:
        from .judge import SHUT_RAD
        lines.append(f"Read-out: the wheel must end within {math.degrees(SHUT_RAD):.0f} deg of its closed stop (joint 0), however far it has to turn for that.")
        return lines
    lines.append("Read-out: the part's joint must have turned at least 72 deg (0.8 of a quarter turn) in the asked sense since the step "
                 f"began ({'up' if ctx.get('sense', 1) > 0 else 'down'} here).")
    return lines


def step_facts(sess, ctx, args):
    if not args:
        return None
    return _cylinder_step(sess, ctx, args, "valve")


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF
    L = AF.valve(sess, ctx, args)
    if L and len(L) > 1:                                              # how a hand gets round the wheel, as at a door's bar
        AF.safe(L, _fits, sess, args[0], (ctx or {}).get("sense", 1) > 0)
    return L


def part_now(sess):
    """HOST2_RARE_SAYS: the count of the [target] line now (deg turned toward the asked side since the step began), for what one call did to it; None: not known."""
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    c = sess.ctx
    v = CVH.joint_value(sess.inner, c.get("cylinder"), c.get("part")) if c.get("cylinder") else None
    return None if v is None or c.get("joint0") is None else math.degrees(float(v) - float(c["joint0"])) * float(c.get("sense") or 1)


def after_call(sess, v0, out) -> dict:
    """{"part": {name, was, now, unit}} for the feedback line (step_session._part_moved), as a door's."""
    v = part_now(sess)
    if v is None or v0 is None:
        return {}
    return {"part": {"name": f"the {'handwheel' if sess.ctx.get('part') == 'handwheel' else 'adjusting knob'}'s turn", "was": round(float(v0), 1), "now": round(v, 1), "unit": "deg"}}


def _fits(sess, cid, opens=True):
    asset = (getattr(sess.inner.scene, "cylinders", {}) or {}).get(cid, (None,))[0]
    if asset is None:
        return []
    from matterix_tasks.chemlab_embodied import scene_more as SMO

    from rua.skills import _facts as AF
    from rua.skills.door.facts import fits_at
    from rua.skills.valve import holds as HO

    o, yaw = sess.inner.scene.cylinder_pose(cid)
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(o, float) + np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(SMO.cylinder_parts(asset)["handwheel"], float)
    seen = [] if HO.on() else None                                    # how far round each of them goes with the wheel (valve/holds.py)
    L = fits_at(sess, p, "the wheel's middle", (("forward", "left"), ("forward", "right"), ("forward", "down"), ("left", "down"), ("right", "down"), ("down", "forward")), seen)
    if L and seen:
        AF.safe(L, HO.line, sess, sess.ad.to_action(sess.bs, p + np.asarray(sess._o0(), float)), seen, opens)
    return L
