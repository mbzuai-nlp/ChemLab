"""A regulator step's facts: where the gas cylinder regulator's adjusting knob is, its axis, size and present reading, how its joint
behaves, the hand's reach and wrist range, and what the read-out compares (the builder lives in the valve pack).

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.skills.valve.facts import _cylinder_step, part_now  # noqa: F401 (part_now: host2/session._part_note)
from rua.skills.valve.facts import after_call as _after_call


def _gauges(L, sess, cid):
    """(HOST2_REG_GAUGE; 0, the default: no line): what the regulator's two gauges read now, to half a mark (rua/host2/reg_gauge.py)."""
    from rua.host2 import reg_gauge as RGG

    if L is not None and RGG.on():
        from rua.skills import _facts as AF

        AF.safe(L, RGG.fact_lines, sess.inner, cid)
    return L


def after_call(sess, v0, out) -> dict:
    """host2/session._part_note: what one call did to the knob.  12-23 (HOST2_REG_GAUGE): and what the outlet gauge reads after it; without the switch the valve pack's line as it was."""
    d = _after_call(sess, v0, out)
    if d.get("part"):
        from rua.host2 import reg_gauge as RGG

        d["part"]["unit"] += RGG.after_words(sess.inner, sess.ctx.get("cylinder"))
    return d


def step_facts(sess, ctx, args):
    if not args:
        return None
    return _gauges(_cylinder_step(sess, ctx, args, "regulator"), sess, args[0])


def short_facts(sess, ctx, args):
    """12-22: the knob as the valve's wheel is told to the model of a two-handed body (rua/skills/_facts.valve): place, axis, size, how far it stands, what is asked,
    what stands round it and whether a hand gets there."""
    if not args:
        return None
    import math

    import numpy as np
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH
    from matterix_tasks.chemlab_embodied import scene_more as SMO

    from rua.skills import _facts as AF

    cid, sc = args[0], sess.inner.scene
    asset = (getattr(sc, "cylinders", {}) or {}).get(cid, (None,))[0]
    if asset is None:
        return [f"{cid} is not a hosted gas cylinder of this scene: it has no regulator to set."]
    o, yaw = sc.cylinder_pose(cid)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    parts = SMO.cylinder_parts(asset)
    p, ax = np.asarray(o, float) + Rz @ np.asarray(parts["knob"], float), Rz @ np.asarray(parts["knob_axis"], float)
    v, dia = CVH.joint_value(sess.inner, cid, "knob"), float(CVH.DIAMETER_M["knob"])
    up = (ctx or {}).get("sense", 1) > 0
    from rua.host2 import turn_words as TW                                   # 12-23 an earlier check
    L = [f"The adjusting knob of the regulator on {cid}: a round knob {1e3 * dia:.0f} mm across, its middle at {AF.at(sess, p)}; it turns about the line through that point along {AF.way(sess, ax)} "
         "(pointing out of the regulator), and it is the front-most part of the regulator.",
         f"It stands at {'an unknown angle' if v is None else '%.0f deg' % math.degrees(v)} now (its range 0 to 1800 deg). Asked: at least 72 deg {'clockwise' if up else 'counter-clockwise'} seen from its "
         f"front{TW.way(not up, AF.way(sess, ax))} ({'outlet pressure up' if up else 'outlet pressure down'}), counted from the start of the step. No spring: it stays where it is left and turns only as far as something turns it."]
    from rua.skills.regulator import pressure as PR                          # (HOST2_REG_PRESSURE)
    if PR.MODE and (w := PR.asked_words(sess.inner, ctx)):
        a, b = L[1].index("Asked: "), L[1].index(". No spring")
        up = PR.here(sess.inner, ctx)["up"] > 0
        L[1] = L[1][:a] + w + f". {'Clockwise' if up else 'Counter-clockwise'} seen from its front{TW.way(not up, AF.way(sess, ax))} the outlet pressure goes {'up' if up else 'down'}" + L[1][b:]
    _gauges(L, sess, cid)
    AF.safe(L, AF.around_line, sess, p, 0.5 * dia, 0.15, 0.045, "the knob")
    AF.safe(L, AF.reach_line, sess, p, "the knob's middle")
    from rua.skills.door.facts import fits_at
    from rua.skills.regulator import holds as HO                             # HOST2_KNOB_HOLDS: the ways in which the CLOSED hand ends on the knob alone, instead of those where it stands clear open
    n = len(L)
    if HO.on():
        AF.safe(L, HO.lines, sess, p, ax, up)
    if len(L) == n:
        AF.safe(L, fits_at, sess, p, "the knob's middle", (("forward", "left"), ("forward", "right"), ("forward", "down"), ("forward", "up"), ("left", "forward"), ("right", "forward")))
    AF.safe(L, AF.front_line, sess, p, AF.at(sess, p)[2] + 0.5 * dia, "the knob", ())
    return L
