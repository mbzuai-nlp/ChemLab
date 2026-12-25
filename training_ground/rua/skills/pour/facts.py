"""A pour step's facts: the source and receiver now, the source's lip and fill, the receiver's rim and opening, the amount asked and
the accepted band, how the scene's liquid model moves liquid, and the space around the receiver.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.isaac import checks as CH
from rua.isaac.step_facts import _around, _frames


def _pour(sess, ctx):
    from matterix_tasks.chemlab_embodied import pour_check as PC

    inner = sess.inner
    src, tgt = ctx.get("container"), ctx.get("receiver")
    sn, tn = CH.scene_name(inner, src), CH.scene_name(inner, tgt)
    sc = inner.scene
    lines = []
    pr = PC.profile(sc.assets[sn])
    op = PC.opening(sc.assets[tn])
    v0, basis = ctx.get("fill0") or (None, "")
    from matterix_tasks.chemlab_embodied import crosswalk as X

    sp, sq = inner.pose(sn)
    sw, sb = _frames(sess, [float(x) for x in sp])
    sbo = float(X.asset_spec(sc.assets[sn]).get("base_offset_m", 0.0))
    tbo = float(X.asset_spec(sc.assets[tn]).get("base_offset_m", 0.0))
    lines.append(f"Source {src}: body origin now world {sw}, action frame {sb}, tilt {inner.tilt_deg(sq):.1f} deg; its base is "
                 f"{sbo * 1e3:.0f} mm below the body origin along its axis.")
    if pr is not None:
        lines.append(f"Source {src} (in the hand): interior lip at {pr['z_lip'] * 1e3:.0f} mm above its base, inner lip radius "
                     f"{pr['r_lip'] * 1e3:.1f} mm; it holds {'an unknown amount' if v0 is None else '%.1f mL' % v0} ({basis}).")
    tp, _ = inner.pose(tn)
    tw, tb = _frames(sess, [float(x) for x in tp])
    if op is not None:
        lines.append(f"Receiver {tgt}: body origin now world {tw}, action frame {tb}; its rim is {op[0] * 1e3:.0f} mm above its base, its "
                     f"opening radius {op[1] * 1e3:.1f} mm; its base is {tbo * 1e3:.0f} mm below its body origin.")
    ak = PC.asked_of(ctx.get("plan") or {}, ctx.get("args"), v0, getattr(inner, "world", None), src) if v0 is not None else {}
    if ak.get("asked_ml") is not None:
        lines.append(f"Asked: {ak['asked_ml']:.1f} mL ({ak['basis']}); the read-out accepts +- {PC.band_ml(ak['asked_ml'], ak['sd']):.1f} mL.")
    else:
        lines.append(f"Asked: {ak.get('kind', 'unknown')} ({ak.get('basis', 'no fill known')}).")
    lines.append("The scene's liquid model (no particles): whenever the source reaches a new largest tilt, the liquid above the plane through "
                 "the lowest point of its inner lip leaves it (the interior below that plane keeps the rest); what leaves counts as poured "
                 "in when that lip point is above the receiver's rim and within its opening radius (horizontal distance from the receiver's "
                 f"axis), else as spilled. A first flow more than {PC.LIP_MAX_MM:.0f} mm above the receiver's rim fails (the stream splashes). "
                 "Tilting back does not take liquid back. The source must still be in the hand at the end.")
    return lines


def step_facts(sess, ctx, args):
    if ctx.get("plunger_watch") is not None:            # HOST2_SYRINGE_PLUNGER: the emptying by the plunger states its own facts
        return ctx["plunger_watch"].short_facts(sess)
    lines = _pour(sess, ctx)
    if ctx.get("receiver"):
        lines += _around(sess, ctx["receiver"])
    return lines


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF
    if ctx.get("plunger_watch") is not None:            # (HOST2_SYRINGE_PLUNGER)
        return ctx["plunger_watch"].short_facts(sess)
    return AF.pour(sess, ctx, args)
