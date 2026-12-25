"""A pipette step's facts: the tool, its strokes and their work points measured from the containers as they stand now, and the space
around each container worked in.  The scrape pack uses the same builder.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import numpy as np

from rua.isaac.step_facts import _around, _frames


def tool_holders(tu) -> list:
    """The containers a tool verb works in (each stroke phase's holder), once each, in the order of the strokes."""
    out = []
    for tp in getattr(tu, "plans", None) or []:
        for ph in getattr(tp, "phases", None) or []:
            c = getattr(getattr(ph, "holder", None), "cid", None)
            if c and c not in out:
                out.append(c)
    return out


def _tool_live(sess, lines) -> list:
    """12-12 (EF-3c): the tool verb's stroke work points measured from the containers as they stand NOW (the scene's work check
    measures from the container's live base: skills_tools._work_check), with the receiving / source mouth's size; replaces
    tool_rua.ToolUse.facts' 'a good working point' lines, which are planned from the holder's recorded base."""
    tu = sess.tooluse
    inner = sess.inner
    if getattr(tu, "error", None) or not getattr(tu, "plans", None):
        return lines
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied import skills_tools as STL
    from matterix_tasks.chemlab_embodied import tools as T

    out = [x for x in lines if not (str(x).startswith("Stroke ") and "a good working point" in str(x))]
    k_read = next((i for i, x in enumerate(out) if str(x).startswith("Read-out")), len(out))
    new = []
    for k, tp in enumerate(tu.plans):
        if tp is None:
            continue
        for ph in tp.phases:
            h = ph.holder
            obj = inner.scene.containers.get(h.cid)
            if obj is not None:
                cp, _cq = inner.pose(obj)
                spec = X.asset_spec(inner.scene.assets[obj])
                base = np.array([float(cp[0]), float(cp[1]), float(cp[2]) - float(spec.get("base_offset_m", 0.0))])
                src = "as it stands now"
            else:
                base = np.asarray([float(c) for c in h.base_w])
                src = "its recorded place (no body of it in this scene)"
            W = base + (np.asarray([float(c) for c in ph.W]) - np.asarray([float(c) for c in h.base_w]))
            ww, wb = _frames(sess, W)
            bw, bb = _frames(sess, base)
            inn = T.interior(h.type_id)
            lo, hi = STL.WORK_TOL[ph.name]
            if ph.name == "aspirate":
                band = (f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm under the liquid surface, above the floor, horizontally within the inner wall's "
                        f"radius at that height, tool axis within 8 deg of vertical")
            elif ph.name == "scoop":
                band = f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm into the solid's surface (or on the floor), horizontally within the inner wall's radius"
            else:
                lim = (min(inn.box) if inn.box else inn.mouth_r()) + (0.0 if ph.name == "dispense" else 0.002)
                band = (f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm below the rim, horizontally within {lim * 1e3:.1f} mm of the base centre's "
                        "vertical line" + (", tool axis within 47 deg of vertical" if ph.name == "dispense" else ""))
            mouth = (f"inner box {[round(c * 1e3, 1) for c in inn.box]} mm" if inn.box else
                     f"mouth (narrowest inner radius near the top) {inn.mouth_r() * 1e3:.1f} mm, inner radius at the floor "
                     f"{inn.r_in(inn.floor) * 1e3:.1f} mm")
            new.append(f"Stroke {k + 1} {ph.name} in {h.cid}: the scene's work check measures the working point from {h.cid}'s base "
                       f"centre ({src}: world {bw}, action frame {bb}); its rim is {inn.top * 1e3:.1f} mm above that base, its cavity "
                       f"{mouth}. A good working point is world {ww}, action frame {wb}; accepted: {band}.")
    return out[:k_read] + new + out[k_read:]


def _tool_step(sess):
    """The pipette / scrape branch of the old dispatcher (amendment TL): the lines."""
    lines = sess.tooluse.facts(lambda p, d=None: _frames(sess, p, d))
    try:
        lines = _tool_live(sess, lines)                                                 # 12-12 (EF-3c)
    except Exception as exc:  # noqa: BLE001
        lines.append(f"(live work points not available: {type(exc).__name__}: {str(exc)[:160]})")
    for c_ in tool_holders(sess.tooluse):                                               # 12-13 (wave 2)
        lines += _around(sess, c_)
    return lines


def step_facts(sess, ctx, args):
    if getattr(sess, "tooluse", None) is None:
        return None
    return _tool_step(sess)


def short_facts(sess, ctx, args):
    """12-22: the same step for a two-handed body of the training ground: short lines, action frame only (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF

    tu = getattr(sess, "tooluse", None)
    if tu is not None and hasattr(tu, "short_facts"):            # 12-22: the two-hand syringe draw states its own facts (rua/host2/syringe_hand.py)
        return tu.short_facts(sess)
    return AF.tool(sess, ctx, args) if tu is not None else None
