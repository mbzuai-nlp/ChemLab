"""A knob step's facts: the instrument joint the knob turns, its type, limits and value now, the asked value and tolerance, and the
grip box (builder in the part pack).

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.skills.part.facts import _part


def step_facts(sess, ctx, args):
    if not sess.step.get("gesture"):
        return None
    lines = _part(sess, sess.step["gesture"], sess.step.get("instrument"))
    try:                                   # what the part is when it is a collar of the gas sorption analyser (rua/host2/collar.py; facts only, nothing without that step)
        from rua.host2 import collar as CL

        lines = list(lines) + CL.facts(sess.step["gesture"])
    except Exception:  # noqa: BLE001 - the pack's own lines stay
        pass
    return lines
