"""A base (move the robot) step's facts: the station the robot stands at now, what it holds, and the read-out.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations


def step_facts(sess, ctx, args):
    held = ctx.get("held0")
    lines = [f"The robot stands at the station {getattr(sess.inner, 'station', None)} now" + (f", holding {held}." if held else "."),
             "Read-out: the robot stands at the named station (any spot on its line) and what it held at the start is still held."]
    return lines
