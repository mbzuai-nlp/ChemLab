"""A part step's facts: the instrument joint the step moves, its type, limits and value now, the asked value and tolerance, and the
grip box.  The knob and door packs use the same builder.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.isaac.step_facts import _part_lines


def _part(sess, g, iid):
    from matterix_tasks.chemlab_embodied import gestures as G

    j = g.get("joint")
    return _part_lines(sess, iid, j, g.get("target"),
                       g.get("tol") or (G.SLIDE_TOL_M if g.get("kind") == "slide" else G.SWING_TOL_RAD))


def step_facts(sess, ctx, args):
    if not sess.step.get("gesture"):
        return None
    lines = _part(sess, sess.step["gesture"], sess.step.get("instrument"))
    return lines
