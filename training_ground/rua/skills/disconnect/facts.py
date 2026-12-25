"""A disconnect step's facts: the plug-in tube end and its socket, as the scene's plug model states them.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.isaac.step_facts import _frames


def step_facts(sess, ctx, args):
    # 12-10 (amendment PL)
    if getattr(sess, "plug", None) is None:
        return None
    lines = sess.plug.facts(lambda p, d=None: _frames(sess, p, d))
    return lines


def short_facts(sess, ctx, args):
    """(HOST2_RARE_FACTS=1; 0 = the lines above): the same step for the model of a two-handed body (rua/skills/_rare.py)."""
    from rua.skills import _rare as RA
    return RA.tubes(sess, ctx, args) if RA.on() else step_facts(sess, ctx, args)
