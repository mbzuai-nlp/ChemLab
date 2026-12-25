"""A recap step's facts: the same as an uncap step's (the container, its cap, the thread model, the cap pads, the space around it;
builder in the uncap pack), with the recap read-out.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.skills.uncap.facts import _cap_step


def step_facts(sess, ctx, args):
    return _cap_step(sess, ctx, "recap")


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.isaac import checks as CH
    from rua.skills import _facts as AF
    from rua.skills import _recap_spill as RS
    L = AF.cap(sess, ctx, "recap")
    if RS.ON:                                       # HOST2_RECAP_SPILL: the judge's own limit, in a place's words
        AF.safe(L, RS.SP.line, sess, ctx, CH.scene_name(sess.inner, ctx["container"]))
    return L
