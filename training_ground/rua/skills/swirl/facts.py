"""A swirl step's facts: where the container is and whether it is in the hand, what counts as a swirl, and the read-out.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import os

from rua.isaac.step_facts import _frames


def _start() -> str:
    """(goes with HOST2_CIRCLE=1, default 0 = nothing): how the sum begins.  A way has no direction before its first STEP_MIN_MM: a level circle of 5 mm radius and more reads 0.01 to
    0.19 turns low, in the reckoning and in the plays (2.88 to 2.99 of 3): 2 rounds asked of circle() read under 2."""
    from rua.skills.swirl import judge as J

    if os.environ.get("HOST2_CIRCLE", "0") != "1" or not J.COUNT or J.STEP != 3.0:            # the 0.2 is reckoned for a direction read every 3 mm
        return ""
    return f" The direction is read every {J.STEP:.0f} mm of way, so the first {J.STEP:.0f} mm have none yet: the sum of a level circle can read up to 0.2 turns less than was drawn."


def step_facts(sess, ctx, args):
    # 12-10 (amendment SW)
    if ctx.get("swirl_watch") is None:
        return None
    from rua.isaac import checks as CH

    w = ctx["swirl_watch"]
    p, q = sess.inner.pose(w.n)
    pw, pb = _frames(sess, [float(c) for c in p])
    now = w.held0 or getattr(w, "begun_held", False)          # a held start (heldstart.py) has it in the hand and the count at 0
    lines = [f"{ctx.get('container')} ({'in the hand now' if now else 'standing, not in the hand'}): body origin world {pw}, "
             f"action frame {pb}, tilt {float(sess.inner.tilt_deg(q)):.1f} deg.",
             f"A swirl counts while the container is in the hand: the turn of its horizontal direction of travel, summed, is at "
             f"least {CH.SwirlWatch.REVS_MIN:.0f} full turns (360 deg each) with its path spanning at least "
             f"{CH.SwirlWatch.SPAN_MIN_MM:.0f} mm in both horizontal directions and its tilt under {CH.SwirlWatch.TILT_MAX_DEG:.0f} deg "
             "throughout (back-and-forth motion does not count)." + _start() + " The mixing time is not part of this check.",
             "Read-out: swirled as above, and then " + ("the container still in the hand, under 20 deg tilt." if w.held0 else
                                                         "the container back where it stood (within 30 mm), upright (under 10 deg) and out of the hand.")]
    return lines


def short_facts(sess, ctx, args):
    """(HOST2_RARE_FACTS=1; 0 = the lines above): the same step for the model of a two-handed body (rua/skills/_rare.py)."""
    from rua.skills import _rare as RA
    return RA.swirl(sess, ctx, args) if RA.on() else step_facts(sess, ctx, args)
