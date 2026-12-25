"""(11:22: does the policy get steps counted that a chemist would not count?): HOST2_ON_ITS_OWN=1; default 0 = as before.

What was wrong.  A container counts as put down (place), as standing where it stood (uncap, recap) and as back where it stood (swirl) while it leans on the robot's own hand: place and swirl allow 15 and
10 deg, uncap and recap 30.  Of run4's 3,586 counted steps that end with such a container on a flat place 45 ended so, 5 to 15 deg off upright; of run5's first 631 16, 13 of them among 129 uncaps: an open
bottle of methanol, styrene or sulfuric acid propped up by the fingers that let its cap go.  In 11 of those 16 the policy's last answer says it: "tilted only 8 deg (under 30)".
What it asks.  A container that stands by itself (the asset's own word, stands_upright), leans more than LEAN_DEG and has a hand of the robot against it is held up by that hand: LEANS.  A flat foot on a
flat place stands at 0 deg or falls: what holds it in between is something else.  Not asked: tubes (they stand in a holder and lean by its play), a thing the lab wants turned, a step worked with tweezers or
tongs, a container that leans with no hand on it.  It only ever takes a counted step away, never adds one.  LEAN_DEG is the number the balance's pan has (rua/host2/true_seat.py FLAT_DEG).

The second half: a pipette or a scrape takes from a container that is no bystander (the lab's list of what a step knocked over leaves the step's own container out) and that the tool's read-out does not
look at either: run5 slot 7 k 14, 5 mL out of an open bottle of isoamyl alcohol, the bottle knocked over by the pipette on its way back to the stand and lying on its side at the end: OK.  "The bottle fell
on its side but didn't spill - I'll call done."  It stands at the end, or the step is not done: TIPPED, the lab's own word and number for a container that fell (checks.TIP_KNOCK_DEG)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_ON_ITS_OWN"
ON = os.environ.get(ENV, "0") == "1"
LEAN_DEG = 5.0
NAMED_DEG = 3.0          # the live line names the hand from here on, where it stops saying "stands upright" (7 of run5's 30 leaning ends were told 3.9 to 4.9 deg last, and no hand)
CODE = "LEANS"
RULE = f" It stands on its own: a container that leans more than {LEAN_DEG:g} deg with a hand against it is held up by that hand ({CODE})." if ON else ""
CODES = (CODE,) if ON else ()
FELL = "TIPPED"
RULE_FROM = " The container it takes from stands at the end: one that leans more than 30 deg has been knocked over (TIPPED)." if ON else ""
CODES_FROM = (FELL,) if ON else ()


def by_itself(inner, n) -> bool:
    """Does this kind of thing stand on a flat place without a holder?"""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    a = (getattr(inner.scene, "assets", None) or {}).get(n)
    return bool(a) and X.asset_spec(a).get("stands_upright") is not False


def body_of(inner):
    """The session whose hands work in this scene (it gives the scene its hand_grips: rua/host2/session.py), or None.  Not the step's hold watch: only a pick and a place have one in every setting."""
    s = getattr(getattr(inner, "hand_grips", None), "__self__", None)
    return s if getattr(s, "ad", None) is not None else None


def pushes(s, names) -> dict:
    """{hand: N}: the strongest push of one part of each of the robot's hands on these bodies now; only what is felt."""
    from rua.skills._in_hand import TOUCH_N

    out = {}
    for h in s.ad.hands(s.bs):
        for m in names:
            for v in (s.ad.part_forces_w(s.bs, h, m) or {}).values():
                f = math.hypot(*(float(c) for c in v))
                if f > max(TOUCH_N, out.get(h, 0.0)):
                    out[h] = f
    return out


def held_up(inner, n, turned=False, least=LEAN_DEG) -> dict | None:
    """{"deg", "hand", "n"} of a container that leans more than least on a hand, or None.  turned: the lab wants it turned there."""
    if not ON or turned or (s := body_of(inner)) is None:
        return None
    try:
        deg = float(inner.tilt_deg(inner.pose(n)[1]))
        if not deg > least or not by_itself(inner, n):
            return None
        f = pushes(s, (n, f"{n}_cap") if inner.cap_on(n) else (n,))
    except Exception:  # noqa: BLE001 - a scene that cannot say: the older rule alone
        return None
    if not f:
        return None
    h = max(f, key=f.get)
    return {"deg": round(deg, 1), "hand": h, "n": round(f[h], 3)}


def taken_from(inner, ctx, r):
    """The read-out of a pipette or a scrape, not done when the container it took from does not stand any more."""
    if not ON or not r or not r.get("success") or not ctx.get("container"):
        return r
    try:
        from rua.isaac.checks import TIP_KNOCK_DEG, scene_name

        n = scene_name(inner, ctx["container"])
        deg = float(inner.tilt_deg(inner.pose(n)[1])) if n in inner.env.scene.keys() else 0.0
    except Exception:  # noqa: BLE001 - an instrument's vessel, or a scene that cannot say: the older rule alone
        return r
    if deg <= TIP_KNOCK_DEG:
        return r
    return dict(r, success=False, code=FELL, progress=min(0.9, float(r.get("progress") or 0.9)), message=f"{ctx['container']} has been knocked over: it leans {deg:.0f} deg")


def says(u) -> str:
    return f"it leans {u['deg']:g} deg against the {u['hand']} hand ({u['n']:.2g} N): it does not stand on its own"
