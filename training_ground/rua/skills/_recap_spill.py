"""HOST2_RECAP_SPILL=1 (needs HOST2_PICK_SPILL=1; default 0 = a recap does not ask, as before): a recap whose container was tilted in the step so far that some of what it holds
ran out is not done (SPILLS), as a pick, a place and an uncap are not.

Why: a bottle that lay open, was stood up again and closed passed: the judge asked where the container stands, whether it is upright and whether the cap is on.  104 of the 125 recaps of seven tasks have a vessel with
a liquid in it by the lab's record before or after them (26 by both).

The same reading, limit and words as a pick's and a place's (_spill.py: RULE, SHORT, line, said, the pour's liquid model).  What is different: this step ends with the vessel closed, and _spill.spill() has nothing to say of
a closed one.  So the watch takes the tilt while the cap is off its thread only, and what ran out until then is still read once it is closed.  A closed bottle that lies has lost nothing by that.

Only what runs out in this step counts: the vessel that lies when the step begins counts from when it is first under its limit (_spill.SpillWatch).  How much is in it is the lab's record at the start of the step, which knows
nothing of what an earlier step spilled.  ALSO IN THE PLAN: the verb lists carry what the container holds (host2/labtask/expand.py)."""
from __future__ import annotations

import os

from . import _spill as SP

ON = SP.ON and os.environ.get("HOST2_RECAP_SPILL", "0") == "1"
RULE, SHORT = SP.RULE, SP.SHORT


class _AsOpen:
    """The simulator, as _spill reads it, with the container's cap off; still: .. and the container upright (its tilt since it is closed is not asked)."""

    def __init__(self, inner, still=False):
        self._inner, self._still = inner, still

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def cap_on(self, _n):
        return False

    def tilt_deg(self, q):
        return 0.0 if self._still else self._inner.tilt_deg(q)


class Watch(SP.SpillWatch):
    """The largest tilt while the cap is off its thread, from the moment the vessel was first under its limit (called from the body's step loop)."""

    def sample(self):
        if self.inner.cap_on(self.n):
            self.samples += 1
        else:
            super().sample()


def watch(inner, n, ctx):
    """A recap's watch, or None: the setting is off, the container has no screw cap here, or nothing can run out of it."""
    if not ON or not n or inner.cap_on(n) is None:
        return None
    w = SP.watch(_AsOpen(inner), n, ctx)
    return None if w is None else Watch(inner, n, w.limit_deg)


def spill(inner, n, ctx) -> dict | None:
    """_spill.spill's reading; of a container that is closed by now, what ran out in this step before it was (None: nothing did)."""
    if not ON:
        return None
    if not inner.cap_on(n):
        return SP.spill(inner, n, ctx)
    if ctx.get("spill_watch") is None:
        return None
    s = SP.spill(_AsOpen(inner, still=True), n, ctx)
    return dict(s, tilt_deg=round(SP._tilt(inner, n), 1)) if s and s["spills"] else None


def says(s) -> str:
    """The judge's word on a spill, as an uncap's."""
    return f"tilted {s['tilt_max_deg']:.0f} deg while its cap was off, {s['runs_out_ml']:g} of its {s['holds_ml']:g} mL ran out"


def now(sess, n) -> dict | None:
    """The numbers for the line after each reply (_spill.said): what ran out, now or earlier in the step; None: nothing."""
    s = spill(sess.inner, n, sess.ctx)
    return dict({k: s[k] for k in ("holds_ml", "runs_out_ml", "from_deg", "tilt_max_deg", "before")}, **({"closed": True} if sess.inner.cap_on(n) else {})) if s and s["spills"] else None


def said(s, ml) -> str:
    """now()'s numbers in words: _spill.said, and for a vessel that is closed by now the same without "it is open"."""
    if s.get("closed"):
        return f"; tilted {s['tilt_max_deg']:.0f} deg while it was open in this step, {ml(s['runs_out_ml'])} of its {ml(s['holds_ml'])} mL ran out (from {s['from_deg']:.0f} deg on)"
    return SP.said(s, ml)
