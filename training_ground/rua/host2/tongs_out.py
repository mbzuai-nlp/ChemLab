"""A crucible taken out of the furnace comes out in the tongs.  Part of HOST2_TONGS_TIE=1; default 0 = as before.

What was wrong: the check of such a pick (rua/isaac/tongs_rua.tongs_code) asks only that the tongs were in a hand at any moment of the step.  Gripped once on their rack and let go, never near the furnace,
and the crucible taken out with the bare hand: done, OK.  And the pay on the way (rua/skills/pick/reward.py) read the bare hand's lift as 0.95 of a done step, with or without the tongs.  The hand does fit in:
the model sets the same crucibles into that furnace bare-handed (run6: 43 of 48).  A person takes a hot crucible out with the tongs; that is what the step is for.

Now: what holds the crucible at the moment its axis crosses the front edge of the chamber's floor.  The jaws: as before.  Anything else (a bare hand, a push): it does not count (NOT_BY_TONGS), and the hand's
lift is worth what an open hand round it is worth.  Set back into the chamber it can be taken out anew.  In a bare hand inside the chamber: not out yet, the same.  A step that begins with the crucible outside
is not asked.  Stricter only: no try that failed is done now.  The front edge is the furnace's own (rua/host2/furnace_place.CHAMBER); another furnace than the Nabertherm L 9: as before."""
from __future__ import annotations

CODE = "NOT_BY_TONGS"
SAME = (None, "OK", "TOOL_NOT_TAKEN", "TOOL_NOT_RETURNED")          # the codes this one goes before: a spill, a thing knocked over keep their own


class Out:
    def __init__(self, t):
        self.t, self.inside, self.by = t, None, None
        self.look()

    def in_chamber(self) -> bool:
        from . import furnace_place as FP

        v = FP.in_furnace(self.t.inner, [float(c) for c in self.t.inner.pose(self.t.obj)[0]])[1]
        return v >= FP.CHAMBER["y"][0]

    def look(self) -> None:
        now = self.in_chamber()
        if now:
            self.by = None
        elif self.inside:
            self.by = "jaws" if self.t.obj in (self.t.inner.__dict__.get("tongs_hold") or {}) else "not the jaws"
        self.inside = now

    def bad(self) -> bool:
        """The crucible is out, or in a bare hand, and it was not the jaws that brought it."""
        self.look()
        return self.by == "not the jaws" or (self.inside and self.t.obj not in (self.t.inner.__dict__.get("tongs_hold") or {}) and self.t.inner.holding() == self.t.obj)


def says(cid) -> str:
    return f"{cid} came out of the chamber, or is held in it, by something else than the closed jaws: so it does not count"


def watch(t):
    """The step's tongs episode t (a pick) with this rule; t itself, unchanged, at another furnace."""
    from . import furnace_place as FP

    if getattr(t, "verb", None) != "pick" or t.kit.instrument != FP.IID:
        return t
    t.out = o = Out(t)
    sample0, readout0 = t.sample, t.readout

    def sample():
        sample0()
        o.look()

    def readout(r):
        r = readout0(r)
        if o.bad():
            r["by_tongs"] = False
            if r.get("own_code") in SAME or r.get("own_success"):
                r["own_success"], r["own_code"] = False, CODE
            if r.get("success") or r.get("code") in SAME:
                r["success"], r["code"], r["message"] = False, CODE, says(t.cid)
        return r
    t.sample, t.readout = sample, readout
    return t


def said(sess) -> str:
    """For the [target] line: the fact while it holds, else ""."""
    t = getattr(sess, "tongs", None)
    o = getattr(t, "out", None)
    return says(t.cid) if o is not None and o.bad() else ""
