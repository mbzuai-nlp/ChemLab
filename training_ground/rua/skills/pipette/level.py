"""HOST2_DRAW_LEVEL; default 0 = as before.

What was wrong.  A draw counted whole when the tip's end stood 1 to 6.5 mm under the liquid's surface, however far the surface falls while the load is taken.  3 mL out of a 15 mL tube lower it by
16.5 mm: with the tip 1.9 mm under it 0.34 mL are taken, then air.  9.9 mL out of the 100 mL bottle lower it by 4.7 mm.  run5: 2 of 73 counted pipettings, run4: 3 of 146 (and 8 loads of tries that were not counted).
What a person does.  The tip follows the surface down (Eppendorf Research plus, 4.3: it is to stay 2 to 4 mm under it, 3 to 5 at 1 to 10 mL).
What counts now (1).  A draw takes what stands above the tip's end, no more.  Less than the load: that part is in the tip, the surface stands at the tip's end, the draw place has come down with it, and
the next draw takes up from there; the load is whole when its parts are.  The lab's limits (1 to 6.5 mm, 8 deg, inside the wall) are asked of every draw, against the surface as it is then: nothing is
looser.  A part let out before the load is whole is lost wherever it is let out, as a whole load let out over its own vessel is (18:55; the first version put it back into its own vessel without a
fault: a try that is lost today would have gone on).
Within REACH_ALL_M of the floor a tip takes what there is: the last film runs to it.  A load short by SHORT (1 %) is whole.
Everything here is the ledger's volume and the vessel's own shape (tools.interior): the scene has no liquid."""
from __future__ import annotations

import contextlib
import math
import os

ENV = "HOST2_DRAW_LEVEL"
SHORT = 0.01                                    # the maker's systematic error at 1 to 10 mL is 0.6 to 3 %
REACH_ALL_M = 0.001
SAY_MM = 1.0                                    # a load that lowers the surface by less than the least dip is never short: nothing is said


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def volume(inn, z) -> float:
    """m3 in the vessel up to the height z over its base: the inverse of its own level() (tools.Interior), the same steps summed up."""
    z = min(float(z), float(inn.top))
    if z <= inn.floor:
        return 0.0
    if inn.vtable:
        t = inn.vtable
        for (z0, v0), (z1, v1) in zip(t, t[1:]):
            if z <= z1:
                return v0 if z1 - z0 < 1e-12 else max(0.0, v0 + (v1 - v0) * (z - z0) / (z1 - z0))
        return t[-1][1]
    if inn.box:
        return 4 * inn.box[0] * inn.box[1] * (z - inn.floor)
    h, v, dz = inn.floor, 0.0, 0.0005
    while h < z - 1e-12:
        step = min(dz, z - h)
        v += math.pi * inn.r_in(h + dz / 2) ** 2 * step
        h += dz
    return v


def load_m3(tu) -> float:
    """One load of the step (m3), as the lab shares it out (tools.strokes_of)."""
    f = tu.full or {}
    return float(f.get("volume_m3") or f.get("asked_m3") or 0.0) / max(1, int(tu.strokes))


def surface(ph) -> float | None:
    """The surface over the vessel's base now (m)."""
    return None if ph is None or ph.level_z is None else float(ph.level_z) - float(ph.holder.base_w[2])


def ours(tu, ph) -> bool:
    return on() and getattr(tu, "verb", None) == "pipette" and getattr(ph, "name", None) == "aspirate" and surface(ph) is not None and load_m3(tu) > 0.0


def part(tu) -> dict | None:
    """{"m3", "of", "k", "fell"} of the load that is only begun; None: no such load."""
    p = getattr(tu, "part_load", None)
    return p if p and p["k"] == int(tu.done_strokes) and not tu.loaded else None


def share(tu) -> float:
    p = part(tu) if on() else None
    return min(1.0, p["m3"] / p["of"]) if p else 0.0


def falls_mm(tu, ph) -> float:
    """How far what is still to be taken of this load lowers the surface."""
    inn, z = tu.T.interior(ph.holder.type_id), surface(ph)
    p = part(tu)
    return 1e3 * (z - inn.level(max(0.0, volume(inn, z) - load_m3(tu) + (p["m3"] if p else 0.0))))


def _lower(ph, dz):
    ph.level_z = float(ph.level_z) - dz
    ph.W = (*ph.W[:2], float(ph.W[2]) - dz)


@contextlib.contextmanager
def by_level(tu):
    """While an actuate runs: the scene's own work check of a draw is asked first; where it says yes, what stands above the tip's end is taken."""
    k, ph = int(getattr(tu, "done_strokes", 0) or 0), None
    if on() and getattr(tu, "verb", None) == "pipette" and hasattr(tu, "phase") and not getattr(tu, "error", None):
        ph = tu.phase(k, "draw")
    inner = getattr(tu, "inner", None)
    if ph is None or not ours(tu, ph) or not hasattr(inner, "_work_check"):
        yield
        return
    said, n0 = {}, len(tu.events)
    own, before = "_work_check" in vars(inner), inner._work_check

    def check(name, tool, ph_, *a, **kw):
        c = before(name, tool, ph_, *a, **kw)
        if ph_ is not ph or tu.loaded or not isinstance(c, dict) or not c.get("ok"):
            return c
        inn, z, of = tu.T.interior(ph.holder.type_id), surface(ph), load_m3(tu)
        p = part(tu) or {"m3": 0.0, "of": of, "k": k, "fell": 0.0}
        dip = 1e-3 * float(c["immersion_mm"])
        tip = z - dip
        there = volume(inn, z) - (0.0 if tip <= inn.floor + REACH_ALL_M else volume(inn, tip))
        if p["m3"] + there >= (1.0 - SHORT) * of:
            tu.part_load = None
            return c
        p = dict(p, m3=p["m3"] + there, fell=p["fell"] + dip)
        _lower(ph, dip)
        tu.part_load = p
        said.update(now=there, **p)
        return dict(c, ok=False, part={"now_ml": round(1e6 * there, 2), "ml": round(1e6 * p["m3"], 2), "of_ml": round(1e6 * of, 2), "dip_mm": round(1e3 * dip, 1)})

    inner._work_check = check
    try:
        yield
    finally:
        if own:
            inner._work_check = before
        else:
            del inner._work_check
        ev = tu.events[-1] if len(tu.events) > n0 else {}
        if said and ev.get("event") == "draw":
            ev["effect"] = (f"a part of the load: {ml(said['now'])} mL taken, then the liquid's surface in {ph.holder.cid} had come down to the tip's end; {ml(said['m3'])} of {ml(said['of'])} mL are in the tip, "
                            f"the rest is still in {ph.holder.cid}")
        elif ev.get("event") == "release" and ev.get("held", True) and (p := part(tu)):
            _let_out(tu, p, ev)


def _let_out(tu, p, ev):
    """A part of a load let out: it is lost (the lab's rule for a whole load let out anywhere but at the target's place, its own vessel too)."""
    tu.part_load = None
    tu.spilled += 1
    ev["effect"] = f"the {ml(p['m3'])} mL in the tip, a part of the load, were let out: they are lost (spilled)"


def ml(m3) -> str:
    v = 1e6 * m3
    return f"{v:.0f}" if abs(v - round(v)) < 0.005 else f"{v:.2f}" if v < 9.95 else f"{v:.1f}"


def fact(tu, ph) -> str:
    """Behind the draw place's line; '' where a load cannot be short (the surface falls less than the least dip)."""
    if not ours(tu, ph) or (f := falls_mm(tu, ph)) <= SAY_MM:
        return ""
    p = part(tu)
    left = load_m3(tu) - (p["m3"] if p else 0.0)
    return (f" Taking {'the other ' if p else ''}{ml(left)} mL lowers the surface in {ph.holder.cid} by {f:.1f} mm. A draw takes what stands above the tip's end and no more; when that is less than the load, the surface "
            "stands at the tip's end afterwards, the draw place has come down with it, and another draw there goes on with the same load.")


def now(tu) -> dict | None:
    """For the live line: {"ml", "of", "falls"}; None: nothing begun and nothing to say."""
    k = int(getattr(tu, "done_strokes", 0) or 0)
    if not on() or getattr(tu, "verb", None) != "pipette" or getattr(tu, "error", None) or not hasattr(tu, "phase") or tu.loaded:
        return None
    ph = tu.phase(k, "draw")
    if not ours(tu, ph):
        return None
    p, f = part(tu), falls_mm(tu, ph)
    return {"ml": ml(p["m3"]) if p else None, "of": ml(load_m3(tu)), "left": ml(load_m3(tu) - (p["m3"] if p else 0.0)), "falls": round(f, 1)} if p or f > SAY_MM else None


def words(d) -> str:
    """In the live line, in place of 'empty'."""
    return "empty" if not d or d.get("ml") is None else f"holding {d['ml']} of {d['of']} mL of this load, {d['left']} mL still to be drawn (that lowers the surface by {num(d['falls'])} mm)"


def num(v) -> str:
    return f"{v:.1f}"


RULE = (" A draw takes what stands above the tip's end and no more: a load is whole when its draws together have taken it up; a part of a load let out before the load is whole is spilled, wherever it is let out.") if on() else ""
