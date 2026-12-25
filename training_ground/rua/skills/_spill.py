"""An open vessel tilted so far that what it holds runs out: one reading for the steps that carry it (pick, place), by the pour's own liquid model.

HOST2_PICK_SPILL=1 (default 0 = both steps as before).  The one place it is read: the rule's text, the judges, the reward, the facts and the line after each
reply all run in the simulator's process and look here.
What it holds and whether it is closed: the lab's record in the step's plan (host2/labtask/expand.holds).  Where the liquid stands at a tilt: the build's
pour_check (retained_m3), its drop (DROP_ML) and the pour judge's angle up to which dry powder lies still (DRY_LIES_DEG).  No number of its own.
12-23: the largest tilt while the step is open counts, not the last one: tipped and righted again is a spill too (SpillWatch, sampled like the pour's
watch).  A vessel that is over its limit when the step begins (an earlier step left it lying) counts from the moment it is first under it, else no way of
doing the step could be right."""
from __future__ import annotations

import math
import os

ON = os.environ.get("HOST2_PICK_SPILL", "0") == "1"
# for the packs' success rules ({drop:g}: the judge's number, filled in by rua.xh.facts.check_text / host2/manual.py)
RULE = (" A vessel that is open and holds something must at no time in the step be tilted so far that it runs out: by the scene's liquid model not more than {drop:g} mL of it above the "
        "lowest point of its lip (SPILLS; the step's facts give the tilt from which it runs out; one that lies when the step begins counts from when it is first under that tilt).")
SHORT = (" An open vessel that holds something must stay, all through the step, under the tilt from which it runs out, which the facts give (else SPILLS: more than {drop:g} mL lay above the "
         "lowest point of its lip; one that lies at the start counts from when it is first under it).")

# (HOST2_UNCAP_SPILL=1, needs the switch above; default 0 = an uncap does not ask): the container an uncap has opened.  It is closed when the step begins, so every
# tilt counts from the moment its cap is off, one that lay as it was opened too: "a fallen open bottle that lost its content is not undone by standing it up".
UNCAP = ON and os.environ.get("HOST2_UNCAP_SPILL", "0") == "1"
UNCAP_RULE = (" From the moment its cap is off, a container that holds something must at no time be tilted so far that it runs out: by the scene's liquid model not more than {drop:g} mL of it above "
              "the lowest point of its lip (SPILLS; opened while it lies counts as well, and standing it up again does not bring back what ran out).")

CLOSED_BY_ITSELF = ("syringe", "microfluidic_cartridge")       # families of the lab without a cap that hold their liquid at any tilt: behind a plunger, in a channel
_FROM = {}                 # (asset, mL held, dry) -> the tilt from which a drop of it runs out


def _open_and_filled(inner, n, ctx):
    """(record, inner profile, asset) of the vessel when it is open and holds something, else None: closed, empty, no inner shape, not recorded, or the setting is off."""
    if not ON:
        return None
    plan = ctx.get("plan") or {}
    rec = plan.get("holds") or {}
    if not rec.get("ml") or "capped" not in rec or plan.get("family") in CLOSED_BY_ITSELF:
        return None
    on = inner.cap_on(n)                                   # the scene's thread; None: it has no such cap here, then the lab's record (a stopper, a push-on lid)
    if on or (on is None and rec["capped"]):
        return None
    from matterix_tasks.chemlab_embodied import pour_check as PC

    asset = inner.scene.assets.get(n)
    pr = PC.profile(asset) if asset else None
    return None if pr is None else (rec, pr, asset)


def _limit(pr, asset, v0, dry):
    """The tilt (deg) from which more than a drop of v0 mL runs out; None: it holds no more than a drop."""
    from matterix_tasks.chemlab_embodied import pour_check as PC

    from rua.skills.pour.judge import DRY_LIES_DEG

    key = (asset, float(v0), dry)
    if key not in _FROM:                                   # read several times a turn, the same all along
        full = min(float(v0) * 1e-6, PC.retained_m3(pr, 0.0))
        first = math.degrees(PC.tilt_for(pr, full, PC.DROP_ML * 1e-6)[0]) if 1e6 * full > PC.DROP_ML else None
        _FROM[key] = first if first is None or not dry else max(first, DRY_LIES_DEG)
    return _FROM[key]


def _tilt(inner, n) -> float:
    return float(inner.tilt_deg(inner.pose(n)[1]))


class SpillWatch:
    """The largest tilt of the vessel over the step, from the moment it was first under its limit (called from the body's step loop)."""

    def __init__(self, inner, n, limit_deg: float):
        self.inner, self.n, self.limit_deg = inner, n, float(limit_deg)
        self.under, self.max_tilt, self.samples = False, 0.0, 0
        self.sample()

    def sample(self):
        self.samples += 1
        t = _tilt(self.inner, self.n)
        self.under = self.under or t < self.limit_deg
        if self.under and t > self.max_tilt:
            self.max_tilt = t


class OpenedWatch:
    """HOST2_UNCAP_SPILL: the largest tilt of the container since its cap is off (called from the body's step loop)."""

    def __init__(self, inner, n):
        self.inner, self.n, self.max_tilt, self.samples = inner, n, 0.0, 0
        self.sample()

    def sample(self):
        self.samples += 1
        if self.inner.cap_on(self.n) is False:
            self.max_tilt = max(self.max_tilt, _tilt(self.inner, self.n))


def watch_opened(inner, n, ctx):
    """An uncap's watch, or None: the switch is off, or what the container holds is not known or nothing."""
    return OpenedWatch(inner, n) if UNCAP and n and ((ctx.get("plan") or {}).get("holds") or {}).get("ml") and inner.cap_on(n) else None


def line_closed(sess, ctx, n) -> str | None:
    """For an uncap's facts: what the closed container holds and the tilt from which it runs out once it is open; None: nothing, or not known."""
    rec = (ctx.get("plan") or {}).get("holds") or {}
    if not UNCAP or not rec.get("ml") or not sess.inner.cap_on(n):
        return None
    from matterix_tasks.chemlab_embodied import pour_check as PC

    from rua.skills._facts import held_amount

    asset = sess.inner.scene.assets.get(n)
    pr = PC.profile(asset) if asset else None
    lim = None if pr is None else _limit(pr, asset, float(rec["ml"]), bool(rec.get("solid")))
    if lim is None:
        return None
    return (f"It holds {held_amount(float(format(float(rec['ml']), '.4g')), {'solid': rec.get('solid'), 'src_solid_g_before': rec.get('solid_g')})}: once its cap is off, tilted {lim:.0f} deg or more from "
            "upright, some of it runs out (SPILLS, at any time in the step).")


def watch(inner, n, ctx):
    """The step's watch, or None when nothing can run out of the vessel (closed, empty, not known, the setting off)."""
    o = _open_and_filled(inner, n, ctx) if n else None
    if o is None:
        return None
    rec, pr, asset = o
    lim = _limit(pr, asset, rec["ml"], bool(rec.get("solid")))
    return None if lim is None else SpillWatch(inner, n, lim)


def spill(inner, n, ctx) -> dict | None:
    """What the vessel holds and how much of it lies (or lay, at the largest tilt of the step so far: ctx["spill_watch"]) above the lowest point of its lip:
    {holds_ml, solid, tilt_deg (now), tilt_max_deg, runs_out_ml, from_deg, spills, before (it is under its limit again now)}.  None: nothing can run out."""
    o = _open_and_filled(inner, n, ctx)
    if o is None:
        return None
    from matterix_tasks.chemlab_embodied import pour_check as PC

    from rua.skills.pour.judge import DRY_LIES_DEG

    rec, pr, asset = o
    v0, dry, now = float(rec["ml"]), bool(rec.get("solid")), _tilt(inner, n)
    w = ctx.get("spill_watch")
    most = max(now, w.max_tilt) if w is not None else now
    full = min(v0 * 1e-6, PC.retained_m3(pr, 0.0))         # a shape a little too small for its record holds no more than itself

    def out(t):
        return 1e6 * (full - (full if dry and t < DRY_LIES_DEG else min(full, PC.retained_m3(pr, math.radians(t)))))

    lim, ml = _limit(pr, asset, v0, dry), out(most)
    return {"holds_ml": float(f"{v0:.4g}"), "solid": dry, "tilt_deg": round(now, 1), "tilt_max_deg": round(most, 1), "runs_out_ml": float(f"{ml:.4g}"),
            "from_deg": None if lim is None else round(lim, 1), "spills": ml > PC.DROP_ML, "before": ml > PC.DROP_ML >= out(now)}


def stays(s) -> float:
    """The share of what it held that stays in, 0 .. 1, of a reading of spill()."""
    return max(0.0, min(1.0, 1.0 - s["runs_out_ml"] / s["holds_ml"]))


def line(sess, ctx, n) -> str | None:
    """For the step's facts: what an open vessel holds and the tilt from which it runs out (the judge's own reading); None: closed, empty or not known."""
    s = spill(sess.inner, n, ctx)
    if not s or s["from_deg"] is None:
        return None
    from rua.skills._facts import held_amount

    rec = ctx["plan"]["holds"]
    return (f"It is open and holds {held_amount(s['holds_ml'], {'solid': rec.get('solid'), 'src_solid_g_before': rec.get('solid_g')})}: tilted {s['from_deg']:.0f} deg or more from upright, "
            "some of it runs out (SPILLS, at any time in the step).")


def now(sess, cid) -> dict | None:
    """For the line after each reply: the numbers of a spill, now or earlier in the step; None: nothing has run out."""
    from rua.isaac import checks as CH

    s = spill(sess.inner, CH.scene_name(sess.inner, cid), sess.ctx)
    return {k: s[k] for k in ("holds_ml", "runs_out_ml", "from_deg", "tilt_max_deg", "before")} if s and s["spills"] else None


def said(s, ml) -> str:
    """now()'s numbers in words (ml: the line's own way to write an amount)."""
    if s.get("before"):
        return f"; it is open: tilted {s['tilt_max_deg']:.0f} deg earlier in this step, {ml(s['runs_out_ml'])} of its {ml(s['holds_ml'])} mL ran out (from {s['from_deg']:.0f} deg on)"
    return f"; it is open: at this tilt {ml(s['runs_out_ml'])} of its {ml(s['holds_ml'])} mL run out (from {s['from_deg']:.0f} deg on)"


def fill_once(plan) -> None:
    """A pour's plan: the lab's record of the source with the solids' particles counted once (host2/labtask/expand.fill_before, the *_once values) in place of the
    one that counts them in the liquid as well (12-23: the dry powders of the calcination 4 to 6 % too full, and "liquid" where there is none)."""
    if ON:
        for k in ("src_liquid_ml", "src_fill_ml"):
            if plan.get(f"{k}_once") is not None:
                plan[f"{k}_before"] = plan[f"{k}_once"]
