"""pour: reads the held source's tilt track sampled during the episode against the liquid model - how much left the
source, how much went into the receiver's opening, how much was spilled - and whether the source is still held.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math
import os

from rua.skills.pour import closed as CL, overflow as OV

DRY_LIES_DEG = 25.0      # 12-22: a dry powder lies still on a tilted face up to its angle of repose: 25 deg and more even for the freest flowing ones (USP <1174>:
#                          25 - 30 deg "excellent" flow, 56 and more "very poor").  The liquid model let 54 mg run off a flat glass plate at 0.1 deg
# HOST2_HOLDER_LIES=1 (default 0 = as before): the X-ray holder's powder is pressed flat into its well and stays there while the diffractometer itself leans
#   the holder (Boise State SOP p. 4, 30 deg in our scan): it comes out only when the holder is turned over, past PRESSED_DEG.  Before, all of it had left at 25 deg (paid at 28 to 55).
#   Only over the receiver's opening: leaned more than 25 deg with its lip beside it, it falls beside as before, so this is stricter and nowhere looser (18:45; the first version let the holder lean
#   up to 90 deg on the way as well).  How far the filled holder may lean while it is carried in a pick or a place (_spill) stays at 25 too.
PRESSED_DEG = 90.0
PRESSED = ("xrd_holder",)


def lies_to(container) -> float:
    """The tilt (deg) up to which a dry powder lies still in this container."""
    return PRESSED_DEG if os.environ.get("HOST2_HOLDER_LIES", "0") == "1" and str(container or "").startswith(PRESSED) else DRY_LIES_DEG


def lies_words(container) -> str:
    """The start of the check's sentence."""
    to = lies_to(container)
    s = f"it lies still up to a tilt of {DRY_LIES_DEG:.0f} deg; "
    return s + "then, " if to <= DRY_LIES_DEG else s + f"leaned further with its lip beside the receiver's opening it has fallen beside; over the opening it stays in its well, pressed flat, up to {to:.0f} deg; then, "


def leaves(track, container, PC, pr, op, tbo=0.0, sbo=0.0) -> list:
    """The samples of a dry solid's track at which any of it can leave: past DRY_LIES_DEG; for one that is pressed into its vessel past PRESSED_DEG, and between the two only where its lip is not over the opening."""
    to = lies_to(container)

    def beside(p, q, tp) -> bool:
        lip = PC.lip_point(pr, p, q, sbo)[0]
        return not (lip[2] > tp[2] - tbo + op[0] and math.dist(lip[:2], tp[:2]) <= op[1])
    return [e for e in track if e[0] >= to or e[0] >= DRY_LIES_DEG and beside(*e[1:])]


SMALL_ML, SMALL_SHARE = 0.2, 0.05         # a whole fill under two drops: counted in shares of itself, 5 % may stay or go beside.  pour_check counts nothing under one
#                          drop (0.1 mL), so no pour of 0.1 mL or less (58 mg of copper: 0.013 mL) could ever be read as poured


def split(PC, pr, fill_m3, track, op, tbo=0.0, sbo=0.0) -> tuple:
    """(into the opening, beside it, left in the source), mL not rounded: pour_check.evaluate's own count."""
    left, into, beside = fill_m3, 0.0, 0.0
    for _tl, p, q, tp in track:
        lip, th = PC.lip_point(pr, p, q, sbo)
        vr = PC.retained_m3(pr, th)
        if vr < left:
            ok = lip[2] > tp[2] - tbo + op[0] and math.dist(lip[:2], tp[:2]) <= op[1]
            into, beside, left = into + (left - vr if ok else 0.0), beside + (0.0 if ok else left - vr), vr
    return into * 1e6, beside * 1e6, left * 1e6


class PourWatch:
    """Samples of the held source and the receiver during the episode (called from the primitives' step loops): one entry at each new
    largest tilt of the source, the track pour_check.evaluate reads (the executor's own liquid model: the interior volume below the lowest
    inner-lip point at that tilt leaves the source; it counts as poured in when the lip is over the receiver's opening and above its rim).
    An entry every STEP_DEG while nothing flows; while liquid leaves, one for every SHARE of the accepted +- of the asked amount.  (12-22: STEP_DEG
    alone counted a full 1 l bottle, 33 mL per degree, in steps of 8 mL and more, with +- 0.6 or 1.2 mL asked: the hand's 0.02 deg were not seen.)"""
    STEP_DEG, SHARE = 0.25, 0.05

    def __init__(self, inner, src: str, tgt: str, fill_ml=None, asked=None):
        self.inner, self.src, self.tgt = inner, src, tgt
        self.track, self.max_tilt, self.n = [], 0.0, 0
        self.peak = None                             # the furthest tilt seen since more.lean_start() (one call); text only, the judge does not read it
        self.src_held_all = True
        self.pr, self.left_ml, self.fine_ml, self.stop_ml = None, fill_ml, None, 0.0
        if fill_ml is not None:                      # asked = pour_check.asked_of's answer for this step
            from matterix_tasks.chemlab_embodied import pour_check as PC

            a = asked or {}
            want = min(float(fill_ml), float(fill_ml if a.get("asked_ml") is None else a["asked_ml"]))
            band = float(PC.band_ml(want, a.get("sd")))
            self.pr, self.fine_ml, self.stop_ml = PC.profile(inner.scene.assets[src]), self.SHARE * band, float(fill_ml) - want - band

    def _flows(self, tl: float) -> bool:
        """At tilt tl a countable share has left since the last entry (once more than asked is out, the coarse step is enough)."""
        if self.pr is None or self.left_ml < self.stop_ml:
            return False
        from matterix_tasks.chemlab_embodied import pour_check as PC

        left = 1e6 * PC.retained_m3(self.pr, math.radians(tl))
        return self.left_ml - left >= self.fine_ml

    def sample(self):
        self.n += 1
        p, q = self.inner.pose(self.src)
        tl = float(self.inner.tilt_deg(q))
        self.peak = tl if self.peak is None else max(self.peak, tl)
        if tl > self.max_tilt + self.STEP_DEG or (tl > self.max_tilt and self._flows(tl)):
            if CL.closed(self.inner, self.src):          # HOST2_POUR_CLOSED: nothing leaves it, and this tilt counts once it is open
                return
            self.max_tilt = tl
            pt, qt = self.inner.pose(self.tgt)
            from . import true_mouth as TM
            pt = TM.place(self, p, q, pt, qt)                # HOST2_POUR_TRUE_MOUTH: the opening of one that leans is where its mouth is
            up = CL.FAR_M if CL.closed(self.inner, self.tgt) else 0.0                       # .. and nothing gets into a closed receiver
            self.track.append((tl, [float(c) for c in p], [float(c) for c in q], [float(pt[0]), float(pt[1]), float(pt[2]) + up]))
            if self.pr is not None:
                from matterix_tasks.chemlab_embodied import pour_check as PC

                self.left_ml = min(self.left_ml, 1e6 * PC.retained_m3(self.pr, math.radians(tl)))

    def readout(self, ctx) -> dict:
        from matterix_tasks.chemlab_embodied import crosswalk as X
        from matterix_tasks.chemlab_embodied import pour_check as PC

        self.sample()
        inner, sc = self.inner, self.inner.scene
        plan = ctx.get("plan") or {}
        sa, ta = sc.assets[self.src], sc.assets[self.tgt]
        pr, op = PC.profile(sa), PC.opening(ta)
        world = getattr(inner, "world", None)
        cid = ctx.get("container")
        v0, basis = ctx.get("fill0") or (None, "fill unknown")
        hold = ctx.get("hold_watch")
        held = bool(inner.held(self.src)) if hold is None else hold.carried()
        base = {"source": cid, "receiver": ctx.get("receiver"), "max_tilt_deg": round(self.max_tilt, 1), "track_n": len(self.track),
                "still_held": held, "fill_basis": basis}
        if pr is None or op is None or v0 is None:
            return dict(base, success=False, code="NO_LIQUID_MODEL", progress=0.0,
                        message="no interior profile / receiver opening / fill for this pair: the pour cannot be read")
        sbo = float(X.asset_spec(sa).get("base_offset_m", 0.0))
        tbo = float(X.asset_spec(ta).get("base_offset_m", 0.0))
        ak = PC.asked_of(plan, ctx.get("args"), v0, world, cid)
        asked = ak["asked_ml"]
        track = leaves(self.track, cid, PC, pr, op, tbo, sbo) if plan.get("solid") else self.track
        res = PC.evaluate(pr, v0 * 1e-6, None if asked is None else asked * 1e-6, track, op, tbo, sbo, sd=ak["sd"], kind=ak["kind"])
        if v0 < SMALL_ML and ak["kind"] == "all":
            into, beside, left = split(PC, pr, v0 * 1e-6, track, op, tbo, sbo)
            least = SMALL_SHARE * v0
            res.update(flows=into + beside > 0.0, lands=into + beside > 0.0 and beside <= least, asked_deliverable=into >= v0 - least, drop_ml=float(f"{least:.4g}"),
                       **{k: float(f"{v:.4g}") for k, v in dict(fill_ml=v0, want_ml=v0, band_ml=least, flowed_ml=into + beside, into_opening_ml=into, spilled_ml=beside,
                                                          left_in_source_ml=left, off_ml=into - v0).items()})
        ran = OV.counted(PC, plan, ta, *split(PC, pr, v0 * 1e-6, track, op, tbo, sbo)[:2], res) if OV.on() else {}      # HOST2_OVERFLOW: what is above the receiver's brim ran over
        res.update(ran)
        ff = res.get("first_flow") or {}
        high = PC.LIP_MAX_MM > 0 and ff.get("lip_above_rim_mm") is not None and float(ff["lip_above_rim_mm"]) > PC.LIP_MAX_MM
        if not held:
            code = "DROPPED"
        elif not res["flows"]:
            code = "NO_FLOW"
        elif not res["lands"]:
            code = "SPILLED"
        elif high:
            code = "POURED_FROM_TOO_HIGH"
        elif not res.get("asked_deliverable", True):
            code = "WRONG_AMOUNT"
        else:
            code = "OK"
        want = res.get("want_ml") or res.get("fill_ml") or 1.0
        prog = 1.0 if code == "OK" else max(0.0, min(0.99, float(res.get("into_opening_ml") or 0.0) / max(1e-6, float(want))))
        keep = {k: res.get(k) for k in ("fill_ml", "flowed_ml", "into_opening_ml", "spilled_ml", "want_ml", "band_ml", "off_ml", "asked_kind",
                                         "first_flow", "first_spill", "opening_mm", "left_in_source_ml", "drop_ml") if k in res or k != "drop_ml"}
        keep.update({k: ran[k] for k in ("overflow_ml", "brim_ml") if k in ran})
        if plan.get("solid"):
            keep["lies_deg"] = lies_to(cid)
            if keep["lies_deg"] > DRY_LIES_DEG:
                keep["beside_deg"] = DRY_LIES_DEG
        shut = [str(x) for n, x in ((self.src, cid), (self.tgt, ctx.get("receiver"))) if CL.closed(inner, n)] if code != "OK" else []
        if shut:
            keep["message"] = f"the cap of {' and of '.join(shut)} is on: a closed vessel gives and takes nothing"
        return dict(base, success=code == "OK", code=code, progress=round(prog, 3), asked_basis=ak["basis"], **keep)


def check(inner, ctx: dict):
    return ctx["pour_watch"].readout(ctx)
