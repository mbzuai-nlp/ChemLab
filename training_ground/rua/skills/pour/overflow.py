"""What goes into a receiver above its brim runs over: it is spilled (HOST2_OVERFLOW=1, default 0).

The lab's own books have it so already (chemlab world/robot.py _receive: what exceeds the vessel's brim is taken out again and booked as a spill, for pours and pipettings); the judge of a pour counted
all that came through the opening as poured in, 970 mL into a 100 mL beaker too, and the text never said what goes into it.
brim   the vessel's own: the volume to the brim in the lab's record of it (the asset catalogue's brim_ml); where the record has none, the volume of the asset's inner shape (pour_check.profile).
before what is in it when the verb begins, liquid and solids: only the lab's record knows that, so the DRIVER puts both into the pour's plan (labtask/expand.py): the setting is read there too.
A dry solid is left out, as in the lab's books: powder heaps.  A receiver whose brim or content is not known: as before."""
from __future__ import annotations

import os


def on() -> bool:
    return os.environ.get("HOST2_OVERFLOW", "0") == "1"


def receiver(world, cid) -> dict:
    """For the plan of a pour (driver): {"tgt_ml_before", "tgt_brim_ml" (left out: the lab's record has none)}; {} = no vessel of the lab."""
    try:
        c = world.containers[cid]
        brim = c.info.get("brim_capacity_m3")
        return {"tgt_ml_before": round(1e6 * float(c.fill_m3()), 4), **({"tgt_brim_ml": round(1e6 * float(brim), 4)} if brim else {})}
    except Exception:  # noqa: BLE001 - no text world / an instrument's own part: as before
        return {}


def room(PC, plan, asset) -> tuple | None:
    """(to the brim, in it before), mL; None: not known, or not asked."""
    had = (plan or {}).get("tgt_ml_before")
    if not on() or had is None or plan.get("solid"):
        return None
    brim = plan.get("tgt_brim_ml")
    if not brim:
        pr = PC.profile(asset) or {}
        brim = pr.get("catalog_brim_ml") or pr.get("brim_ml")
    return (float(brim), float(had)) if brim else None


def counted(PC, plan, asset, into, beside, res) -> dict:
    """What changes in the judge's reckoning res when of `into` mL (through the opening, not rounded; `beside` mL beside it) a part ran over; {} = nothing did."""
    r = room(PC, plan, asset)
    over = 0.0 if r is None else into - max(0.0, r[0] - r[1])
    if over <= 0.0:
        return {}
    show = (lambda v: float(f"{v:.4g}")) if "drop_ml" in res else (lambda v: round(v, 1))       # (as the judge rounds: a fill under two drops finer)
    stays, beside = into - over, beside + over
    out = {"into_opening_ml": show(stays), "spilled_ml": show(beside), "overflow_ml": show(over), "brim_ml": round(r[0], 1), "lands": bool(res.get("lands")) and beside <= float(res.get("drop_ml") or PC.DROP_ML)}
    if res.get("want_ml") is not None:
        out["off_ml"] = show(stays - float(res["want_ml"]))
    return out


def fact(PC, plan, asset, name, v0) -> str | None:
    """The start fact, only where the source holds more than still goes in."""
    r = room(PC, plan, asset)
    if r is None or v0 is None or float(v0) <= r[0] - r[1]:
        return None
    return f"{name} holds {r[0]:.3g} mL to its brim" + (f", {r[1]:.3g} mL are in it now." if r[1] >= 0.05 else ", it is empty now.")


def words(over_ml, brim_ml, to, ml) -> str:
    """For the [target] line, behind the spilled amount."""
    return f" ({ml(over_ml)} mL of it over the brim of {to}, which holds {ml(brim_ml)} mL)"
