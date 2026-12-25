"""The wording shared by the three transfer packs (pour, pipette, scrape): source, receiver and the asked amount from chemlab's
resolved plan.  Standard library only.  (Was rua.isaac.index.transfer_instruction; that name still works.)"""
from __future__ import annotations


def _amount_ml(m3) -> str:
    return "%.4g mL" % (float(m3) * 1e6)


def _amount_mass(kg) -> str:
    g = float(kg) * 1e3
    return "%.4g mg" % (g * 1e3) if g < 1.0 else "%.4g g" % g


def transfer_instruction(cls: str, plan: dict | None) -> str | None:
    """12-17: the sentence of a pour / pipette / scrape from chemlab's resolved plan (world/executor.py: source, target, asked_m3,
    all, layer, mass_kg), or None when the plan does not name both containers.  These verbs are typed with options only
    (`robot pipette --from A --to B --volume 3mL`): their positional args are empty, so the args wording below gave "Pour ." /
    "Pipette ." / "Scrape ." for every such step (1,083 index rows, and every whole-task verb).  The amount is the one ASKED
    (asked_m3 / mass_kg), never volume_m3 / kg (what the world will move after its scatter: not something the operator is told)."""
    p = plan or {}
    src, tgt = p.get("source") or p.get("container"), p.get("target")
    if cls not in ("pour", "pipette", "scrape") or not src or not tgt:
        return None
    try:
        if cls == "scrape":
            amt = (_amount_mass(p["mass_kg"]) + " of the solid") if p.get("mass_kg") is not None else "the solid"
            return f"Scrape {amt} from {src} into {tgt}."
        if cls == "pour" and p.get("all"):
            amt = "all of the solid" if p.get("solid") else "all of the liquid"
        else:
            amt = _amount_ml(p["asked_m3"]) if p.get("asked_m3") else (
                _amount_mass(p["mass_kg"]) if cls == "pour" and p.get("mass_kg") else None)
        if cls == "pour":
            return f"Pour {amt} from {src} (in the hand) into {tgt}." if amt else f"Pour from {src} (in the hand) into {tgt}."
        layer = f" of the {p['layer']} layer" if p.get("layer") in ("upper", "lower") else ""
        return f"Pipette {amt}{layer} from {src} into {tgt}." if amt else f"Pipette{layer} from {src} into {tgt}."
    except (TypeError, ValueError):
        return None


def restate(cls: str, stored: str | None, v: dict, plan: dict | None) -> str | None:
    """The sentence of a pour / pipette / scrape step at its reset: built from the plan when it names the transfer; else the stored
    sentence, without the hanging space the recorded rows have ("Scrape ." -> "Scrape.": a step whose containers are not in the
    scene has no plan to word).  Other classes: the stored sentence unchanged."""
    if cls not in ("pour", "pipette", "scrape"):
        return stored
    s = transfer_instruction(cls, plan)
    if s:
        return s
    if stored is None or str(stored).endswith(" ."):
        a = [str(x) for x in (v or {}).get("args") or []]
        return (cls.capitalize() + " " + " ".join(a)).rstrip() + "."
    return stored
