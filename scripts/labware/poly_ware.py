"""Sample cup of the Frontier multi-shot pyrolyzer for the chemlab material world, 2026-10-28).

* labware.frontier_ecocup_sf_50ul - Frontier Laboratories Eco-Cup SF, part PY1-EC50F (100 pcs): deactivated stainless-steel sample
  cup, maximum capacity 50 uL, for single-shot (flash) pyrolysis on the EGA/PY-3030D (operation manual v1.29, Table 5.1 "Selection
  of sample cups and sticks" p.5-11: drawing 4 mm diameter x 5 mm height, "made of stainless steel; the entire surface has been
  deactivated by coating with fused silica", "The wall thickness is 0.1 mm for all"; specifications p.2-1 "Eco cup SF (small)
  Maximum capacity: 50 uL (deactivated stainless steel)"; standard accessories p.2-2: 20 Eco-Cups 50 uL).  The sample goes into the
  cup (a few tens of ug of polymer: p.5-1 STEP3 "Place 5 uL of the sample in an Eco cup SF and evaporate the solvent", p.5-8 "The
  amount of sample needed is usually 0.1 mg or less"); a stick (Eco-Stick SF) fixes the cup to the sampler and the cup drops into
  the furnace (p.5-1 / 5-2).

Documented: identity, part number, capacity, outer diameter / height (manual drawing), wall thickness, material.  Assumption: the
floor thickness equals the wall (0.1 mm) and the mass is the modelled shell volume x 7900 kg/m3 (stainless steel, handbook value).
The stick and the tweezers / Eco pickup used to handle the cup are not modelled (the chemlab robot places the cup on the sampler,
standing in for the pickup tool).  Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion.

Register (one small Edit): "poly_ware" in build_labware.registries().
"""
from __future__ import annotations

import consumables as CS
from sources import SOURCES as _GLOBAL_SOURCES

PY_MANUAL = ("Chemistry-Sim/references/manuals/frontier_egapy/operating_manual__py3030d_operation_manual_v1_29.pdf "
             "(local copy, never published)")
LOCAL = {
    "frontier_ecocup_manual": {
        "kind": "manufacturer", "reference": "Frontier Laboratories Multi-Shot Pyrolyzer EGA/PY-3030D Operation Manual Ver. 1.29 (" + PY_MANUAL + ")",
        "locator": "Table 5.1 p.5-11: Eco-cup SF, PY1-EC50F (100 pcs), 50 uL, drawing 4 mm x 5 mm, stainless steel deactivated with fused "
                   "silica, wall thickness 0.1 mm for all cups; p.2-1 Eco cup SF maximum capacity 50 uL; p.2-2 standard accessories Eco cup "
                   "(50 uL) 20 pcs; p.5-1/5-2 single-shot sample introduction (5 uL of a 5 ug/uL solution into an Eco cup SF, solvent "
                   "evaporated; the cup drops into the furnace); p.5-8 sample amount usually 0.1 mg or less",
        "note": "Identity, size and use of the PY-3030D sample cup.", "licence": "facts (page references)"},
    "ecocup_geometry_assumption": {
        "kind": "assumption", "reference": "Eco-Cup floor thickness and mass (not published)",
        "locator": "floor = wall = 0.1 mm; mass = modelled shell volume x 7900 kg/m3 (stainless steel)", "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)
STEEL_DEACT = (0.72, 0.72, 0.74, 1.0)


def ecocup_sf() -> object:
    R, H, t = 0.002, 0.005, 0.0001
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - t, H), (R - t, t), (0.0, t)]
    a = CS._open_revolved("frontier_ecocup_sf_50ul", "Frontier Eco-Cup SF 裂解样品杯 50 µL（PY1-EC50F）",
                          "Frontier Laboratories Eco-Cup SF pyrolysis sample cup, 50 uL (PY1-EC50F)",
                          "pyrolysis_cup", "pyrolysis_cup", outer, inner, "stainless_18_10", STEEL_DEACT, 5e-8,
                          "documented (manual Table 5.1: 50 uL)", ("pyrolysis_cup", "py3030d_sampler"), "Frontier Laboratories",
                          "Eco-Cup SF, deactivated stainless steel, 50 uL, 100 pcs", "PY1-EC50F",
                          ("frontier_ecocup_manual", "ecocup_geometry_assumption", "robot_access"), "frontier_ecocup_manual",
                          ["Ø4×5 mm、50 µL、壁厚 0.1 mm、去活化不锈钢按 PY-3030D 手册表 5.1（p.5-11）；底厚与质量为假设。",
                           "样品量通常 0.1 mg 以下（p.5-8）；杯用 Eco-Stick 固定在进样器上，单击模式中落入裂解炉（p.5-1）。"],
                          "PY-3030D 单击裂解用 Frontier Eco-Cup SF 50 µL 去活化不锈钢样品杯（PY1-EC50F，手册表 5.1）。", n_ring=8, min_t=0.0003,
                          fit={"instrument.frontier_egapy": {"slot": "sampler (cup at the stick, standby position above the furnace)",
                                                            "note_zh": "杯挂在进样杆上，待机位在炉上方，按落杯钮后落入炉中"}})
    a.labware.update({"max_temperature_K": 1323.15, "material": "stainless steel (fused-silica deactivated)", "pack_note": "100 pcs (PY1-EC50F)"})
    return a


BUILDERS = {
    "frontier_ecocup_sf_50ul": ecocup_sf,
}
