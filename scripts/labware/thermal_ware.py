"""TGA sample pans and a porcelain ashing crucible for the chemlab material world wave 7b, 2026-10-27).

* labware.ta_tga_pan_pt_100ul - TA Instruments "100 uL platinum sample pan kit", part 952018.906 (TGA Q Series Getting Started
  Guide rev K p.65 "TGA Sample Pans and Accessories"; p.28-29 sample pan table: platinum 50 / 100 uL, alumina 100 / 250 / 500 uL,
  aluminium 100 uL; the Auto TGA takes these six pans).  Platinum: most samples, max 1000 C; alumina for samples that may alloy
  with platinum (metals), up to 1200 C (WWU TGA 5500 SOP v1 p.2 "Loading and choosing pans").
* labware.ta_tga_pan_ceramic_100ul - TA Instruments "100 uL ceramic sample pan kit", part 952018.907 (same guide p.65; alumina).
* labware.haldenwanger_crucible_79mf6 - Haldenwanger porcelain crucible 79 MF/6, medium form, glazed, DIN 12904: top diameter
  45 mm, height 36 mm, nominal 30 mL (retailer listing; its spec table says 38 mL - discrepancy recorded); porcelain crucibles are
  the usual vessel for ignition / ashing in a muffle furnace (Nabertherm L 9/11/SKM: charge on the floor, manual p.50-51).

The chemlab world (chemlab/chemlab/world/bridges_solid.py) reads the families 'tga_pan' and 'crucible'.

Documented: identity, part numbers, pan volumes and materials, crucible top diameter / height / nominal volume.  Not published,
therefore stated assumptions: the pan outer diameter and height (TA gives only the volume; chosen so that the 100 uL fits with
about 40 % to the rim), the sheet / wall thicknesses, the crucible's bottom diameter and wall, and every mass (modelled volume x
density: platinum 21450, alumina 3950, porcelain 2400 kg/m3, handbook values).  The TGA pans' hang-down bail wire is not
modelled (the autosampler hooks it; the robot puts pans on the tray position, never on the hook: WWU SOP p.1 "No users shall
manually load pans onto the hook").  Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion.

Register (one small Edit): "thermal_ware" in build_labware.registries().
"""
from __future__ import annotations

from containers import DENSITY
import consumables as CS
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-27"
TGA_GUIDE = "Chemistry-Sim/references/manuals/ta_tga5500/operating_manual__tga_q_series_getting_started_guide_rev_k.pdf (local copy, never published)"
TGA_SOP = "Chemistry-Sim/references/manuals/ta_tga5500/quick_guide__wwu_tga5500_sops_v1.pdf (local copy, never published)"
L9_MANUAL = "Chemistry-Sim/references/manuals/nabertherm_l9/operating_manual__laboratory_furnaces_l_le_lt_lv_lvt_skm.pdf (local copy)"

LOCAL = {
    "ta_tga_guide_pans": {
        "kind": "manufacturer", "reference": "TA Instruments TGA Q Series Getting Started Guide rev K (" + TGA_GUIDE + ")",
        "locator": "p.65 TGA Sample Pans and Accessories: 952018.906 100 uL platinum sample pan kit, 952018.907 100 uL ceramic sample pan kit, "
                   "952018.908 50 uL platinum, 952018.909 250 uL ceramic, 952323.902 100 uL aluminum, 952018.910 500 uL ceramic; 900905.901 "
                   "calcium oxalate sample; p.29 sample pans: platinum 50/100 uL, alumina 100/250/500 uL, aluminium 100 uL; balance 1.0 g "
                   "capacity, ranges 200 mg and 1000 mg; p.28 the Auto TGA takes these six pans",
        "note": "Identity and volume of the TGA 5500 sample pans (the Discovery TGA 5500 uses the same pan family).", "licence": "facts (page references)"},
    "wwu_tga5500_sop_pans": {
        "kind": "publication", "reference": "WWU TGA 5500 SOPs v1 (" + TGA_SOP + ")",
        "locator": "p.1 'No users shall manually load pans onto the hook'; p.2 Loading and choosing pans: Platinum (100 uL) max 1000 C, "
                   "Platinum HT up to 1200 C, Alumina (100 uL) for samples that may alloy or react with platinum (all metals), up to 1200 C, porous",
        "note": "Pan choice and temperature limits at a TGA 5500 facility.", "licence": "facts"},
    "tga_pan_geometry_assumption": {
        "kind": "assumption", "reference": "TGA pan outer size, wall thickness and mass (not published by TA Instruments)",
        "locator": "platinum pan: outer D 10.0 mm x 2.0 mm, foil 0.1 mm (brim about 143 uL for the 100 uL pan); ceramic pan: outer D 10.6 mm x "
                   "2.6 mm, wall 0.5 mm (brim about 152 uL); masses = modelled volume x density (Pt 21450, Al2O3 3950 kg/m3); bail wire "
                   "not modelled",
        "note": "assumption", "licence": "n/a"},
    "haldenwanger_79mf6": {
        "kind": "publication", "reference": "Haldenwanger porcelain crucibles 45 mm O medium form, glazed, DIN 12904, manufacturer no. 79 MF/6 "
                                          "(Labfriend listing https://www.labfriend.com.au/haldenwanger-porcelain-crucibles-45mm-medium-form-glazed-din-12904)",
        "locator": "top diameter 45 mm, height 36 mm, nominal volume 30 ml (the listing's specification table gives 38 ml: discrepancy "
                   "recorded, 30 ml used as nominal, the modelled brim volume is about 31 ml), glazed porcelain, DIN 12904; " + ACCESS,
        "note": "Real porcelain ignition crucible.", "licence": "facts"},
    "crucible_geometry_assumption": {
        "kind": "assumption", "reference": "crucible bottom diameter, wall thickness and mass (not in the listing)",
        "locator": "bottom outer diameter 30 mm, wall and floor 2 mm; mass = modelled volume x 2400 kg/m3 (porcelain)", "note": "assumption", "licence": "n/a"},
    "nabertherm_l9_charging": {
        "kind": "manufacturer", "reference": "Nabertherm laboratory furnaces L, LE, LT, LV(T), SKM operating instructions (" + L9_MANUAL + ")",
        "locator": "p.50-51 6.6 Loading/Charging: leave space between the material and to the walls; the heating is switched off when the door "
                   "opens; do not open the furnace when it is hot if it can be avoided; the heating program must be stopped while the furnace is "
                   "being loaded; p.25: the concentration of organic gases must never exceed 3 % of the LEL (furnaces other than LV(T))",
        "note": "How crucibles go into the L 9/11/SKM.", "licence": "facts (page references)"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)
DENSITY.setdefault("platinum", 21450.0)
DENSITY.setdefault("alumina", 3950.0)
DENSITY.setdefault("porcelain", 2400.0)
PT = (0.86, 0.86, 0.84, 1.0)
AL2O3 = (0.95, 0.94, 0.90, 1.0)
PORCELAIN = (0.97, 0.97, 0.95, 1.0)


def _pan(slug, name_zh, name_en, material, rgba, d, h, t, cat, model, limits, notes, max_T_K):
    R = d / 2
    outer = [(0.0, 0.0), (R, 0.0), (R, h)]
    inner = [(R - t, h), (R - t, t), (0.0, t)]
    a = CS._open_revolved(slug, name_zh, name_en, "tga_pan", "tga_sample_pan", outer, inner, material, rgba, 1e-7,
                          "documented (TA: 100 uL pan, guide p.65 / p.29)", ("tga_pan", "tga5500_autosampler"), "TA Instruments", model, cat,
                          ("ta_tga_guide_pans", "wwu_tga5500_sop_pans", "tga_pan_geometry_assumption", "robot_access"), "tga_pan_geometry_assumption",
                          limits, notes, n_ring=12, min_t=0.0003,
                          fit={"instrument.ta_tga5500": {"slot": "autosampler tray position 1-25", "note_zh": "托盘位放盘；挂钩由自动进样器操作"}})
    a.labware.update({"max_temperature_K": max_T_K, "material": material, "pack_note": "kit (TA part)"})
    return a


def tga_pan_pt() -> object:
    return _pan("ta_tga_pan_pt_100ul", "TA TGA 100 µL 铂金样品盘（952018.906）", "TA Instruments TGA 100 uL platinum sample pan (952018.906)",
                "platinum", PT, 0.0100, 0.0020, 0.0001, "952018.906 (100 uL platinum sample pan kit)", "TGA sample pan, platinum, 100 uL",
                ["件号与容积按 TA 入门指南 p.65 / p.29；外径 10 mm、高 2 mm、箔厚 0.1 mm 与质量为假设（TA 不公布尺寸）。",
                 "铂盘最高 1000 °C；金属等会与铂合金的样品用陶瓷盘（WWU SOP p.2）。挂丝未建模；机器人只放托盘位。"],
                "TGA 5500 自动进样器用 TA 100 µL 铂金样品盘（952018.906，入门指南 p.65）。", 1273.15)


def tga_pan_ceramic() -> object:
    return _pan("ta_tga_pan_ceramic_100ul", "TA TGA 100 µL 陶瓷（氧化铝）样品盘（952018.907）", "TA Instruments TGA 100 uL ceramic (alumina) sample pan (952018.907)",
                "alumina", AL2O3, 0.0106, 0.0026, 0.0005, "952018.907 (100 uL ceramic sample pan kit)", "TGA sample pan, ceramic (alumina), 100 uL",
                ["件号与容积按 TA 入门指南 p.65 / p.29；外径 10.6 mm、高 2.6 mm、壁厚 0.5 mm 与质量为假设。",
                 "氧化铝盘可到 1200 °C，多孔（WWU SOP p.2）；挂丝未建模；机器人只放托盘位。"],
                "TGA 5500 自动进样器用 TA 100 µL 陶瓷样品盘（952018.907，入门指南 p.65）。", 1473.15)


def crucible_79mf6() -> object:
    Rt, Rb, H, t = 0.0225, 0.0150, 0.036, 0.002
    outer = [(0.0, 0.0), (Rb, 0.0), (Rt, H)]
    inner = [(Rt - t, H), (Rb - t * 0.9, t), (0.0, t)]
    a = CS._open_revolved("haldenwanger_crucible_79mf6", "Haldenwanger 瓷坩埚 79 MF/6（中型，Ø45 mm，30 mL，DIN 12904）",
                          "Haldenwanger porcelain crucible 79 MF/6, medium form, glazed, 45 mm, 30 mL (DIN 12904)",
                          "crucible", "crucible", outer, inner, "porcelain", PORCELAIN, 3e-5, "documented (listing: nominal volume 30 ml)",
                          ("crucible", "muffle_furnace_hearth", "balance_pan"), "Haldenwanger (Morgan Advanced Materials)",
                          "Porcelain crucible, medium form, glazed, DIN 12904, 45 mm, 30 ml", "79 MF/6",
                          ("haldenwanger_79mf6", "crucible_geometry_assumption", "nabertherm_l9_charging", "robot_access"), "haldenwanger_79mf6",
                          ["上口径 45 mm、高 36 mm、30 mL 按零售商列表（其规格表写 38 mL，记录差异）；底径 30 mm、壁厚 2 mm 与质量为假设。",
                           "瓷坩埚可灼烧至约 1100 °C 以上（L 9/11 最高 1100 °C）；不带盖（灰化时开口）。机器人从上方夹外壁（钳夹的替代）。"],
                          "马弗炉灰化 / 灼烧失重用 Haldenwanger 79 MF/6 中型瓷坩埚（DIN 12904）。", n_ring=16, min_t=0.002,
                          fit={"instrument.nabertherm_l9": {"slot": "hearth positions (floor of the 9 L chamber)",
                                                           "note_zh": "炉底放坩埚，彼此及与炉壁留空（手册 p.50）"}})
    a.labware.update({"max_temperature_K": 1373.15, "material": "porcelain"})
    return a


BUILDERS = {
    "ta_tga_pan_pt_100ul": tga_pan_pt,
    "ta_tga_pan_ceramic_100ul": tga_pan_ceramic,
    "haldenwanger_crucible_79mf6": crucible_79mf6,
}
