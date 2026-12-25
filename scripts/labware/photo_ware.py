"""Reaction vials of the photochemistry stations, 2026-11-18): the vial the HepatoChem PhotoRedOx Box 4 x 20 mL holder
(HCK1022-01-004, holes 29.2 mm, chemlab/chemlab/world/bridges_photoredox.py HOLDERS['4x20ml']) is made for.

* labware.wheaton_scint_vial_20ml_986546 - DWK Life Sciences WHEATON 986546 "20 mL liquid scintillation vial, glass, urea cap,
  polyethylene cone liner, 22-400, 28 x 61 mm", case of 500 (Wheaton scintillation vials data sheet, Sigma-Aldrich copy; reseller
  listings CP Lab Safety WH-986546 and Capitol Scientific 986546: diameter x height (cap on) 28 x 61 mm, 22-400 screw thread,
  Type I borosilicate (Wheaton 180 low-potassium glass), thermoset (urea) screw cap with PE cone liner).
  Not published, assumption: the 22-400 neck (thread major diameter 22 mm, bore 15.6 mm, thread zone 10 mm, 12 threads per inch),
  wall 1.1 mm, base 2 mm, the cap 24.5 mm OD x 12.5 mm (top 2 mm), white, urea-formaldehyde 1500 kg/m3; the body height 58.5 mm
  follows from the documented 61 mm capped height (cap 12.5 mm over a 10 mm thread zone).  Mass: modelled glass x density.

Manufacturer documents are cited, not copied.

Register (one small Edit): "photo_ware" in build_labware.registries().
"""
from __future__ import annotations

import consumables as CS
from containers import CAP_WHITE, DENSITY, GLASS_CLEAR, ScrewCapSpec, build_screwcap
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-11-18"
DENSITY.setdefault("urea_formaldehyde", 1500.0)     # UF moulding compound, about 1.5 g/cm3 (assumption)

LOCAL = {
    "wheaton_986546": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, WHEATON scintillation vials data sheet (Sigma-Aldrich copy: "
                     "https://perfqws.sigmaaldrich.com/deepweb/assets/sigmaaldrich/product/documents/112/853/wheaton-scintillation-vials.pdf); "
                     "Sigma-Aldrich product DWK986546 (https://sigmaaldrich.com/BS/en/product/aldrich/dwk986546); reseller listings "
                     "CP Lab Safety WH-986546 (https://www.cplabsafety.com/20ml-ls-scintillation-glass-vials-22-400-urea-cap-pe-cone-liner-case-500/wh-986546) "
                     "and Capitol Scientific 986546",
        "locator": "986546: 20 mL, glass, urea cap, polyethylene cone liner, 22-400, 28 x 61 mm (diameter x height, cap on), 500 per case; "
                   "Type I borosilicate, Wheaton 180 low-potassium glass; thermoset screw cap (" + ACCESS + ")",
        "note": "Identity, size, closure and material of the 20 mL scintillation vial.", "licence": "facts"},
    "hepatochem_4x20ml_holder": {
        "kind": "manufacturer",
        "reference": "HepatoChem PhotoRedOx Box vial holder 4 x 20 mL, HCK1022-01-004 (the asset's geometry manifest, vials.hole_radius 14.6 mm)",
        "locator": "four 29.2 mm holes for 20 mL scintillation vials",
        "note": "The holder this vial is made for.", "licence": "facts"},
    "photo_ware_assumption": {
        "kind": "assumption",
        "reference": "sizes the maker does not publish on the cited pages (new-429b, 2026-11-18)",
        "locator": "22-400 neck: thread major diameter 22 mm, bore 15.6 mm, thread zone 10 mm, 12 threads per inch (2.1 mm pitch), one turn "
                   "(400 finish); wall 1.1 mm, base 2 mm; cap 24.5 mm OD x 12.5 mm, top 2 mm, white urea-formaldehyde (1500 kg/m3); "
                   "body 58.5 mm = 61 mm capped height - 12.5 mm cap + 10 mm thread zone",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def scint_vial_20ml() -> object:
    s = ScrewCapSpec(
        slug="wheaton_scint_vial_20ml_986546", type_id="labware.wheaton_scint_vial_20ml_986546",
        name_zh="WHEATON 20 mL 玻璃闪烁瓶（986546，28×61 mm，22-400 脲醛螺旋盖 + PE 锥形内衬）",
        name_en="DWK WHEATON 986546 20 mL glass liquid scintillation vial, 28 x 61 mm, 22-400 urea cap, PE cone liner",
        family="vial", nominal_ml=20.0, od_m=0.028, h_body_m=0.0585, h_total_m=0.061,
        neck_r_m=0.011, neck_in_r_m=0.0078, thread_zone_m=0.010, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.6,
        wall_m=0.0011, bottom_m=0.002, body_material="borosilicate_3_3", body_rgba=GLASS_CLEAR,
        cap_od_m=0.0245, cap_h_m=0.0125, cap_top_m=0.002, cap_material="urea_formaldehyde", cap_rgba=CAP_WHITE, turns=1.0,
        pitch_m=0.0021, thread_name="22-400", n_ring=12,
        sources=("wheaton_986546", "hepatochem_4x20ml_holder", "photo_ware_assumption", "iso3585", "wall_assumption", "closure_turns",
                 "robot_access"),
        dims_source="wheaton_986546", cap_source="photo_ware_assumption", nominal_source="wheaton_986546",
        labware_class="vial", fits=("vial", "scintillation_vial_20ml"),
        storage_note_zh="20 mL 闪烁瓶：光化学反应瓶（HepatoChem 4×20 mL 支架），拧紧盖后可放冰箱",
        maker="DWK Life Sciences (WHEATON)", model="20 mL glass liquid scintillation vial, urea cap, PE cone liner, 22-400, 28 x 61 mm",
        catalogue_no="986546 (case of 500)",
        extra_limitations=("28×61 mm 为带盖外形（WHEATON 986546）；瓶身高 58.5 mm 由此推得；22-400 颈部、壁厚 1.1 mm、底厚 2 mm、"
                           "盖 24.5×12.5 mm（白色脲醛）与质量为假设。",
                           "PE 锥形内衬未单独建模（并入盖）。"),
        notes_zh="DWK WHEATON 986546 20 mL 玻璃液体闪烁瓶（I 型硼硅玻璃，22-400 脲醛螺旋盖，PE 锥形内衬）：HepatoChem PhotoRedOx Box "
                 "4×20 mL 支架（HCK1022-01-004，孔径 29.2 mm）所用的瓶型。")
    a = build_screwcap(s)
    a.sources = CS._src(*s.sources)
    a.labware["nominal_capacity_evidence"] = "documented (WHEATON 986546: 20 mL)"
    a.labware["closure"]["liner"] = {"material": "polyethylene cone", "source_ids": ["wheaton_986546"]}
    a.labware["instrument_fit"] = {"instrument.hepatochem_photoredoxbox": {"slot": "4x20ml holder pos_1-pos_4", "slot_radius_m": 0.0146,
                                                                           "item_radius_m": 0.014,
                                                                           "note_zh": "HCK1022-01-004 孔径 29.2 mm；瓶外径 28 mm"}}
    return a


BUILDERS = {
    "wheaton_scint_vial_20ml_986546": scint_vial_20ml,
}
