"""Sample boat of the tube furnace (2026-10-28).

* labware.haldenwanger_alsint_boat_87x17x9 - Haldenwanger combustion boat, Alsint 99.7 (99.7 % aluminium oxide), 87 x 17 x 9 mm,
  manufacturer code ALS.SCH/87X17X9, article 6.006 229 (Hermes Labsystems catalogue listing "Combustion boats, Alsint", variant table:
  Width 17.0 mm, Depth 87 mm, Height 9 mm; Labfriend listing "Haldenwanger Alsint Combustion Boat 87 x 17 x 9 mm - ALS.SCH/87X17X9";
  Fisher Scientific listing 12327018 of the Haldenwanger alumina boats: continuous use up to 1750 C).  The Carbolite TF1 12/60/300
  takes work tubes up to 60 mm outer diameter (TF1 manual title page "TF1 300mm o60mm"; TF range data sheet: furnace diameter 60 mm,
  heated length 300 mm): the 87 mm boat lies in the middle of the 300 mm heated length.  The chemlab world
  (chemlab/chemlab/world/bridges_react.py, CarboliteTF1Bridge) reads the family 'combustion_boat'.

Documented: identity, code, outer size, material, temperature rating.  Not published, therefore stated assumptions: the wall and
floor thickness 1.5 mm (the inner cavity is then 84 x 14 x 7.5 mm, a box: the real boat's inside is rounded, so the modelled brim
volume of 8.8 mL is an upper bound), and the mass (modelled shell volume x 3950 kg/m3, sintered alumina: about 18 g).
Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion.

Register (one small Edit): "react_ware" in build_labware.registries().
"""
from __future__ import annotations

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, LabwareAsset, Link, Prim, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
ALUMINA = 3950.0                     # kg/m3, sintered 99.7 % alumina (handbook value; the thermal_ware convention)
AL2O3 = (0.95, 0.94, 0.90, 1.0)

LOCAL = {
    "haldenwanger_alsint_boat_87x17x9": {
        "kind": "publication",
        "reference": "Haldenwanger combustion boats, Alsint (99.7 % Al2O3), ALS.SCH/87X17X9, article 6.006 229: Hermes Labsystems catalogue "
                     "https://katalog.hermeslab.sk/en/Combustion-boats-Alsint-p (variant table); Labfriend "
                     "https://www.labfriend.com.au/haldenwanger-alsint-combustion-boat-87x17x9mm-als-sch-87x17x9; Fisher Scientific 12327018 "
                     "https://www.fishersci.co.uk/shop/products/aluminum-oxide-combustion-boats-7/12327018",
        "locator": "Hermes variant 6006229 / ALS.SCH/87X17X9: Height 9 mm, Width 17.0 mm, Depth 87 mm, material Alsint, manufacturer "
                   "Haldenwanger GmbH; Fisher: aluminium oxide combustion boats, suitable for continuous use up to 1750 C; " + ACCESS,
        "note": "Real alumina combustion boat for a tube furnace.", "licence": "facts"},
    "alsint_boat_geometry_assumption": {
        "kind": "assumption", "reference": "boat wall / floor thickness and mass (not in the listings)",
        "locator": "wall and floor 1.5 mm, inner cavity a box 84 x 14 x 7.5 mm (the real inside is rounded: brim volume an upper bound); "
                   "mass = modelled shell volume x 3950 kg/m3", "note": "assumption", "licence": "n/a"},
    "carbolite_tf1_tube_60": {
        "kind": "manufacturer",
        "reference": "Carbolite Gero TF1 12/60/300 installation & operation instructions (references/manuals/carbolite_tf1_12_60_300, local copy) "
                     "and TF range product data sheet",
        "locator": "manual title page '1200 C Tube Furnace - TF1 300mm o60mm', p.16 specifications (heated length 300 mm, work tube 580-750 mm); "
                   "data sheet: furnace diameter 60 mm, heated length 300 mm",
        "note": "The boat lies in the heated length of the work tube.", "licence": "facts (page references)"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def alsint_boat() -> LabwareAsset:
    slug = "haldenwanger_alsint_boat_87x17x9"
    notes = "管式炉还原 / 灼烧用 Haldenwanger Alsint 99.7 氧化铝燃烧舟（87×17×9 mm，ALS.SCH/87X17X9）：样品放舟内，舟放入工作管加热区中部。"
    a = LabwareAsset(slug, f"labware.{slug}", "Haldenwanger Alsint 99.7 氧化铝燃烧舟（87×17×9 mm，ALS.SCH/87X17X9）",
                     "Haldenwanger combustion boat, Alsint 99.7 alumina, 87 x 17 x 9 mm (ALS.SCH/87X17X9)", "consumables",
                     "labware.consumable.combustion_boat", "passive", description_zh=notes,
                     sources={k: _GLOBAL_SOURCES[k] for k in ("haldenwanger_alsint_boat_87x17x9", "alsint_boat_geometry_assumption",
                                                              "carbolite_tf1_tube_60", "robot_access")})
    X, Y, H, t = 0.087, 0.017, 0.009, 0.0015
    ix, iy = X - 2 * t, Y - 2 * t
    prims = [Prim("box", [X, Y, t], [0, 0, t / 2]),
             Prim("box", [t, Y, H - t], [-(X - t) / 2, 0, t + (H - t) / 2]), Prim("box", [t, Y, H - t], [(X - t) / 2, 0, t + (H - t) / 2]),
             Prim("box", [ix, t, H - t], [0, -(Y - t) / 2, t + (H - t) / 2]), Prim("box", [ix, t, H - t], [0, (Y - t) / 2, t + (H - t) / 2])]
    m = trimesh.util.concatenate([p.mesh() for p in prims])
    vol = sum(p.mesh().volume for p in prims)
    a.add(Link("body", "燃烧舟", "盛放样品（敞口）", "Alsint 99.7 氧化铝舟 87×17×9 mm", visual=[(m, AL2O3)], collision=prims,
               mass_kg=vol * ALUMINA, mass_evidence="assumption", mass_note_zh="壳体体积 × 3950 kg/m3（烧结氧化铝）", material="alumina",
               geometry_evidence="documented"))
    z_g = 0.6 * H                                      # fingertips on the long walls; the hand stays above the boat
    fr = top_down_frames(z_g, H, Y, yaw_free=False, contact_z=(0.002, H), note_zh="俯抓两长边（舟宽 17 mm）；热舟不抓（≤ 50 °C）")
    fr["grasp"]["franka_ok"] = Y <= FRANKA_MAX_GRASP_M
    brim = ix * iy * (H - t)
    a.labware.update({"type_id": a.asset_type_id, "family": "combustion_boat", "labware_class": "combustion_boat",
                      "fits": ["combustion_boat", "tube_furnace_boat"], "maker": "Haldenwanger GmbH",
                      "model": "Combustion boat, Alsint 99.7, 87 x 17 x 9 mm", "catalogue_no": "ALS.SCH/87X17X9 (6.006 229)", "frames": fr,
                      "nominal_capacity_m3": round(brim, 10), "nominal_capacity_evidence": "assumption (modelled brim volume)",
                      "brim_capacity_m3": round(brim, 10),
                      "interior": {"shape": "box", "size_m": [ix, iy], "radius_m": round(iy / 2, 5), "floor_m": t, "height_m": H,
                                   "note_zh": "方形内腔 84 × 14 × 7.5 mm（radius_m 为内切圆，供圆柱近似；真实内底为圆弧）"},
                      "outer": {"size_m": [X, Y, H], "source_id": "haldenwanger_alsint_boat_87x17x9"}, "stands_upright": True,
                      "franka_grasp_ok": fr["grasp"]["franka_ok"], "max_temperature_K": 2023.15, "material": "alumina",
                      "instrument_fit": {"instrument.carbolite_tf1_12_60_300": {"slot": "tube (middle of the 300 mm heated length)",
                                                                                 "note_zh": "端封拆下后由管口推入加热区中部"}}})
    a.labware.setdefault("empty_mass_kg", round(sum(l.mass_kg for l in a.links), 6))
    a.limitations_zh = ["外形 87×17×9 mm、材料与 1750 °C 连续使用按目录；壁厚 1.5 mm、方形内腔与质量为假设。",
                        "舟只敞口使用；机器人从上方夹两长边，热舟（> 50 °C）不夹。"]
    a.prop("body", "outer_size_m", [X, Y, H], "m", "外形 87×17×9 mm", "documented", ["haldenwanger_alsint_boat_87x17x9"])
    return a


BUILDERS = {
    "haldenwanger_alsint_boat_87x17x9": alsint_boat,
}
