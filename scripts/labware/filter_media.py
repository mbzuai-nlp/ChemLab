"""Filter media for removing fine solids (palladium black) at gram scale (2026-10-27).

* labware.whatman_nl17_membrane_50mm - Cytiva Whatman NL 17 polyamide (nylon) membrane circles, 0.45 um, 50 mm (10414114), pack
  of 100: laid on the Whatman Grade 1 paper in the Haldenwanger 127 C/1 Büchner funnel (55 mm paper, 44 mm perforated area); the
  paper is its support on the perforated plate.  The chemlab world (chemlab/chemlab/world/robot.py fit_paper with --box,
  world/workup.py membrane_resistance, world/particles.py) reads pore_size_m, water_flow_ml_min_cm2, water_flow_dp_pa and
  diameter_m from the catalog.

The filter aid (Celite 545) is not an asset here: it is a material (substances.json ``celite_545``, added through
scripts/substances/new_substances.py) kept in an existing jar type (labware.nalgene_wm_hdpe_500ml, Nalgene 312189-0016); its
data (permeability, wet density, true density) are in chemlab/chemlab/world/particles.py FILTER_AIDS with their sources.

Documented: identity, catalogue number, diameter, pore size, pack size, thickness, water flow at 0.9 bar, maximum temperature,
bubble point, hydrophilic polyamide (LOCAL sources).  Not published, therefore stated assumptions: the membrane porosity and so its
mass (porosity 0.7 of a comparable 0.45 um microfiltration membrane - Merck Durapore 0.45 um lists 70 % - and nylon 6,6 at
1140 kg/m3).  Edge bypass: a 50 mm membrane on a 55 mm paper leaves a 2.5 mm ring of paper; liquid entering it has to run
>= 3 mm sideways through the 0.18 mm paper to reach the 44 mm perforated area - a Darcy estimate (paper permeability from its
Herzberg time) gives under 1 % of the flow, so the world neglects it (stated in the asset's limitations).

Register (lead): add "filter_media" to the module list in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-27"
NYLON66 = 1140.0                    # polyamide 6,6 density (assumption for the membrane polymer)
MEMBRANE_POROSITY = 0.70            # assumption (module doc)
MEMBRANE_WHITE = (0.96, 0.96, 0.95, 1.0)

LOCAL = {
    "whatman_nl17_10414114": {
        "kind": "manufacturer",
        "reference": "Cytiva Whatman polyamide membrane circles (NL 17), 0.45 um, 50 mm, 100/pk, cat. 10414114 "
                     "(https://www.cytivalifesciences.com/en/us/products/items/polyamide-membrane-circles-p-04556); distributor table "
                     "Hermes LabSystems 'Membrane filters Grade NL made from pure polyamide' "
                     "(https://katalog.hermeslab.sk/en/Membrane-filters-Grade-NL-made-from-pure-polyamide-p)",
        "locator": "NL 17 9057454 / 10414114: diameter 50 mm, type NL 17, pore size 0.45 um (rows 10414106 25 mm, 10414112 47 mm); "
                   "material PA, autoclavable, max. temp. resistance 135 C (read " + ACCESS + ")",
        "note": "Identity, diameter, pore size and pack of the membrane; the Cytiva item page renders by script (title and pack read from the search index).",
        "licence": "facts"},
    "whatman_nl17_specs": {
        "kind": "manufacturer",
        "reference": "Whatman NL 17 polyamide membrane circle specifications as listed by Polyscientific (https://www.poly.my/?p=6569) and "
                     "Tisch Scientific / scientificfilters.com for 10414112 (https://scientificfilters.com/whatman/membranes-nylon-membranes-polyamide-10414112); "
                     "Sigma-Aldrich WHA10414112 (NL 17: thickness 110 um, water flow 20 mL/min/cm2 at 0.9 bar, bubble point 2.8 bar, 135 C)",
        "locator": "Polyscientific: 'Membrane Type: NL17, Operating temp. max.: 135 C, Water Flow Rate (Delta p equals 0.9 bar): 20 ml/min/cm2, "
                   "Pore Size: 0.45 um, Diameter: 25 mm, 47 mm, 50 mm'; Tisch: 'Membrane Thickness 110um, Bubble Point 32-46psi, pH Range 3-14, "
                   "Wettability Hydrophilic, Material Nylon' (read " + ACCESS + ")",
        "note": "Thickness, water flow at 0.9 bar (-> the world's membrane resistance), bubble point, temperature limit of NL 17.",
        "licence": "facts"},
    "membrane_porosity_assumption": {
        "kind": "assumption",
        "reference": "membrane porosity (not published for NL 17)",
        "locator": "porosity 0.70 as Merck Durapore 0.45 um (HVLP: '0.45 um pore size, 70 % porosity', merckmillipore.com HVLP04700, "
                   "search-indexed " + ACCESS + ") and nylon 6,6 density 1140 kg/m3: mass = area x 110 um x 0.30 x 1140 kg/m3",
        "note": "Only the membrane mass depends on it.",
        "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def build_nl17_membrane() -> LabwareAsset:
    d, t = 0.050, 1.1e-4
    area = math.pi * d * d / 4
    disc = trimesh.creation.cylinder(radius=d / 2, height=t, sections=64)
    disc.apply_translation([0.0, 0.0, t / 2])
    t_col = 5e-4
    mass = area * t * (1 - MEMBRANE_POROSITY) * NYLON66
    flow, dp = 20.0, 0.9e5
    a = LabwareAsset("whatman_nl17_membrane_50mm", "labware.whatman_nl17_membrane_50mm",
                     "Whatman NL 17 尼龙（聚酰胺）滤膜 0.45 µm Ø50 mm（Cytiva 10414114，100 张/盒）",
                     "Cytiva Whatman NL 17 polyamide membrane circles, 0.45 um, 50 mm (10414114), pack of 100", "consumables",
                     "labware.consumable.membrane_filter", "passive",
                     sources=_src("whatman_nl17_10414114", "whatman_nl17_specs", "membrane_porosity_assumption", "robot_access"),
                     description_zh="Whatman NL 17 亲水聚酰胺（尼龙）滤膜：孔径 0.45 µm、Ø50 mm、厚 110 µm，0.9 bar 下水通量 20 mL/(min·cm2)，"
                                    "最高 135 °C，耐醇类等有机溶剂；铺在 Haldenwanger 127 C/1 布氏漏斗里的 Whatman 1 号滤纸上（滤纸作支撑），"
                                    "截留滤纸放过的细颗粒（如钯黑细粉）。")
    a.add(Link("body", "滤膜", "截留 ≥ 0.45 µm 的颗粒；滤液透过", "聚酰胺滤膜圆片 Ø50 mm × 0.11 mm", visual=[(disc, MEMBRANE_WHITE)],
               collision=[Prim("cylinder", [d / 2, t_col], [0.0, 0.0, t_col / 2])], mass_kg=mass, mass_evidence="assumption",
               mass_note_zh="面积 × 厚 110 µm × (1 − 孔隙率 0.70) × 1140 kg/m3（孔隙率与密度为假设）", material="polyamide",
               geometry_evidence="documented", geometry_note_zh="直径 50 mm、厚 110 µm 按 Cytiva / 经销商；碰撞厚度加到 0.5 mm 便于物理稳定"))
    a.properties["_mass_sources"] = {"body": ["membrane_porosity_assumption", "whatman_nl17_specs"]}
    fr = top_down_frames(t / 2, t, d, yaw_free=True, contact_z=(0.0, t), note_zh="平铺的滤膜无法用 Franka 俯抓（指下没有空隙）")
    fr["grasp"]["franka_ok"] = False
    fr["grasp"]["franka_blocked_reason"] = "flat 0.11 mm membrane lying on a surface: no finger clearance (laid from the pack with tweezers: a host action)"
    fr["center"] = frame([0.0, 0.0, t], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="上表面中心：在漏斗里时 = 滤纸上表面 + 厚度")
    a.labware = {
        "type_id": a.asset_type_id, "family": "membrane_filter", "labware_class": "membrane_filter",
        "fits": ["membrane_filter_50mm", "buchner_funnel"],
        "maker": "Cytiva (Whatman)", "model": "Whatman NL 17 polyamide membrane circles, 0.45 um, 50 mm", "catalogue_no": "10414114",
        "diameter_m": d, "thickness_m": t, "pore_size_m": 4.5e-7, "water_flow_ml_min_cm2": flow, "water_flow_dp_pa": dp,
        "bubble_point_pa": 2.8e5, "max_temperature_K": 408.15, "material": "polyamide (nylon), hydrophilic", "pack_count": 100,
        "porosity": MEMBRANE_POROSITY, "porosity_evidence": "assumption (membrane_porosity_assumption)",
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "frames": fr, "empty_mass_kg": round(mass, 8), "franka_grasp_ok": False, "stands_upright": True, "closure": None,
        "fits_funnels": {"labware.haldenwanger_buchner_127c1_55mm": {
            "on_paper": True, "support": "labware.whatman_grade1_filter_55mm (the paper under it)", "covers_perforated_area": True,
            "perforated_diameter_m": 0.044,
            "edge_bypass_note": "50 mm membrane on a 55 mm paper: the 2.5 mm paper ring outside it reaches the perforated area only "
                                "sideways through the paper (>= 3 mm at 0.18 mm thickness): < 1 % of the flow by a Darcy estimate, neglected"}},
        "storage_note_zh": "盒装 100 张（包装盒未建模）；放耗材柜，保持干燥",
    }
    a.prop("body", "diameter_m", d, "m", "直径 50 mm", "documented", ["whatman_nl17_10414114"])
    a.prop("body", "pore_size_m", 4.5e-7, "m", "孔径 0.45 µm", "documented", ["whatman_nl17_10414114", "whatman_nl17_specs"])
    a.prop("body", "thickness_m", t, "m", "厚度 110 µm", "documented", ["whatman_nl17_specs"])
    a.prop("body", "water_flow_ml_min_cm2", flow, "mL/(min cm2)", "水通量 20 mL/(min·cm2)（Δp 0.9 bar）", "documented", ["whatman_nl17_specs"])
    a.prop("body", "water_flow_dp_pa", dp, "Pa", "水通量的测试压差 0.9 bar", "documented", ["whatman_nl17_specs"])
    a.prop("body", "bubble_point_pa", 2.8e5, "Pa", "泡点 2.8 bar", "documented", ["whatman_nl17_specs"])
    a.prop("body", "max_temperature_c", 135.0, "degC", "最高使用温度 135 °C", "documented", ["whatman_nl17_10414114", "whatman_nl17_specs"])
    a.prop("body", "pack_count", 100, "1", "每盒张数", "documented", ["whatman_nl17_10414114"])
    a.prop("body", "porosity", MEMBRANE_POROSITY, "1", "孔隙率（假设）", "assumption", ["membrane_porosity_assumption"])
    a.contract_ports = {"filter_face": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:center",
                                        "meaning_zh": "滤膜上表面：固体留在膜上，滤液透过",
                                        "connection_constraints": ["须铺在布氏漏斗的滤纸上（滤纸作支撑），先于任何物料放入",
                                                                   "截留、阻力与滤液由宿主过滤模型计算（chemlab world particles / workup）"]}}
    a.limitations_zh = ["直径、孔径、厚度、水通量（0.9 bar）、泡点、最高温度与包装按 Cytiva / 经销商资料；孔隙率 0.70 与聚合物密度为假设，质量由此计算。",
                        "50 mm 滤膜铺在 55 mm 滤纸上：膜外 2.5 mm 的滤纸环只能横向渗到 44 mm 的筛孔区，按 Darcy 估算不到流量的 1 %，世界模型忽略此旁路。",
                        "单张圆片资产；100 张的包装盒未建模（库存 count 记账）；平铺薄膜 Franka 无法俯抓，铺膜作为宿主动作。"]
    return a


BUILDERS = {
    "whatman_nl17_membrane_50mm": build_nl17_membrane,
}
