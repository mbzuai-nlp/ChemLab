"""Sample vessels of the calorimetry and fast-kinetics instruments (2026-10-28).

* labware.netzsch_arc_sphere_ti_1in_035 - NETZSCH "MMC - ARC Module - ARC 244 - 254 - Testing Vessel - Spherical", titanium,
  1" diameter, wall .035", 1/4" neck, part no. NIB010813 (NETZSCH shop listing; the same listing has .02" titanium NIB010816,
  Hastelloy NGB820435, stainless NGB820436 and a 1/2" titanium sphere NIB011641).  The ARC module of the MMC 315 / 274 Nexus takes
  "a tube-shaped or spherical container", "usually ... a volume of between 0.1 ml and 8.5 ml" (MMC 274 Nexus brochure p.6, local copy
  references/manuals/netzsch_mmc315); its documented DTBP example ran in a "spherical titanium vessel (mass 10.028 g)" (brochure
  p.8).  The chemlab world (chemlab/chemlab/world/bridges_heat.py, ARCBridge) fills it by pipette through the neck, caps the neck,
  and the MMC 315 runtime takes its volume, mass, material and heat capacity.
* labware.hsw_normject_5ml_luer_4050 - HSW (Henke-Sass, Wolf) NORM-JECT 5 mL (6 mL) Luer syringe, 4050.000V0 (FDA GUDID
  device 04035873017400: "5 ML (6 ML)"), two-piece: polypropylene barrel, polyethylene plunger, no rubber.  The SX20 user manual
  (4140Q001, p.51) recommends "5 ml or 10 ml plastic disposable syringes" as reservoir syringes on the drive valves' Luer fittings;
  the drive syringes are filled from them with the valves in Load (p.30, p.52).  The world (bridges_heat.SX20Bridge) fills it with
  the robot's pipette and sets it on reservoir port A or B.

Documented: identities, part numbers, the sphere's 1" (25.4 mm) diameter, .035" (0.889 mm) wall and 1/4" neck, the syringe's 5 mL
(6 mL graduation) and materials.  Computed: the sphere's internal volume 4/3 pi (12.7 - 0.889 mm)^3 = 6.90 mL (the shop page also
prints "Volume: 1 mL" for all four spheres, which a 1" sphere cannot be - recorded, not used; the brochure's 8.5 mL upper end is the
outer volume of a 1" sphere, 8.58 mL).  Not published, therefore stated assumptions: the sphere's mass is taken as the 10.028 g of
the NETZSCH example vessel (the titanium shell alone computes to 7.6 g at 4510 kg/m3 - neck tube and fitting the rest), its neck
length and the transport cap (a 1/4" tube-fitting cap, 6 g); the syringe's bore, lengths and mass (geometry x resin densities).
Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion.

Register (one small Edit): "heat_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
TITANIUM = 4510.0                    # kg/m3, commercially pure titanium (handbook value)
PP, HDPE = 900.0, 950.0              # resin densities (the project's consumables assumption pp_hdpe_density)
TI_GREY = (0.62, 0.62, 0.64, 1.0)
BARREL_CLEAR = (0.93, 0.95, 0.96, 0.55)
PLUNGER_WHITE = (0.97, 0.97, 0.96, 1.0)
INCH = 0.0254

LOCAL = {
    "netzsch_shop_arc_sphere": {
        "kind": "manufacturer",
        "reference": "NETZSCH web shop, 'MMC - ARC Module - ARC 244 - 254 - Testing Vessel - Spherical' "
                     "(https://shop-at.netzsch.com/mmc-arc-module-arc-244-254-testing-vessel-spherical/, " + ACCESS + ")",
        "locator": "variant table: NIB010813 Titanium, diameter 1\", wall thickness .035\"; NIB010816 Titanium 1\" .02\"; NGB820435 Hastelloy 1\"; "
                   "NGB820436 Stainless Steel 1\"; NIB011641 Titanium 1/2\"; neck size 1/4\"; thermocouple clip: yes; 'Volume: 1 mL' (printed for "
                   "every variant; not used, a 1\" sphere holds 6.9 mL inside a .035\" wall)",
        "note": "Identity, part number, material, diameter, wall and neck of the ARC sample sphere.",
        "licence": "facts"},
    "netzsch_mmc274_brochure_container": {
        "kind": "manufacturer",
        "reference": "NETZSCH MMC 274 Nexus brochure (local copy Chemistry-Sim/references/manuals/netzsch_mmc315/datasheet__mmc274_nexus_brochure.pdf, "
                     "never published)",
        "locator": "p.6: 'A defined volume of a sample (ml scale) is placed in a tube-shaped or spherical container', 'Usually, the sample container "
                   "has a volume of between 0.1 ml and 8.5 ml'; p.8: DTBP example '... toluene in a spherical titanium vessel (mass 10.028 g)'",
        "note": "The ARC module's container range and the mass of the example titanium sphere.",
        "licence": "facts (page references)"},
    "arc_sphere_assumption": {
        "kind": "assumption",
        "reference": "mass, neck and cap of the 1\" titanium ARC sphere (not published per part)",
        "locator": "mass 10.028 g = the brochure's example vessel (the 1\" x .035\" shell computes to 7.6 g at 4510 kg/m3; neck tube and fitting "
                   "the rest); neck: 1/4\" tube 30 mm above the sphere; transport cap: 1/4\" tube-fitting cap 6 g; heat capacity 576.8 J/(kg K) is "
                   "the value the MMC 315 runtime back-calculates from the example's phi = 1.48 (runtime BACK_CALCULATED)",
        "note": "assumption", "licence": "n/a"},
    "normject_5ml_4050": {
        "kind": "manufacturer",
        "reference": "HSW NORM-JECT 5 mL Luer syringe 4050.000V0 (FDA AccessGUDID device 04035873017400, https://accessgudid.nlm.nih.gov/devices/04035873017400; "
                     "vendor listings: 2-part, PP barrel, PE piston, " + ACCESS + ")",
        "locator": "GUDID description '5 ML (6 ML)'; Henke-Sass, Wolf GmbH; two-part syringe without rubber or silicone oil",
        "note": "Identity, nominal / graduated volume and materials of the reservoir syringe.",
        "licence": "facts"},
    "sx20_manual_reservoir": {
        "kind": "manufacturer",
        "reference": "Applied Photophysics SX20 User Manual 4140Q001 (local copy references/manuals/applied_sx20, never published)",
        "locator": "p.51: 'Fit ... reservoir syringes ... to the ... Luer fittings. It is recommended that 5 ml or 10 ml plastic disposable syringes "
                   "are used'; p.30 and p.52: drive valves to Load, fill the drive syringes by pushing down the reservoir syringe pistons; p.79: "
                   "two 2.5 ml drive syringes",
        "note": "Use of the reservoir syringes on the SX20.", "licence": "facts (page references)"},
    "normject_5ml_geometry_assumption": {
        "kind": "assumption",
        "reference": "dimensions of the 5 mL Luer syringe (not published by HSW)",
        "locator": "barrel bore 12.5 mm (6 mL over 49 mm), wall 1.0 mm, barrel 62 mm, finger flange 28 x 2 mm, Luer slip tip 4.0 mm x 9 mm with a "
                   "1.2 mm bore, plunger 26 mm out; mass = volume x PP / HDPE density",
        "note": "Only the outer size, the tip opening and the empty mass depend on it.", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


# ======================================================================== NETZSCH ARC sphere
SPHERE = dict(od=1.0 * INCH, wall=0.035 * INCH, neck_od=0.25 * INCH, neck_wall=0.035 * INCH, neck_h=0.030, mass=10.028e-3, cp=576.8)


def build_arc_sphere() -> LabwareAsset:
    s = SPHERE
    R, ri = s["od"] / 2, s["od"] / 2 - s["wall"]
    vol = 4.0 / 3.0 * math.pi * ri ** 3
    rn = s["neck_od"] / 2
    z_c = R                                              # the sphere stands in a ring holder on its bottom pole (centre at R)
    a = LabwareAsset("netzsch_arc_sphere_ti_1in_035", "labware.netzsch_arc_sphere_ti_1in_035",
                     "NETZSCH ARC 模块球形钛样品容器（1\"，壁厚 .035\"，1/4\" 颈，NIB010813）",
                     "NETZSCH ARC module testing vessel, spherical, titanium, 1 in diameter, .035 in wall (NIB010813)", "consumables",
                     "labware.consumable.calorimeter_vessel", "passive",
                     sources=_src("netzsch_shop_arc_sphere", "netzsch_mmc274_brochure_container", "arc_sphere_assumption", "robot_access"),
                     description_zh="NETZSCH 绝热加速量热（ARC）模块的球形钛样品容器：外径 1\"、壁厚 .035\"、1/4\" 颈，经颈部接压力管路与热电偶夹；"
                                    "内容积按尺寸计算 6.90 mL（商城页面印的“1 mL”不可能，不采用）；质量取厂家 DTBP 示例的 10.028 g 钛球（假设为同一规格）。"
                                    "比热 576.8 J/(kg·K) 为运行层由示例 φ=1.48 反推的值。")
    shell = trimesh.creation.icosphere(subdivisions=3, radius=R)        # the outer surface (the cavity is booked in the ledger only)
    shell.apply_translation([0.0, 0.0, z_c])
    neck = Prim("cylinder", [rn, s["neck_h"]], [0.0, 0.0, 2 * R + s["neck_h"] / 2 - 0.001])
    ball = Prim("sphere", [R], [0.0, 0.0, z_c])
    vis = trimesh.util.concatenate([shell, neck.mesh()])
    a.add(Link("body", "钛球容器", "盛放样品，经颈部接压力管路", "钛球 Ø25.4 mm（壁 0.889 mm）+ 1/4\" 颈管",
               visual=[(vis, TI_GREY)], collision=[ball, neck], mass_kg=s["mass"], mass_evidence="assumption",
               mass_note_zh="取厂家示例钛球质量 10.028 g（壳体按尺寸算 7.6 g，其余为颈管与接头，假设）", material="titanium",
               geometry_evidence="documented", geometry_note_zh="外径、壁厚、颈径按 NETZSCH 商城 NIB010813；颈长为假设"))
    top = 2 * R + s["neck_h"]
    fr = top_down_frames(top - 0.012, top, s["neck_od"] + 0.002, yaw_free=True, contact_z=(top - 0.02, top - 0.004),
                         note_zh="俯抓颈管（1/4\"）；球坐在环形支架上")
    fr["neck"] = frame([0.0, 0.0, top], "base_link", note_zh="颈口：移液加样、接压力管路（Swagelok 接头）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "arc_vessel", "labware_class": "arc_sphere",
        "fits": ["arc_vessel", "netzsch_arc_cell"],
        "maker": "NETZSCH", "model": "MMC - ARC Module - ARC 244 - 254 - Testing Vessel - Spherical, titanium, 1\", wall .035\", neck 1/4\"",
        "catalogue_no": "NIB010813",
        "nominal_capacity_m3": round(vol, 10), "brim_capacity_m3": round(vol, 10),
        "nominal_capacity_evidence": "computed from the documented 1\" diameter and .035\" wall (4/3 pi r_i^3)",
        "interior": {"shape": "sphere", "radius_m": round(ri, 6), "floor_m": round(z_c - ri, 6), "height_m": round(2 * ri, 6),
                     "neck_radius_m": round(rn - s["neck_wall"], 6),
                     "note_zh": "球形内腔 Ø23.6 mm；只经 1/4\" 颈管内孔与外界相通"},
        "outer": {"size_m": [s["od"], s["od"], round(top, 4)], "source_id": "netzsch_shop_arc_sphere"},
        "material": "titanium", "specific_heat_j_kg_k": s["cp"], "specific_heat_evidence": "back-calculated (MMC 315 runtime, NETZSCH DTBP example phi 1.48)",
        "max_fill_fraction": 0.9, "max_fill_evidence": "the MMC 315 runtime's rule (liquid at most 90 % of the container volume, CONTAINER_OVERFILLED)",
        "frames": fr, "empty_mass_kg": round(s["mass"] + 0.006, 6), "mass_cap_kg": 0.006,
        "mass_evidence": "10.028 g sphere (example vessel, assumption) + 6 g 1/4\" tube-fitting cap (assumption)",
        "franka_grasp_ok": True, "grasp_note": "grip the 1/4\" neck", "stands_upright": True,
        "closure": {"type": "tube_fitting_cap", "cap": "1/4\" tube-fitting cap (transport; in the ARC the neck goes onto the pressure line)",
                    "geometry": "not modelled (ledger closure only)"},
        "pressure_rating_pa": 150e5, "pressure_rating_evidence": "the ARC module's pressure range up to 150 bar (MMC 274 brochure p.6) - assumption that "
                                                                 "the sphere is rated for it",
        "instrument_fit": {"instrument.netzsch_mmc315": {"with": "the ARC module's pressure line (1/4\" fitting) and thermocouple clip",
                                                         "note_zh": "托盘拉出、盖打开后放入量热腔并接管；测试后冷却到 60 °C 以下才能取出"}},
    }
    a.prop("body", "diameter_m", s["od"], "m", "外径 1\"", "documented", ["netzsch_shop_arc_sphere"])
    a.prop("body", "wall_m", s["wall"], "m", "壁厚 .035\"", "documented", ["netzsch_shop_arc_sphere"])
    a.prop("body", "internal_volume_m3", round(vol, 10), "m3", "内容积（由厂家外径与壁厚计算）", "documented", ["netzsch_shop_arc_sphere"])
    a.prop("body", "mass_kg", s["mass"], "kg", "质量（取示例钛球 10.028 g）", "assumption", ["netzsch_mmc274_brochure_container", "arc_sphere_assumption"])
    a.contract_ports = {"neck": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:neck",
                                 "meaning_zh": "颈口：加样；在 ARC 中接压力管路",
                                 "connection_constraints": ["装液不超过容积的 90 %（MMC 315 运行层规则）"]}}
    a.limitations_zh = ["外径、壁厚、颈径与零件号按 NETZSCH 商城；内容积为计算值；质量取厂家示例钛球 10.028 g（假设为同一规格），颈长与运输帽为假设。",
                        "比热 576.8 J/(kg·K) 为 MMC 315 运行层由厂家示例反推；压力等级假设与 ARC 模块 150 bar 相同。",
                        "碰撞体为实心球 + 颈管；内腔只在账本中记账。"]
    return a


# ======================================================================== HSW NORM-JECT 5 mL Luer
def build_normject_5ml() -> LabwareAsset:
    bore_r, wall = 0.00625, 0.0010
    r_out = bore_r + wall
    L_barrel, z0 = 0.062, 0.011
    tip_r, tip_h, tip_bore_r = 0.0020, 0.009, 0.0006
    a = LabwareAsset("hsw_normject_5ml_luer_4050", "labware.hsw_normject_5ml_luer_4050",
                     "HSW NORM-JECT 5 mL（6 mL）Luer 一次性注射器（4050.000V0）",
                     "HSW NORM-JECT 5 mL (6 mL) Luer syringe, two-part PP/PE (4050.000V0)", "consumables",
                     "labware.consumable.syringe", "passive",
                     sources=_src("normject_5ml_4050", "sx20_manual_reservoir", "normject_5ml_geometry_assumption", "pp_hdpe_density",
                                  "robot_access"),
                     description_zh="两件式（聚丙烯针筒 + 聚乙烯活塞，无橡胶无硅油）5 mL 一次性 Luer 注射器，刻度到 6 mL；SX20 停流仪手册建议用 5 或 10 mL "
                                    "塑料注射器作储液注射器，接在驱动阀的 Luer 接口上，阀在 Load 位时把试剂推入 2.5 mL 驱动注射器。尺寸为假设。")
    barrel = [Prim("cylinder", [r_out, L_barrel], [0, 0, z0 + L_barrel / 2])]
    tip = [Prim("cylinder", [tip_r, tip_h], [0, 0, z0 - tip_h / 2])]
    flange = [Prim("box", [0.028, 0.0145, 0.002], [0, 0, z0 + L_barrel + 0.001])]
    m_barrel = trimesh.util.concatenate([p.mesh() for p in barrel + tip + flange])
    shell_vol = math.pi * (r_out ** 2 - bore_r ** 2) * L_barrel + math.pi * (tip_r ** 2 - tip_bore_r ** 2) * tip_h + 0.028 * 0.0145 * 0.002
    a.add(Link("body", "针筒", "盛放试剂（Luer 锥头）", "聚丙烯针筒 Ø14.5 × 62 mm，Luer 锥头", visual=[(m_barrel, BARREL_CLEAR)],
               collision=barrel + tip + flange, mass_kg=shell_vol * PP, mass_evidence="assumption",
               mass_note_zh="壁厚 1.0 mm 的针筒与锥头的塑料体积 × PP 900 kg/m3（几何为假设）", material="pp", geometry_evidence="assumption"))
    rod = [Prim("box", [0.010, 0.010, 0.026], [0, 0, 0.013]), Prim("cylinder", [0.0105, 0.0015], [0, 0, 0.026 + 0.00075])]
    m_rod = trimesh.util.concatenate([p.mesh() for p in rod])
    a.add(Link("plunger", "活塞杆", "推出试剂", "聚乙烯活塞杆（十字筋，体积按 35 % 实心计）", parent="body", origin_m=[0, 0, z0 + L_barrel + 0.002],
               visual=[(m_rod, PLUNGER_WHITE)], collision=rod, mass_kg=sum(p.mesh().volume for p in rod) * HDPE * 0.35,
               mass_evidence="assumption", mass_note_zh="体积 × HDPE 950 kg/m3 × 35 %（几何为假设）", material="hdpe", geometry_evidence="assumption"))
    top = z0 + L_barrel + 0.002 + 0.026 + 0.0015
    z_g = top - HAND_ABOVE_TCP_M + 0.001
    fr = top_down_frames(z_g, top, 2 * r_out, yaw_free=True, contact_z=(z_g - 0.008, z_g + 0.008),
                         note_zh="俯抓针筒上部（法兰下方）；注射器竖放，锥头朝下")
    fr["tip"] = frame([0.0, 0.0, z0 - tip_h], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="Luer 锥头出口（接 SX20 驱动阀的 Luer 接口）")
    nominal, brim = 5e-6, 6e-6
    a.labware = {
        "type_id": a.asset_type_id, "family": "syringe", "labware_class": "luer_syringe_5ml",
        "fits": ["syringe", "luer_syringe_5ml", "sx20_reservoir_port"],
        "maker": "Henke-Sass, Wolf (HSW)", "model": "NORM-JECT 5 mL (6 mL) Luer, two-part", "catalogue_no": "4050.000V0",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (GUDID '5 ML (6 ML)')",
        "brim_capacity_m3": brim, "brim_capacity_evidence": "documented: graduated to 6 mL (GUDID '5 ML (6 ML)')",
        "interior": {"shape": "cylinder", "radius_m": bore_r, "floor_m": z0, "height_m": L_barrel, "neck_radius_m": tip_bore_r,
                     "note_zh": "针筒内腔 Ø12.5 mm；只经 Luer 锥头 Ø1.2 mm 的孔与外界相通"},
        "outer": {"size_m": [0.028, 0.0145, round(top, 4)], "source_id": "normject_5ml_geometry_assumption"},
        "frames": fr, "empty_mass_kg": round(sum(l.mass_kg for l in a.links), 6), "franka_grasp_ok": bool(2 * r_out <= FRANKA_MAX_GRASP_M),
        "stands_upright": True, "closure": None, "lubricant_free": True,
        "storage_note_zh": "单支；SX20 的储液注射器放在量热台耗材托盘（calorimetry_tray）",
    }
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称 5 mL", "documented", ["normject_5ml_4050"])
    a.prop("body", "brim_capacity_m3", brim, "m3", "刻度到 6 mL", "documented", ["normject_5ml_4050"])
    a.prop("body", "bore_radius_m", bore_r, "m", "针筒内半径（假设）", "assumption", ["normject_5ml_geometry_assumption"])
    a.contract_ports = {"luer_tip": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:tip",
                                     "meaning_zh": "Luer 锥头：吸入试剂；接 SX20 驱动阀（Load 位）把试剂推入驱动注射器",
                                     "connection_constraints": ["SX20：驱动阀在 Load 位时推储液注射器活塞、同时拉驱动注射器活塞，避免气泡（手册 p.31）"]}}
    a.limitations_zh = ["身份、容量与材料按 FDA GUDID 与销售页；针筒内径、壁厚、长度为假设，质量由几何与树脂密度计算。",
                        "针头未建模（接 Luer 接口时不用针头）。"]
    return a


BUILDERS = {
    "netzsch_arc_sphere_ti_1in_035": build_arc_sphere,
    "hsw_normject_5ml_luer_4050": build_normject_5ml,
}
