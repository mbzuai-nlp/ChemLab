"""Thermal-desorption sorbent tube for the Markes UNITY-xr (2026-10-28).

* labware.markes_tenax_ta_tube_ss - Markes International stainless-steel sorbent tube packed with Tenax TA, conditioned and capped
  (Markes part C1-CAXX-5003; Agilent cross-reference 5190-1112 "comparable to Markes p/n C1-CAXX-5003"): the industry-standard
  3.5 in. (89 mm) x 1/4 in. (6.4 mm) O.D. tube with 5 mm I.D. the UNITY-xr takes (UNITY-xr user manual QUI-1119 section 3.1.4),
  sorbent held by stainless-steel gauzes and a gauze-retaining spring, the sampling end grooved; stored with 1/4 in. brass
  Swagelok-type screw caps with combined PTFE ferrules (manual 12.2.3; caps part C-CF010, pack of 10, manual 12.7) - "tightened
  by hand plus a further quarter turn".  200 mg of Tenax TA: the bed of the Markes TDTS20 retention-volume table the UNITY-xr runtime
  library uses (assets/expansion_batch03/t3_analytical/markes_unityxr/retention_library.json, conditions sorbent_mass_kg 0.0002,
  "standard quarter-inch stainless steel").  The chemlab world (chemlab/chemlab/world/bridges_gasan.py) keeps what the bed
  adsorbed during pumped sampling in the tube's sorbed record and hands it to the UNITY-xr runtime when the tube is sealed in the
  instrument.

Documented: identity / part numbers, the tube's length, O.D., I.D. and stainless steel, the brass caps with PTFE ferrules (manual
on this machine, page numbers only; Agilent listing via search).  Not published, therefore stated assumptions: the cap outer
size (9/16 in. hex as the 1/4 in. Swagelok nut, 15 mm long), the groove, the gauze / spring masses; the mass follows from the
geometry (stainless steel 7990 kg/m3, brass 8500 kg/m3 - engineering densities).

Register (lead): "gasan_ware" in the module list of build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
SS, BRASS, TENAX_BULK = 7990.0, 8500.0, 250.0      # kg/m3: 316 stainless, free-cutting brass (engineering); Tenax TA bed: 200 mg in the bed volume
STEEL = (0.74, 0.75, 0.77, 1.0)
BRASS_RGBA = (0.78, 0.62, 0.29, 1.0)

LOCAL = {
    "markes_unityxr_manual_tubes": {
        "kind": "manufacturer",
        "reference": "Markes International UNITY-xr User Manual QUI-1119 (references/manuals/markes_unityxr/operating_manual__unity_xr_user_manual.pdf, "
                     ", not included)",
        "locator": "3.1.4 'Sample tubes': industry standard sample tubes 3.5 in. (89 mm) long by 1/4 in. (6.4 mm) O.D. with 5 mm (stainless steel) I.D., "
                   "sorbent retained by stainless-steel gauzes and a gauze retaining spring; 3.1.3: tube inserted with the sampling (grooved) end to "
                   "the rear, Viton O-rings seal ~2 mm from either end; 12.2.3 (p.73) 'Tube storage': 1/4-inch brass Swagelok-type screw caps with "
                   "combined PTFE ferrules, hand tight plus a quarter turn; 12.7 (p.83) part numbers: caps C-CF010 (10); 12.2.1: Tenax TA tubes good for "
                   "100-200 thermal cycles",
        "note": "Tube format, material, caps and handling.",
        "licence": "facts (page numbers cited; the manual is not redistributed)"},
    "markes_c1caxx5003": {
        "kind": "manufacturer",
        "reference": "Agilent listing 5190-1112 (UltiMetal Tenax TA thermal desorption tube, 'comparable to Markes p/n C1-CAXX-5003'), "
                     "https://www.agilent.com/store/de_DE/Prod-5190-1112/5190-1112 (search-indexed text, " + ACCESS + ")",
        "locator": "cross-reference to Markes part C1-CAXX-5003: stainless-steel Tenax TA tube, conditioned and capped",
        "note": "The Markes part number of the conditioned, capped Tenax TA stainless-steel tube.",
        "licence": "facts"},
    "markes_tdts20_bed": {
        "kind": "manufacturer",
        "reference": "Markes TDTS20 v8 (June 2012) 'Confirming sorbent tube retention volumes and checking for analyte breakthrough', table 2 "
                     "(as stored in assets/expansion_batch03/t3_analytical/markes_unityxr/retention_library.json)",
        "locator": "retention / safe sampling volumes for 200 mg Tenax TA in a standard 1/4 in. stainless-steel tube at 20 C",
        "note": "Bed mass of the standard Tenax TA tube.",
        "licence": "facts"},
    "td_tube_geometry_assumption": {
        "kind": "assumption",
        "reference": "cap and groove dimensions of the tube (not published)",
        "locator": "brass cap: 9/16 in. (14.3 mm) hex across flats as a 1/4 in. Swagelok nut, 15 mm long, 2 mm overlap on the tube end; sampling-end "
                   "groove 0.5 mm deep, 1 mm wide, 14 mm from the end; bed 200 mg over 60 mm; masses = volume x density (SS 7990, brass 8500 kg/m3)",
        "note": "Only the outer size the robot grasps and the empty mass depend on it.",
        "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def build_markes_tenax_tube() -> LabwareAsset:
    L, r_o, r_i = 0.089, 0.0064 / 2, 0.005 / 2
    cap_af, cap_L, overlap = 0.0143, 0.015, 0.002
    cap_r = cap_af / 2 / math.cos(math.pi / 6)            # hex corner radius
    z0 = cap_L - overlap                                  # tube bottom sits in the lower cap
    a = LabwareAsset("markes_tenax_ta_tube_ss", "labware.markes_tenax_ta_tube_ss",
                     "Markes Tenax TA 不锈钢吸附管（3.5 in × 1/4 in，200 mg，已老化带帽，C1-CAXX-5003）",
                     "Markes Tenax TA stainless-steel sorbent tube, 3.5 in. x 1/4 in. O.D., 200 mg, conditioned and capped (C1-CAXX-5003)",
                     "consumables", "labware.consumable.sorbent_tube", "passive",
                     sources=_src("markes_unityxr_manual_tubes", "markes_c1caxx5003", "markes_tdts20_bed", "td_tube_geometry_assumption",
                                  "robot_access"),
                     description_zh="Markes 工业标准热脱附吸附管：不锈钢管长 89 mm、外径 6.4 mm、内径 5 mm，装 200 mg Tenax TA（两端不锈钢网与压簧固定），"
                                    "采样端有刻槽；保存时两端用 1/4 in. 黄铜 Swagelok 式螺帽（PTFE 卡套）封住。泵吸采样时气体从刻槽端进入，挥发性有机物"
                                    "吸附在床层上；装入 UNITY-xr 后两级热脱附送入 GC。")
    tube = [Prim("cylinder", [r_o, L], [0, 0, z0 + L / 2])]
    tm = trimesh.util.concatenate([p.mesh() for p in tube])
    shell = math.pi * (r_o ** 2 - r_i ** 2) * L
    bed_kg = 2e-4
    a.add(Link("body", "管体", "装吸附剂床层；气体沿管轴流过", "316 不锈钢管 89 × 6.4 mm（内径 5 mm），Tenax TA 200 mg", visual=[(tm, STEEL)],
               collision=tube, mass_kg=shell * SS + bed_kg + 0.0003, mass_evidence="assumption",
               mass_note_zh="管壁体积 × 7990 kg/m3 + 200 mg Tenax TA + 约 0.3 g 不锈钢网与压簧（假设）", material="ss316",
               geometry_evidence="documented"))
    caps = []
    # the upper cap (the closure link): screws off upwards; the lower cap stays fixed under the standing tube in this model (the
    # world uncaps / recaps both ends together)
    for lid, zc, name in (("cap_top", z0 + L + cap_L / 2 - overlap, "上端螺帽（采样端）"), ("cap_bottom", cap_L / 2, "下端螺帽")):
        top_cap = lid == "cap_top"
        shift = overlap / 2 if top_cap else -overlap / 2
        prim = [Prim("cylinder", [cap_r * 0.97, cap_L - overlap], [0, 0, shift])]      # solid part beyond the tube end (no overlap)
        cm = trimesh.creation.cylinder(radius=cap_r, height=cap_L, sections=6)
        vol = 3 * math.sqrt(3) / 2 * cap_r ** 2 * cap_L - math.pi * r_o ** 2 * (cap_L * 0.6)
        caps.append(a.add(Link(lid, name, "密封管端（保存 / 运输）", "黄铜 Swagelok 式 1/4 in. 螺帽（PTFE 卡套），六角 14.3 mm（假设）", parent="body",
                               origin_m=[0, 0, zc],
                               joint=({"type": "prismatic", "axis": [0, 0, 1], "limits": [0.0, 0.03], "evidence": "assumption",
                                       "source_ids": ["td_tube_geometry_assumption"], "note_zh": "拧松后沿管轴向上取下"} if top_cap else None),
                               visual=[(cm, BRASS_RGBA)], collision=prim, mass_kg=vol * BRASS, mass_evidence="assumption",
                               mass_note_zh="六角体积减去管端孔 × 黄铜 8500 kg/m3（几何为假设）", material="brass", geometry_evidence="assumption",
                               detachable=top_cap)))
    top = z0 + L + cap_L - overlap
    z_g = top - HAND_ABOVE_TCP_M + 0.002              # the hand clears the top cap; the fingers close on the tube below it
    fr = top_down_frames(z_g, top, 2 * r_o, yaw_free=True, contact_z=(z_g - 0.01, z_g + 0.01),
                         note_zh="竖放在管架上：俯抓上端螺帽下方的管身（外径 6.4 mm）")
    fr["sampling_end"] = frame([0, 0, z0 + L], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="采样端（刻槽端，竖放时朝上）：泵吸采样时气体由此进入")
    fr["outlet_end"] = frame([0, 0, z0], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="另一端：接采样泵 / 质量流量控制器")
    bed_v = math.pi * r_i ** 2 * 0.060
    a.labware = {
        "type_id": a.asset_type_id, "family": "sorbent_tube", "labware_class": "td_tube_3_5in",
        "fits": ["sorbent_tube", "td_tube_3_5in", "unityxr_tube_position", "td_sampling_union"],
        "maker": "Markes International", "model": "Tenax TA stainless-steel sorbent tube, 3.5 in. x 1/4 in. O.D., conditioned and capped",
        "catalogue_no": "C1-CAXX-5003 (caps C-CF010)",
        "sorbent": {"name": "Tenax TA (poly(2,6-diphenyl-p-phenylene oxide))", "mass_kg": bed_kg, "source_id": "markes_tdts20_bed",
                    "max_temperature_k": 623.15, "max_temperature_note": "the UNITY-xr runtime's Tenax limit (EPA TO-17 table 3, 350 C)"},
        "nominal_capacity_m3": round(math.pi * r_i ** 2 * L, 10),
        "nominal_capacity_evidence": "derived: pi x (2.5 mm)^2 x 89 mm (documented I.D. and length); the bed fills 60 mm of it (assumption)",
        "brim_capacity_m3": round(math.pi * r_i ** 2 * L, 10), "brim_capacity_evidence": "the tube bore",
        "interior": {"shape": "cylinder", "radius_m": r_i, "floor_m": z0, "height_m": z0 + L, "neck_radius_m": r_i,
                     "bed": {"length_m": 0.060, "volume_m3": round(bed_v, 10)},
                     "note_zh": "内腔 Ø5 mm × 89 mm，床层 60 mm（假设）；吸附在床层上的有机物记在世界的 sorbed 记录里（不是游离液体）"},
        "outer": {"size_m": [round(2 * cap_r, 5), round(2 * cap_r, 5), round(top, 5)], "tube_od_m": 2 * r_o, "tube_length_m": L,
                  "source_id": "markes_unityxr_manual_tubes"},
        "size_m": [round(2 * cap_r, 5), round(2 * cap_r, 5), round(top, 5)],
        "frames": fr, "empty_mass_kg": None, "franka_grasp_ok": bool(2 * r_o <= FRANKA_MAX_GRASP_M), "stands_upright": True,
        "closure": {"type": "screw_cap", "thread": "1/4 in. Swagelok-type tube fitting (brass cap + PTFE ferrule; 7/16-20 UNF nut thread)",
                    "link": "cap_top", "joint": "cap_top_joint", "axis": [0, 0, 1], "second_cap_link": "cap_bottom", "clear_lift_m": 0.02,
                    "unscrew_sign": 1, "turns": 4.0, "pitch_m": round(0.0254 / 20, 6), "detach_after_rad": round(2 * math.pi * 4.0, 6),
                    "turns_evidence": "assumption: about 4 turns of a 20 threads/in. nut to take the cap off the tube end",
                    "rule_zh": "两端螺帽一起拧下 / 拧上（手紧再加 1/4 圈，手册 12.2.3）；世界里 uncap / recap 同时作用于两端"},
        "mass_cap_kg": None,
        "storage_note_zh": "已老化、两端带帽，竖放在分析台的吸附管架上；Tenax TA 管可用 100-200 次热循环（手册 12.2.1）",
        "instrument_fit": {"instrument.markes_unityxr": {"slots": ["tube"], "source": "UNITY-xr manual 3.1.3-3.1.4",
                                                         "note_zh": "取下两端螺帽，刻槽端朝仪器后方放入，压下封管杆"}},
    }
    a.labware["mass_cap_kg"] = round(sum(c.mass_kg for c in caps), 6)
    # round E2 fix: mass_cap_kg is the closure's mass - both end caps, as the world uncaps / recaps both ends together; the single caps
    # apart for an asset that models them as separate bodies (the Matterix port: the top cap is its own rigid body, the bottom one fixed)
    a.labware["mass_cap_top_kg"] = round(caps[0].mass_kg, 6)
    a.labware["mass_cap_bottom_kg"] = round(caps[1].mass_kg, 6)
    a.labware["mass_cap_note"] = ("mass_cap_kg = both end caps (the closure: the world uncaps / recaps both ends together); "
                                  "per cap: mass_cap_top_kg, mass_cap_bottom_kg")
    a.labware["empty_mass_kg"] = round(sum(l.mass_kg for l in a.links), 6)
    a.prop("body", "length_m", L, "m", "管长 3.5 in.（89 mm）", "documented", ["markes_unityxr_manual_tubes"])
    a.prop("body", "outer_diameter_m", 2 * r_o, "m", "外径 1/4 in.（6.4 mm）", "documented", ["markes_unityxr_manual_tubes"])
    a.prop("body", "inner_diameter_m", 2 * r_i, "m", "内径 5 mm（不锈钢管）", "documented", ["markes_unityxr_manual_tubes"])
    a.prop("body", "sorbent_mass_kg", bed_kg, "kg", "Tenax TA 200 mg（TDTS20 表的标准床层）", "documented", ["markes_tdts20_bed"])
    a.prop("cap_top", "hex_across_flats_m", cap_af, "m", "螺帽六角对边（假设：1/4 in. Swagelok 螺母 9/16 in.）", "assumption", ["td_tube_geometry_assumption"])
    a.contract_ports = {"sampling_end": {"component_id": "body", "medium": "gas", "direction": "in", "frame": "frame:sampling_end",
                                         "meaning_zh": "刻槽采样端：泵吸采样时样气由此进入床层",
                                         "connection_constraints": ["采样时取下螺帽，两端接 1/4 in. 管接头；保存时两端拧上螺帽"]},
                        "outlet_end": {"component_id": "body", "medium": "gas", "direction": "out", "frame": "frame:outlet_end",
                                       "meaning_zh": "出气端：接采样泵 / 流量控制器", "connection_constraints": []}}
    a.limitations_zh = ["管长、外径、内径、不锈钢、黄铜螺帽与 PTFE 卡套、零件号按 Markes UNITY-xr 手册与 Agilent 交叉参考；200 mg Tenax TA 按 TDTS20 表的标准床层。",
                        "螺帽外形、刻槽、网与压簧质量为假设；质量由几何与密度计算。",
                        "吸附与穿透在 chemlab 世界里按 TDTS20 的 20 C 保留体积（集总模型，与 UNITY-xr 运行层相同）计算，不解析床层轴向分布。"]
    return a


BUILDERS = {
    "markes_tenax_ta_tube_ss": build_markes_tenax_tube,
}
