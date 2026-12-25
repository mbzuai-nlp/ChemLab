"""Consumables of the chromatography sample-introduction front ends (2026-10-28): the vial the bridge of
chemlab/chemlab/world/bridges_chromatography.py hands to the Teledyne Tekmar Atomx XYZ purge-and-trap concentrator.

* labware.chemglass_cg4907_02_voa_vial_40ml - Chemglass CG-4907-02 "Vial, Sample, Pre-Cleaned, 40mL, Clear, 28x95mm, GPI 24-400,
  with PTFE Lined Screw Cap", pack of 72 (Chemglass Life Sciences product page "Pre-cleaned sample vials with PTFE lined screw cap,
  clear and amber vials, Type 1 borosilicate glass": "pre-cleaned and certified for volatile organic analysis ... fully assembled
  with green polypropylene closure and 0.125" PTFE silicone septa.  Made from Type 1 borosilicate glass").
  The Atomx XYZ user manual (Table 1-2 Performance Specifications, p.1-5; section 1.5.2 Vials) asks for exactly this class of vial:
  nominal 40 mL, single hole cap with PTFE-faced silicone septum per USEPA specifications, 3-3/4 in (9.5 cm) high without cap and
  septum, 1-1/16 in (2.7 cm) OD, 24 mm cap; vials may not exceed 2.83 cm OD including labels; 84 tray positions.
  Not published, assumption: the 24-400 neck (thread major diameter 24 mm, bore 17 mm, thread zone 10 mm), wall 1.3 mm, base 2 mm,
  the green open-top cap 26.5 mm OD x 12.5 mm with a 3.2 mm septum, one turn of an 8 tpi thread (400 finish).

* labware.merck_105629_hptlc_silica60_f254_10x10 - Merck HPTLC silica gel 60 F254 glass plates 10 x 10 cm, 100 pcs, 1.05629.0001
  (MZ-Analysentechnik product page "SILICA 60 F254 HPTLC-PLATES 10 X10 CM, Part Number 1.05629.0001, Manufacturer Merck, packaging
  unit 100 pcs"; Sigma-Aldrich / Merck product 105629).  The plate size the CAMAG TLC Scanner 4 runtime models (10 x 10 cm,
  silica_gel_60_f254).  Not published here, assumption: glass 1.3 mm, layer 200 um (Merck HPTLC silica gel 60 glass plates).
* labware.camag_0225155_twin_trough_chamber_10x10 - CAMAG Twin Trough Chamber for 10 x 10 cm plates, with stainless steel lid,
  022.5155 (camag.com product page "CAMAG Twin Trough Chamber": glass tank with two troughs for manual development; ordering
  information 022.5155).  Not published here, assumption: outer 115 x 55 x 105 mm, glass 3 mm, the troughs split by a 15 mm ridge;
  the mobile phase goes into one trough (about 5 mL for a 10 x 10 cm chamber, a common CAMAG figure - assumption).

Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion this round.

Register (one small Edit): "chrom_ware" in build_labware.registries().
"""
from __future__ import annotations

import consumables as CS
from containers import GLASS_CLEAR, ScrewCapSpec, build_screwcap
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
PP_GREEN = (0.16, 0.55, 0.27, 1.0)

LOCAL = {
    "chemglass_cg4907_02": {
        "kind": "manufacturer",
        "reference": "Chemglass Life Sciences, 'Pre-cleaned sample vials with PTFE lined screw cap, clear and amber vials, Type 1 borosilicate "
                     "glass' (https://chemglass.com/pre-cleaned-sample-vials-with-ptfe-lined-screw-cap-clear-and-amber-vials-type-1-borosilicate-glass); "
                     "reseller listing CG-4907-02 (https://www.calpaclab.com/vial-sample-pre-cleaned-40ml-clear-28x95mm-gpi-24-400-with-ptfe-lined-screw-cap-pack-72/cg-4907-02)",
        "locator": "CG-4907-02 Vial, Sample, Pre-Cleaned, 40mL, Clear, 28x95mm, GPI 24-400, with PTFE Lined Screw Cap, P72; 'pre-cleaned and "
                   "certified for volatile organic analysis', 'green polypropylene closure and 0.125\" PTFE silicone septa', 'Type 1 borosilicate "
                   "glass', certificate of analysis in each case (" + ACCESS + ")",
        "note": "Identity, size, closure and material of the 40 mL VOA vial.", "licence": "facts"},
    "atomx_manual_vials": {
        "kind": "manufacturer",
        "reference": "Teledyne Tekmar Atomx XYZ user manual (local copy in Chemistry-Sim/references/manuals/teledyne_atomxxyz, never published)",
        "locator": "Table 1-2 Performance Specifications p.1-5: 84 positions for 40 mL VOA vials; nominal 40 mL capacity, single hole cap with "
                   "PTFE-faced silicone septum per USEPA specifications, 3-3/4 in (9.5 cm) high without cap and septum, 1-1/16 in (2.7 cm) O.D., "
                   "24 mm ID cap; maximum sample concentration 1 ppm; section 1.5.2 Vials: vials cannot exceed 1.115 in (2.83 cm) O.D. "
                   "including labels",
        "note": "The vial the Atomx XYZ autosampler takes.", "licence": "facts (page references)"},
    "chrom_ware_assumption": {
        "kind": "assumption",
        "reference": "sizes the maker does not publish (2026-10-28)",
        "locator": "GPI 24-400 neck: thread major diameter 24 mm, bore 17 mm, thread zone 10 mm, 8 threads per inch (3.2 mm pitch), one turn "
                   "(400 finish); wall 1.3 mm, base 2 mm; open-top cap 26.5 mm OD x 12.5 mm, top 2.5 mm (incl. the 3.2 mm septum seat)",
        "note": "assumption", "licence": "n/a"},
}
LOCAL.update({
    "merck_105629": {
        "kind": "manufacturer",
        "reference": "MZ-Analysentechnik, product page '1.05629.0001 SILICA 60 F254 HPTLC-PLATES 10 X10 CM' "
                     "(https://www.mz-at.de/en/1056290001-silica-60-f254hptlc-plates-10-x10-cm.html); Sigma-Aldrich / Merck product 105629 "
                     "(https://sigmaaldrich.com/DK/en/product/mm/105629)",
        "locator": "Part Number 1.05629.0001, Manufacturer Merck, HPTLC silica gel 60 F254, glass plates 10 x 10 cm, packaging unit 100 pcs ("
                   + ACCESS + ")",
        "note": "Identity and size of the HPTLC plate.", "licence": "facts"},
    "camag_twin_trough_022_5155": {
        "kind": "manufacturer",
        "reference": "CAMAG, product page 'CAMAG Twin Trough Chamber' (https://www.camag.com/product/camag-twin-trough-chamber)",
        "locator": "glass tank with two troughs for manual development; available for 20 x 10, 20 x 20 and 10 x 10 cm plates; steel or glass "
                   "lid; ordering information '022.5155 CAMAG Twin Trough Chamber for 10 x 10 cm plates, with stainless steel lid'; "
                   "saturation pad recommended (" + ACCESS + ")",
        "note": "Identity of the developing chamber.", "licence": "facts"},
    "tlc_ware_assumption": {
        "kind": "assumption",
        "reference": "sizes the makers do not publish on the cited pages (2026-10-28)",
        "locator": "HPTLC plate: glass 1.3 mm, silica layer 200 um; twin trough chamber 10 x 10: outer 115 x 55 x 105 mm, glass 3 mm, "
                   "ridge 15 mm high between the troughs, stainless-steel lid 1 mm; about 5 mL mobile phase in one trough",
        "note": "assumption", "licence": "n/a"},
})
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def voa_vial() -> object:
    s = ScrewCapSpec(
        slug="chemglass_cg4907_02_voa_vial_40ml", type_id="labware.chemglass_cg4907_02_voa_vial_40ml",
        name_zh="Chemglass 40 mL VOA 样品瓶（CG-4907-02，28×95 mm，GPI 24-400，绿色开孔盖 + PTFE/硅胶隔垫）",
        name_en="Chemglass CG-4907-02 pre-cleaned 40 mL VOA vial, 28 x 95 mm, GPI 24-400, septum cap",
        family="vial", nominal_ml=40.0, od_m=0.028, h_body_m=0.095, h_total_m=0.0975,
        neck_r_m=0.012, neck_in_r_m=0.0085, thread_zone_m=0.010, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.6,
        wall_m=0.0013, bottom_m=0.002, body_material="borosilicate_3_3", body_rgba=GLASS_CLEAR,
        cap_od_m=0.0265, cap_h_m=0.0125, cap_top_m=0.0025, cap_material="pp", cap_rgba=PP_GREEN, turns=1.0, pitch_m=0.0032,
        thread_name="GPI 24-400", n_ring=12,
        sources=("chemglass_cg4907_02", "atomx_manual_vials", "chrom_ware_assumption", "iso3585", "wall_assumption", "closure_turns",
                 "pp_hdpe_density", "robot_access"),
        dims_source="chemglass_cg4907_02", cap_source="chrom_ware_assumption", nominal_source="chemglass_cg4907_02",
        labware_class="vial", fits=("vial", "voa_vial_40ml"),
        storage_note_zh="VOA 水样瓶：装满（不留顶空）后拧紧隔垫盖，放吹扫捕集进样器托盘",
        maker="Chemglass Life Sciences", model="Vial, Sample, Pre-Cleaned, 40mL, Clear, 28x95mm, GPI 24-400, with PTFE Lined Screw Cap",
        catalogue_no="CG-4907-02 (pack of 72)",
        extra_limitations=("28×95 mm 为瓶身（Chemglass 目录；Atomx 手册：不含盖与隔垫高 9.5 cm、外径 2.7 cm）；24-400 颈部、壁厚 1.3 mm、底厚 2 mm、"
                           "盖 26.5×12.5 mm 与质量为假设。",
                           "开孔盖中间露出 PTFE/硅胶隔垫（3.2 mm）：吹扫捕集的取样针从隔垫穿入，盖不必取下；隔垫孔未单独建模。"),
        notes_zh="Chemglass CG-4907-02 预清洗 40 mL VOA 样品瓶（I 型硼硅玻璃，绿色聚丙烯盖 + 0.125 英寸 PTFE/硅胶隔垫，"
                 "按 USEPA 要求做挥发性有机物分析认证）：Teledyne Tekmar Atomx XYZ 的 84 位托盘所用的瓶型。")
    a = build_screwcap(s)
    a.sources = CS._src(*s.sources)
    a.labware["nominal_capacity_evidence"] = "documented (Chemglass CG-4907-02: 40 mL)"
    a.labware["closure"]["septum"] = {"material": "PTFE-faced silicone", "thickness_m": 0.003175, "pierceable": True,
                                      "source_ids": ["chemglass_cg4907_02", "atomx_manual_vials"]}
    a.labware["instrument_fit"] = {"instrument.teledyne_atomxxyz": {"slot": "vial tray positions 1-84", "slot_radius_m": 0.01415,
                                                                    "item_radius_m": 0.014,
                                                                    "note_zh": "托盘孔按手册上限 2.83 cm（含标签）；瓶外径 2.8 cm"}}
    return a


def hptlc_plate():
    from containers import DENSITY
    DENSITY.setdefault("soda_lime_glass", 2500.0)
    a = CS.flat_item("merck_105629_hptlc_silica60_f254_10x10", "Merck HPTLC 硅胶 60 F254 玻璃板 10×10 cm（1.05629.0001）",
                     "Merck HPTLC silica gel 60 F254 glass plate 10 x 10 cm (1.05629.0001)", "tlc_plate", "hptlc_plate",
                     (0.100, 0.100, 0.0015), (0.93, 0.94, 0.95, 0.9), "soda_lime_glass", 2500.0, ("tlc_plate", "hptlc_plate_10x10"),
                     "Merck", "HPTLC silica gel 60 F254, glass plates 10 x 10 cm, 100 pcs", "1.05629.0001",
                     ("merck_105629", "tlc_ware_assumption", "robot_access"), "merck_105629",
                     ["10×10 cm 与件号按 Merck 1.05629.0001；玻璃 1.3 mm、硅胶层 200 µm（合计 1.5 mm）与质量为假设。",
                      "点样、展开与扫描由宿主记录（板上各样道的物质量、流动相、前沿）；10 cm 宽超出 Franka 夹爪（franka_ok=false）。"],
                     "CAMAG TLC Scanner 4 用的 10×10 cm HPTLC 硅胶 60 F254 玻璃板：样品以条带点在 8 mm 处，在双槽展开缸中展开后放到扫描仪载台。",
                     franka_ok=False,
                     fit={"instrument.camag_tlcscanner": {"slot": "stage", "note_zh": "门全开、载台在 load 位时放到载台上"}},
                     extra={"layer": "silica_gel_60_f254", "layer_thickness_m": 2.0e-4, "material": "soda_lime_glass"})
    return a


def twin_trough_chamber():
    from labware_kit import LabwareAsset, Prim, top_down_frames
    X, Y, H, t, ridge = 0.115, 0.055, 0.105, 0.003, 0.015
    a = LabwareAsset("camag_0225155_twin_trough_chamber_10x10", "labware.camag_0225155_twin_trough_chamber_10x10",
                     "CAMAG 双槽展开缸 10×10 cm（022.5155，不锈钢盖）", "CAMAG Twin Trough Chamber for 10 x 10 cm plates, stainless steel lid (022.5155)",
                     "glassware", "labware.glassware.tlc_chamber", "passive",
                     description_zh="手动展开 10×10 cm TLC/HPTLC 板的双槽玻璃展开缸：流动相倒入一个槽，板斜靠在槽内，盖上不锈钢盖。",
                     sources=CS._src("camag_twin_trough_022_5155", "tlc_ware_assumption", "robot_access"))
    prims = [Prim("box", [X, Y, t], [0, 0, t / 2]),
             Prim("box", [t, Y, H - t], [-(X - t) / 2, 0, t + (H - t) / 2]), Prim("box", [t, Y, H - t], [(X - t) / 2, 0, t + (H - t) / 2]),
             Prim("box", [X - 2 * t, t, H - t], [0, -(Y - t) / 2, t + (H - t) / 2]), Prim("box", [X - 2 * t, t, H - t], [0, (Y - t) / 2, t + (H - t) / 2]),
             Prim("box", [X - 2 * t, 0.004, ridge], [0, 0, t + ridge / 2])]
    CS._box_link(a, "body", prims, (0.86, 0.93, 0.96, 0.35), "borosilicate_3_3", 2230.0, "双槽展开缸", "盛流动相，展开 TLC 板",
                 "玻璃缸 115×55×105 mm，底部中间 15 mm 隔脊分成两个槽")
    lid = [Prim("box", [X + 0.004, Y + 0.004, 0.001], [0, 0, 0.0005])]
    CS._box_link(a, "lid", lid, (0.70, 0.71, 0.74, 1.0), "steel", 7900.0, "不锈钢盖", "盖住展开缸，使缸内蒸气饱和", "不锈钢平盖 1 mm",
                 parent="body", origin=(0, 0, H),
                 joint={"type": "prismatic", "axis": [0, 0, 1], "limits": [0.0, 0.05], "evidence": "assumption", "source_ids": ["tlc_ware_assumption"],
                        "note_zh": "平盖：提起即取下"}, detachable=True)
    a.labware["closure"] = {"type": "lift_off_lid", "link": "lid", "joint": "lid_joint", "axis": [0, 0, 1], "clear_lift_m": 0.01,
                            "rule_zh": "抓盖提起 ≥ clear_lift_m 即取下；放回盖平即可", "parts": {"body": "parts/body.urdf", "lid": "parts/lid.urdf"}}
    trough_w = (Y - 2 * t - 0.004) / 2
    fr = top_down_frames(H * 0.6, H + 0.001, Y, yaw_free=False, contact_z=(H * 0.4, H * 0.8),
                         note_zh="沿 Y 夹住缸的两侧壁（55 mm）")
    CS._finish(a, "tlc_chamber", "twin_trough_chamber", ("tlc_chamber", "twin_trough_chamber_10x10"), "CAMAG",
               "Twin Trough Chamber for 10 x 10 cm plates, with stainless steel lid", "022.5155", fr,
               {"nominal_capacity_m3": 5e-6, "nominal_capacity_evidence": "assumption (about 5 mL mobile phase in one trough)",
                "brim_capacity_m3": round((X - 2 * t) * trough_w * (H - t), 9),
                "interior": {"shape": "box", "size_m": [round(X - 2 * t, 5), round(trough_w, 5)], "radius_m": round(trough_w / 2, 5),
                             "floor_m": t, "height_m": H, "note_zh": "一个槽（流动相槽）的内腔；液深 = 体积 / 槽底面积"},
                "outer": {"size_m": [X, Y, H], "source_id": "tlc_ware_assumption"}, "stands_upright": True, "franka_grasp_ok": True,
                "material": "borosilicate_3_3"},
               ["件号与用途按 CAMAG 产品页（022.5155：10×10 cm 板，不锈钢盖）；外形 115×55×105 mm、壁厚、隔脊高与盖厚为假设。",
                "流动相倒入一个槽（约 5 mL，假设）；板斜靠槽内，点样线（8 mm）须高于液面；盖上盖子使蒸气饱和（饱和垫未建模）。"])
    a.prop("body", "outer_size_m", [X, Y, H], "m", "外形", "assumption", ["tlc_ware_assumption"])
    return a


BUILDERS = {
    "chemglass_cg4907_02_voa_vial_40ml": voa_vial,
    "merck_105629_hptlc_silica60_f254_10x10": hptlc_plate,
    "camag_0225155_twin_trough_chamber_10x10": twin_trough_chamber,
}
