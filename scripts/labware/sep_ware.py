"""Sample and collection ware of the extraction and preparative-separation instruments (2026-10-28) for the
chemlab material world (chemlab/chemlab/world/bridges_sep.py).

Each item is the part the instrument's own documents name (local copies under references/manuals - page references only):

* labware.sft_sample_basket_100ml - Supercritical Fluid Technologies sample basket for the SFT-110 100 mL extraction vessel: stainless
  steel, 30 mesh, with lid (SFT-110 series brochure, PDF p.3 "Sample Baskets: SS, 30 mesh, with lids"; spec sheet PDF p.2: vessels
  5-100 mL with 5 micron frits).  SFT publishes no basket drawing or part number: the size (O 29 x 105 mm, fitting the rebuilt 100 mL vessel, bore ID 34 x 110 mm)
  is an assumption; the mesh lid is not modelled (the world treats the basket as an open container; liquids are not put into it).
* labware.buchi_e916_cell_20ml - BUCHI extraction cell E-916, 20 mL, stainless steel (order no. 051236; SpeedExtractor E-914/E-916
  technical data sheet 11594076 PDF p.5 "Extraction cell E-916, 20 mL 1 pc 051236"; operation manual 093218 PDF p.19 materials:
  "Extraction cells - Stainless steel"; PDF p.20: E-916 cell sizes 10, 20, 40 mL).  The screw cap with its cellulose filter (order
  051249, PDF p.18) closes the top; the cell's outer size is not published (O 22 x 115 mm with the cap is an assumption).
* labware.buchi_e916_collection_60ml - BUCHI collection vial 60 mL, glass, with cap 11056535 and septum 049536 (order no. 049535,
  72 pcs; technical data sheet PDF p.3 collection-vial table; operation manual PDF p.19: "Collection vials - Glass", "Septa for vials -
  Silicon, PTFE"; PDF p.23: "The collection vials are sealed by septum.  A stainless steel needle pierces this septum").  Outer size
  (O 27.5 x 140 mm) is an assumption.
* labware.gilson_tube_18x150_21010189 - Gilson test tube 18 x 150 mm, 25 mL (qty. 250), part 21010189: the tube of the Gilson PLC 2050
  fraction collector's 18 x 150-180 mm rack set (PLC purification systems user guide LT380160-02 PDF p.84 replacement parts: "21040019
  Rack set, 18 x 150 - 180 mm tubes", "21010189 Test tubes, 18 x 150 mm, 25 mL (qty. 250)"; PDF p.23: "Three racks, 18 x 150/180 mm
  tubes").  Glass and round bottom as the usual disposable culture tube (the guide gives no material): Fisherbrand 14-961-32 (18 x 150
  mm borosilicate, round bottom) is the comparable listed tube.

Documented: identity, order numbers, materials, the volumes the documents give.  Not published, therefore stated assumptions: the
other dimensions, wall thickness and mass (modelled volume x material density).  No Isaac/USD conversion in this round.

Register (one small Edit): "sep_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

from containers import CAP_SILVER, DENSITY, GLASS_CLEAR, ScrewCapSpec, build_screwcap  # noqa: F401
import consumables as CS
from sources import SOURCES as _GLOBAL_SOURCES

MAN = "Chemistry-Sim/references/manuals"
STEEL = (0.78, 0.79, 0.80, 1.0)
MESH = (0.72, 0.73, 0.75, 0.85)
PTFE_CAP = (0.15, 0.30, 0.65, 1.0)

LOCAL = {
    "sft110_brochure_baskets": {
        "kind": "manufacturer", "reference": "SFT-110 series brochure and SFT-110 spec sheet (" + MAN + "/sft_sft110/, local copies)",
        "locator": "brochure PDF p.3 configuration options: 'Sample Baskets: SS, 30 mesh, with lids', 'Sample Bags: 5 Micron Nylon'; 'Interchangable "
                   "Sample Vessels: 5, 10, 25, 50 and 100 ml'; spec sheet PDF p.2: 'Extraction Vessel: Accommodates vessels ranging in size from 5 ml "
                   "to 100 ml. Vessels come with 5 micron frits'",
        "note": "The SFE sample basket that holds a solid sample in the extraction vessel.", "licence": "facts (page references)"},
    "sft_basket_assumption": {
        "kind": "assumption", "reference": "dimensions of the SFT sample basket for the 100 mL vessel (no drawing or part number published)",
        "locator": "stainless steel 30-mesh cylinder O 29 mm x 105 mm with a solid bottom disc, effective wall 0.5 mm (brim about 64 mL, fitting the rebuilt (D73-A, 11-13) bore ID 34 x 110 mm of the "
                   "100 mL vessel); mesh lid not modelled; mass = modelled volume x 7900 kg/m3 (the 0.5 mm effective wall stands for the mesh and its frame)", "note": "assumption", "licence": "n/a"},
    "buchi_e916_tds": {
        "kind": "manufacturer", "reference": "BUCHI SpeedExtractor E-914 / E-916 technical data sheet 11594076 (" + MAN +
                                             "/buchi_speedextractore/datasheet__speedextractor_e914_e916_tds_11594076.pdf, local copy)",
        "locator": "PDF p.5 accessories for extraction cells: 'Extraction cell E-916, 10 mL 051237 / 20 mL 051236 / 40 mL 051235'; PDF p.3 collection "
                   "vials: '60 mL, 72 pcs, order no. 049535, cap 11056535, septa 049536'; PDF p.2 scope: 'Quartz sand, 0.3-0.9 mm 2.5 kg', "
                   "'Cellulose filter, top 100'",
        "note": "Order numbers of the E-916 extraction cells and collection vials.", "licence": "facts (page references)"},
    "buchi_e916_om": {
        "kind": "manufacturer", "reference": "BUCHI SpeedExtractor E-914 / E-916 operation manual 093218 (" + MAN +
                                             "/buchi_speedextractore/operating_manual__speedextractor_e914_e916_om_093218.pdf, local copy)",
        "locator": "PDF p.19 materials: 'Extraction cells: Stainless steel', 'Collection vials: Glass', 'Septa for vials: Silicon, PTFE'; PDF p.20: "
                   "'Extraction cell size E-916: 10, 20, 40 mL'; PDF p.23: 'The extraction cells are tailored to the dimensions of the holes in the "
                   "heating block'; 'The collection vials are sealed by septum. A stainless steel needle pierces this septum'",
        "note": "Materials and use of the cells and vials.", "licence": "facts (page references)"},
    "buchi_cell_assumption": {
        "kind": "assumption", "reference": "outer size of the E-916 20 mL extraction cell (not published)",
        "locator": "stainless steel tube O 22 mm, inner O 16 mm x 100 mm (20.1 mL), screw cap O 24 mm x 12 mm with the cellulose top filter; "
                   "mass = modelled volume x 7900 kg/m3", "note": "assumption", "licence": "n/a"},
    "buchi_vial_assumption": {
        "kind": "assumption", "reference": "outer size of the BUCHI 60 mL collection vial (not published in the data sheet)",
        "locator": "borosilicate glass O 27.5 mm x 140 mm, wall 1.3 mm, screw cap O 26.5 x 13 mm with the silicone/PTFE septum; mass = modelled "
                   "volume x 2230 kg/m3", "note": "assumption", "licence": "n/a"},
    "fisher_14_961_32": {
        "kind": "manufacturer", "reference": "Fisherbrand Round Bottom Disposable Borosilicate Glass Tubes with Plain End, cat. 14-961-32 "
                                       "(https://www.fishersci.com/shop/products/1496132/1496132, accessed 2026-10-28)",
        "locator": "product table: 14-961-32, 18 x 150 mm, capacity 28 mL, borosilicate glass, plain end, round bottom",
        "note": "A comparable 18 x 150 mm tube (material and bottom shape of the Gilson tube, which the guide does not state).", "licence": "facts"},
    "plc2050_racks": {
        "kind": "manufacturer", "reference": "Gilson PLC purification systems user guide LT380160-02 (" + MAN +
                                             "/gilson_cpc250/operating_manual__plc_purification_systems_user_guide_lt380160-02.pdf, local copy)",
        "locator": "PDF p.84 replacement parts: '21040019 Rack set, 18 x 150 - 180 mm tubes', '21010189 Test tubes, 18 x 150 mm, 25 mL (qty. 250)', "
                   "'21010190 Test tubes, 18 x 180 mm, 32 mL (qty. 250)'; PDF p.23: 'Three racks, 18 x 150/180 mm tubes (long)'; PDF p.31: 'A three-way "
                   "collection valve ... allows users to direct fractions to collection tubes or to waste'",
        "note": "The fraction collector's racks and tubes.", "licence": "facts (page references)"},
    "tube_18x150_assumption": {
        "kind": "assumption", "reference": "wall of the 18 x 150 mm tube (not in the listing)",
        "locator": "borosilicate glass, wall 0.8 mm, round bottom (as Fisherbrand 14-961-32); mass = modelled volume x 2230 kg/m3", "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def sft_basket():
    R, H, wall, floor = 0.0145, 0.105, 0.0005, 0.0008      # D73-A (11-13): fits the rebuilt 100 mL vessel bore ID 34 x 110 mm (2.5 mm radial play)
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - wall, H), (R - wall, floor), (0.0, floor)]
    a = CS._open_revolved("sft_sample_basket_100ml", "SFT 不锈钢样品篮（30 目，带盖，配 100 mL 萃取釜）", "SFT stainless steel sample basket, 30 mesh, with lid, for the 100 mL SFT-110 vessel",
                          "sample_basket", "sfe_sample_basket", outer, inner, "stainless_18_10", MESH, 6.0e-5,
                          "assumption (brim of the modelled O 29 x 105 mm basket; fits the rebuilt 100 mL vessel bore ID 34 x 110 mm)",
                          ("sample_basket", "sft110_vessel"), "Supercritical Fluid Technologies", "Sample basket, stainless steel, 30 mesh, with lid (SFT-110 option)",
                          "SFT-110 sample basket (no part number published)",
                          ("sft110_brochure_baskets", "sft_basket_assumption", "robot_access"), "sft110_brochure_baskets",
                          ["“不锈钢、30 目、带盖”按 SFT-110 宣传册 PDF p.3；Ø29 × 105 mm（配重建后内径 34 mm × 深 110 mm 的 100 mL 釜，径向余量 2.5 mm）、壁厚、质量为假设（SFT 不公布图纸或件号）；网盖未建模。",
                           "固体样品（可与惰性分散剂混合）装进篮里，掀开烘箱罩、取下釜盖后从上方放进 100 mL 萃取釜（机械手在釜口上方松开，篮子落到底部滤片上）；网壁不盛液体。"],
                          "SFT-110 超临界萃取仪的样品篮：不锈钢 30 目网篮，带盖，放入 100 mL 萃取釜。", n_ring=16, min_t=0.0008,
                          fit={"instrument.sft_sft110": {"slot": "vessel", "note_zh": "掀开上烘箱罩、取下釜盖后从上方放入萃取釜"}},
                          grasp_z=round(H - CS.HAND_ABOVE_TCP_M + 0.004, 4))   # 0.072: gripped near its top, the hand body 4 mm over the rim (0.6 x H = 0.063 left it 5 mm under)
    a.labware.update({"material": "stainless_18_10", "mesh": "30 mesh", "holds_liquid": False})
    return a


def buchi_cell():
    s = ScrewCapSpec(
        slug="buchi_e916_cell_20ml", type_id="labware.buchi_e916_cell_20ml",
        name_zh="BUCHI E-916 萃取池 20 mL（不锈钢，051236）", name_en="BUCHI extraction cell E-916, 20 mL, stainless steel (051236)",
        family="extraction_cell", nominal_ml=20.0, od_m=0.022, h_body_m=0.105, h_total_m=0.115,
        neck_r_m=0.0105, neck_in_r_m=0.0080, thread_zone_m=0.008, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=50.0,
        wall_m=0.0030, bottom_m=0.0050, body_material="stainless_18_10", body_rgba=STEEL,
        cap_od_m=0.0240, cap_h_m=0.0120, cap_top_m=0.0030, cap_material="stainless_18_10", cap_rgba=CAP_SILVER, turns=2.0, pitch_m=0.0015,
        thread_name="cell screw cap (cellulose top filter)", sources=("buchi_e916_tds", "buchi_e916_om", "buchi_cell_assumption", "wall_assumption", "closure_turns", "robot_access"),
        dims_source="buchi_cell_assumption", cap_source="buchi_e916_tds", labware_class="extraction_cell", fits=("extraction_cell", "e916_cell_20ml"),
        storage_note_zh="压力溶剂萃取池；装样（样品与石英砂/硅藻土分散剂）后旋紧池盖再放入加热块", n_ring=12,
        maker="BUCHI", model="Extraction cell E-916, 20 mL, stainless steel", catalogue_no="051236",
        extra_limitations=("容积 20 mL、不锈钢与件号按 BUCHI 资料；外径 22 mm、高与盖尺寸为假设（不公布）；上下两端实为可拆盖与滤片，本模型只有顶盖。",),
        notes_zh="BUCHI SpeedExtractor E-916 的 20 mL 不锈钢萃取池（051236），装样后旋紧池盖（带纤维素顶滤片）放入加热块。")
    a = build_screwcap(s)
    a.labware["nominal_capacity_evidence"] = "documented (BUCHI: extraction cell E-916, 20 mL)"
    a.labware["instrument_fit"] = {"instrument.buchi_speedextractore": {"slot": "cell_1..cell_6", "note_zh": "推屏、抽出加热块后放入（加热块已预热）"}}
    return a


def buchi_vial():
    s = ScrewCapSpec(
        slug="buchi_e916_collection_60ml", type_id="labware.buchi_e916_collection_60ml",
        name_zh="BUCHI E-916 收集瓶 60 mL（玻璃，隔垫盖，049535）", name_en="BUCHI collection vial 60 mL, glass, septum cap (049535)",
        family="collection_vial", nominal_ml=60.0, od_m=0.0275, h_body_m=0.140, h_total_m=0.145,
        neck_r_m=0.0121, neck_in_r_m=0.0090, thread_zone_m=0.009, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=1.5,
        wall_m=0.0013, bottom_m=0.0020, body_material="borosilicate_3_3", body_rgba=GLASS_CLEAR,
        cap_od_m=0.0265, cap_h_m=0.0130, cap_top_m=0.0020, cap_material="pp", cap_rgba=PTFE_CAP, turns=1.0, pitch_m=0.0025,
        thread_name="septum screw cap 11056535 (septum 049536)", sources=("buchi_e916_tds", "buchi_e916_om", "buchi_vial_assumption", "wall_assumption", "closure_turns", "robot_access"),
        dims_source="buchi_vial_assumption", cap_source="buchi_e916_tds", labware_class="vial", fits=("collection_vial", "e916_collection_60ml"),
        storage_note_zh="萃取液收集瓶：隔垫盖旋紧后放入收集架（针刺穿隔垫进液）", n_ring=12,
        maker="BUCHI", model="Collection vials 60 mL with cap and septum (72 pcs)", catalogue_no="049535 (cap 11056535, septum 049536)",
        extra_limitations=("60 mL、玻璃、隔垫盖与件号按 BUCHI 资料；外径 27.5 × 140 mm 与壁厚为假设。",),
        notes_zh="BUCHI SpeedExtractor E-916 的 60 mL 收集瓶（049535，盖 11056535，隔垫 049536）：隔垫封口，不锈钢针刺穿隔垫把萃取液送入瓶中（手册 PDF p.23）。")
    a = build_screwcap(s)
    a.labware["nominal_capacity_evidence"] = "documented (BUCHI: collection vials 60 mL)"
    a.labware["instrument_fit"] = {"instrument.buchi_speedextractore": {"slot": "vial_1..vial_6", "note_zh": "收集架降下时放入，盖着隔垫盖"}}
    a.labware["septum"] = True
    return a


def tube_18x150():
    R, L, t = 0.009, 0.150, 0.0008
    outer = [(0.0, 0.0)] + [(R * math.sin(x), R * (1 - math.cos(x))) for x in [math.pi / 2 * (k + 1) / 6 for k in range(6)]] + [(R, L)]
    ri = R - t
    inner = [(ri, L), (ri, t + ri)] + [(ri * math.sin(x), t + ri * (1 - math.cos(x))) for x in [math.pi / 2 * (5 - k) / 6 for k in range(6)]]
    inner[-1] = (0.0, t)
    a = CS._open_revolved("gilson_tube_18x150_21010189", "Gilson 试管 18 × 150 mm（25 mL，21010189）",
                          "Gilson test tube 18 x 150 mm, 25 mL (21010189)",
                          "test_tube", "tube_18x150", outer, inner, "borosilicate_3_3", GLASS_CLEAR, 2.5e-5,
                          "documented (Gilson PLC user guide LT380160-02 PDF p.84: test tubes 18 x 150 mm, 25 mL)",
                          ("test_tube", "tube_18x150mm", "plc_rack_18x150"), "Gilson",
                          "Test tubes, 18 x 150 mm, 25 mL (qty. 250)", "21010189",
                          ("plc2050_racks", "fisher_14_961_32", "tube_18x150_assumption", "robot_access"), "plc2050_racks",
                          ["18 × 150 mm、25 mL 与件号按 Gilson PLC 用户指南 PDF p.84；硼硅玻璃、圆底与壁厚 0.8 mm 按同规格 Fisherbrand 14-961-32 的假设。",
                           "圆底管不能自立：放管架（PLC 2050 馏分收集器的 18 × 150 mm 管架，用户指南 PDF p.23）。"],
                          "Gilson PLC 2050 馏分收集器 18 × 150 mm 管架用的试管（Gilson 21010189，25 mL，250 支/盒）。", upright=False,
                          fit={"instrument.gilson_cpc250": {"slot": "collector rack positions", "note_zh": "收集器管架（3 架 18 × 150 mm）"}})
    # a 150 mm tube: grasp just below the rim so that the hand (37 mm above the TCP) clears it (as the VELP tube of props_ware)
    from labware_kit import HAND_ABOVE_TCP_M, top_down_frames
    z_g = L - HAND_ABOVE_TCP_M + 0.004
    a.labware["frames"] = top_down_frames(z_g, L, 2 * R, yaw_free=True, contact_z=(z_g - 0.009, z_g + 0.009),
                                          note_zh="俯抓管口下方（手掌高于管口）；竖直从管架中提出")
    a.labware.update({"material": "borosilicate_3_3"})
    return a


BUILDERS = {
    "sft_sample_basket_100ml": sft_basket,
    "buchi_e916_cell_20ml": buchi_cell,
    "buchi_e916_collection_60ml": buchi_vial,
    "gilson_tube_18x150_21010189": tube_18x150,
}
