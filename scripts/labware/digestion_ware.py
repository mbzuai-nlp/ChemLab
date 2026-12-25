"""Digestion vessels (2026-10-28): the vessels the digestion bridges (chemlab/chemlab/world/
bridges_digest.py) take.

* labware.antonpaar_multiwave_vial_8ml_glass - Anton Paar disposable glass vial 8 mL (part no. 179433) with its plug-on cap, the
  vial of the Multiwave 7101/7301/7501 Rack 24 (part no. 183653, 24 positions; Vial 8 mL Glass 179433, Vial 8 mL Quartz 179440,
  Vial 8 mL Quartz Grad. Cl. B 220725 - Anton Paar racks page, au-en, as indexed by a web search 2026-10-28: the vendor site answers
  automated fetches with a bot challenge).  Workflow (Multiwave 7x01 product page, references/manuals/multiwave_7101 datasheet
  text): 'Weigh your samples into vials / Add digestion reagents and cover the vials with plug-on caps / Load the vials into a rack
  ...'; 'disposable borosilicate vials for routine tasks'.  Rack 24 limits (series brochure D80IP001EN-K p.5, as the Multiwave asset
  contract cites it, source manufacturer_brochure_2026): 5 mL fill, 0.2 g sample.  Not published, assumption: the vial's outer
  diameter, height, wall and the cap's size (``mw_vial_geometry_assumption``) - only the grasp, the rack fit and the empty mass
  depend on them.
* labware.scp_digitube_50ml - SCP SCIENCE DigiTUBE 50 mL with RackLock (010-500-261) and screw cap (blue 010-500-060): virgin
  ICP-MS grade polypropylene, 'The major graduation marks on the 15 ml, 50 ml and 100 ml tubes are certified to ASTM Class A
  specifications for accurate dilution and normalization directly in the digestion vessel', 'ridge-less, flat bottoms'
  (SCP catalogue 'Digestion & Evaporation Systems' p.37-38, references/manuals/scp_digiprepms); DigiTUBEs up to 115 C (DigiPREP
  block manual MK-UMAN013 v15.0 p.1); the 50 mL block wells are 30 mm (catalogue: '16 mm inserts ... fit into the 30 mm wells').
  Assumption: the tube's outer diameter 29 mm (fits the 30 mm well), height and wall; the cap's size.
* labware.metrohm_quartz_vessel_12ml - Metrohm quartz sample vessel 12 mL 6.2414.000 (outer diameter 15.6 mm, length 125 mm,
  12 mL) with the PTFE stopper 6.1446.100 (black, 35 mm high, 19 mm outer diameter) - 909 UV Digester manual, scope of delivery
  (references/manuals/metrohm_909uv, printed p.46-47); 'Only use the sample vessels made of quartz glass (6.2414.000) ...  Normal
  reagent glasses do not let UV radiation through' (p.27).  Assumption: wall 1 mm and a round bottom (test-tube form; it stands
  only in the 909 sample holder 6.2041.240 or a rack); the stopper is modelled as a cap over the mouth.

* labware.buchi_hydrolex_sample_tube_frit - BUCHI glass sample tube with frit for the HydrolEx H-506 (standard, for the FatExtractor
  E-500; 6 pcs. order no. 11067497): working volume 64 mL, filling volume 82 mL (HydrolEx H-506 technical data sheet 11594039E p.4,
  references/manuals/buchi_hydrolexh); it sits in the rubber couplings under the hydrolysis vessels and holds about 20 g of quartz sand
  0.3-0.9 mm under a 2 g layer of Celite 545 (operation manual 11593968 p.19-20).  Assumption: outer diameter 34 mm x 120 mm, wall
  1.5 mm, frit 5 mm thick 12 mm above the outlet stem (an 82 mL filling volume above the frit needs about 31 mm inside x 109 mm); the
  hydrolysis vessel is not built as a separate product.
* labware.buchi_hydrolex_hydrolysis_vessel - BUCHI hydrolysis vessel of the HydrolEx H-506 (6 in the scope of delivery; spare set of 2,
  11064547; TDS p.2 / p.4).  The data sheet gives no volume or size; the procedure puts 2 g Celite, up to 10 g of sample and
  2 x 50 mL 4 M HCl in it and boils it under a rinsing funnel (manual p.19-21).  Assumption: a tall borosilicate vessel 60 mm x
  150 mm (about 350 mL to the brim, 250 mL nominal), so that 100 mL of acid boils with headroom and the Franka hand holds it.

Build (registered in build_labware.registries() as "digestion_ware"):  BUILDERS = {slug: builder}.
"""
from __future__ import annotations

import containers as C
from containers import ScrewCapSpec, build_screwcap
from sources import SOURCES as _GLOBAL_SOURCES

C.DENSITY.setdefault("ptfe", 2200.0)          # PTFE (caps, stoppers): 2.2 g/cm3 (typical PTFE data sheets; the polarimeter cells use the same)
PTFE_WHITE = (0.96, 0.96, 0.95, 1.0)
PTFE_BLACK = (0.10, 0.10, 0.11, 1.0)
GLASS = C.GLASS_CLEAR
QUARTZ = (0.92, 0.95, 0.97, 0.30)

LOCAL = {
    "ap_rack24_vials": {
        "kind": "manufacturer",
        "reference": "Anton Paar, Racks for Multiwave 7101/7301/7501 (https://www.anton-paar.com/au-en/products/details/racks/), as indexed by a web "
                     "search on 2026-10-28 (the vendor site answers automated fetches with a bot challenge)",
        "locator": "Rack 24, part no. 183653 (Multiwave 7101, 7301, 7501): Vial 8 mL Glass (179433), Vial 8 mL Quartz (179440), Vial 8 mL Quartz "
                   "Grad. Cl. B (220725)",
        "note": "Identity and part numbers of the 8 mL vials of the Rack 24.",
        "licence": "facts"},
    "ap_multiwave_7x01_page": {
        "kind": "manufacturer",
        "reference": "Anton Paar, Microwave Digestion System Multiwave 7101/7301/7501 product page (corp-en, archived 2026-04-10), saved as "
                     "references/manuals/multiwave_7101/datasheet__multiwave7x01_product_page_corp-en_2026-04.txt (not included)",
        "locator": "Key features: 'Weigh your samples into vials / Add digestion reagents and cover the vials with plug-on caps / Load the vials "
                   "into a rack and put it into the PTFE-TFM liner'; 'thin-walled quartz vials ... disposable borosilicate vials for routine tasks'",
        "note": "Plug-on caps; disposable borosilicate (glass) vials.",
        "licence": "facts"},
    "ap_brochure_rack24": {
        "kind": "manufacturer",
        "reference": "Anton Paar, Multiwave 7101/7301/7501 brochure D80IP001EN-K (https://www.anton-paar.com/?L=1&document=60434&eID=documentsDownload), "
                     "as cited by the Multiwave 7101 asset contract (source manufacturer_brochure_2026; outputs/basic40_batch02/t1_thermal/"
                     "multiwave_7101/source_notes.md)",
        "locator": "p.5, Rack 24 column: maximum filling volume 5 mL, sample amount 0.2 g",
        "note": "Fill and sample limits of the 8 mL vials in the Rack 24.",
        "licence": "facts"},
    "mw_vial_geometry_assumption": {
        "kind": "assumption",
        "reference": "geometry Anton Paar does not publish for the 8 mL Rack 24 vial and its plug-on cap",
        "locator": "engineering values",
        "note": "Vial 16 mm outer diameter x 64 mm, wall 0.8 mm, flat bottom 1.2 mm (an 8 mL brim volume needs about 14 mm inside x 55 mm); "
                "PTFE plug-on cap 18 mm x 12 mm.  Only the grasp, the rack fit and the empty mass depend on them.",
        "licence": "n/a"},
    "scp_digitube": {
        "kind": "manufacturer",
        "reference": "SCP SCIENCE, 'Digestion & Evaporation Systems' catalogue chapter (https://www.scpscience.com/pdfs/Catalogues/English/"
                     "Evaporation_Digestion_Systems.pdf), saved as references/manuals/scp_digiprepms/datasheet__scp_evaporation_digestion_systems_catalogue.pdf",
        "locator": "p.37-38 DigiTUBEs: virgin ICP-MS grade polypropylene; major graduation marks of the 15/50/100 mL tubes certified to ASTM Class A "
                   "'for accurate dilution and normalization directly in the digestion vessel'; double-threaded leak-free screw caps; ridge-less flat "
                   "bottoms; disposable PP watch glasses for 50/100 mL tubes 'to promote refluxing'; ordering: DigiTUBEs with RackLock 50 ml "
                   "010-500-261, screw cap blue 010-500-060; '16 mm Inserts ... designed to fit into the 30 mm wells' (accessories page)",
        "note": "Identity, material, Class A graduations, flat bottom, part numbers, the 30 mm well.",
        "licence": "facts"},
    "scp_digiprep_manual": {
        "kind": "manufacturer",
        "reference": "SCP SCIENCE DigiPREP Digestion Blocks User Manual MK-UMAN013-DPLT-15.0-E (references/manuals/scp_digiprepms, not included)",
        "locator": "p.1 (printed): 'DigiTUBEs have a temperature range of up to 115 C'; blocks ambient to 180 C; p.11 accessories 50 ml",
        "note": "Temperature limit of the DigiTUBEs.",
        "licence": "facts"},
    "digitube_geometry_assumption": {
        "kind": "assumption",
        "reference": "outer dimensions of the DigiTUBE 50 mL and its cap (not in the catalogue text)",
        "locator": "engineering values",
        "note": "Tube 29 mm outer diameter (it sits in the 30 mm well) x 112 mm, wall 1.0 mm, flat bottom 1.4 mm; screw cap 33 mm x 14 mm.",
        "licence": "n/a"},
    "metrohm_909_vessel": {
        "kind": "manufacturer",
        "reference": "Metrohm 909 UV Digester manual (references/manuals/metrohm_909uv, operating_manual__909_uv_digester_manual.pdf, not included)",
        "locator": "printed p.46-47 scope of delivery: 6.2414.000 Quartz sample vessel 12 mL (quartz, outer diameter 15.6 mm, length 125 mm, volume "
                   "12 mL); 6.1446.100 PTFE stopper for UV quartz sample vessel 12 mL (PTFE black, height 35 mm, outer diameter 19 mm); 6.2041.240 "
                   "sample holder for 12 quartz sample vessels; p.26-27: at most 12 mL of sample per vessel, only the quartz vessels 6.2414.000",
        "note": "Identity, material, size and volume of the vessel and its stopper.",
        "licence": "facts (page numbers cited; the manual is not redistributed)"},
    "quartz_vessel_geometry_assumption": {
        "kind": "assumption",
        "reference": "wall and bottom of the Metrohm 6.2414.000 vessel (not published)",
        "locator": "engineering values",
        "note": "Wall 1.0 mm, round (test-tube) bottom; the PTFE stopper is modelled as a 19 mm x 35 mm cap over the mouth (in reality a plug "
                "partly inside the neck).",
        "licence": "n/a"},
}
LOCAL.update({
    "buchi_h506_tds": {
        "kind": "manufacturer",
        "reference": "BUCHI HydrolEx H-506 technical data sheet 11594039E (09.2022), references/manuals/buchi_hydrolexh/datasheet__hydrolex_h506_tds_11594039.pdf "
                     "(not included)",
        "locator": "p.2 scope of delivery: glass sample tube with frit x 6 (standard, for FatExtractor E-500), hydrolysis vessel x 6, quartz sand "
                   "2.5 kg; p.4 spare parts: glass sample tubes with frit, 6 pcs. 11067497, working volume 64 mL, filling volume 82 mL; set of "
                   "hydrolysis vessels, 2 pcs. 11064547; p.6 consumables: quartz sand 0.3-0.9 mm 2.5 kg 037689, Celite 545 1 kg 11068920",
        "note": "Identity, order numbers and volumes of the glass sample tube; the hydrolysis vessel and quartz sand.",
        "licence": "facts (page numbers cited)"},
    "buchi_h506_manual": {
        "kind": "manufacturer",
        "reference": "BUCHI HydrolEx H-506 operation manual 11593968 (references/manuals/buchi_hydrolexh, not included)",
        "locator": "p.10 principle: boiled in HCl, filtered over a layer of Celite and sand in a glass sample tube and dried, the free fat adsorbs "
                   "on the Celite; p.19-20 sample preparation: 2 g Celite 545 into the hydrolysis vessel, sample (max 10 g), 50 mL 4 M HCl, "
                   "rinse with 50 mL 4 M HCl; about 20 g quartz sand 0.3-0.9 mm in the glass sample tube, a 2 g Celite 545 layer on it; "
                   "p.21-22 hydrolysis, filtration (water 40-50 C, rinse three times, pH test)",
        "note": "How the glass sample tube is prepared and used.",
        "licence": "facts (page numbers cited)"},
    "hydrolex_vessel_geometry_assumption": {
        "kind": "assumption",
        "reference": "size and volume of the BUCHI hydrolysis vessel 11064547 (not published)",
        "locator": "engineering values",
        "note": "Tall borosilicate vessel 60 mm x 150 mm, wall 1.8 mm, 250 mL nominal (about 350 mL to the brim): 100 mL of 4 M HCl with "
                "the sample boils with headroom; 60 mm fits the Franka hand (<= 74 mm).",
        "licence": "n/a"},
    "hydrolex_tube_geometry_assumption": {
        "kind": "assumption",
        "reference": "outer dimensions of the BUCHI glass sample tube with frit 11067497 (not published)",
        "locator": "engineering values",
        "note": "Outer diameter 34 mm x 120 mm, wall 1.5 mm, frit 5 mm at 12 mm above the outlet; the outlet stem is not modelled.",
        "licence": "n/a"},
})
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _retag(a, closure_type, rule_zh, fits, family, extra=None):
    """build_screwcap writes a screw-cap closure: set the closure this vessel really has, its family and fits."""
    lw = a.labware
    lw["closure"]["type"] = closure_type
    lw["closure"]["rule_zh"] = rule_zh
    lw["family"] = family
    lw["fits"] = list(fits)
    lw.update(extra or {})
    return a


def build_multiwave_vial():
    s = ScrewCapSpec(
        slug="antonpaar_multiwave_vial_8ml_glass", type_id="labware.antonpaar_multiwave_vial_8ml_glass",
        name_zh="Anton Paar Multiwave 一次性玻璃消解瓶 8 mL（179433，Rack 24，插盖）",
        name_en="Anton Paar Multiwave disposable glass vial 8 mL (179433) for the Rack 24, with plug-on cap",
        family="digestion_vial", nominal_ml=8.0, od_m=0.016, h_body_m=0.064, h_total_m=0.070,
        neck_r_m=0.0078, neck_in_r_m=0.0070, thread_zone_m=0.008, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.0,
        wall_m=0.0008, bottom_m=0.0012, body_material="borosilicate_3_3", body_rgba=GLASS,
        cap_od_m=0.018, cap_h_m=0.012, cap_top_m=0.002, cap_material="ptfe", cap_rgba=PTFE_WHITE, turns=0.0, pitch_m=None,
        thread_name="plug-on cap", bottom_shape="flat",
        sources=("ap_rack24_vials", "ap_multiwave_7x01_page", "ap_brochure_rack24", "mw_vial_geometry_assumption", "iso3585", "wall_assumption", "closure_turns", "robot_access"),
        dims_source="mw_vial_geometry_assumption", cap_source="", nominal_source="ap_rack24_vials", labware_class="vial",
        storage_note_zh="一次性玻璃消解瓶，放在通风橱消解架（digest_rack V1-V8）", n_ring=12,
        maker="Anton Paar", model="Vial 8 mL Glass (Rack 24, Multiwave 7101/7301/7501)", catalogue_no="179433",
        extra_limitations=("外形尺寸与插盖尺寸为假设（厂家未公布）；Rack 24 每瓶最多 5 mL、样品 0.2 g（宣传册 p.5）。",
                           "插盖不是压力密封：PDC 腔压使所有瓶同压（微波消解时盖住防交叉污染）。"),
        notes_zh="Anton Paar Multiwave 7x01 Rack 24 的 8 mL 一次性硼硅玻璃瓶（179433），称样、加酸后盖上插盖，装入 Rack 24。")
    a = build_screwcap(s)
    return _retag(a, "plug_cap", "插盖：竖直提起即取下，对准瓶口压下即盖上（不旋转）", ("digestion_vial", "multiwave_rack24"),
                  "digestion_vial", {"max_fill_m3": 5e-6, "max_sample_kg": 2e-4, "max_fill_source_id": "ap_brochure_rack24"})


def build_digitube_50():
    s = ScrewCapSpec(
        slug="scp_digitube_50ml", type_id="labware.scp_digitube_50ml",
        name_zh="SCP SCIENCE DigiTUBE 50 mL 消解管（010-500-261，RackLock，A 级刻度，螺旋盖）",
        name_en="SCP SCIENCE DigiTUBE 50 mL with RackLock (010-500-261), Class A graduations, screw cap",
        family="digestion_tube", nominal_ml=50.0, od_m=0.029, h_body_m=0.112, h_total_m=0.120,
        neck_r_m=0.0140, neck_in_r_m=0.0130, thread_zone_m=0.010, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.5,
        wall_m=0.0010, bottom_m=0.0014, body_material="pp", body_rgba=C.PP_CLEAR,
        cap_od_m=0.033, cap_h_m=0.014, cap_top_m=0.0016, cap_material="pp", cap_rgba=C.PP_BLUE, turns=1.5, pitch_m=0.0035,
        thread_name="DigiTUBE double thread", bottom_shape="flat",
        sources=("scp_digitube", "scp_digiprep_manual", "digitube_geometry_assumption", "pp_hdpe_density", "wall_assumption", "closure_turns", "robot_access"),
        dims_source="digitube_geometry_assumption", cap_source="", nominal_source="scp_digitube", labware_class="tube",
        storage_note_zh="一次性 PP 消解管，放在通风橱消解架（digest_rack T1-T8）；平底可自立", n_ring=14,
        maker="SCP SCIENCE", model="DigiTUBE 50 mL with RackLock", catalogue_no="010-500-261",
        extra_limitations=("外径 29 mm（30 mm 孔）、高度、壁厚与盖尺寸为假设；50 mL 主刻度经 ASTM A 级认证（目录 p.37-38）。",
                           "DigiTUBE 最高 115 °C（DigiPREP 手册 p.1）。"),
        notes_zh="SCP SCIENCE DigiTUBE 50 mL：ICP-MS 级 PP，A 级刻度可直接在消解管中定容，平底，最高 115 °C。")
    a = build_screwcap(s)
    return _retag(a, "screw_cap", "螺旋盖：拧松取下 / 放回拧紧", ("digestion_tube", "digitube_50ml", "digiprep_50ml_well"),
                  "digestion_tube", {"graduation": {"marks_m3": [5e-6 * k for k in range(1, 11)], "class": "ASTM Class A (major marks)",
                                                    "source_id": "scp_digitube"},
                                     "max_temperature_K": 388.15, "max_temperature_source_id": "scp_digiprep_manual"})


def build_quartz_vessel():
    s = ScrewCapSpec(
        slug="metrohm_quartz_vessel_12ml", type_id="labware.metrohm_quartz_vessel_12ml",
        name_zh="Metrohm 石英样品管 12 mL（6.2414.000）与 PTFE 塞（6.1446.100）",
        name_en="Metrohm quartz sample vessel 12 mL (6.2414.000) with PTFE stopper (6.1446.100), 909 UV Digester",
        family="uv_digestion_vessel", nominal_ml=12.0, od_m=0.0156, h_body_m=0.125, h_total_m=0.150,
        neck_r_m=0.0078, neck_in_r_m=0.0068, thread_zone_m=0.010, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.0,
        wall_m=0.0010, bottom_m=0.0010, body_material="fused_silica", body_rgba=QUARTZ,
        cap_od_m=0.019, cap_h_m=0.035, cap_top_m=0.003, cap_material="ptfe", cap_rgba=PTFE_BLACK, turns=0.0, pitch_m=None,
        thread_name="PTFE stopper", bottom_shape="round", cone_h_m=0.0068, tip_r_m=0.001,
        sources=("metrohm_909_vessel", "quartz_vessel_geometry_assumption", "wall_assumption", "closure_turns", "robot_access"),
        dims_source="metrohm_909_vessel", cap_source="metrohm_909_vessel", nominal_source="metrohm_909_vessel", labware_class="tube",
        storage_note_zh="909 UV 消解仪样品架中（12 个位置）；圆底不能自立", n_ring=12, stands_upright=False,
        maker="Metrohm", model="Quartz sample vessel 12 mL", catalogue_no="6.2414.000",
        extra_limitations=("外径 15.6 mm、长 125 mm、12 mL 与 PTFE 塞 Ø19×35 mm 按手册；壁厚、圆底为假设；塞按盖建模。",),
        notes_zh="Metrohm 909 UV 消解仪的 12 mL 石英样品管（6.2414.000）：普通玻璃不透紫外，只能用此石英管（手册 p.27）。")
    a = build_screwcap(s)
    return _retag(a, "stopper", "PTFE 塞：竖直拔出 / 压入（不旋转）", ("uv_digestion_vessel", "metrohm_909_vessel"),
                  "uv_digestion_vessel", {"uv_transparent": True, "uv_source_id": "metrohm_909_vessel"})


def build_hydrolex_tube():
    import consumables as CS
    R, H, t, z_frit = 0.017, 0.120, 0.0015, 0.017              # outer radius, height, wall, top of the frit (12 mm + 5 mm)
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - t, H), (R - t, z_frit), (0.0, z_frit)]
    a = CS._open_revolved("buchi_hydrolex_sample_tube_frit", "BUCHI HydrolEx 带砂芯玻璃样品管（11067497，工作容积 64 mL）",
                          "BUCHI glass sample tube with frit for the HydrolEx H-506 (11067497; working volume 64 mL, filling 82 mL)",
                          "hydrolysis_sample_tube", "sample_tube", outer, inner, "borosilicate_3_3", GLASS, 64e-6,
                          "documented (TDS p.4: working volume 64 mL)", ("hydrolysis_sample_tube", "hydrolex_coupling"), "BUCHI",
                          "Glass sample tube with frit (standard, FatExtractor E-500)", "11067497 (6 pcs.)",
                          ("buchi_h506_tds", "buchi_h506_manual", "hydrolex_tube_geometry_assumption", "iso3585", "robot_access"),
                          "hydrolex_tube_geometry_assumption",
                          ["工作容积 64 mL、充填容积 82 mL 与件号按 TDS p.4；外径 34 mm × 120 mm、壁厚与砂芯位置为假设。",
                           "使用前装约 20 g 石英砂（0.3-0.9 mm）并在上面铺 2 g Celite 545（手册 p.19-20）；插在仪器下方的橡胶接头中，水解液经抽吸滤过它。"],
                          "BUCHI HydrolEx H-506 的带砂芯玻璃样品管（11067497）：水解液经其中的 Celite/石英砂层过滤，游离脂肪吸附在 Celite 上。",
                          n_ring=14, min_t=0.0015,
                          fit={"instrument.buchi_hydrolexh": {"slot": "tube_1 ... tube_6 (rubber couplings)",
                                                              "note_zh": "插入橡胶接头，水解杯在其上方的架上"}})
    a.labware.update({"filling_volume_m3": 82e-6, "filling_volume_source_id": "buchi_h506_tds", "material": "borosilicate_3_3"})
    from labware_kit import HAND_ABOVE_TCP_M, top_down_frames
    z_g = H - HAND_ABOVE_TCP_M + 0.004                         # a tall open tube: grasp high so the palm clears the rim
    fr = top_down_frames(z_g, H, 2 * R, yaw_free=True, contact_z=(z_g - 0.009, z_g + 0.009), note_zh="俯抓管身上部（手掌高于管口）")
    a.labware["frames"].update(fr)
    return a


def build_hydrolex_vessel():
    import consumables as CS
    R, H, t = 0.030, 0.150, 0.0018
    outer = [(0.0, 0.0), (R - 0.004, 0.0), (R, 0.004), (R, H)]
    inner = [(R - t, H), (R - t, 0.004 + t), (R - t - 0.003, t), (0.0, t)]
    a = CS._open_revolved("buchi_hydrolex_hydrolysis_vessel", "BUCHI HydrolEx 水解杯（11064547）", "BUCHI hydrolysis vessel for the HydrolEx H-506 (11064547)",
                          "hydrolysis_vessel", "hydrolysis_vessel", outer, inner, "borosilicate_3_3", GLASS, 250e-6,
                          "assumption (no volume published; 2 x 50 mL acid + sample with headroom)", ("hydrolysis_vessel", "hydrolex_rack"),
                          "BUCHI", "Hydrolysis vessel (HydrolEx H-506)", "11064547 (set of 2)",
                          ("buchi_h506_tds", "buchi_h506_manual", "hydrolex_vessel_geometry_assumption", "iso3585", "robot_access"),
                          "hydrolex_vessel_geometry_assumption",
                          ["件号按 TDS p.2/p.4；BUCHI 不公布容积与尺寸：60 mm × 150 mm、壁厚、250 mL 标称为假设。",
                           "加 2 g Celite 545、样品（≤10 g）与 2 × 50 mL 4 M HCl，在冲洗漏斗下沸腾水解（手册 p.19-21）。"],
                          "BUCHI HydrolEx H-506 的水解杯（11064547）：装样品、Celite 与 4 M HCl，在加热板上沸腾水解。", n_ring=16, min_t=0.0018,
                          fit={"instrument.buchi_hydrolexh": {"slot": "vessel_1 ... vessel_6 (rack)", "note_zh": "机架升起时放入，降下后坐在加热板上"}})
    from labware_kit import HAND_ABOVE_TCP_M, top_down_frames
    z_g = H - HAND_ABOVE_TCP_M + 0.004
    a.labware["frames"].update(top_down_frames(z_g, H, 2 * R, yaw_free=True, contact_z=(z_g - 0.009, z_g + 0.009), note_zh="俯抓杯身上部"))
    a.labware.update({"material": "borosilicate_3_3"})
    return a


BUILDERS = {
    "buchi_hydrolex_hydrolysis_vessel": build_hydrolex_vessel,
    "buchi_hydrolex_sample_tube_frit": build_hydrolex_tube,
    "antonpaar_multiwave_vial_8ml_glass": build_multiwave_vial,
    "scp_digitube_50ml": build_digitube_50,
    "metrohm_quartz_vessel_12ml": build_quartz_vessel,
}
