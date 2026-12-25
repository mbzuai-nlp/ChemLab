"""Sample consumables of the property meters, the calorimeter, the tensiometer, the pycnometer and the Kjeldahl unit (agent
t1prop, 2026-10-28) for the chemlab material world (chemlab/chemlab/world/bridges_props.py; stocked in the analysis room's props_drawer).

Each item is the consumable the instrument's own documents name (local copies under references/manuals - page references only):

* labware.ika_c7102_va_crucible - IKA C 710.2 "Set of VA combustion crucibles": stainless steel, 25 pieces, O 23 mm x 16 mm high,
  25 combustions per piece, Ident. No. 0001483500 (IKA calorimeters brochure 2018, general consumables p.29; C 6000 manual
  accessories list p.? "C 710.2 VA Combustion crucible (25 x)"); the sample is weighed into it and it hangs in the crucible holder
  of the decomposition vessel.
* labware.knauer_osmometer_tube_a0272 - KNAUER plastic sample tubes for the K-7400S 150 uL / 50 uL measuring heads (A02721 pack of 100,
  A0272 pack of 500, A0720 pack of 1000; K-7400S instructions V3700 spare-parts list; "only use sample tubes which were obtained from
  KNAUER ... sample tubes should not be reused").
* labware.aqualab_disposable_cup - AQUALAB 4TE disposable sample cup: capacity 14 mL (AQUALAB 4 manual 18280-6 specifications); the
  instrument ships with 50 disposable cups (Series 4 manual 13484-15 p.? package contents); do not fill more than half full.
* labware.biolin_t105_sample_vessel_50mm - Biolin Scientific Attension sample vessel, diameter 50 mm, glass, 10 pcs/box, ref. T105
  (Sigma 700/701 accessories data sheet).
* labware.antonpaar_ultrapyc_cell_medium - Anton Paar Ultrapyc 5000 medium sample cell: stainless steel cup, 50 cm3, part 193990,
  inner O 40.68 mm x 38.8 mm deep (Ultrapyc series brochure i15ip006en-a p.4; Anton Paar's part listing; the Ultrapyc 5000 asset's
  source evidence).  Corrected 11-02 (world-side Q2): it was the older Ultrapyc 1200e's medium cell (48.1 cm3, 04000-3314-1, manual
  Table A-2 p.3).  Handling as the 1200e manual p.18-19: weighed, filled to at least 3/4, re-weighed.
* labware.velp_kjeldahl_tube_42x300 - VELP test tube O 42 x 300 mm (UDK series brochure rev 3 accessories, code A00001080; the
  UDK 159 is supplied with one: UDK 159 leaflet).

Documented: identity, part / ident numbers, the dimensions or volumes the documents give.  Not published, therefore stated assumptions:
every other dimension, wall thickness and mass (modelled volume x material density).  No Isaac/USD conversion in this round.

Register (one small Edit): "props_ware" in build_labware.registries().
"""
from __future__ import annotations

from containers import DENSITY, GLASS_CLEAR, PP_CLEAR
import consumables as CS
from sources import SOURCES as _GLOBAL_SOURCES

MAN = "Chemistry-Sim/references/manuals"
STEEL = (0.78, 0.79, 0.80, 1.0)

LOCAL = {
    "ika_c7102_brochure": {
        "kind": "manufacturer", "reference": "IKA Calorimeters brochure 2018 (" + MAN + "/ika_c6000/datasheet__ika_calorimeters_brochure_2018_en.pdf, local copy)",
        "locator": "p.29 general consumables: 'C 710.2 Set of VA combustion crucibles, 25 pieces; O 23 mm x 16 mm high; 25 combustions per piece; "
                   "Ident. No. 0001483500'; C 6000 operating instructions accessories list: 'C 710.2 VA Combustion crucible (25 x)', 'C 9 Gelatine "
                   "capsules (100 x)', 'C 710.4 Cotton wool threads, cut to length'",
        "note": "The steel crucible the sample burns in (VA = V2A stainless steel).", "licence": "facts (page references)"},
    "ika_crucible_assumption": {
        "kind": "assumption", "reference": "wall / floor thickness and mass of the C 710.2 crucible (not published)",
        "locator": "wall 0.4 mm, floor 0.6 mm, straight wall; mass = modelled volume x 7900 kg/m3 (18/10 stainless)", "note": "assumption", "licence": "n/a"},
    "knauer_k7400s_tubes": {
        "kind": "manufacturer", "reference": "KNAUER K-7400S Semi-Micro Osmometer instructions V3700 (" + MAN + "/knauer_k7400s/operating_manual__k7400s_instructions_v3700.pdf, local copy)",
        "locator": "spare parts and accessories: 'Pack of 100 plastic sample tube A02721', 'Pack of 500 ... A0272', 'Pack of 1 000 ... A0720'; "
                   "'150 ul measuring head for plastic sample tubes A0840-2', '50 ul ... A0840-4'; measurement: 'Pipet 50 or 150 ul ... into a clean, "
                   "dry sample tube', 'Only use sample tubes which were obtained from KNAUER ... Sample tubes should not be reused'",
        "note": "The osmometer's sample tube.", "licence": "facts (page references)"},
    "knauer_tube_assumption": {
        "kind": "assumption", "reference": "dimensions of the KNAUER plastic sample tube (not published in the instructions)",
        "locator": "PP tube O 7.0 mm x 26 mm with a round bottom, wall 0.5 mm (brim about 0.6 mL: room for the 150 uL sample and the thermistor); "
                   "mass = modelled volume x 900 kg/m3", "note": "assumption", "licence": "n/a"},
    "aqualab_cup": {
        "kind": "manufacturer", "reference": "AQUALAB 4 manual 18280-6 and AQUALAB Series 4 manual 13484-15 (" + MAN + "/aqualab_4te/, local copies)",
        "locator": "18280-6 specifications: 'Sample Cup Capacity 14 mL'; sample preparation: 'Place the sample in a disposable sample cup', "
                   "'Completely cover the bottom of the cup', 'Do not fill the sample cup more than half full', 'The sample cup lid must be removed'; "
                   "13484-15 package contents: '50 disposable sample cups'",
        "note": "The water-activity meter's sample cup.", "licence": "facts (page references)"},
    "aqualab_cup_assumption": {
        "kind": "assumption", "reference": "dimensions of the AQUALAB disposable sample cup (not published in the manuals)",
        "locator": "PP cup O 40 mm x 12.7 mm, wall 0.6 mm (brim about 14 mL as the documented capacity); lid not modelled; mass = modelled volume x 900 kg/m3",
        "note": "assumption", "licence": "n/a"},
    "biolin_t105": {
        "kind": "manufacturer", "reference": "Biolin Scientific Attension Sigma 700/701 accessories data sheet (" + MAN + "/biolin_sigma700/datasheet__attension_sigma_700_701_accessories.pdf, local copy)",
        "locator": "'Sample vessel, diameter 70 mm, 10 pcs/box, ref. T104'; 'Sample vessel, diameter 50 mm, 10 pcs/box, ref. T105'; 'Glass sample vessels "
                   "for Sigma 700/701'", "note": "The tensiometer's glass sample vessel.", "licence": "facts (page references)"},
    "biolin_vessel_assumption": {
        "kind": "assumption", "reference": "height and wall of the T105 vessel (not published)",
        "locator": "borosilicate glass, outer O 50 mm (documented), 35 mm high, wall 1.8 mm, floor 2.5 mm (brim about 55 mL; the Sigma runtime takes "
                   "1-50 mL); mass = modelled volume x 2230 kg/m3", "note": "assumption", "licence": "n/a"},
    "ultrapyc_cells": {
        "kind": "manufacturer", "reference": "Anton Paar Ultrapyc / UltraFoam Pycnometer operation manual i15ib010en-b (" + MAN + "/antonpaar_ultrapyc5000/operating_manual__ultrapyc_1200e_operating_manual_i15ib010en-b.pdf, local copy)",
        "locator": "p.3 Table A-2: Large 131.7 cm3 04000-0414-1, Medium 48.1 cm3 04000-3314-1, Small 10.8 cm3 04000-3319-1; p.18: 'The sample cell is "
                   "a stainless steel cup, which slides into the sample cell holder'; p.19: 'the sample cell should be weighed, filled with sample "
                   "(optimally to at least 3/4 of the cell volume), and re-weighed'", "note": "How the sample cell is handled (the older Ultrapyc 1200e manual; its 48.1 cm3 medium cell is not the Ultrapyc 5000's).", "licence": "facts (page references)"},
    "ultrapyc5000_cells": {
        "kind": "manufacturer", "reference": "Anton Paar Ultrapyc series brochure i15ip006en-a (" + MAN + "/antonpaar_ultrapyc5000/datasheet__ultrapyc_series_brochure_i15ip006en-a.pdf, local copy)",
        "locator": "p.4 specifications: 'Medium cell: 50 cm3' (large 135 cm3, small 10 cm3)", "note": "The Ultrapyc 5000's medium sample cell volume.",
        "licence": "facts (page references)"},
    "ultrapyc5000_cell_listing": {
        "kind": "manufacturer", "reference": "Anton Paar product listing 'MEDIUM (50 cm3) PYCNOMETER CELL', part 193990, compatible with the Ultrapyc 5000 "
                     "(anton-paar.com, seen in a search result 2026-11-02; the page itself refused a fetch); the Ultrapyc 5000 asset's source evidence "
                     "(outputs/expansion_batch03/t4_measure/antonpaar_ultrapyc5000/build_geometry.py: 'documented 40.68 mm bore, 38.8 mm depth')",
        "locator": "inner diameter 40.68 mm; inner depth 38.8 mm (40.68 x 38.8 mm gives 50.4 cm3, the 50 cm3 nominal)", "note": "The medium cell's bore.",
        "licence": "facts"},
    "ultrapyc_cell_assumption": {
        "kind": "assumption", "reference": "outside of the Ultrapyc 5000 medium sample cell (not published)",
        "locator": "stainless steel cup, inner O 40.68 mm x 38.8 mm (documented), wall 1.0 mm and floor 1.0 mm -> outer O 42.68 mm x 39.8 mm; "
                   "mass = modelled volume x 7900 kg/m3", "note": "assumption", "licence": "n/a"},
    "velp_tube": {
        "kind": "manufacturer", "reference": "VELP UDK series brochure rev 3 and UDK 159 leaflet (" + MAN + "/velp_udk159/, local copies)",
        "locator": "brochure accessories table: 'Test tube O 42x300 mm' code A00001080 (supplied with the unit; also 'Spacer for test tube O 48x260 mm' "
                   "A00000206); leaflet: 'supplied with test tube, pincer for test tube, collecting flask'", "note": "The Kjeldahl distillation tube.", "licence": "facts (page references)"},
    "velp_tube_assumption": {
        "kind": "assumption", "reference": "wall / bottom of the VELP test tube (not published)",
        "locator": "borosilicate glass 3.3, O 42 mm x 300 mm (documented), wall 2.0 mm, round bottom 2.5 mm; nominal = brim volume of the model; "
                   "mass = modelled volume x 2230 kg/m3", "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _cylinder_cup(slug, name_zh, name_en, family, cls, R, H, wall, floor, material, rgba, nominal_m3, nominal_ev, fits, maker, model, cat,
                  sources, dims_src, limitations, notes, fit, upright=True, n_ring=16):
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - wall, H), (R - wall, floor), (0.0, floor)]
    return CS._open_revolved(slug, name_zh, name_en, family, cls, outer, inner, material, rgba, nominal_m3, nominal_ev, fits, maker, model, cat,
                             sources, dims_src, limitations, notes, n_ring=n_ring, min_t=max(wall, 0.0006), upright=upright, fit=fit)


def ika_crucible():
    a = _cylinder_cup("ika_c7102_va_crucible", "IKA C 710.2 VA 燃烧坩埚（不锈钢，Ø23 × 16 mm）", "IKA C 710.2 VA combustion crucible, stainless steel, 23 x 16 mm",
                      "combustion_crucible", "calorimeter_crucible", 0.0115, 0.016, 0.0004, 0.0006, "stainless_18_10", STEEL, None, None,
                      ("combustion_crucible", "c6000_crucible_holder", "balance_pan"), "IKA", "C 710.2 Set of VA combustion crucibles (25 pieces)",
                      "C 710.2 (Ident. No. 0001483500)",
                      ("ika_c7102_brochure", "ika_crucible_assumption", "robot_access"), "ika_c7102_brochure",
                      ["Ø23 × 16 mm、不锈钢、每只可燃烧 25 次按 IKA 2018 宣传册 p.29；壁厚 0.4 mm、底厚 0.6 mm 与质量为假设。",
                       "样品（压片、粉末、液体或胶囊）直接称入坩埚；棉线一端接点火丝、一端触样品（手册）；燃烧后清洗坩埚内外（手册）。"],
                      "IKA C 6000 氧弹量热仪的燃烧坩埚：C 710.2 VA 不锈钢坩埚（25 只/套，Ø23 mm × 16 mm）。",
                      {"instrument.ika_c6000": {"slot": "crucible", "note_zh": "坩埚挂在氧弹盖的坩埚架上（C 5010.8 / C 5010.5）"}})
    a.labware.update({"material": "stainless_18_10", "uses_per_piece": 25})
    return a


def knauer_tube():
    a = _cylinder_cup("knauer_osmometer_tube_a0272", "KNAUER 渗透压仪塑料样品管（A0272 系列）", "KNAUER plastic sample tube for the K-7400S osmometer (A02721 / A0272 / A0720)",
                      "osmometer_tube", "osmometer_sample_tube", 0.0035, 0.026, 0.0005, 0.0012, "pp", PP_CLEAR, None, None,
                      ("osmometer_tube", "k7400s_measuring_head"), "KNAUER", "Plastic sample tubes for K-7400S (pack of 100 / 500 / 1000)",
                      "A02721 (100) / A0272 (500) / A0720 (1000)",
                      ("knauer_k7400s_tubes", "knauer_tube_assumption", "pp_hdpe_density", "robot_access"), "knauer_k7400s_tubes",
                      ["件号与“只用 KNAUER 样品管、不重复使用”按 K-7400S 说明书；Ø7 × 26 mm、壁厚与质量为假设（说明书不给尺寸）。",
                       "测量时管套在测量头的热敏电阻上，管内 150 µL（或 50 µL 头的 50 µL）样品；放在抽屉的管架里（竖放）。"],
                      "KNAUER K-7400S 冰点渗透压仪的一次性塑料样品管（A0272 系列）。",
                      {"instrument.knauer_k7400s": {"slot": "head", "note_zh": "套在测量头的热敏电阻上（测量头抬起时）"}}, n_ring=10)
    a.labware.update({"material": "pp", "single_use": True})
    return a


def aqualab_cup():
    a = _cylinder_cup("aqualab_disposable_cup", "AQUALAB 一次性样品杯（14 mL）", "AQUALAB disposable sample cup, 14 mL",
                      "aw_sample_cup", "aqualab_sample_cup", 0.0200, 0.0127, 0.0006, 0.0008, "pp", PP_CLEAR, 1.4e-5,
                      "documented (AQUALAB 4 manual 18280-6: sample cup capacity 14 mL)",
                      ("aw_sample_cup", "aqualab_sample_drawer", "balance_pan"), "AQUALAB (Addium, formerly METER Group)", "Disposable sample cup (AQUALAB 4TE)",
                      "AQUALAB disposable sample cup (50 supplied with the instrument)",
                      ("aqualab_cup", "aqualab_cup_assumption", "pp_hdpe_density", "robot_access"), "aqualab_cup",
                      ["容量 14 mL、“不超过半满”“盖满杯底”“测量时去掉杯盖”按 AQUALAB 4 手册；Ø40 × 12.7 mm、壁厚与质量为假设；杯盖未建模。"],
                      "AQUALAB 4TE 水活度仪的一次性样品杯（容量 14 mL，最多装半满）。",
                      {"instrument.aqualab_4te": {"slot": "chamber", "note_zh": "样品杯放入样品室抽屉（盖子打开、锁杆释放）"}})
    a.labware.update({"material": "pp", "single_use": True, "max_fill_m3": 7e-6})
    return a


def biolin_vessel():
    a = _cylinder_cup("biolin_t105_sample_vessel_50mm", "Biolin T105 玻璃样品杯（Ø50 mm）", "Biolin Scientific Attension sample vessel, glass, diameter 50 mm (ref. T105)",
                      "tensiometer_vessel", "sigma_sample_vessel", 0.0250, 0.035, 0.0018, 0.0025, "borosilicate_3_3", GLASS_CLEAR, None, None,
                      ("tensiometer_vessel", "sigma_sample_stage", "open_vessel"), "Biolin Scientific", "Sample vessel, diameter 50 mm, glass, 10 pcs/box", "T105",
                      ("biolin_t105", "biolin_vessel_assumption", "robot_access"), "biolin_t105",
                      ["Ø50 mm、玻璃、10 只/盒按 Biolin 附件资料；高 35 mm、壁厚、底厚与质量为假设。",
                       "样品杯放在 Sigma 700 的样品台上，铂金 Wilhelmy 板 / Du Noüy 环从上方浸入液面。"],
                      "Biolin Sigma 700 力学张力仪的玻璃样品杯（Ø50 mm，T105）。",
                      {"instrument.biolin_sigma700": {"slot": "stage", "note_zh": "放在样品台中央；液面在探针下方"}})
    a.labware.update({"material": "borosilicate_3_3"})
    return a


def ultrapyc_cell():
    a = _cylinder_cup("antonpaar_ultrapyc_cell_medium", "Anton Paar Ultrapyc 5000 中号样品池（50 cm³，193990）", "Anton Paar Ultrapyc 5000 medium sample cell, 50 cm3 (193990)",
                      "pycnometer_cell", "ultrapyc_sample_cell", 0.02134, 0.0398, 0.0010, 0.0010, "stainless_18_10", STEEL, 5.0e-5,
                      "documented (Ultrapyc series brochure i15ip006en-a p.4: medium cell 50 cm3)",
                      ("pycnometer_cell", "ultrapyc_cell_holder", "balance_pan"), "Anton Paar", "Ultrapyc 5000 sample cell, medium (50 cm3)", "193990",
                      ("ultrapyc5000_cells", "ultrapyc5000_cell_listing", "ultrapyc_cells", "ultrapyc_cell_assumption", "robot_access"), "ultrapyc5000_cell_listing",
                      ["容积 50 cm³ 按 Ultrapyc 系列手册 i15ip006en-a p.4；件号 193990 与内径 40.68 mm 按 Anton Paar 零件页；内深 38.8 mm 按 Ultrapyc 5000 资产的来源证据。",
                       "外径 42.68 mm、高 39.8 mm（壁 1.0 mm、底 1.0 mm）与质量为假设（外形未公布）。11-02 更正：原为旧型 Ultrapyc 1200e 的 48.1 cm³ 样品池（04000-3314-1）。",
                       "测量前称空杯、装样（至少 3/4 杯）、再称（1200e 手册 p.18-19 的操作）。"],
                      "Anton Paar Ultrapyc 5000 气体比重瓶的中号样品池（不锈钢杯，50 cm³）。",
                      {"instrument.antonpaar_ultrapyc5000": {"slot": "cell", "note_zh": "滑入样品池座（中号杯带适配套），盖上并锁紧"}})
    a.labware.update({"material": "stainless_18_10"})
    a.asset_version = "1.0.1"   # fix (11-02, world-side Q2): the Ultrapyc 5000's 50 cm3 cell (193990), was the 1200e's 48.1 cm3 cell
    return a


def velp_tube():
    import math
    R, H, wall, floor = 0.021, 0.300, 0.0020, 0.0025
    n = 6
    outer = [(0.0, 0.0)] + [(R * math.sin(t), R * (1 - math.cos(t))) for t in [math.pi / 2 * (k + 1) / n for k in range(n)]] + [(R, H)]
    ri = R - wall
    inner = [(ri, H), (ri, floor + ri)] + [(ri * math.sin(t), floor + ri * (1 - math.cos(t))) for t in [math.pi / 2 * (n - 1 - k) / n for k in range(n)]]
    inner[-1] = (0.0, floor)
    a = CS._open_revolved("velp_kjeldahl_tube_42x300", "VELP 凯氏蒸馏管 Ø42 × 300 mm", "VELP Kjeldahl test tube O 42 x 300 mm (A00001080)",
                          "kjeldahl_tube", "kjeldahl_tube_42x300", outer, inner, "borosilicate_3_3", GLASS_CLEAR, None, None,
                          ("kjeldahl_tube", "udk_tube_holder"), "VELP Scientifica", "Test tube O 42 x 300 mm", "A00001080",
                          ("velp_tube", "velp_tube_assumption", "robot_access"), "velp_tube",
                          ["Ø42 × 300 mm 与件号按 VELP UDK 系列宣传册；壁厚 2 mm、圆底与质量为假设；标称容积取模型满口体积。",
                           "管插入 UDK 159 的管座（杠杆夹紧、防护门关闭后才能蒸馏）；圆底管放管架。"],
                          "VELP UDK 159 凯氏定氮蒸馏滴定仪的蒸馏管（Ø42 × 300 mm）。", n_ring=16, min_t=0.002, upright=False,
                          fit={"instrument.velp_udk159": {"slot": "tube", "note_zh": "插入管座，杠杆夹紧"}})
    # a 300 mm tube: grasp just below the top so that the hand (37 mm above the TCP) clears the rim (the pincer of the leaflet grips it
    # there too); the robot lifts it out of the holder vertically
    from labware_kit import HAND_ABOVE_TCP_M, top_down_frames
    z_g = H - HAND_ABOVE_TCP_M + 0.004
    a.labware["frames"] = top_down_frames(z_g, H, 2 * R, yaw_free=True, contact_z=(z_g - 0.009, z_g + 0.009),
                                          note_zh="俯抓管口下方（手掌高于管口）；竖直从管座 / 管架中提出")
    a.labware.update({"material": "borosilicate_3_3", "nominal_capacity_m3": a.labware["brim_capacity_m3"],
                      "nominal_capacity_evidence": "assumption: the brim volume of the modelled O 42 x 300 mm tube"})
    return a


BUILDERS = {
    "ika_c7102_va_crucible": ika_crucible,
    "knauer_osmometer_tube_a0272": knauer_tube,
    "aqualab_disposable_cup": aqualab_cup,
    "biolin_t105_sample_vessel_50mm": biolin_vessel,
    "antonpaar_ultrapyc_cell_medium": ultrapyc_cell,
    "velp_kjeldahl_tube_42x300": velp_tube,
}
