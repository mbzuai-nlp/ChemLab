"""Labware of the solid sample preparation instruments (2026-10-28): RETSCH grinding jars with their
balls (PM 100), RETSCH ISO 3310-1 test sieves and collecting pan (AS 200), the Specac 13 mm evacuable pellet die and the 13 mm
pellet holder (Atlas manual press -> FT-IR).

* labware.retsch_easyfit_jar_zro2_50ml - RETSCH grinding jar EasyFit 50 ml, zirconium oxide, 01.462.0508, with 3 zirconium
  oxide grinding balls 20 mm, 05.368.0093 (PM 100 product data sheet, ordering information: grinding jars EasyFit p.13, grinding
  balls p.15-16; jar filling table p.8 and PM 100 / PM 200 operating manual sec. 5.15.1 p.38: 50 ml jar, 5-20 ml sample, feed
  < 3 mm, 3-4 balls of 20 mm - the number of balls is the minimum).
* labware.retsch_easyfit_jar_steel_12ml - RETSCH grinding jar EasyFit 12 ml, hardened stainless steel, 01.462.0239, with 5
  stainless steel balls 10 mm, 05.368.0063 (same pages: 12 ml jar, <= 5 ml sample, feed < 1 mm, 5 balls of 10 mm).
* labware.retsch_test_sieve_200x50_<aperture> - RETSCH test sieve O 200 mm x 50 mm, ISO 3310-1, stainless steel / wire gauze,
  article 60.131.000045 ... 60.131.004000 (the eight sieves of the AS 200 sieve set 60.131.000999: 45, 63, 125, 250, 500 um, 1,
  2, 4 mm; AS 200 control product data sheet, ordering information p.8-10: article = prefix 60.131. + six-digit aperture code).
  Nominal wire diameters: ASTM E11-95 series as tabulated by wovenwire.com (ISO/ASTM Standard Sieve Series Specifications):
  4.00 mm 1.37, 2.00 mm 0.90, 1.00 mm 0.580, 500 um 0.340, 250 um 0.180, 125 um 0.091, 63 um 0.044, 45 um 0.030 mm.
* labware.retsch_collecting_pan_200x50 - RETSCH collecting pan O 200 mm x 50 mm, stainless steel, 69.720.0050 (data sheet p.9).
* labware.specac_pellet_die_13mm - Specac 13 mm evacuable pellet die P/N GS03000 (Advanced Solid Pack user manual 2i-01160,
  p.35-41: die body, base with evacuation ring and port, two polished pellets, plunger, extractor ring; 2-4 mg sample in
  175-225 mg KBr; typical load 7 t, maximum 10 t; hold 10-15 s).
* labware.specac_pellet_holder_13mm - Specac 13 mm pellet holder P/N GS03410: 3 in x 2 in slide mount plate with an 11.8 mm
  aperture, holds a 13 mm KBr pellet up to 3 mm thick (same manual, sec. 8 p.44).

The chemlab world (chemlab/chemlab/world/bridges_powder.py) reads the families 'grinding_jar', 'test_sieve', 'sieve_pan',
'pellet_die' and 'pellet_holder' and the keys 'grinding_media', 'aperture_m', 'wire_diameter_m', 'sample_volume_range_m3',
'max_feed_m', 'die', 'pellet'.

Documented: identities, article numbers, nominal volumes, ball charges, sieve diameter / height / apertures, die bore, holder plate
and aperture, material densities (RETSCH jar material pages: zirconium oxide 6.05, stainless steel 7.7 g/cm3).  Not published,
therefore stated assumptions: the jars' outer size and wall, the sieve frame sheet, the die's outer size, every mass (modelled
volume x density).  Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion.

Register (material world brief: one small Edit): "powder_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

import consumables as CS
from containers import DENSITY
from labware_kit import Link, Prim, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
PM100_DS = "Chemistry-Sim/references/manuals/retsch_pm100/datasheet__pm100_product_data_sheet.pdf (local copy, never published)"
PM100_MAN = "Chemistry-Sim/references/manuals/retsch_pm100/operating_manual__pm100_pm200_index_p.pdf (local copy, never published)"
AS200_DS = "Chemistry-Sim/references/manuals/retsch_as200/datasheet__as200control_product_data_sheet.pdf (local copy, never published)"
SPECAC_MAN = "Chemistry-Sim/references/manuals/specac_atlasmanual/other__advanced_solid_pack_user_manual_2i-01160.pdf (local copy, never published)"

LOCAL = {
    "retsch_pm100_jars": {
        "kind": "manufacturer", "reference": "RETSCH PM 100 product data sheet (" + PM100_DS + ")",
        "locator": "p.13 ordering information, grinding jars EasyFit: hardened stainless steel 01.462.0239 12 ml; zirconium oxide 01.462.0508 50 ml; "
                   "p.15-16 grinding balls: stainless steel 05.368.0063 10 mm; zirconium oxide 05.368.0093 20 mm; p.8 recommended jar fillings: "
                   "12 ml jar <= 5 ml sample, feed < 1 mm, 5 balls of 10 mm; 50 ml jar 5-20 ml sample, feed < 3 mm, 3-4 balls of 20 mm; "
                   "'the grinding balls are ideally sized 3 times bigger than the largest sample piece'",
        "note": "Identity, part numbers and filling of the PM 100 grinding jars and balls.", "licence": "facts (page references)"},
    "retsch_pm100_manual_filling": {
        "kind": "manufacturer", "reference": "RETSCH PM 100 / PM 200 operating manual (" + PM100_MAN + ")",
        "locator": "sec. 5.15 p.38: fill level too high or too low impairs the milling result and increases abrasion; the specified number of "
                   "balls is the minimum quantity per jar (reduction by up to 15 % only with increased abrasion); about one third sample, one third "
                   "balls, one third free volume; sec. 5.14 p.37: jars of 12-500 ml only",
        "note": "Filling rules of the grinding jars.", "licence": "facts (page references)"},
    "retsch_jar_materials": {
        "kind": "manufacturer", "reference": "RETSCH grinding jar material data on retsch.com (order-data pages of the ball mills: 'zirconium oxide: "
                                          "density 6.05 g/cm3', 'stainless steel: density 7.7 g/cm3')",
        "locator": "https://www.retsch.com/products/milling/ball-mills/mixer-mill-mm-400/order-data-quote-request/ (" + ACCESS + ")",
        "note": "Densities of the grinding-set materials (used for ball masses).", "licence": "facts"},
    "retsch_as200_sieves": {
        "kind": "manufacturer", "reference": "RETSCH AS 200 control product data sheet (" + AS200_DS + ")",
        "locator": "p.8 sieve set 60.131.000999: 8 test sieves ISO 3310-1, 200 mm O, 50 mm height (45, 63, 125, 250, 500 um, 1, 2, 4 mm) and collecting "
                   "pan; p.9 accessories 200 mm O x 50 mm: collecting pan 69.720.0050, sieve lid 69.520.0051; test sieve rack 32.012.0001 (10 sieves); "
                   "p.10 test sieves O 200 mm ISO 3310/1 stainless steel / wire gauze, article = 60.131. + six-digit aperture code (50 mm height, "
                   "compliance certificate); p.7 technical data: measuring range 20 um - 25 mm, max. feed 3 kg, max. mass of sieve stack 6 kg",
        "note": "Identity and article numbers of the RETSCH test sieves and pan.", "licence": "facts (page references)"},
    "astm_e11_wire": {
        "kind": "publication", "reference": "ISO/ASTM Standard Sieve Series Specifications (ASTM E11-95 alternate designations), wovenwire.com reference "
                                          "table https://www.wovenwire.com/reference/astm-sieve.htm",
        "locator": "nominal wire diameter: 4.00 mm (No. 5) 1.37 mm; 2.00 mm (No. 10) 0.90; 1.00 mm (No. 18) 0.580; 500 um (No. 35) 0.340; 250 um (No. 60) "
                   "0.180; 125 um (No. 120) 0.091; 63 um (No. 230) 0.044; 45 um (No. 325) 0.030 mm (" + ACCESS + ")",
        "note": "Wire diameters of the test sieve cloth (the open area of the mesh).", "licence": "facts"},
    "specac_solid_pack": {
        "kind": "manufacturer", "reference": "Specac Advanced Solid Pack P/N GS01160 user manual 2i-01160 (" + SPECAC_MAN + ")",
        "locator": "p.4-6: 13 mm evacuable pellet die GS03000, pellet holder GS03410 (3 in x 2 in slide mount plate), agate mortar GS03600, KBr powder "
                   "50 g GS03610; p.35-41: die parts (die body, base with evacuation ring and port, two polished pellets, plunger with O-ring, "
                   "extractor ring), fill 2-4 mg sample in 175-225 mg KBr, typical load 7 t / maximum 10 t for the 13 mm die, hold 10-15 s, extract "
                   "with the extractor ring; 0.1-2 % sample in KBr; p.44 sec. 8: the holder has an 11.8 mm aperture and holds a 13 mm pellet up "
                   "to 3 mm thick between ring clip and retainer",
        "note": "Identity and use of the KBr die and pellet holder.", "licence": "facts (page references)"},
    "retsch_dr100": {
        "kind": "manufacturer", "reference": "RETSCH DR 100 vibratory feeder product data sheet (Chemistry-Sim/references/manuals/retsch_pt100/"
                                          "datasheet__dr100_product_data_sheet.pdf, local copy, never published) and PT 100 operating manual",
        "locator": "DR 100 data sheet p.4: material feed size < 2 mm (15 mm chute), speed setting 1-99 / 0-5 l/min, hopper volume 2.8 l (15 mm chute); "
                   "p.5 ordering: 72.020.0009 feeding kit, push-fit feed chute 15 mm, holder, hopper 2.8 litres and fixture; PT 100 manual p.28: the gap "
                   "between push-fit chute and hopper about 3 times the max. particle size",
        "note": "Identity and use of the DR 100 feed hopper.", "licence": "facts (page references)"},
    "claisse_platinum_2023": {
        "kind": "manufacturer", "reference": "Malvern Panalytical, Claisse Platinum and Labware brochure PN13891 (2023), https://www.malvernpanalytical.com/"
                                          "de/assets/Claisse_Platinum_and_Labware_Brochure_2023_PN13891_tcm57-64175.pdf",
        "locator": "p.3: molds and crucibles of 95 % platinum and 5 % gold; fusion dissolves a fully oxidized sample in a flux in a platinum crucible, "
                   "the melt is poured into a mold to a glass disk for XRF (or into a beaker for ICP / AA); p.7 catalog: P-0125-00 Claisse flat "
                   "bottom crucible, 25 mL, 26 g; P-0232-01 32 mm Claisse heavy mold, 1 mm thick, 36 g ('heavy molds are highly recommended'); "
                   "weights nominal +-5 %; p.4: fusion vs pressed pellet - desirable powder size 50-100 um vs 5-30 um, accuracy <= 1 % vs <= 10 % "
                   "(" + ACCESS + ")",
        "note": "Identity of the LeNeo crucible and mould.", "licence": "facts"},
    "powder_ware_assumption": {
        "kind": "assumption", "reference": "outer sizes, walls and masses of the jars, sieve frames, pan, die and holder (not published)",
        "locator": "jar 50 ml: inside O 42 x 37 mm, ZrO2 liner 5 mm in a stainless jacket (outer O 64 x 62 mm with lid); jar 12 ml: inside O 26 x 23 mm, "
                   "wall 6 mm; sieve frame and pan: 0.6 mm stainless sheet, O 203 mm outside, mesh at 8 mm above the frame bottom; die: body O 50 x "
                   "45 mm, bore 13 mm, free height between the polished pellets 6 mm; holder: plate 76.2 x 50.8 x 3 mm aluminium, retainer O 24 x 4 mm; agate mortar: bowl O 66 x 30 mm, wall 6 mm; Pt/Au crucible: O 35 mm top, O 22 mm bottom, 44 mm high, 0.4 mm wall; Pt/Au mould: O 32 mm well, 4 mm deep, 1 mm sheet; "
                   "DR 100 hopper: cone O 220 mm top, O 40 mm outlet, 200 mm high, 1.2 mm sheet; masses = modelled volume x density",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)
DENSITY.setdefault("zirconia", 6050.0)
DENSITY.setdefault("stainless_retsch", 7700.0)
DENSITY.setdefault("agate", 2600.0)                 # RETSCH jar material data: agate 2.6 g/cm3 (retsch_jar_materials)
ZRO2 = (0.95, 0.94, 0.90, 1.0)
STEEL = (0.75, 0.76, 0.78, 1.0)
MESH = (0.62, 0.63, 0.66, 1.0)

SIEVES = [  # aperture m, wire diameter m (astm_e11_wire), code
    (45e-6, 0.030e-3, "000045"), (63e-6, 0.044e-3, "000063"), (125e-6, 0.091e-3, "000125"), (250e-6, 0.180e-3, "000250"),
    (500e-6, 0.340e-3, "000500"), (1.0e-3, 0.580e-3, "001000"), (2.0e-3, 0.90e-3, "002000"), (4.0e-3, 1.37e-3, "004000")]


def _lid(R, t, material, rgba, rho):
    def add(a, Hb):
        disc = Prim("cylinder", [R, t], [0, 0, t / 2])
        a.add(Link("lid", "盖", "封闭研磨罐（夹紧装置压住）", f"{material} 盖", parent="body", origin_m=[0.0, 0.0, Hb],
                   joint={"type": "prismatic", "axis": [0, 0, 1], "limits": [0.0, 0.03], "evidence": "assumption",
                          "source_ids": ["powder_ware_assumption"], "note_zh": "盖可提起/放回；研磨时由夹紧装置压紧"},
                   visual=[(disc.mesh(), rgba)], collision=[disc], mass_kg=disc.mesh().volume * rho, mass_evidence="assumption",
                   mass_note_zh="盖体积 × 密度", material=material, geometry_evidence="assumption", detachable=True))
    return add


def _jar(slug, name_zh, name_en, cat, model, nominal_ml, Ri, Hi, wall, floor, lid_t, material, rgba, rho, media, vol_range_ml, max_feed_m, notes):
    Ro = Ri + wall
    H = Hi + floor
    outer = [(0.0, 0.0), (Ro, 0.0), (Ro, H)]
    inner = [(Ri, H), (Ri, floor), (0.0, floor)]
    a = CS._open_revolved(slug, name_zh, name_en, "grinding_jar", "grinding_jar", outer, inner, material, rgba, nominal_ml * 1e-6,
                          "documented (RETSCH nominal jar volume)", ("grinding_jar", "pm100_clamp"), "RETSCH", model, cat,
                          ("retsch_pm100_jars", "retsch_pm100_manual_filling", "retsch_jar_materials", "powder_ware_assumption", "robot_access"),
                          "retsch_pm100_jars",
                          ["件号、容积、装样量、进料粒度与磨球数量按 PM 100 产品资料 p.8/p.13/p.15-16 与手册 p.38；外形、壁厚与质量为假设。",
                           "磨球是该类型的一部分（info grinding_media）：从罐中刮出样品时球留在罐里（筛网/镊子分离由宿主记账）。"],
                          notes, n_ring=16, min_t=0.002, lid=_lid(Ro, lid_t, material, rgba, rho),
                          fit={"instrument.retsch_pm100": {"slot": "jar (clamping station on the sun wheel)",
                                                           "note_zh": "开盖放罐、夹紧；研磨时盖由夹紧装置压住"}})
    a.labware["closure"] = {"type": "lid", "link": "lid", "joint": "lid_joint", "axis": [0, 0, 1], "clear_lift_m": 0.01,
                            "rule_zh": "盖可取下/放回；研磨前必须盖好并夹紧", "parts": {"body": "parts/body.urdf", "lid": "parts/lid.urdf"}}
    n, d, mat, rho_b, part = media
    m_balls = n * math.pi / 6 * d ** 3 * rho_b
    a.labware.update({"grinding_media": {"count": n, "diameter_m": d, "material": mat, "density_kg_m3": rho_b, "catalogue_no": part,
                                         "mass_kg": round(m_balls, 6), "source_ids": ["retsch_pm100_jars", "retsch_jar_materials"]},
                      "sample_volume_range_m3": [vol_range_ml[0] * 1e-6, vol_range_ml[1] * 1e-6], "max_feed_m": max_feed_m,
                      "material": material, "mass_cap_kg": round(a.links[-1].mass_kg, 6)})
    a.labware["empty_mass_kg"] = round(sum(l.mass_kg for l in a.links) + m_balls, 6)
    a.labware["mass_evidence"] = "modelled jar and lid (assumed walls) + the documented ball charge (RETSCH densities)"
    return a


def jar_zro2_50ml():
    return _jar("retsch_easyfit_jar_zro2_50ml", "RETSCH EasyFit 50 ml 氧化锆研磨罐（01.462.0508）+ 3 颗 20 mm 氧化锆球（05.368.0093）",
                "RETSCH grinding jar EasyFit 50 ml, zirconium oxide (01.462.0508) with 3 zirconium oxide balls 20 mm (05.368.0093)",
                "01.462.0508 (jar) + 3 x 05.368.0093 (balls)", "Grinding jar EasyFit 50 ml, zirconium oxide; grinding balls ZrO2 20 mm",
                50, 0.021, 0.037, 0.011, 0.012, 0.012, "zirconia", ZRO2, 6050.0, (3, 0.020, "zirconium oxide", 6050.0, "05.368.0093"),
                (5, 20), 3e-3, "PM 100 行星球磨机用 RETSCH EasyFit 50 ml 氧化锆研磨罐，配 3 颗 20 mm 氧化锆球（装样 5–20 mL，进料 < 3 mm；资料 p.8）。")


def jar_steel_12ml():
    return _jar("retsch_easyfit_jar_steel_12ml", "RETSCH EasyFit 12 ml 不锈钢研磨罐（01.462.0239）+ 5 颗 10 mm 不锈钢球（05.368.0063）",
                "RETSCH grinding jar EasyFit 12 ml, hardened stainless steel (01.462.0239) with 5 stainless steel balls 10 mm (05.368.0063)",
                "01.462.0239 (jar) + 5 x 05.368.0063 (balls)", "Grinding jar EasyFit 12 ml, hardened stainless steel; grinding balls stainless 10 mm",
                12, 0.013, 0.023, 0.009, 0.010, 0.010, "stainless_retsch", STEEL, 7700.0, (5, 0.010, "stainless steel", 7700.0, "05.368.0063"),
                (0, 5), 1e-3, "PM 100 行星球磨机用 RETSCH EasyFit 12 ml 不锈钢研磨罐，配 5 颗 10 mm 不锈钢球（装样 ≤ 5 mL，进料 < 1 mm；资料 p.8）。")


def _sieve_frame(slug, name_zh, name_en, family, cls, cat, model, mesh_z, notes, extra, limits):
    Ro, H, t = 0.1015, 0.050, 0.0006
    outer = [(0.0, mesh_z - 0.0004), (Ro - t, mesh_z - 0.0004), (Ro - t, 0.0), (Ro, 0.0), (Ro, H)]
    inner = [(Ro - t, H), (Ro - t, mesh_z), (0.0, mesh_z)]
    a = CS._open_revolved(slug, name_zh, name_en, family, cls, outer, inner, "stainless_retsch", STEEL,
                          round(0.98 * math.pi * (Ro - t) ** 2 * (H - mesh_z), 9), "computed (frame O 200 mm x 50 mm above the cloth, 98 % of the brim)",
                          (family, "as200_stack", "test_sieve_200mm"), "RETSCH", model, cat,
                          ("retsch_as200_sieves", "astm_e11_wire", "retsch_jar_materials", "powder_ware_assumption", "robot_access"),
                          "retsch_as200_sieves", limits, notes, n_ring=24, min_t=0.0015,
                          fit={"instrument.retsch_as200": {"slot": "sieve_1 ... sieve_8 / pan of the clamped stack",
                                                           "note_zh": "筛子按孔径由大到小自上而下叠放，底盘在最下"}})
    a.labware.update(extra)
    # rim pinch (round E2 fix: the frame used to sit at the centre with width 0.203 m, contradicting the grasp note): the grasp point on the
    # frame wall at (Ro - t/2, 0), a yaw-free grip (fingers close along x = radially there; by symmetry any rim point is the same grip);
    # TCP z 0.037 m: a stock pad (+-9 mm) lies on the wall and the hand bottom (37 mm above the TCP) clears the 50 mm rim, and long
    # fingertips 25 mm below the TCP stay above the cloth (mesh_z <= 8 mm)
    z_g = 0.037
    a.labware["frames"] = top_down_frames(z_g, H, t, yaw_free=True, xy=(round(Ro - t / 2, 5), 0.0), contact_z=(z_g - 0.009, min(z_g + 0.009, H)),
                                          note_zh="捏住筛框壁（0.6 mm）：抓取点在框壁上，手指沿径向（x）合拢；筛框比夹爪开口宽")
    a.labware["franka_grasp_ok"] = True
    a.labware["grasp_note"] = "rim pinch (the 203 mm frame is wider than the gripper opening; the gripper pinches the 0.6 mm frame wall)"
    a.labware["material"] = "stainless steel"
    return a


def _sieve(ap, wire, code):
    label = ("%g um" % round(ap * 1e6, 3)) if ap < 1e-3 else ("%g mm" % round(ap * 1e3, 3))
    slug = "retsch_test_sieve_200x50_%s" % (("%dum" % round(ap * 1e6)) if ap < 1e-3 else ("%gmm" % round(ap * 1e3, 3)).replace(".", "p"))
    return _sieve_frame(slug, "RETSCH 试验筛 Ø200×50 mm，ISO 3310-1，孔径 %s（60.131.%s）" % (label, code),
                        "RETSCH test sieve 200 mm x 50 mm, ISO 3310-1, stainless steel, aperture %s (60.131.%s)" % (label, code),
                        "test_sieve", "test_sieve", "60.131.%s" % code, "Test sieve O 200 mm x 50 mm, ISO 3310-1, wire gauze, aperture %s" % label,
                        0.008, "AS 200 振动筛分仪用 RETSCH 不锈钢试验筛 Ø200×50 mm（ISO 3310-1，孔径 %s；资料 p.8-10）。" % label,
                        {"aperture_m": ap, "wire_diameter_m": wire, "open_area_fraction": round((ap / (ap + wire)) ** 2, 4),
                         "standard": "ISO 3310-1", "mesh_z_m": 0.008},
                        ["孔径与件号按 AS 200 资料 p.8-10；丝径按 ASTM E11-95 表（wovenwire.com）；框板厚、网面高度与质量为假设。",
                         "机器人捏住 0.6 mm 筛框边（筛子比夹爪开口宽）；筛分时筛网上的料与通过的料由宿主记账（不生成颗粒）。"])


def collecting_pan():
    return _sieve_frame("retsch_collecting_pan_200x50", "RETSCH 收集底盘 Ø200×50 mm（69.720.0050）", "RETSCH collecting pan 200 mm x 50 mm, stainless steel (69.720.0050)",
                        "sieve_pan", "sieve_pan", "69.720.0050", "Collecting pan O 200 mm x 50 mm, stainless steel", 0.0006,
                        "AS 200 筛组最下层的 RETSCH 不锈钢收集底盘 Ø200×50 mm（资料 p.9）。", {"aperture_m": 0.0, "mesh_z_m": 0.0006},
                        ["件号按 AS 200 资料 p.9；板厚与质量为假设。", "收集通过最细筛的物料（底盘无网）。"])


def pellet_die():
    Ro, H, bore = 0.025, 0.045, 0.0065
    floor = H - 0.006 - 0.012                        # the free height between the lower polished pellet and the upper one (6 mm) sits
    outer = [(0.0, 0.0), (Ro, 0.0), (Ro, H)]         # 12 mm below the rim (plunger guide)
    inner = [(bore, H), (bore, floor), (0.0, floor)]
    a = CS._open_revolved("specac_pellet_die_13mm", "Specac 13 mm 可抽真空压片模具（GS03000）", "Specac evacuable pellet die 13 mm (GS03000)",
                          "pellet_die", "pellet_die", outer, inner, "stainless_retsch", STEEL, math.pi * bore ** 2 * 0.006,
                          "computed (13 mm bore x 6 mm free height between the polished pellets; assumption)",
                          ("pellet_die", "atlas_press_bolster"), "Specac", "Evacuable pellet die, 13 mm diameter", "GS03000",
                          ("specac_solid_pack", "powder_ware_assumption", "robot_access"), "specac_solid_pack",
                          ["件号、装样量（2–4 mg 样品 + 175–225 mg KBr）、负荷（典型 7 t、最大 10 t）与保压 10–15 s 按 Specac 手册 p.35-41；外形与质量为假设。",
                           "模具零件（底座、两片抛光垫片、柱塞、脱模环）作为一个整体；脱模与抽真空由宿主记账。"],
                          "Atlas 手动液压机压 KBr 片用 Specac 13 mm 可抽真空压片模具（GS03000，Advanced Solid Pack 手册 p.35-41）。",
                          n_ring=16, min_t=0.003,
                          fit={"instrument.specac_atlasmanual": {"slot": "bolster (centre of the lower pressing face)",
                                                                 "note_zh": "模具居中放在下压板上"}})
    a.labware.update({"die": {"bore_diameter_m": 0.013, "typical_load_N": 7 * 9806.65, "max_load_N": 10 * 9806.65, "hold_s": [10.0, 15.0],
                              "kbr_mass_kg": [175e-6, 225e-6], "sample_mass_kg": [2e-6, 4e-6], "sample_fraction": [0.001, 0.02],
                              "source_ids": ["specac_solid_pack"]}, "material": "stainless steel"})
    return a


def pellet_holder():
    X, Y, Z = 0.0762, 0.0508, 0.003
    ret = Prim("cylinder", [0.012, 0.004], [0, 0, Z + 0.002])
    a = CS.flat_item("specac_pellet_holder_13mm", "Specac 13 mm 压片支架（GS03410，3×2 英寸滑块板）", "Specac 13 mm pellet holder, 3 in x 2 in slide mount plate (GS03410)",
                     "pellet_holder", "pellet_holder", (X, Y, Z), STEEL, "aluminium", 2700.0, ("pellet_holder", "ftir_slide_mount"),
                     "Specac", "13 mm diameter pellet holder (3 in x 2 in slide mount plate, 11.8 mm aperture)", "GS03410",
                     ("specac_solid_pack", "powder_ware_assumption", "robot_access"), "specac_solid_pack",
                     ["件号、3×2 英寸板、11.8 mm 通光孔与可装 ≤3 mm 厚的 13 mm 片按 Specac 手册 p.44；板厚、材料与质量为假设。",
                      "压片放在环夹与保持座之间（宿主记账）；支架插入光谱仪样品室的标准 3×2 英寸滑块座。"],
                     "把 13 mm KBr 片装进 FT-IR 样品室的 Specac 压片支架（GS03410；手册 sec. 8 p.44）。",
                     features=[ret], grasp_axis="Y",
                     fit={"instrument.jasco_ftir4700": {"slot": "standard 3 in x 2 in slide mount of the sample compartment (lead hook)",
                                                         "note_zh": "支架插入样品室滑块座"}},
                     extra={"pellet": {"diameter_m": 0.013, "max_thickness_m": 0.003, "aperture_m": 0.0118},
                            "nominal_capacity_m3": round(math.pi * 0.0065 ** 2 * 0.003, 10),
                            "nominal_capacity_evidence": "computed: a 13 mm pellet up to 3 mm thick (manual p.44)"})
    return a


def dr100_hopper():
    Rt, Rb, H, t, z0 = 0.110, 0.020, 0.200, 0.0012, 0.0
    outer = [(0.0, 0.0), (Rb, 0.0), (Rt, H)]
    inner = [(Rt - t, H), (Rb - t, t), (0.0, t)]
    a = CS._open_revolved("retsch_dr100_hopper_2p8l", "RETSCH DR 100 振动给料器料斗 2.8 L（给料套件 72.020.0009，15 mm 料槽）",
                          "RETSCH DR 100 feed hopper 2.8 l (feeding kit 72.020.0009, push-fit chute 15 mm)",
                          "feed_hopper", "feed_hopper", outer, inner, "stainless_retsch", STEEL, 2.8e-3, "documented (DR 100 data sheet: hopper volume 2.8 l)",
                          ("feed_hopper", "dr100_feeder"), "RETSCH", "Feeding kit: push-fit feed chute 15 mm, holder, hopper 2.8 litres and fixture",
                          "72.020.0009", ("retsch_dr100", "powder_ware_assumption", "robot_access"), "retsch_dr100",
                          ["件号与 2.8 L 容积按 DR 100 资料 p.4-5；锥形外形、板厚与质量为假设。",
                           "料斗固定在 DR 100 上（机器人不搬动它），从上方倒入/刮入样品；出口与料槽的间隙约为最大颗粒的 3 倍（PT 100 手册 p.28）。"],
                          "PT 100 旋转缩分器的 DR 100 振动给料器料斗（2.8 L，15 mm 料槽，进料 < 2 mm）。", n_ring=24, min_t=0.0015,
                          fit={"instrument.retsch_pt100": {"slot": "hopper (on the DR 100 vibratory feeder)", "note_zh": "固定安装"}})
    a.labware["franka_grasp_ok"] = False
    a.labware["grasp_note"] = "fixed to the DR 100 feeder (not moved by the robot)"
    a.labware["max_feed_m"] = 2e-3
    return a


def agate_mortar():
    R, H, t = 0.033, 0.030, 0.006
    n = 12
    outer = [(0.0, 0.0), (0.020, 0.0)] + [(0.020 + (R - 0.020) * math.sin(k * math.pi / 2 / n), (H - 0.006) * (1 - math.cos(k * math.pi / 2 / n)) + 0.006)
                                         for k in range(1, n + 1)]
    inner = [(R - t, H)] + [((R - t) * math.sin(k * math.pi / 2 / n), t + (H - t) * (1 - math.cos(k * math.pi / 2 / n))) for k in range(n - 1, 0, -1)] + [(0.0, t)]
    a = CS._open_revolved("specac_agate_mortar_gs03600", "Specac 玛瑙研钵与研杵（GS03600）", "Specac agate pestle and mortar (GS03600)",
                          "mortar", "mortar", outer, inner, "agate", (0.82, 0.78, 0.74, 1.0), 2e-5,
                          "assumption (bowl about 20 mL; Specac gives no volume)", ("mortar",), "Specac", "Agate pestle and mortar",
                          "GS03600", ("specac_solid_pack", "powder_ware_assumption", "robot_access"), "specac_solid_pack",
                          ["件号按 Specac 手册（Advanced Solid Pack 含 GS03600 玛瑙研钵与研杵，用于把样品与 KBr 研细混匀，p.41）；碗形尺寸与质量为假设。",
                           "研杵不单独建模；研磨由宿主按研磨时间记账（chemlab robot grind）。"],
                          "KBr 压片前把样品与 KBr 研细混匀的 Specac 玛瑙研钵（GS03600，手册 p.41）。", n_ring=16, min_t=0.004)
    a.labware["material"] = "agate"
    return a


PTAU = (0.88, 0.86, 0.80, 1.0)


def claisse_crucible():
    Rt, Rb, H, t = 0.0175, 0.011, 0.044, 0.0004
    outer = [(0.0, 0.0), (Rb, 0.0), (Rt, H)]
    inner = [(Rt - t, H), (Rb - t, t), (0.0, t)]
    a = CS._open_revolved("claisse_crucible_p012500", "Claisse 平底铂金坩埚 25 mL（95% Pt–5% Au，P-0125-00）",
                          "Claisse flat bottom crucible 25 mL, 95 % Pt - 5 % Au (P-0125-00)", "fusion_crucible", "fusion_crucible", outer, inner,
                          "platinum", PTAU, 25e-6, "documented (Claisse catalog: 25 mL)", ("fusion_crucible", "leneo_crucible_holder", "balance_pan"),
                          "Malvern Panalytical (Claisse)", "Flat bottom crucible, 25 mL, 95 % Pt / 5 % Au, 26 g", "P-0125-00",
                          ("claisse_platinum_2023", "powder_ware_assumption", "robot_access"), "claisse_platinum_2023",
                          ["件号、25 mL 与 26 g 名义质量按 Claisse 铂器手册 PN13891 p.7；外形与壁厚为假设（质量取名义 26 g）。",
                           "熔融前在台面称入样品与熔剂；只放充分氧化的样品（金属会合金化损坏铂坩埚：手册 p.3 '完全氧化的样品'）。"],
                          "LeNeo 熔样机用 Claisse 95%Pt–5%Au 平底坩埚 25 mL（P-0125-00）。", n_ring=16, min_t=0.0015,
                          fit={"instrument.malvern_leneo": {"slot": "crucible holder", "note_zh": "开门放坩埚"}})
    a.labware.update({"material": "95 % Pt / 5 % Au", "max_temperature_K": 1473.15, "empty_mass_kg": 0.026,
                      "mass_evidence": "documented nominal mass 26 g (+-5 %)"})
    return a


def claisse_mould():
    R, d, t = 0.016, 0.004, 0.001
    outer = [(0.0, 0.0), (R + t, 0.0), (R + t + 0.002, d + t)]
    inner = [(R + 0.002, d + t), (R, t), (0.0, t)]
    a = CS._open_revolved("claisse_mould_p023201", "Claisse 32 mm 厚型铂金模具（1 mm，95% Pt–5% Au，P-0232-01）",
                          "Claisse 32 mm heavy mold, 1 mm thick, 95 % Pt - 5 % Au (P-0232-01)", "fusion_mould", "fusion_mould", outer, inner,
                          "platinum", PTAU, round(math.pi * R ** 2 * d * 0.95, 9), "computed (O 32 mm well, 4 mm deep, 95 % of the brim; assumption)",
                          ("fusion_mould", "leneo_mould_holder", "balance_pan"), "Malvern Panalytical (Claisse)",
                          "32 mm Claisse heavy mold, 1 mm thick, 95 % Pt / 5 % Au, 36 g", "P-0232-01",
                          ("claisse_platinum_2023", "powder_ware_assumption", "robot_access"), "claisse_platinum_2023",
                          ["件号、32 mm、1 mm 厚与 36 g 名义质量按 Claisse 铂器手册 PN13891 p.7；井深与边沿为假设（质量取名义 36 g）。",
                           "熔体倒入模具冷却成玻璃片（XRF）；玻璃片冷却后自行脱模，由机器人取出（宿主记账）。"],
                          "LeNeo 熔样机浇铸 32 mm 玻璃熔片用 Claisse 厚型铂金模具（P-0232-01）。", n_ring=16, min_t=0.001,
                          fit={"instrument.malvern_leneo": {"slot": "mould holder", "note_zh": "开门放模具"}})
    a.labware.update({"material": "95 % Pt / 5 % Au", "max_temperature_K": 1473.15, "empty_mass_kg": 0.036, "bead_diameter_m": 0.032,
                      "mass_evidence": "documented nominal mass 36 g (+-5 %)"})
    return a


BUILDERS = {
    "claisse_crucible_p012500": claisse_crucible,
    "claisse_mould_p023201": claisse_mould,
    "specac_agate_mortar_gs03600": agate_mortar,
    "retsch_dr100_hopper_2p8l": dr100_hopper,
    "retsch_easyfit_jar_zro2_50ml": jar_zro2_50ml,
    "retsch_easyfit_jar_steel_12ml": jar_steel_12ml,
    "retsch_collecting_pan_200x50": collecting_pan,
    "specac_pellet_die_13mm": pellet_die,
    "specac_pellet_holder_13mm": pellet_holder,
}
for _ap, _w, _code in SIEVES:
    _s = _sieve(_ap, _w, _code)
    BUILDERS[_s.slug] = (lambda ap=_ap, w=_w, code=_code: _sieve(ap, w, code))
