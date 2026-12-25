"""Consumables of the particle- and fibre-making instruments (2026-10-28).

* labware.bd_luer_lok_syringe_<n>ml_<ref> - BD Luer-Lok tip syringes 3 mL (REF 309657), 5 mL (309646), 10 mL (302995) and 20 mL
  (302830): single-use polypropylene syringes with the threaded Luer-Lok tip.  The NanoAssemblr Ignite takes "BD Luer-Lok syringes
  (centered tip) 3, 5, 10, 20, 30 mL" (operating instructions NIN1134 AA p.112, syringe compatibility; one syringe per reagent,
  p.82; set into the R / C / L channels of the rotating block and twisted onto the cartridge's Luer inlets, p.94-96; disposed of
  after the run, p.104; no polycarbonate syringes for the solvent phase - use polypropylene, p.113).  The Linari RT Advanced
  syringe pumps take the same kind of syringe (the chemlab world: world/bridges_form.py).
* labware.cytiva_nxgen_cartridge_nin0061 - Cytiva NxGen microfluidic cartridge (product code NIN0061, 100 pack): the single-use
  two-inlet mixing cartridge of the NanoAssemblr Ignite (brochure CY51482 p.9 ordering information; manual p.23 cartridge types:
  NxGen, 2 inlets, bench scale up to 20 mL/min; p.24-25 inlets with Luer fittings and one outlet; p.90 loaded into the rotating
  block, label up, snaps in magnetically; p.30-31 the instrument shows a used cartridge as unacceptable; p.115 cyclo olefin
  polymer (COP)).

Documented: identities, REF / product codes, nominal volumes, the syringes' inside diameters (New Era NE-1000 user manual, section
12.7 "Syringe Diameters and Rate Limits", PDF p.55: B-D 3 mL 8.585 mm, 5 mL 11.99 mm, 10 mL 14.43 mm, 20 mL 19.05 mm), the
cartridge's material, inlets and single use.  Not published, therefore stated assumptions: the syringes' wall thickness, barrel
length, flange and tip sizes (masses follow from them and the resin densities), and every dimension of the cartridge and its
internal hold-up volume.  Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion this round.

Register: "form_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
PP, COP = 900.0, 1010.0              # polypropylene (project assumption pp_hdpe_density); cyclo olefin polymer ~1.01 g/cm3 (assumption)
BARREL_CLEAR = (0.93, 0.95, 0.96, 0.55)
PLUNGER_WHITE = (0.97, 0.97, 0.96, 1.0)
CARTRIDGE_CLEAR = (0.86, 0.92, 0.95, 0.6)

LOCAL = {
    "bd_luerlok_listings": {
        "kind": "manufacturer",
        "reference": "BD Luer-Lok tip syringes, syringe only (maker's REF numbers as listed by distributors): REF 309657 (3 mL), 309646 (5 mL), 302995 (10 mL), 302830 (20 mL) - distributor catalogue "
                     "listings (Thomas Scientific 'Disposable Syringes', https://www.thomassci.com/scientific-supplies/Disposable-Syringes; McKesson BD 309646, "
                     "https://mms.mckesson.com/product/726719/BD-309646; McKesson BD 302830, https://mms.mckesson.com/product/811977/BD-302830; "
                     "Ward's/VWR 'BD Syringes only with Luer-Lok, Slip or Eccentric tips', https://www.wardsci.com/us/en/product/4644665), " + ACCESS,
        "locator": "309657: 3 mL syringe only, Luer-Lok tip; 309646: 5 mL Luer-Lok tip, clear barrel with scale markings, BD Luer-Lok thread; "
                   "302995: 10 mL syringe only, Luer-Lok tip; 302830: 20 mL Luer-Lok tip, flat-top plunger",
        "note": "Identity, REF and nominal volume of the syringes.", "licence": "facts"},
    "ne1000_manual_syringe_table": {
        "kind": "manufacturer",
        "reference": "New Era Pump Systems NE-1000 user manual, section 12.7 'Syringe Diameters and Rate Limits' (references/manuals/newera_ne1000/"
                     "operating_manual__ne1000_user_manual.pdf, not included)",
        "locator": "PDF p.55: B-D 3 mL inside diameter 8.585 mm, 5 mL 11.99 mm, 10 mL 14.43 mm, 20 mL 19.05 mm",
        "note": "Barrel bores of the BD syringes (the bore a syringe pump drives with).", "licence": "facts (page references)"},
    "ignite_manual_consumables": {
        "kind": "manufacturer",
        "reference": "Cytiva NanoAssemblr Ignite and Ignite+ Operating Instructions NIN1134 AA (references/manuals/cytiva_nanoassemblrignite, not included)",
        "locator": "p.23 cartridge types (NxGen: 2 inlets, bench scale up to 20 mL/min pre-dilution; shelf life 1 year); p.24-25 two-inlet cartridge: inlets "
                   "with Luer fittings, one outlet; p.30-31 cartridge indicator (used before -> unacceptable); p.82 one syringe per reagent; p.90 load "
                   "a cartridge (label up, snaps in magnetically); p.94-96 load syringes (R, C, optional L channel; Luer-Lok twist); p.104 dispose "
                   "of the used cartridge and syringes; p.112 syringe compatibility: BD Luer-Lok (centered tip) 3, 5, 10, 20, 30 mL; p.113 no "
                   "polycarbonate syringes for the solvent phase; p.115 cartridges are cyclo olefin polymer (COP)",
        "note": "Use, compatibility and material of the Ignite consumables.", "licence": "facts (page references)"},
    "ignite_brochure_codes": {
        "kind": "manufacturer",
        "reference": "Cytiva NanoAssemblr Ignite / Ignite+ brochure CY51482-26Mar26-BR (references/manuals/cytiva_nanoassemblrignite, not included)",
        "locator": "p.9 ordering information: NxGen cartridge, 100 pack, product code NIN0061; NxGen dilution cartridge, 50 pack, NIN0063",
        "note": "Product code and pack of the NxGen cartridge.", "licence": "facts"},
    "bd_syringe_geometry_assumption": {
        "kind": "assumption",
        "reference": "outer geometry of the BD Luer-Lok syringes (not published by BD)",
        "locator": "barrel wall 1.0 mm, barrel length = nominal volume / bore area + 6 mm, finger flange 1.9 x barrel OD by 2 mm, Luer-Lok collar "
                   "8 mm x 9 mm with a 1.0 mm tip bore, plunger rod 30 % solid PP, modelled pushed in (12 mm out, as packed); brim = nominal (graduated volume)",
        "note": "Only the outer size (grasp, fit), the evaporating opening (tip bore) and the empty mass depend on it.", "licence": "n/a"},
    "nxgen_cartridge_geometry_assumption": {
        "kind": "assumption",
        "reference": "dimensions and internal hold-up of the NxGen cartridge (not published)",
        "locator": "COP body 60 x 25 x 12 mm (density 1010 kg/m3, 60 % solid), two Luer inlets on the underside, one outlet; internal channel "
                   "hold-up 0.1 mL (the mixer and its connections; the runtime's own mixer volume is a host assumption of 20 uL)",
        "note": "The world books the liquid held in the cartridge (it leaves with the cartridge into the waste).", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


# REF, nominal mL, inside diameter (m) of the NE-1000 manual table
BD_SYRINGES = {3: ("309657", 0.008585), 5: ("309646", 0.01199), 10: ("302995", 0.01443), 20: ("302830", 0.01905)}


def _build_bd_syringe(ml: int) -> LabwareAsset:
    ref, bore_d = BD_SYRINGES[ml]
    bore_r, wall = bore_d / 2, 0.0010
    r_out = bore_r + wall
    nominal = ml * 1e-6
    L_barrel = nominal / (math.pi * bore_r ** 2) + 0.006
    z0 = 0.009                                       # collar below the barrel (stands tip-down in a rack)
    collar_r, collar_h, tip_bore_r = 0.004, 0.009, 0.0005
    flange_w = 1.9 * 2 * r_out
    sid = "bd_luer_lok_syringe_%dml_%s" % (ml, ref)
    a = LabwareAsset(sid, "labware." + sid, "BD Luer-Lok 注射器 %d mL（REF %s，单支）" % (ml, ref),
                     "BD Luer-Lok tip syringe %d mL, syringe only (REF %s), polypropylene" % (ml, ref), "consumables",
                     "labware.consumable.syringe", "passive",
                     sources=_src("bd_luerlok_listings", "ne1000_manual_syringe_table", "ignite_manual_consumables", "bd_syringe_geometry_assumption",
                                  "pp_hdpe_density", "robot_access"),
                     description_zh="BD Luer-Lok 螺口注射器 %d mL（REF %s）：一次性聚丙烯针筒，螺纹 Luer-Lok 锥头。NanoAssemblr Ignite 兼容 BD Luer-Lok 3–30 mL"
                                    "（操作说明 p.112），装入旋转块 R/C/L 通道并拧到芯片的 Luer 入口（p.94-96），溶剂相不得用聚碳酸酯针筒（p.113）；"
                                    "也用于 Linari RT Advanced 的注射泵。内径 %.3f mm 按 NE-1000 手册 12.7 表；壁厚、长度与质量为假设。" % (ml, ref, bore_d * 1e3))
    barrel = [Prim("cylinder", [r_out, L_barrel], [0, 0, z0 + L_barrel / 2])]
    collar = [Prim("cylinder", [collar_r, collar_h], [0, 0, z0 - collar_h / 2])]
    flange = [Prim("box", [flange_w, 1.2 * r_out, 0.002], [0, 0, z0 + L_barrel + 0.001])]
    m_barrel = trimesh.util.concatenate([p.mesh() for p in barrel + collar + flange])
    shell_vol = math.pi * (r_out ** 2 - bore_r ** 2) * L_barrel + math.pi * (collar_r ** 2 - tip_bore_r ** 2) * collar_h + flange_w * 1.2 * r_out * 0.002
    a.add(Link("body", "针筒", "盛放并推出液体（Luer-Lok 螺口）", "聚丙烯针筒 Ø%.1f × %.0f mm，Luer-Lok 锥头" % (2 * r_out * 1e3, L_barrel * 1e3),
               visual=[(m_barrel, BARREL_CLEAR)], collision=barrel + collar + flange, mass_kg=shell_vol * PP, mass_evidence="assumption",
               mass_note_zh="壁厚 1.0 mm 的针筒、锥头与法兰的塑料体积 × PP 900 kg/m3（几何为假设）", material="pp", geometry_evidence="assumption"))
    rod_l = 0.012                                    # the plunger pushed in (an empty syringe as packed): 12 mm of rod + thumb press out
    rod = [Prim("box", [1.2 * bore_r, 1.2 * bore_r, rod_l], [0, 0, rod_l / 2]), Prim("cylinder", [bore_r + 0.002, 0.0015], [0, 0, rod_l + 0.00075])]
    m_rod = trimesh.util.concatenate([p.mesh() for p in rod])
    a.add(Link("plunger", "活塞杆", "推出液体", "聚丙烯活塞杆（十字筋，体积按 30 % 实心计）", parent="body", origin_m=[0, 0, z0 + L_barrel + 0.002],
               visual=[(m_rod, PLUNGER_WHITE)], collision=rod, mass_kg=sum(p.mesh().volume for p in rod) * PP * 0.30, mass_evidence="assumption",
               mass_note_zh="体积 × PP 900 kg/m3 × 30 %（几何为假设）", material="pp", geometry_evidence="assumption"))
    top = z0 + L_barrel + 0.002 + rod_l + 0.0015
    z_g = top - HAND_ABOVE_TCP_M + 0.001             # the hand clears the plunger head; the fingers close on the upper barrel
    fr = top_down_frames(z_g, top, 2 * r_out, yaw_free=True, contact_z=(z_g - 0.008, z_g + 0.008),
                         note_zh="俯抓针筒上部（法兰下方）；注射器竖放，锥头朝下")
    fr["tip"] = frame([0.0, 0.0, z0 - collar_h], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="Luer-Lok 锥头出口")
    a.labware = {
        "type_id": a.asset_type_id, "family": "syringe", "labware_class": "luer_lock_syringe_%dml" % ml,
        "fits": ["syringe", "luer_lock_syringe", "bd_luer_lok_syringe", "luer_lock_syringe_%dml" % ml, "ignite_channel", "rt_advanced_pump"],
        "maker": "Becton, Dickinson and Company (BD)", "model": "BD Luer-Lok tip syringe %d mL, syringe only" % ml, "catalogue_no": "REF %s" % ref,
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (BD REF %s, %d mL)" % (ref, ml),
        "brim_capacity_m3": nominal, "brim_capacity_evidence": "assumption: graduated to the nominal volume",
        "inside_diameter_m": bore_d, "inside_diameter_evidence": "documented (NE-1000 user manual 12.7, PDF p.55)",
        "interior": {"shape": "cylinder", "radius_m": bore_r, "floor_m": z0, "height_m": L_barrel - 0.006, "neck_radius_m": tip_bore_r,
                     "note_zh": "针筒内腔；蒸发只经 Luer 锥头孔（neck_radius_m），活塞端密封"},
        "outer": {"size_m": [round(flange_w, 4), round(1.2 * r_out, 4), round(top, 4)], "source_id": "bd_syringe_geometry_assumption"},
        "frames": fr, "empty_mass_kg": round(sum(l.mass_kg for l in a.links), 6), "franka_grasp_ok": bool(2 * r_out <= FRANKA_MAX_GRASP_M),
        "stands_upright": True, "closure": None, "single_use": True, "material_contact": "polypropylene",
        "storage_note_zh": "单支无菌包装；放耗材抽屉，竖放在架上",
        "instrument_fit": {"instrument.cytiva_nanoassemblrignite": {"with": "R / C / L channel of the rotating block, Luer-Lok onto the cartridge inlets",
                                                                     "note_zh": "BD Luer-Lok 3–30 mL 兼容（操作说明 p.112）"},
                           "instrument.linari_rtadvanced": {"with": "a syringe pump of a needle group", "note_zh": "注射泵推注纺丝溶液"}},
    }
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称容量", "documented", ["bd_luerlok_listings"])
    a.prop("body", "inside_diameter_m", bore_d, "m", "针筒内径（泵按此计算排量）", "documented", ["ne1000_manual_syringe_table"])
    a.prop("body", "wall_thickness_m", wall, "m", "针筒壁厚（假设）", "assumption", ["bd_syringe_geometry_assumption"])
    a.contract_ports = {"luer_tip": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:tip",
                                     "meaning_zh": "Luer-Lok 锥头：吸入液体；拧到 NanoAssemblr 芯片入口或电纺针座",
                                     "connection_constraints": ["Ignite：每种试剂一支针筒，用后与芯片一同丢弃（操作说明 p.82、p.104）"]}}
    a.limitations_zh = ["身份、REF 与标称容量按经销商目录；内径按 NE-1000 手册注射器表。", "壁厚、长度、法兰与锥头尺寸为假设，质量由几何与 PP 密度计算。",
                        "针头与 Luer 连接的死体积未单独建模。"]
    return a


def build_nxgen_cartridge() -> LabwareAsset:
    L, W, H = 0.060, 0.025, 0.012
    hold = 1.0e-7
    a = LabwareAsset("cytiva_nxgen_cartridge_nin0061", "labware.cytiva_nxgen_cartridge_nin0061",
                     "Cytiva NxGen 微流控混合芯片（NIN0061，100 个/包，单次使用）",
                     "Cytiva NxGen microfluidic mixing cartridge (two inlets), single use, product code NIN0061 (100 pack)", "consumables",
                     "labware.consumable.microfluidic_cartridge", "passive",
                     sources=_src("ignite_manual_consumables", "ignite_brochure_codes", "nxgen_cartridge_geometry_assumption", "robot_access"),
                     description_zh="NanoAssemblr Ignite 的单次使用两入口 NxGen 混合芯片（NIN0061）：环烯烃聚合物（COP）芯片，两个 Luer 入口（C、R 通道针筒）与一个出口，"
                                    "标签朝上装入旋转块（磁吸，操作说明 p.90）；用过的芯片仪器显示为不可用（p.30-31），运行后与针筒一同丢弃（p.104）。外形尺寸与内部滞留体积为假设。")
    body = [Prim("box", [L, W, H], [0, 0, H / 2])]
    m = trimesh.util.concatenate([p.mesh() for p in body])
    a.add(Link("body", "芯片", "在内部混合器中混合 C、R 两股液体", "COP 芯片 %d × %d × %d mm（假设）" % (L * 1e3, W * 1e3, H * 1e3),
               visual=[(m, CARTRIDGE_CLEAR)], collision=body, mass_kg=L * W * H * COP * 0.6, mass_evidence="assumption",
               mass_note_zh="外形体积 × COP 1010 kg/m3 × 60 % 实心（假设）", material="cop", geometry_evidence="assumption"))
    fr = top_down_frames(H - 0.004, H, W, yaw_free=False, contact_z=(H - 0.008, H), note_zh="俯抓芯片两长边；标签朝上")
    fr["inlet_c"] = frame([-0.012, 0.0, 0.0], "base_link", note_zh="C 通道 Luer 入口（底面）")
    fr["inlet_r"] = frame([0.012, 0.0, 0.0], "base_link", note_zh="R 通道 Luer 入口（底面）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "microfluidic_cartridge", "labware_class": "nxgen_cartridge",
        "fits": ["microfluidic_cartridge", "nxgen_cartridge", "ignite_cartridge_slot"],
        "maker": "Cytiva", "model": "NxGen cartridge (two inlets)", "catalogue_no": "NIN0061 (100 pack)", "pack_count": 100,
        "nominal_capacity_m3": hold, "brim_capacity_m3": hold,
        "nominal_capacity_evidence": "assumption: internal hold-up of the channels (not published)",
        "interior": {"shape": "cylinder", "radius_m": 0.002, "floor_m": 0.002, "height_m": 0.002 + hold / (math.pi * 0.002 ** 2),
                     "note_zh": "内部通道滞留体积 0.1 mL，按 Ø4 mm 等效圆柱记（假设）"},
        "outer": {"size_m": [L, W, H], "source_id": "nxgen_cartridge_geometry_assumption"},
        "frames": fr, "empty_mass_kg": round(L * W * H * COP * 0.6, 6), "franka_grasp_ok": bool(W <= FRANKA_MAX_GRASP_M),
        "stands_upright": True, "closure": None, "single_use": True, "material_contact": "cyclo olefin polymer (COP)",
        "chemical_resistance_note": "COP: good resistance to acetone, DMSO, DMF, ethanol, isopropanol, methanol, aqueous acids and bases (manual p.115); "
                                    "caution with oils and low-polarity solvents",
        "instrument_fit": {"instrument.cytiva_nanoassemblrignite": {"with": "the rotating block (cartridge slot)",
                                                                     "note_zh": "标签朝上装入旋转块；两入口芯片需芯片适配器（p.90）"}},
    }
    a.prop("body", "hold_up_m3", hold, "m3", "内部滞留体积（假设）", "assumption", ["nxgen_cartridge_geometry_assumption"])
    a.contract_ports = {"inlets": {"component_id": "body", "medium": "liquid", "direction": "in", "frame": "frame:inlet_c",
                                   "meaning_zh": "两个 Luer 入口接 C、R 针筒", "connection_constraints": ["单次使用：用过的芯片不得再用（p.30-31）"]}}
    a.limitations_zh = ["产品号、材料、入口与单次使用按 Cytiva 资料；外形与内部滞留体积为假设。", "内部混合器几何未建模；混合与成粒由宿主（chemlab 世界）按文献计算。"]
    return a


# round E2 fix (duplicate product): BD REF 302995 (10 mL) was built twice, here and in mix_ware.py (labware.bd_luerlok_syringe_10ml_302995,
# the NE-1000 pump syringe); it is built once, in mix_ware.py, with this module's data merged in (fits, Ignite / RT Advanced fit, single
# use), and labware.bd_luer_lok_syringe_10ml_302995 stays as a catalog alias of it (build_labware.CATALOG_ALIASES; chemlab's form bridge
# and golds use this id)
ALIASED_ML = (10,)
BUILDERS = {("bd_luer_lok_syringe_%dml_%s" % (ml, ref)): (lambda ml=ml: _build_bd_syringe(ml)) for ml, (ref, _) in BD_SYRINGES.items()
            if ml not in ALIASED_ML}
BUILDERS["cytiva_nxgen_cartridge_nin0061"] = build_nxgen_cartridge
