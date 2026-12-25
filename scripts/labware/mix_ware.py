"""Labware of the mixing and dosing instruments (2026-10-28): the THINKY standard container for the ARE-310
planetary centrifugal mixer and the B-D Luer-Lok syringes the New Era NE-1000 syringe pump's diameter table lists.

* labware.thinky_container_300ml_no002 - THINKY standard 300 ml container No.002 (HDPE, screw lid): the ARE-310 instruction
  manual (Chemistry-Sim/references/manuals/thinky_are310s/operating_manual__are310_instruction_manual.pdf, local copy) p.17 "Standard
  container - Inner volume: 300 ml and 150 ml, Material: HDPE", max. mixing volume for the 300 ml container 250 ml / 250 g net,
  310 g gross; p.22 accessories "300 ml container No.002 x 3"; p.31 amounts 120-250 ml, 50-250 g; p.32 "Use only designated
  container"; p.36 setting the 300 ml container (weigh it with the materials, keyways into the cup holder).  THINKY does not
  publish the container's outer size or mass: the outer diameter 72 mm is an assumption below the 86 mm cup holder of the asset
  (assets/expansion_batch03/t1_thermal/thinky_are310s, adapter_150: 'cup holder inner diameter 86 mm', engineering estimate) and
  within the robot gripper's 74 mm (stated: the real container may be wider); the height follows from the documented 300 ml inner
  volume; the mass is the modelled HDPE volume x 950 kg/m3.
* labware.bd_luerlok_syringe_10ml_302995, labware.bd_luerlok_syringe_60ml_309653 - BD Luer-Lok tip syringes 10 mL (REF 302995)
  and 60 mL (REF 309653): inside diameters 14.43 mm and 26.59 mm and the rate limits from the NE-1000 user manual 12.7 "Syringe
  Diameters and Rate Limits" (Chemistry-Sim/references/manuals/newera_ne1000/operating_manual__ne1000_user_manual.pdf, PDF p.55;
  the pump's syringe library assets/expansion_batch05/t5_automation/newera_ne1000/syringe_templates.json holds the same values as
  'bd_10ml' / 'bd_60ml').  Not published: barrel wall, lengths, tip and flange sizes and the masses (assumptions, stated).  The
  chemlab world (chemlab/chemlab/world/bridges_mix.py) fills a syringe with the robot's pipette or a pour (it draws up), mounts it
  on the NE-1000 (``syringe`` slot: the pump's own ``syringe.load`` with the template named in ``pump_syringe_template``) and books
  what the pump delivers through its outlet line.

Register (material world rule: one small Edit): "mix_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from containers import CAP_WHITE, HDPE_WHITE, ScrewCapSpec, build_screwcap
from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
PP, PE = 900.0, 950.0
BARREL_CLEAR = (0.93, 0.95, 0.96, 0.55)
PLUNGER_WHITE = (0.97, 0.97, 0.96, 1.0)
ARE_MAN = "Chemistry-Sim/references/manuals/thinky_are310s/operating_manual__are310_instruction_manual.pdf (local copy, never published)"
NE_MAN = "Chemistry-Sim/references/manuals/newera_ne1000/operating_manual__ne1000_user_manual.pdf (local copy, never published)"

LOCAL = {
    "thinky_are310_manual_container": {
        "kind": "manufacturer", "reference": "THINKY ARE-310 instruction manual (" + ARE_MAN + ")",
        "locator": "p.17 specifications: 'Standard container - Inner volume: 300 ml and 150 ml, Material: HDPE'; max. mixing volume for the 300 ml "
                   "container 250 ml, 250 g (net weight), 310 g (gross weight); p.22 accessories: '300 ml container No.002' x 3; p.31 4-2-1 "
                   "material amount for the 300 ml container 120 to 250 ml, 50 to 250 g; p.32 'Use only designated container'; p.36 setting the "
                   "300 ml container (weigh with materials, keyways at 3 positions into the cup holder)",
        "note": "Identity, material, inner volume and fill limits of the standard container.", "licence": "facts (page numbers cited)"},
    "thinky_container_geometry_assumption": {
        "kind": "assumption", "reference": "outer size, wall and lid of the THINKY 300 ml container (not published by THINKY)",
        "locator": "outer diameter 72 mm (below the 86 mm cup holder of the ARE-310 asset, an engineering estimate there, and within the 74 mm "
                   "robot grasp); wall 1.5 mm, bottom 2 mm; height so that the inner volume is the documented 300 ml; screw lid 74 x 14 mm; mass "
                   "= modelled HDPE / PP volume x density",
        "note": "Only the grasp, the holder fit, the free surface and the empty mass depend on it; the real container may be wider.", "licence": "n/a"},
    "ne1000_manual_syringe_table": {
        "kind": "manufacturer", "reference": "New Era Pump Systems NE-1000 Multi-Phaser user manual, Publication #1200-01 (" + NE_MAN + ")",
        "locator": "12.7 'Syringe Diameters and Rate Limits', PDF p.55: B-D 10 mL inside diameter 14.43 mm, max. rate 500.4 mL/hr, min. 6.876 uL/hr; "
                   "B-D 60 mL 26.59 mm, 1699 mL/hr, 23.35 uL/hr",
        "note": "Inside diameters the pump's diameter setting must match (the volume a pump delivers follows the true bore).",
        "licence": "facts (page number cited)"},
    "bd_luerlok_syringes": {
        "kind": "manufacturer", "reference": "BD (Becton, Dickinson and Company) Luer-Lok tip syringes, REF 302995 (10 mL) and REF 309653 (60 mL), "
                                             "polypropylene barrel, latex-free plunger stopper (BD product catalogue listings, " + ACCESS + ")",
        "locator": "catalogue numbers, nominal capacities 10 mL / 60 mL, Luer-Lok tip",
        "note": "Identity of the syringes the NE-1000 table calls 'B-D 10' and 'B-D 60'.", "licence": "facts"},
    "bd_syringe_geometry_assumption": {
        "kind": "assumption", "reference": "barrel walls, lengths, Luer-Lok collar, flange and plunger of the BD syringes (not taken from a drawing)",
        "locator": "wall 1.0 mm (10 mL) / 1.5 mm (60 mL); graduated length = nominal / bore area + 4 mm dead space; Luer-Lok collar O 9.5 x 9 mm with a "
                   "1.2 mm tip bore; flange 32 x 2 mm (10 mL) / 46 x 3 mm (60 mL); plunger stopper 8 mm; masses = modelled volume x PP / PE density",
        "note": "Only the grasp, the rack fit, the evaporating opening and the empty mass depend on it.", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


# ------------------------------------------------------------------------------------------------ THINKY 300 ml container No.002
def thinky_300ml() -> LabwareAsset:
    od, wall, bottom = 0.072, 0.0015, 0.002
    r_in = od / 2 - wall
    h_body = round(bottom + 300e-6 / (math.pi * r_in * r_in) + 0.003, 4)       # 300 ml inner volume to the rim (+3 mm thread zone)
    s = ScrewCapSpec(slug="thinky_container_300ml_no002", type_id="labware.thinky_container_300ml_no002",
                     name_zh="THINKY 300 mL 标准容器 No.002（HDPE，螺旋盖；ARE-310 用）",
                     name_en="THINKY standard 300 ml container No.002 (HDPE, screw lid) for the ARE-310", family="mixer_container", nominal_ml=300,
                     od_m=od, h_body_m=h_body, h_total_m=round(h_body + 0.012, 4), neck_r_m=0.0352, neck_in_r_m=r_in, thread_zone_m=0.010,
                     collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.0, wall_m=wall, bottom_m=bottom, body_material="hdpe", body_rgba=HDPE_WHITE,
                     cap_od_m=0.074, cap_h_m=0.014, cap_top_m=0.0025, cap_material="pp", cap_rgba=CAP_WHITE, turns=1.0, pitch_m=0.004,
                     thread_name="THINKY container lid (assumed)",
                     sources=("thinky_are310_manual_container", "thinky_container_geometry_assumption", "pp_hdpe_density", "wall_assumption",
                              "closure_turns", "robot_access"),
                     dims_source="thinky_container_geometry_assumption", nominal_source="thinky_are310_manual_container",
                     labware_class="thinky_container", fits=("thinky_container_300ml", "are310_cup_holder"),
                     maker="THINKY", model="Standard container 300 ml (HDPE)", catalogue_no="No.002 (ARE-310 accessory, manual p.22)",
                     storage_note_zh="ARE-310 随机附 3 个；装料 120–250 mL / 50–250 g（总重 ≤ 310 g），称总重后按总重调公转平衡（手册 p.31、p.36-37）",
                     extra_limitations=("外径 72 mm、壁厚、盖尺寸与质量为假设（THINKY 不公开）；高度按文件的 300 mL 内容积算出。",),
                     notes_zh="THINKY ARE-310 的标准 300 mL HDPE 容器（No.002，手册 p.17、p.22）：装料 120–250 mL、50–250 g，含容器总重不超过 310 g；"
                              "只能用指定容器（p.32）。")
    a = build_screwcap(s)
    a.sources = _src(*s.sources)
    a.labware["max_fill_m3"] = 250e-6
    a.labware["max_fill_evidence"] = "documented (manual p.17: max. mixing volume 250 ml / 250 g net, 310 g gross)"
    a.labware["max_gross_kg"] = 0.310
    a.labware["instrument_fit"] = {"instrument.thinky_are310s": {"slot": "cup (cup holder, keyways at 3 positions, manual p.36)",
                                                                  "cup_volume_m3": 3e-4, "adapter_mass_kg": 0.0}}
    return a


# ------------------------------------------------------------------------------------------------ BD Luer-Lok syringes
def _bd_syringe(ml: int, ref: str, bore_d: float, wall: float, flange: tuple, template: str, max_rate_ml_h: float) -> LabwareAsset:
    bore_r = bore_d / 2
    r_out = bore_r + wall
    L = round(ml * 1e-6 / (math.pi * bore_r * bore_r) + 0.004, 4)            # graduated length + dead space
    z0 = 0.011                                                               # the Luer-Lok collar below the barrel (tip down)
    coll_r, coll_h, tip_bore_r = 0.00475, 0.009, 0.0006
    slug = f"bd_luerlok_syringe_{ml}ml_{ref}"
    a = LabwareAsset(slug, f"labware.{slug}", f"BD {ml} mL Luer-Lok 注射器（REF {ref}）",
                     f"BD {ml} mL syringe, Luer-Lok tip (REF {ref})", "consumables", "labware.consumable.syringe", "passive",
                     sources=_src("bd_luerlok_syringes", "ne1000_manual_syringe_table", "bd_syringe_geometry_assumption", "pp_hdpe_density", "robot_access"),
                     description_zh=f"BD {ml} mL Luer-Lok 注射器（REF {ref}，聚丙烯针筒）：NE-1000 注射泵内径表的 B-D {ml}（内径 {bore_d * 1e3:.2f} mm，"
                                    f"最大流量 {max_rate_ml_h:g} mL/h，手册 12.7 PDF p.55）。机器人用移液或倾倒装液（吸入），装到泵上由泵推出。")
    barrel = [Prim("cylinder", [r_out, L], [0, 0, z0 + L / 2])]
    collar = [Prim("cylinder", [coll_r, coll_h], [0, 0, z0 - coll_h / 2])]
    fl = [Prim("box", [flange[0], r_out * 2 * 0.7, flange[1]], [0, 0, z0 + L + flange[1] / 2])]
    m_vis = trimesh.util.concatenate([p.mesh() for p in barrel + collar + fl])
    shell = math.pi * (r_out ** 2 - bore_r ** 2) * L + math.pi * (coll_r ** 2 - tip_bore_r ** 2) * coll_h + flange[0] * r_out * 1.4 * flange[1]
    a.add(Link("body", "针筒", "盛放并推出液体（Luer-Lok 锥头）", f"聚丙烯针筒 Ø{2 * r_out * 1e3:.1f} × {L * 1e3:.0f} mm",
               visual=[(m_vis, BARREL_CLEAR)], collision=barrel + collar + fl, mass_kg=shell * PP, mass_evidence="assumption",
               mass_note_zh="针筒壁、锥头与法兰的塑料体积 × PP 900 kg/m3（几何为假设）", material="pp", geometry_evidence="assumption"))
    rod_h = 0.012
    rod = [Prim("box", [bore_r * 1.3, bore_r * 1.3, rod_h], [0, 0, rod_h / 2]), Prim("cylinder", [bore_r * 1.1, 0.002], [0, 0, rod_h + 0.001])]
    m_rod = trimesh.util.concatenate([p.mesh() for p in rod])
    a.add(Link("plunger", "活塞杆", "推出液体（泵的推块推动活塞法兰）", "聚乙烯活塞杆（十字筋，体积按 35 % 实心计；空针筒时推到底）",
               parent="body", origin_m=[0, 0, z0 + L + flange[1]], visual=[(m_rod, PLUNGER_WHITE)], collision=rod,
               mass_kg=sum(p.mesh().volume for p in rod) * PE * 0.35, mass_evidence="assumption", mass_note_zh="体积 × PE 950 kg/m3 × 35 %",
               material="pe", geometry_evidence="assumption"))
    top = z0 + L + flange[1] + rod_h + 0.002
    z_g = max(top - HAND_ABOVE_TCP_M + 0.001, z0 + L * 0.6)
    fr = top_down_frames(z_g, top, 2 * r_out, yaw_free=True, contact_z=(z_g - 0.008, z_g + 0.008), note_zh="俯抓针筒上部；注射器竖放，锥头朝下")
    fr["tip"] = frame([0.0, 0.0, z0 - coll_h], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="Luer-Lok 锥头出口（接泵的出口管路）")
    nominal = ml * 1e-6
    a.labware = {
        "type_id": a.asset_type_id, "family": "syringe", "labware_class": "pump_syringe",
        "fits": ["syringe", "pump_syringe", "luer_lok"], "maker": "BD", "model": f"BD {ml} mL syringe, Luer-Lok tip", "catalogue_no": f"REF {ref}",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (BD nominal capacity; NE-1000 table 'B-D %d')" % ml,
        "brim_capacity_m3": round(nominal * 1.1, 9), "brim_capacity_evidence": "assumption: graduation runs ~10 % past the nominal mark",
        "inside_diameter_m": bore_d, "inside_diameter_evidence": "documented (NE-1000 user manual 12.7, PDF p.55)",
        "pump_syringe_template": template, "max_rate_m3_s": max_rate_ml_h * 1e-6 / 3600.0,
        "interior": {"shape": "cylinder", "radius_m": bore_r, "floor_m": z0, "height_m": L, "neck_radius_m": tip_bore_r,
                     "note_zh": f"针筒内腔 Ø{bore_d * 1e3:.2f} mm（文件值）；蒸发只经 Luer 锥头 Ø1.2 mm 的孔，活塞端密封"},
        "outer": {"size_m": [flange[0], round(2 * r_out, 4), round(top, 4)], "source_id": "bd_syringe_geometry_assumption"},
        "frames": fr, "empty_mass_kg": round(sum(l.mass_kg for l in a.links), 6), "franka_grasp_ok": bool(2 * r_out <= FRANKA_MAX_GRASP_M),
        "stands_upright": True, "closure": None,
        "storage_note_zh": "单支，放注射泵旁的抽屉（pump_drawer）",
    }
    a.prop("body", "nominal_capacity_m3", nominal, "m3", f"标称 {ml} mL", "documented", ["bd_luerlok_syringes"])
    a.prop("body", "inside_diameter_m", bore_d, "m", "针筒内径（NE-1000 内径表）", "documented", ["ne1000_manual_syringe_table"])
    a.prop("body", "wall_m", wall, "m", "针筒壁厚（假设）", "assumption", ["bd_syringe_geometry_assumption"])
    a.contract_ports = {"luer_lok_tip": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:tip",
                                         "meaning_zh": "Luer-Lok 锥头：吸入液体；装到注射泵上接出口管路",
                                         "connection_constraints": ["NE-1000：泵的内径设定须与针筒内径一致（14.43 / 26.59 mm），否则送出体积按面积比偏差"]}}
    a.limitations_zh = ["身份、REF 号、标称容量按 BD；内径与流量上限按 NE-1000 手册 12.7（PDF p.55）。",
                        "壁厚、长度、锥头、法兰与活塞尺寸及质量为假设；世界里只用两次称量之差与内径。",
                        "活塞位置不单独建模：装液量即针筒中液体（机器人移液 / 倾倒视为吸入）。"]
    return a


def bd_10ml() -> LabwareAsset:
    a = _bd_syringe(10, "302995", 0.01443, 0.0010, (0.032, 0.002), "bd_10ml", 500.4)
    # round E2 fix (duplicate product): form_ware.py built the same BD REF 302995 as labware.bd_luer_lok_syringe_10ml_302995; this is now the
    # one model and that id a catalog alias of it (build_labware.CATALOG_ALIASES), so it carries what the form bridge needs too
    import form_ware as FW

    a.sources.update(FW._src("bd_luerlok_listings", "ignite_manual_consumables"))
    lw = a.labware
    lw["fits"] = list(dict.fromkeys(lw["fits"] + ["luer_lock_syringe", "bd_luer_lok_syringe", "luer_lock_syringe_10ml", "ignite_channel", "rt_advanced_pump"]))
    lw.update({"single_use": True, "material_contact": "polypropylene",
               "instrument_fit": {"instrument.cytiva_nanoassemblrignite": {"with": "R / C / L channel of the rotating block, Luer-Lok onto the cartridge inlets",
                                                                            "note_zh": "BD Luer-Lok 3–30 mL 兼容（操作说明 p.112）"},
                                  "instrument.linari_rtadvanced": {"with": "a syringe pump of a needle group", "note_zh": "注射泵推注纺丝溶液"},
                                  "instrument.newera_ne1000": {"with": "the syringe clamp (pump syringe table 'B-D 10')"}},
               "aliases": ["labware.bd_luer_lok_syringe_10ml_302995"]})
    return a


def bd_60ml() -> LabwareAsset:
    return _bd_syringe(60, "309653", 0.02659, 0.0015, (0.046, 0.003), "bd_60ml", 1699.0)


BUILDERS = {
    "thinky_container_300ml_no002": thinky_300ml,
    "bd_luerlok_syringe_10ml_302995": bd_10ml,
    "bd_luerlok_syringe_60ml_309653": bd_60ml,
}
