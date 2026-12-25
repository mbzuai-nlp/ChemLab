"""Sample syringes for the liquid-sample instruments (2026-10-27).

* labware.antonpaar_syringe_2ml_luer_51974 - Anton Paar "Syringe 2 mL Luer", mat. no. 51974: the syringe of the DMA M density
  meters' accessory kit (159958 holds seven) and the one the manual asks for (a 2 mL syringe for the full accuracy, approx. 1 mL of
  sample, no lubricant).  The chemlab world (chemlab/chemlab/world/bridges_liquid.py) fills it with the robot's pipette (the
  syringe draws up), sets it on the DMA 5002 sample inlet (it injects its whole content into the U-tube) or on the septum of the
  Metrohm 899 titration cell (it injects its liquid into the KF reagent; the 899 manual p.29-31 weighs the syringe before and after
  the injection: back-weighing).

Documented (LOCAL sources): identity, mat. no., nominal 2 mL and the no-lubricant requirement (Anton Paar manual, on this machine:
page numbers only); the two-piece lubricant-free make (polypropylene barrel, polyethylene plunger, no rubber seal, no silicone oil,
graduated beyond 2 mL to 3 mL) is that of the HSW Norm-Ject 2 mL Luer syringe (4020.000V0) the manual's requirement points to -
Anton Paar does not name its supplier, so this is an assumption about the make, stated.  Not published, therefore stated
assumptions: the barrel bore, outer size, length and the Luer tip bore; the mass follows from that geometry and the polymer
densities (only differences of two weighings matter in the world).

Register (lead): add "syringes" to the module list in build_labware.registries().
"""
from __future__ import annotations

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-27"
PP, HDPE = 900.0, 950.0             # resin densities (assumption, as the project's consumables: pp_hdpe_density)
BARREL_CLEAR = (0.93, 0.95, 0.96, 0.55)
PLUNGER_WHITE = (0.97, 0.97, 0.96, 1.0)

LOCAL = {
    "antonpaar_dma_m_manual_syringe": {
        "kind": "manufacturer",
        "reference": "Anton Paar, DMA 4100 M / 4500 M / 5000 M Instruction Manual C76IB003EN-U (references/manuals/antonpaar_dma5002, "
                     "operating_manual__dma_m_series_4100m_4500m_5000m.pdf, not included)",
        "locator": "Table 5-1 p.11: accessory kit DMA M 159958 contains 7 x 'Syringe 2 mL Luer' 51974; Table 5-2 p.12: 'Syringe 2 mL Luer (1 pc.) "
                   "51974', 10 pcs 58802, 1000 pcs 66399, 5 mL Luer 6772; 10.2 p.37: 'we recommend using a 2 mL syringe only', 'approx. 1 mL "
                   "of sample', 'Do not use syringes that contain lubricants', 'Inject the entire sample volume'; p.38: 'Leave the syringe in "
                   "the filling position during the measurement'",
        "note": "Identity, part number, nominal volume and use of the syringe.",
        "licence": "facts (page numbers cited; the manual is not redistributed)"},
    "normject_2ml_4020": {
        "kind": "manufacturer",
        "reference": "HSW Norm-Ject 2 mL Luer slip syringe, OEM 4020.000V0 (PartsSource listing https://www.partssource.com/parts/norm-ject/4020000V0; "
                     "Air-Tite cross-reference and FDA GUDID entries quoted by search, " + ACCESS + "); Norm-Ject brand now B. Braun (NJ-4606027)",
        "locator": "2 mL (3 mL) graduation, polypropylene barrel, HDPE plunger, sterile, Luer slip; Norm-Ject line: no rubber, no silicone oil",
        "note": "The make assumed for the Anton Paar syringe (a two-piece syringe without lubricant, as the DMA manual requires): materials and the "
                "3 mL graduation (the brim capacity).",
        "licence": "facts"},
    "syringe_geometry_assumption": {
        "kind": "assumption",
        "reference": "dimensions of the 2 mL Luer syringe (not published by Anton Paar or HSW)",
        "locator": "barrel bore 8.7 mm (2 mL over 33.6 mm of plunger travel), wall 0.9 mm, barrel 62 mm, finger flange 22 x 2 mm, Luer slip tip "
                   "4.0 mm x 8 mm with a 1.2 mm bore, plunger 26 mm out at 2 mL; mass = volume x PP / HDPE density",
        "note": "Only the outer size (grasp, rack fit), the evaporating opening (the tip bore) and the empty mass depend on it.",
        "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def _link(a, lid, prims, rgba, material, rho, name_zh, func, phys, parent=None, origin=(0, 0, 0)):
    m = trimesh.util.concatenate([p.mesh() for p in prims])
    vol = sum(p.mesh().volume for p in prims)
    return a.add(Link(lid, name_zh, func, phys, parent=parent, origin_m=list(origin), visual=[(m, rgba)], collision=prims,
                      mass_kg=vol * rho, mass_evidence="assumption", mass_note_zh=f"体积 × {material} 密度 {rho:.0f} kg/m3（几何为假设）",
                      material=material, geometry_evidence="assumption"))


def build_antonpaar_syringe_2ml() -> LabwareAsset:
    bore_r, wall = 0.00435, 0.0009
    r_out = bore_r + wall
    L_barrel, z0 = 0.062, 0.010                     # barrel from z0 (tip below, standing tip-down in a rack) to the flange
    tip_r, tip_h, tip_bore_r = 0.0020, 0.008, 0.0006
    a = LabwareAsset("antonpaar_syringe_2ml_luer_51974", "labware.antonpaar_syringe_2ml_luer_51974",
                     "Anton Paar 2 mL Luer 注射器（物料号 51974，DMA M 附件包 159958）",
                     "Anton Paar Syringe 2 mL Luer (mat. no. 51974), lubricant-free two-piece PP/PE", "consumables",
                     "labware.consumable.syringe", "passive",
                     sources=_src("antonpaar_dma_m_manual_syringe", "normject_2ml_4020", "syringe_geometry_assumption", "pp_hdpe_density",
                                  "robot_access"),
                     description_zh="Anton Paar DMA M 密度计附件包（159958）中的 2 mL Luer 注射器（51974）：手册要求用 2 mL 注射器、约 1 mL 样品、"
                                    "不含润滑剂，并把整个样品注入测量池；也用于 Karl Fischer 库仑仪的进样（注射前后称量注射器，差减得样品量）。"
                                    "两件式聚丙烯针筒 + 聚乙烯活塞、无橡胶无硅油（按 HSW Norm-Ject 2 mL 的做法，假设），刻度到 3 mL。")
    barrel = [Prim("cylinder", [r_out, L_barrel], [0, 0, z0 + L_barrel / 2])]
    tip = [Prim("cylinder", [tip_r, tip_h], [0, 0, z0 - tip_h / 2])]
    flange = [Prim("box", [0.022, 0.0105, 0.002], [0, 0, z0 + L_barrel + 0.001])]
    # the barrel as a solid cylinder for collision; its plastic volume for the mass is the wall shell only
    m_barrel = trimesh.util.concatenate([p.mesh() for p in barrel + tip + flange])
    shell_vol = 3.14159265 * (r_out ** 2 - bore_r ** 2) * L_barrel + 3.14159265 * (tip_r ** 2 - tip_bore_r ** 2) * tip_h + 0.022 * 0.0105 * 0.002
    a.add(Link("body", "针筒", "盛放并注射样品（Luer 锥头）", "聚丙烯针筒 Ø10.5 × 62 mm，Luer 锥头", visual=[(m_barrel, BARREL_CLEAR)],
               collision=barrel + tip + flange, mass_kg=shell_vol * PP, mass_evidence="assumption",
               mass_note_zh="壁厚 0.9 mm 的针筒与锥头的塑料体积 × PP 900 kg/m3（几何为假设）", material="pp", geometry_evidence="assumption"))
    rod = [Prim("box", [0.0075, 0.0075, 0.026], [0, 0, 0.013]), Prim("cylinder", [0.008, 0.0015], [0, 0, 0.026 + 0.00075])]
    _link(a, "plunger", rod, PLUNGER_WHITE, "hdpe", HDPE * 0.35, "活塞杆", "推出样品", "聚乙烯活塞杆（十字筋，体积按 35 % 实心计）",
          parent="body", origin=(0, 0, z0 + L_barrel + 0.002))
    top = z0 + L_barrel + 0.002 + 0.026 + 0.0015
    z_g = top - HAND_ABOVE_TCP_M + 0.001             # the hand clears the plunger head; the fingers close on the upper barrel
    fr = top_down_frames(z_g, top, 2 * r_out, yaw_free=True, contact_z=(z_g - 0.008, z_g + 0.008),
                         note_zh="俯抓针筒上部（法兰下方）；注射器竖放在架上，锥头朝下")
    fr["tip"] = frame([0.0, 0.0, z0 - tip_h], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="Luer 锥头出口（连接 DMA 进样适配器 / 穿过 KF 隔垫）")
    nominal, brim = 2e-6, 3e-6
    a.labware = {
        "type_id": a.asset_type_id, "family": "syringe", "labware_class": "luer_syringe_2ml",
        "fits": ["syringe", "luer_syringe_2ml", "dma_luer_inlet", "kf_septum"],
        "maker": "Anton Paar (two-piece PP/PE syringe; make assumed: HSW Norm-Ject 2 mL)", "model": "Syringe 2 mL Luer",
        "catalogue_no": "51974 (pack of 10: 58802)",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (Anton Paar 'Syringe 2 mL Luer', DMA M manual Table 5-2 p.12)",
        "brim_capacity_m3": brim, "brim_capacity_evidence": "assumption: graduated to 3 mL as the HSW Norm-Ject 2 mL ('2 mL (3 mL)')",
        "interior": {"shape": "cylinder", "radius_m": bore_r, "floor_m": z0, "height_m": L_barrel, "neck_radius_m": tip_bore_r,
                     "note_zh": "针筒内腔 Ø8.7 mm；蒸发只经 Luer 锥头 Ø1.2 mm 的孔（neck_radius_m），活塞端密封"},
        "outer": {"size_m": [0.022, 0.0105, round(top, 4)], "source_id": "syringe_geometry_assumption"},
        "frames": fr, "empty_mass_kg": round(sum(l.mass_kg for l in a.links), 6), "franka_grasp_ok": bool(2 * r_out <= FRANKA_MAX_GRASP_M),
        "stands_upright": True, "closure": None, "lubricant_free": True,
        "storage_note_zh": "单支（10 支包 58802）；放耗材柜/玻璃器皿柜，竖放在架上",
    }
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称 2 mL", "documented", ["antonpaar_dma_m_manual_syringe"])
    a.prop("body", "brim_capacity_m3", brim, "m3", "刻度到 3 mL（按 Norm-Ject 2 mL，假设）", "assumption", ["normject_2ml_4020"])
    a.prop("body", "bore_radius_m", bore_r, "m", "针筒内半径（假设）", "assumption", ["syringe_geometry_assumption"])
    a.prop("body", "tip_bore_radius_m", tip_bore_r, "m", "Luer 锥头孔半径（假设）", "assumption", ["syringe_geometry_assumption"])
    a.contract_ports = {"luer_tip": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:tip",
                                     "meaning_zh": "Luer 锥头：吸入样品；插到 DMA 进样适配器或刺穿 KF 隔垫注入",
                                     "connection_constraints": ["DMA：整个样品注入，测量期间注射器留在进样口（手册 p.37-38）",
                                                                "KF：注射前后称量注射器，差值即样品量（899 手册 p.29-31）"]}}
    a.limitations_zh = ["身份、物料号、标称 2 mL 与“不含润滑剂”按 Anton Paar 手册；两件式 PP/PE、无硅油、刻度到 3 mL 按 HSW Norm-Ject 2 mL（制造商为假设）。",
                        "针筒内径、壁厚、长度、锥头孔径为假设（未公开）；质量由几何与树脂密度计算，世界里只用两次称量之差。",
                        "针头未单独建模：KF 进样时视为装了长针头（899 手册 p.31）；DMA 进样直接接 Luer 适配器。"]
    return a


BUILDERS = {
    "antonpaar_syringe_2ml_luer_51974": build_antonpaar_syringe_2ml,
}
