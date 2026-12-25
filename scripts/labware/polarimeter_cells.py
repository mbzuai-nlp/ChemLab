"""Polarimeter sample cell (2026-10-27).

* labware.jasco_cylindrical_glass_cell_10x100 - JASCO cylindrical glass cell, 10 mm inner diameter x 100 mm path, part no.
  1103-4206: the standard cell supplied with the JASCO P-2000 / P-4000 polarimeters (P-2000 hardware manual, consumables list
  p.26; P-2000 iRM operation manual 10.3.1 p.85, Table 10.2 'Cylindrical glass cell phi10 100, 50, 10 mm' and 'The cylindrical
  glass cell 10mm 100mm is supplied for the standard cell').  It lies in the trough of the cell holder with its optical windows at
  both ends; the sample goes in through the filling neck in the middle of the tube, which a PTFE stopper closes.  The chemlab world
  (chemlab/chemlab/world/bridges_liquid.py, P4200Bridge) registers what the robot filled into it with the P-4200 runtime (path
  0.1 m, the runtime's only cell) when it is set into the holder.

Documented (manuals on this machine, page numbers only): identity, part number, 10 mm ID, 100 mm path, glass body with optical
windows (Figure 5.7 p.34), no air bubbles in the optical path (p.36, said of the SUS demountable cell; the same applies to any
cell).  Not published, therefore stated assumptions: the outer tube and window diameters, the filling neck and its stopper, the
wall thickness - so the mass, and the outer size the robot grasps.

Register (lead): add "polarimeter_cells" to the module list in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

GLASS = 2230.0                        # borosilicate glass 3.3 density (assumption, as the project's glassware)
PTFE = 2200.0
GLASS_CLEAR = (0.86, 0.92, 0.95, 0.35)
PTFE_WHITE = (0.96, 0.96, 0.95, 1.0)

LOCAL = {
    "jasco_p2000_hw_cells": {
        "kind": "manufacturer",
        "reference": "JASCO P-2000 Hardware / Function Manual (references/manuals/jasco_p4200, operating_manual__p2000_hardware_function_manual.pdf, "
                     ", not included)",
        "locator": "consumables list p.26: '1103-4206 Cylindrical glass cell 10 (inner diameter) x 100 mm (other types of cells are available)'; "
                   "5.7 p.34 Figure 5.7: cylindrical glass cell with optical windows at both ends, 'made of glass ... ensure that the optical window "
                   "is not in contact with the table'; p.36: 'Ensure that there are no air bubbles in the optical path'",
        "note": "Identity, part number, inner diameter, path length, glass body and handling of the cell.",
        "licence": "facts (page numbers cited; the manual is not redistributed)"},
    "jasco_p2000_irm_cells": {
        "kind": "manufacturer",
        "reference": "JASCO P-2000 iRM Operation Manual (references/manuals/jasco_p4200, operating_manual__p2000_irm_operation_manual.pdf)",
        "locator": "10.3.1 p.85: cylindrical cells of 3.5 mm and 10 mm ID; 10 mm ID cell with the sample compartment aperture at 8 mm; "
                   "Table 10.2 'Cylindrical glass cell phi10 100, 50, 10 mm (3 kinds)'; 'The cylindrical glass cell 10mm 100mm is supplied for "
                   "the standard cell'; 'Use a quartz cell for measurement in the UV region'",
        "note": "That this cell is the polarimeter's standard (supplied) cell.",
        "licence": "facts"},
    "polarimeter_cell_geometry_assumption": {
        "kind": "assumption",
        "reference": "outer dimensions of the JASCO 1103-4206 cell (not published)",
        "locator": "tube wall 1.5 mm (outer diameter 13 mm), window discs 18 mm x 2 mm at both ends, filling neck in the middle 8 mm outer / "
                   "5 mm inner diameter and 12 mm high, PTFE stopper 7 mm x 14 mm; mass = glass / PTFE volume x density",
        "note": "Only the grasp, the holder fit, the filling opening and the empty mass depend on it.",
        "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def build_jasco_cell_10x100() -> LabwareAsset:
    r_in, wall, L = 0.005, 0.0015, 0.100           # inner radius, wall, path (window to window)
    r_out = r_in + wall
    win_r, win_t = 0.009, 0.002
    neck_ro, neck_ri, neck_h = 0.004, 0.0025, 0.012
    zc = win_r                                       # tube axis height: the cell lies on its window discs
    a = LabwareAsset("jasco_cylindrical_glass_cell_10x100", "labware.jasco_cylindrical_glass_cell_10x100",
                     "JASCO 圆柱形玻璃旋光池（内径 10 mm × 100 mm，部件号 1103-4206）",
                     "JASCO cylindrical glass cell, 10 mm ID x 100 mm path (1103-4206), with filling neck and PTFE stopper",
                     "consumables", "labware.consumable.polarimeter_cell", "passive",
                     sources=_src("jasco_p2000_hw_cells", "jasco_p2000_irm_cells", "polarimeter_cell_geometry_assumption", "robot_access"),
                     description_zh="JASCO P-2000/P-4000 旋光仪随机附带的标准样品池：圆柱形玻璃池，内径 10 mm、光程 100 mm（部件号 1103-4206）。"
                                    "两端为光学窗，平放在样品室的池槽中；样品从中部的灌注颈加入（PTFE 塞），光路中不得有气泡。")
    tube = Prim("cylinder", [r_out, L], [0, 0, zc], [0, math.pi / 2, 0])
    wins = [Prim("cylinder", [win_r, win_t], [s * (L / 2 + win_t / 2), 0, zc], [0, math.pi / 2, 0]) for s in (-1, 1)]
    neck = Prim("cylinder", [neck_ro, neck_h], [0, 0, zc + r_out + neck_h / 2 - 0.001])
    m = trimesh.util.concatenate([p.mesh() for p in [tube] + wins + [neck]])
    glass_vol = math.pi * (r_out ** 2 - r_in ** 2) * L + 2 * math.pi * win_r ** 2 * win_t + math.pi * (neck_ro ** 2 - neck_ri ** 2) * neck_h
    a.add(Link("body", "池体", "盛放样品；光沿管轴（±X）穿过两端光学窗", "玻璃圆管 内径 10 mm × 100 mm，两端光学窗，中部灌注颈",
               visual=[(m, GLASS_CLEAR)], collision=[tube] + wins + [neck], mass_kg=glass_vol * GLASS, mass_evidence="assumption",
               mass_note_zh="玻璃体积（壁厚 1.5 mm 管 + 两片窗 + 灌注颈，几何为假设）× 2230 kg/m3", material="borosilicate_3_3",
               geometry_evidence="documented"))
    top_neck = zc + r_out + neck_h - 0.001
    stopper = [Prim("cylinder", [0.0035, 0.014], [0, 0, -0.004])]
    sm = trimesh.util.concatenate([p.mesh() for p in stopper])
    a.add(Link("stopper", "PTFE 塞", "封住灌注颈（防挥发、防溅）", "PTFE 塞 Ø7 × 14 mm", parent="body", origin_m=[0, 0, top_neck],
               joint={"type": "prismatic", "axis": [0, 0, 1], "limits": [0.0, 0.02], "evidence": "assumption",
                      "source_ids": ["polarimeter_cell_geometry_assumption"], "note_zh": "塞子提起即取下"},
               visual=[(sm, PTFE_WHITE)], collision=stopper, mass_kg=sum(p.mesh().volume for p in stopper) * PTFE, mass_evidence="assumption",
               mass_note_zh="体积 × PTFE 2200 kg/m3", material="ptfe", geometry_evidence="assumption", detachable=True))
    top = top_neck + 0.010
    z_g = top - HAND_ABOVE_TCP_M + 0.001
    if z_g > zc + r_out:
        z_g = zc + r_out - 0.002
    fr = top_down_frames(zc, top, 2 * r_out, yaw_free=False, contact_z=(zc - r_out, zc + r_out),
                         note_zh="俯抓池管中段两侧（避开两端光学窗）：手指沿 Y 合拢")
    fr["optical_axis"] = frame([0, 0, zc], "base_link", rot=[0, 0.70710678, 0, 0.70710678], note_zh="光路沿 +X（管轴），光程 100 mm")
    fr["fill_port"] = frame([0, 0, top_neck], "base_link", rot=[1.0, 0.0, 0.0, 0.0], note_zh="灌注颈口（取下 PTFE 塞后加样）")
    vol = math.pi * r_in ** 2 * L
    a.labware = {
        "type_id": a.asset_type_id, "family": "polarimeter_cell", "labware_class": "polarimeter_cell_100mm",
        "fits": ["polarimeter_cell_100mm", "p4200_cell_holder"],
        "maker": "JASCO", "model": "Cylindrical glass cell, 10 mm ID x 100 mm", "catalogue_no": "1103-4206",
        "nominal_capacity_m3": round(vol, 10), "nominal_capacity_evidence": "derived: pi x (5 mm)^2 x 100 mm (documented ID and path)",
        "brim_capacity_m3": round(vol + math.pi * neck_ri ** 2 * neck_h, 10),
        "brim_capacity_evidence": "assumption: the tube plus the filling neck",
        "light_path_m": L, "inner_diameter_m": 2 * r_in,
        "interior": {"shape": "cylinder_horizontal", "radius_m": r_in, "floor_m": zc - r_in, "height_m": top_neck, "neck_radius_m": neck_ri,
                     "note_zh": "水平圆管内腔 Ø10 × 100 mm；灌注颈 Ø5 mm（neck_radius_m：蒸发经颈口）；装满后光路无气泡"},
        "outer": {"size_m": [L + 2 * win_t, 2 * win_r, round(top, 4)], "source_id": "polarimeter_cell_geometry_assumption"},
        "frames": fr, "empty_mass_kg": None, "franka_grasp_ok": True, "stands_upright": True,
        "closure": {"type": "stopper", "link": "stopper", "joint": "stopper_joint", "axis": [0, 0, 1], "clear_lift_m": 0.016,
                    "rule_zh": "抓塞提起 ≥ clear_lift_m 即取下；放回对准后压下"},
        "storage_note_zh": "随仪器附带的标准池（1 个）；平放，光学窗不要接触台面（手册 p.34）",
    }
    a.labware["empty_mass_kg"] = round(sum(l.mass_kg for l in a.links), 6)
    a.prop("body", "inner_diameter_m", 2 * r_in, "m", "内径 10 mm", "documented", ["jasco_p2000_hw_cells"])
    a.prop("body", "light_path_m", L, "m", "光程 100 mm", "documented", ["jasco_p2000_hw_cells", "jasco_p2000_irm_cells"])
    a.prop("body", "nominal_capacity_m3", round(vol, 10), "m3", "管内容积 7.85 mL（由内径与光程计算）", "documented", ["jasco_p2000_hw_cells"])
    a.contract_ports = {"fill_port": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:fill_port",
                                      "meaning_zh": "灌注颈：取下 PTFE 塞后用移液器加样，装满（光路无气泡）",
                                      "connection_constraints": ["装满后放入 P-4200 样品室的池槽（光路沿管轴）"]}}
    a.limitations_zh = ["身份、部件号、内径 10 mm、光程 100 mm、玻璃池体与光学窗按 JASCO P-2000 手册；外径、窗片尺寸、灌注颈与 PTFE 塞为假设，质量由此计算。",
                        "世界模型：池中液体少于管内容积（7.85 mL）时光路中有气泡（手册 p.36），桥接拒绝放入样品室。"]
    return a


BUILDERS = {
    "jasco_cylindrical_glass_cell_10x100": build_jasco_cell_10x100,
}
