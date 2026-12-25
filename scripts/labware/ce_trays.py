"""SCIEX PA 800 Plus sample tray A94461 as a loose labware item (robot simulation).

One asset: ``sciex_pa800_sample_tray_a94461`` - the 48-vial sample tray for universal vials of the PA 800 Plus.

Manufacturer facts (local copies under Chemistry-Sim/references/manuals/sciex_pa800, never published; PDF page numbers):
* overview guide RUO-IDV-05-5521-E p.21: 'The sample tray holds either 48 universal vials or a 96-well plate.  The trays are numbered
  from the front to the back, starting with 1, and a letter from left to right, starting with A'; Fig 2-3 (inlet sample tray behind
  the inlet buffer tray); p.22 Fig 2-4 item 3 '48-vial sample tray for universal vials': 6 columns A-F x 8 rows 1-8;
* overview guide p.41 Table 3-1 step 7: 'Prepare the sample and buffer vials, install the vials in the trays, and then put the trays
  in the system'; p.42 steps 4-8: Direct Control > Load 'to move the trays to the front of the sample compartment', vials into the
  trays, 'Install the cartridge and the trays, and then close the sample cover.  The instrument automatically detects the trays and
  moves to the home position';
* maintenance guide RUO-IDV-05-5519 spare parts table: 'A94461 Sample tray, 6 x 8' (A94462 Buffer tray, 6 x 6).

NOT published by SCIEX: every dimension, the material and the mass of the tray.  Assumptions (labelled, source id
pa800_tray_assumption): the footprint, height, hole pitch and hole depth are those of the fixed part ``sample_tray_inlet`` of the
existing PA 800 Plus asset (93.8 x 113.8 x 20 mm, 14 mm pitch, vial seat 4 mm over the underside), turned so that the six columns
A-F run left to right and the eight rows front to back as the manual states (that asset draws it 8 wide x 6 deep); hole diameter
12.6 mm for the 11.5 mm universal vial body of the catalog; solid polypropylene, mass = modelled volume x 900 kg/m3.

The tray is wider than a Franka hand opens (six vials abreast: 93.8 mm > 80 mm) and SCIEX shows no handle on it: the robot does not
carry it (franka_grasp_ok False).  Register: "ce_trays" in build_labware.registries().
"""
from __future__ import annotations

import trimesh

from labware_kit import LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

PA_DIR = "Chemistry-Sim/references/manuals/sciex_pa800"
LOCAL = {
    "pa800_overview_trays": {
        "kind": "manufacturer",
        "reference": "SCIEX PA 800 Plus Pharmaceutical Analysis System Overview Guide RUO-IDV-05-5521-E (local copy " + PA_DIR +
                     "/operating_manual__pa800plus_system_overview_guide.pdf, never published; PDF page numbers)",
        "locator": "p.21 Fig 2-3 and text: 'The sample tray holds either 48 universal vials or a 96-well plate. The trays are numbered from "
                   "the front to the back, starting with 1, and a letter from left to right, starting with A'; p.22 Fig 2-4 item 3 '48-vial "
                   "sample tray for universal vials' (6 columns A-F, 8 rows 1-8); p.41 Table 3-1 step 7 'install the vials in the trays, and "
                   "then put the trays in the system'; p.42 steps 4-8 (Load moves the trays to the front of the sample compartment; 'Install "
                   "the cartridge and the trays, and then close the sample cover'); p.25 (with the sample cover open no tray moves)",
        "note": "Identity, layout, numbering and handling of the sample tray.",
        "licence": "facts (page references)"},
    "pa800_maintenance_trays": {
        "kind": "manufacturer",
        "reference": "SCIEX PA 800 Plus Maintenance Guide RUO-IDV-05-5519 (local copy " + PA_DIR +
                     "/service_manual__pa800plus_maintenance_guide.pdf, never published)",
        "locator": "spare parts table: 'A94461 Sample tray, 6 x 8', 'A94462 Buffer tray, 6 x 6'",
        "note": "Part number.", "licence": "facts"},
    "pa800_tray_assumption": {
        "kind": "assumption",
        "reference": "dimensions, material and mass of the sample tray A94461 (not published by SCIEX)",
        "locator": "footprint 93.8 x 113.8 mm, height 20 mm, hole pitch 14 mm and vial seat 4 mm over the underside = the fixed part "
                   "sample_tray_inlet of the existing asset (Chemistry-Sim assets/expansion_batch04/t3_analytical/sciex_pa800), turned to "
                   "6 columns x 8 rows as the overview guide states; hole diameter 12.6 mm; solid polypropylene 900 kg/m3; front left "
                   "corner as position A1",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


TRAY = dict(w=0.0938, d=0.1138, h=0.020, pitch=0.014, hole_d=0.0126, floor=0.004, cols="ABCDEF", rows=8)
PP_RHO = 900.0
TRAY_C = (0.13, 0.13, 0.14, 1.0)


def tray_positions() -> dict:
    """{'A1': (x, y)} in the tray's frame (origin: centre of the underside; +x right, +y back): A1 front left, F8 back right."""
    t = TRAY
    return {f"{c}{r}": ((ci - (len(t["cols"]) - 1) / 2) * t["pitch"], (r - (t["rows"] + 1) / 2) * t["pitch"])
            for ci, c in enumerate(t["cols"]) for r in range(1, t["rows"] + 1)}


def build_pa800_sample_tray() -> LabwareAsset:
    t = TRAY
    w, d, h, fl, hd = t["w"], t["d"], t["h"], t["floor"], t["hole_d"]
    pos = tray_positions()
    block = trimesh.creation.box([w, d, h])
    block.apply_translation([0.0, 0.0, h / 2])
    cutters = []
    for x, y in pos.values():
        c = trimesh.creation.cylinder(radius=hd / 2, height=h, sections=32)
        c.apply_translation([x, y, fl + h / 2])
        cutters.append(c)
    try:
        body_v = block.difference(trimesh.util.concatenate(cutters))
        vol = float(body_v.volume)
        if not (0.0 < vol < block.volume):
            raise ValueError("boolean volume")
    except Exception:  # noqa: BLE001 - no boolean backend: the block as it is, the volume by formula
        body_v = block
        vol = block.volume - len(pos) * 3.141592653589793 * (hd / 2) ** 2 * (h - fl)
    # collision: the floor and the webs between the holes (square openings of the hole diameter), as racks.py / flash_ware.py
    col = [Prim("box", [w, d, fl], [0.0, 0.0, fl / 2])]
    xs = sorted({round(v[0], 6) for v in pos.values()})
    ys = sorted({round(v[1], 6) for v in pos.values()})
    zc, hz = (fl + h) / 2, h - fl
    ex = [-w / 2] + [x + s * hd / 2 for x in xs for s in (-1, 1)] + [w / 2]
    ey = [-d / 2] + [y + s * hd / 2 for y in ys for s in (-1, 1)] + [d / 2]
    for x0, x1 in zip(ex[0::2], ex[1::2]):
        if x1 - x0 > 1e-6:
            col.append(Prim("box", [x1 - x0, d, hz], [(x0 + x1) / 2, 0.0, zc]))
    for y0, y1 in zip(ey[0::2], ey[1::2]):
        if y1 - y0 > 1e-6:
            col.append(Prim("box", [w, y1 - y0, hz], [0.0, (y0 + y1) / 2, zc]))
    mass = vol * PP_RHO
    a = LabwareAsset("sciex_pa800_sample_tray_a94461", "labware.sciex_pa800_sample_tray_a94461",
                     "SCIEX PA 800 Plus 样品盘（A94461，6 × 8，48 位通用样品瓶）",
                     "SCIEX PA 800 Plus sample tray A94461, 6 x 8, for 48 universal vials", "racks", "labware.rack.vial", "passive",
                     sources=_src("pa800_overview_trays", "pa800_maintenance_trays", "pa800_tray_assumption", "robot_access"),
                     description_zh="PA 800 Plus 的 48 位样品盘（货号 A94461）：6 列 A–F（自左向右）× 8 排 1–8（自前向后），放通用样品瓶 A62251。"
                                    "样品盘是可取出的部件：样品瓶装进盘里，再把盘装回仪器（概览指南 PDF p.41、p.42）。厂家未公布尺寸、材料与质量："
                                    "外形、孔距与孔底高度取自现有 PA 800 Plus 资产的固定样品盘并改正为 6 × 8，其余为假设。")
    a.add(Link("body", "样品盘", "竖直承放 48 只通用样品瓶；整盘装入、取出仪器样品仓", "实心塑料块，48 个盲孔（6 × 8，孔距 14 mm，孔底高 4 mm）",
               visual=[(body_v, TRAY_C)], collision=col, solid_collision=[Prim("box", [w, d, h], [0.0, 0.0, h / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模体积 {vol * 1e6:.0f} cm3 × 900 kg/m3（聚丙烯；材料与质量均为假设）",
               material="pp", geometry_evidence="assumption",
               geometry_note_zh="6 × 8、编号方向按厂家概览指南；外形 93.8 × 113.8 × 20 mm、孔距 14 mm、孔底高 4 mm 取自现有仪器资产的固定样品盘；孔径 12.6 mm 为假设"))
    fr = top_down_frames(h / 2, h, w, yaw_free=False, contact_z=(0.0, h), note_zh="样品盘宽 93.8 mm（六瓶并排），大于 Franka 手爪开口 80 mm：机器人不搬运")
    fr["grasp"]["franka_ok"] = False
    fr["grasp"]["franka_blocked_reason"] = "93.8 mm wide (six universal vials abreast) > 80 mm hand opening; no handle shown by SCIEX"
    for n, (x, y) in pos.items():
        fr[f"{n}_seat"] = frame([x, y, fl], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{n} 位：样品瓶底中心（{n[0]} 列，自前向后第 {n[1]} 排）")
        a.ports.append({"name": n, "part": "body", "kind": "storage", "position_m": [round(x, 5), round(y, 5), fl],
                        "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.006, "radius_m": hd / 2, "moves_with": "body", "headroom_m": None,
                        "fits": ["ce_universal_vial"], "column": n[0], "row": int(n[1]),
                        "note_zh": "样品瓶底（孔底）中心；列 A–F 自左向右，排 1–8 自前向后（概览指南 PDF p.21）"})
    a.labware = {
        "type_id": a.asset_type_id, "family": "rack", "labware_class": "vial_tray",
        "fits": ["ce_sample_tray", "pa800_sample_tray_seat"],
        "maker": "SCIEX", "model": "Sample tray, 6 x 8 (PA 800 Plus)", "catalogue_no": "A94461",
        "nominal_capacity_m3": None, "nominal_capacity_evidence": None, "brim_capacity_m3": None,
        "holds": ["labware.sciex_universal_vial_2ml"], "holds_families": ["vial"], "carried_with_load": True,
        "frames": fr, "empty_mass_kg": round(mass, 6),
        "mass_evidence": "assumption: modelled volume x 900 kg/m3 (SCIEX publishes no mass or material)",
        "franka_grasp_ok": False, "grasp_note": "not carried by the robot: 93.8 mm wide, no handle", "stands_upright": True, "closure": None,
        "instrument_fit": {"instrument.sciex_pa800": {"slot": "sample_tray", "note_zh": "样品瓶装进盘里，再把盘装回样品仓；关上样品盖后仪器自动识别样品盘并回到初始位置（概览指南 PDF p.42）"}}}
    a.prop("body", "order_no", "A94461", "1", "货号（维护指南备件表）", "documented", ["pa800_maintenance_trays"])
    a.prop("body", "positions", [len(t["cols"]), t["rows"]], "1", "6 列 × 8 排（概览指南 PDF p.21、p.22）", "documented", ["pa800_overview_trays"])
    a.prop("body", "size_m", [w, d, h], "m", "外形（取自现有仪器资产，改正为 6 × 8）", "assumption", ["pa800_tray_assumption"])
    a.prop("body", "hole_pitch_m", t["pitch"], "m", "孔距（取自现有仪器资产）", "assumption", ["pa800_tray_assumption"])
    a.limitations_zh = ["厂家只给出货号、位数与编号方向；全部尺寸、材料、质量为假设。", "被动器具：机器人不搬运（宽 93.8 mm 大于手爪开口）；样品瓶从上方放入盘孔。",
                        "盘在仪器内随托架移动的机构未建模。"]
    return a


BUILDERS = {
    "sciex_pa800_sample_tray_a94461": build_pa800_sample_tray,
}
