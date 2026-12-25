"""BUCHI SpeedExtractor E-916 collection unit (order no. 053698) as a loose labware item (robot simulation option 1).

One asset: ``buchi_e916_collection_unit_053698`` - the tray that carries six 60 mL collection vials (049535) under the E-916's needles.

Manufacturer facts (local copies under Chemistry-Sim/references/manuals/buchi_speedextractore, never published):
* operation manual 093218 sec. 6.4.1 (printed p.49): 'Fill the collection tray with empty vials and push it to holding fixture.  The tray
  will automatically move upwards as the extraction process starts.  If 60 mL vials are used (P/N 049535) fix the vials with the optional
  retaining plate P/N 11055205'; 'The collection tray must be placed properly on the instrument to start a method.  It is not possible
  to start a run in the absence of the tray.'; sec. 4 (f) 'Up to 6 collection vials are loaded into the collection unit';
* sec. 10 spare parts, 'Accessories related to the standard collection unit': 'o Collection unit for E-916, 1, 053698'; technical data:
  'Collection unit: Stainless steel, POM'.

NOT published by BUCHI: every dimension and the mass.  Assumptions (labelled, source id e916_collection_unit_assumption): the footprint
(332 x 163 mm), the side plates' height (155 mm) and the vial pitch (54 mm, six abreast, on one line 18.5 mm in front of the tray's centre)
are those of the collection rack the existing SpeedExtractor asset draws (Chemistry-Sim chemsim_articulated/buchi_speedextractore,
link collection_rack); a 3 mm floor (the asset's 15 mm floor block cannot carry a 145 mm capped vial under its needles: on the
instrument's base plate a 3 mm floor puts the caps 2 mm under the extract needle tips while the tray is down); a 6 mm POM guide plate
with 30 mm holes (27.5 mm vials) 50 mm over the floor; stainless sheet 1.5 mm; mass from the modelled volumes (7900 / 1410 kg/m3).

The tray is 332 mm wide with six vials abreast - wider than the robot's hand opens - and BUCHI shows no handle: the robot does not carry
it (franka_grasp_ok False).  It stands on a stand in front of the holding fixture; the robot's closed fingers slide it onto the fixture (`robot slide`,
world/bridges_e916_tray.py, D198 option 1); with no handle to hold, a person pulls it out (`person-tray-out`).  Register:
"e916_trays" in build_labware.registries()."""
from __future__ import annotations

import trimesh

from labware_kit import LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

B_DIR = "Chemistry-Sim/references/manuals/buchi_speedextractore"
LOCAL = {
    "e916_om_collection": {
        "kind": "manufacturer",
        "reference": "BUCHI SpeedExtractor E-916 / E-916XL / E-914 Operation Manual 093218 (local copy " + B_DIR +
                     "/operating_manual__speedextractor_e914_e916_om_093218.pdf, never published)",
        "locator": "sec. 6.4.1 (printed p.49): 'Fill the collection tray with empty vials and push it to holding fixture. The tray will "
                   "automatically move upwards as the extraction process starts. If 60 mL vials are used (P/N 049535) fix the vials with "
                   "the optional retaining plate P/N 11055205'; 'The collection tray must be placed properly on the instrument to start a "
                   "method'; sec. 4 (f) 'Up to 6 collection vials are loaded into the collection unit'; sec. 10 'o Collection unit for "
                   "E-916 1 053698'; technical data 'Collection unit Stainless steel, POM'",
        "note": "Identity, order number, material, six positions, handling (filled outside, pushed onto the holding fixture).",
        "licence": "facts (page references)"},
    "e916_collection_unit_assumption": {
        "kind": "assumption",
        "reference": "dimensions and mass of the E-916 collection unit 053698 (not published by BUCHI)",
        "locator": "footprint 332 x 163 mm, side plates 155 mm, six positions at 54 mm pitch on one line 18.5 mm in front of the centre = the "
                   "collection rack of the existing SpeedExtractor asset (link collection_rack); floor 3 mm (vial caps 2 mm under the extract "
                   "needle tips with the tray down on the base plate); POM guide plate 6 mm with 30 mm holes, 50 mm over the floor; stainless "
                   "sheet 1.5 mm; mass from modelled volumes x 7900 (steel) / 1410 (POM) kg/m3; position 1 at the left",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


UNIT = dict(w=0.332, d=0.163, h=0.155, floor=0.003, sheet=0.0015, guide_z=0.050, guide_t=0.006, hole_d=0.030, pitch=0.054, n=6, row_y=-0.0185)
STEEL_RHO, POM_RHO = 7900.0, 1410.0
UNIT_C = (0.72, 0.73, 0.75, 1.0)


def unit_positions() -> dict:
    """{'1': (x, y)} in the tray's frame (origin: centre of the underside; +x right, +y back): position 1 at the left."""
    u = UNIT
    return {str(k + 1): ((k - (u["n"] - 1) / 2) * u["pitch"], u["row_y"]) for k in range(u["n"])}


def build_e916_collection_unit() -> LabwareAsset:
    u = UNIT
    w, d, h, fl, sh, gz, gt, hd = u["w"], u["d"], u["h"], u["floor"], u["sheet"], u["guide_z"], u["guide_t"], u["hole_d"]
    pos = unit_positions()
    floor = trimesh.creation.box([w, d, fl])
    floor.apply_translation([0.0, 0.0, fl / 2])
    sides = []
    for s in (-1, 1):
        b = trimesh.creation.box([sh, d, h - fl])
        b.apply_translation([s * (w / 2 - sh / 2), 0.0, fl + (h - fl) / 2])
        sides.append(b)
    guide = trimesh.creation.box([w - 2 * sh, d, gt])
    guide.apply_translation([0.0, 0.0, fl + gz + gt / 2])
    cutters = []
    for x, y in pos.values():
        c = trimesh.creation.cylinder(radius=hd / 2, height=gt * 3, sections=40)
        c.apply_translation([x, y, fl + gz + gt / 2])
        cutters.append(c)
    try:
        guide_v = guide.difference(trimesh.util.concatenate(cutters))
        gvol = float(guide_v.volume)
        if not (0.0 < gvol < guide.volume):
            raise ValueError("boolean volume")
    except Exception:  # noqa: BLE001 - no boolean backend: the plate as it is, the volume by formula
        guide_v = guide
        gvol = guide.volume - len(pos) * 3.141592653589793 * (hd / 2) ** 2 * gt
    steel_vol = w * d * sh + 2 * d * (h - fl) * sh   # floor and side plates of 1.5 mm stainless sheet (the 3 mm floor: a folded / stiffened sheet)
    mass = steel_vol * STEEL_RHO + gvol * POM_RHO
    # collision: floor, two side plates, the guide plate as strips round the holes (square openings of the hole diameter)
    col = [Prim("box", [w, d, fl], [0.0, 0.0, fl / 2])]
    col += [Prim("box", [sh, d, h - fl], [s * (w / 2 - sh / 2), 0.0, fl + (h - fl) / 2]) for s in (-1, 1)]
    zc = fl + gz + gt / 2
    xs = sorted(v[0] for v in pos.values())
    y0 = u["row_y"]
    ex = [-(w / 2 - sh)] + [x + s * hd / 2 for x in xs for s in (-1, 1)] + [w / 2 - sh]
    for a0, a1 in zip(ex[0::2], ex[1::2]):
        if a1 - a0 > 1e-6:
            col.append(Prim("box", [a1 - a0, hd, gt], [(a0 + a1) / 2, y0, zc]))
    front = (y0 - hd / 2) - (-d / 2)
    back = d / 2 - (y0 + hd / 2)
    col.append(Prim("box", [w - 2 * sh, front, gt], [0.0, -d / 2 + front / 2, zc]))
    col.append(Prim("box", [w - 2 * sh, back, gt], [0.0, d / 2 - back / 2, zc]))
    a = LabwareAsset("buchi_e916_collection_unit_053698", "labware.buchi_e916_collection_unit_053698",
                     "BUCHI SpeedExtractor E-916 收集架（货号 053698，6 位 60 mL 收集瓶）",
                     "BUCHI SpeedExtractor E-916 collection unit 053698, six 60 mL collection vials", "racks", "labware.rack.vial", "passive",
                     sources=_src("e916_om_collection", "e916_collection_unit_assumption", "robot_access"),
                     description_zh="E-916 的收集架（货号 053698，不锈钢 + POM）：在仪器外装入 6 只空的 60 mL 收集瓶，再推到仪器的固定座上；"
                                    "运行开始时托架自动上升，针刺穿隔垫（操作手册 093218 第 6.4.1 节）。厂家未公布尺寸与质量："
                                    "外形、侧板高度与瓶位间距取自现有 SpeedExtractor 资产的收集架，底板 3 mm、导向板与孔径为假设。")
    a.add(Link("body", "收集架", "竖直承放 6 只 60 mL 收集瓶；整架推入、拉出仪器的固定座", "底板 + 两块侧板（不锈钢薄板）+ 带 6 个孔的 POM 导向板",
               visual=[(trimesh.util.concatenate([floor] + sides + [guide_v]), UNIT_C)], collision=col,
               solid_collision=[Prim("box", [w, d, fl], [0.0, 0.0, fl / 2])],
               mass_kg=mass, mass_evidence="assumption",
               mass_note_zh=f"建模体积：不锈钢 1.5 mm 薄板（底板、侧板）+ POM 导向板 {gvol * 1e6:.0f} cm3；质量 {mass:.3f} kg 为假设",
               material="stainless_steel", geometry_evidence="assumption",
               geometry_note_zh="外形 332 × 163 mm、侧板高 155 mm、瓶距 54 mm 取自现有 SpeedExtractor 资产的收集架；底板 3 mm、导向板 6 mm（孔径 30 mm、高 50 mm）为假设"))
    fr = top_down_frames(h / 2, h, w, yaw_free=False, contact_z=(0.0, h), note_zh="收集架宽 332 mm（六瓶并排），大于 Franka 手爪开口 80 mm，厂家未示把手：机器人不搬运")
    fr["grasp"]["franka_ok"] = False
    fr["grasp"]["franka_blocked_reason"] = "332 mm wide (six 60 mL vials abreast) > 80 mm hand opening; no handle shown by BUCHI"
    for n, (x, y) in pos.items():
        fr[f"{n}_seat"] = frame([x, y, fl], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{n} 号位：收集瓶底中心（自左向右第 {n} 位）")
        a.ports.append({"name": n, "part": "body", "kind": "storage", "position_m": [round(x, 5), round(y, 5), fl],
                        "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.008, "radius_m": hd / 2, "moves_with": "body", "headroom_m": None,
                        "fits": ["collection_vial"], "note_zh": "收集瓶底（底板上）中心；1–6 号位自左向右，对应仪器的针 1–6"})
    a.labware = {
        "type_id": a.asset_type_id, "family": "rack", "labware_class": "collection_unit",
        "fits": ["e916_collection_unit", "e916_collection_unit_seat"],
        "maker": "BUCHI", "model": "Collection unit for E-916", "catalogue_no": "053698",
        "nominal_capacity_m3": None, "nominal_capacity_evidence": None, "brim_capacity_m3": None,
        "holds": ["labware.buchi_e916_collection_60ml"], "holds_families": ["collection_vial"], "carried_with_load": True,
        "frames": fr, "empty_mass_kg": round(mass, 6),
        "mass_evidence": "assumption: modelled volumes x 7900 / 1410 kg/m3 (BUCHI publishes no mass)",
        "franka_grasp_ok": False, "grasp_note": "not carried by the robot: 332 mm wide, no handle", "stands_upright": True, "closure": None,
        "instrument_fit": {"instrument.buchi_speedextractore": {"slot": "collection_unit", "note_zh": "在仪器外装好空瓶，再推到固定座上；运行开始时托架自动上升（操作手册 6.4.1）"}}}
    a.prop("body", "order_no", "053698", "1", "货号（操作手册第 10 章备件表）", "documented", ["e916_om_collection"])
    a.prop("body", "positions", u["n"], "1", "6 位（操作手册第 4 章 f）", "documented", ["e916_om_collection"])
    a.prop("body", "size_m", [w, d, h], "m", "外形（取自现有仪器资产的收集架）", "assumption", ["e916_collection_unit_assumption"])
    a.prop("body", "pitch_m", u["pitch"], "m", "瓶距（取自现有仪器资产）", "assumption", ["e916_collection_unit_assumption"])
    a.limitations_zh = ["厂家只给出货号、位数、材料与操作方式；全部尺寸与质量为假设。", "被动器具：机器人不搬运（宽 332 mm 大于手爪开口）；收集瓶从上方放入；机器人用并拢的手指把整盘推上固定座，无把手，拉出由人完成。",
                        "托架在仪器内的升降机构未建模（升起由运行时承担）；可选压板 11055205 未建模。"]
    return a


BUILDERS = {
    "buchi_e916_collection_unit_053698": build_e916_collection_unit,
}
