"""The default lab's glassware cabinet (world place ``glassware_cabinet``, positions G01..G100: the day's clean glassware).

Real product: Dominique Dutscher SAS, ClearLine "High cabinet with glass doors", part number 371182 (datasheet
https://pdf.dutscher.com/doc/371182/371182_FTen.pdf, accessed 2026-10-26): 1200 x 580 x 1910 mm, 19 mm melamine-faced chipboard,
two framed glass doors on 270 deg hinges, a vertical partition, 4 adjustable shelves (5 compartments) per section on a 32 mm hole
grid, steel handles, height-adjustable plinth, light grey (similar to RAL 7035), 148 kg net, 30 kg per shelf, "suitable for storage
of tools, accessories and labware".  The same cabinet is sold in the UK as SLS9083 (Scientific Laboratory Supplies, "Clearline Tall
Cabinet 2 Glass Doors W x D 1200X580MM H:1910MM").

What the datasheet does not give is an assumption with its reason (source ``glassware_cabinet_assumption``): plinth height, door
leaf build-up and mass, shelf heights on the 32 mm grid, the 5 x 2 position grid per compartment, handle height / length.
Round-bottom flasks are kept in witeg cork rings (labware.witeg_cork_ring_80mm) on these positions (Matterix storage lab); the
cabinet itself only gives flat positions.

Registration (lead): add "glassware_cabinet" to build_labware.registries() and PLACE_MAP below to the catalog's places.
Build alone: ``python scripts/labware/glassware_cabinet.py`` (export + contract + verify of this asset only; catalog.json untouched).
"""
from __future__ import annotations

import math

import trimesh

from appearance import RAL, SOURCES as APPEARANCE_SOURCES
from furniture import _storage, box, door_link, prims_mesh
from labware_kit import LabwareAsset, Link, Prim, frame, hex_rgba

SLUG = "dutscher_clearline_371182"
TYPE_ID = f"furniture.{SLUG}"
PLACE_ID = "glassware_cabinet"
CHIPBOARD = 650.0          # kg/m3, melamine-faced chipboard (typical P2 board 600-700 kg/m3; only used to split the documented 148 kg)

SOURCES = {
    "dutscher_371182": {
        "kind": "manufacturer",
        "reference": "Dominique Dutscher SAS, ClearLine datasheet part number 371182 'High cabinet with glass doors' (https://pdf.dutscher.com/doc/371182/371182_FTen.pdf)",
        "locator": "datasheet p.1: dimensions length 1200 mm, depth 580 mm, height 1910 mm; 19 mm melamine faced chipboard with ABS edges; 2 framed glass "
                   "doors with hinges that open at 270 deg; vertical partition; 4 adjustable shelves (5 compartments) every 32 mm in each section; steel "
                   "handles; height adjustable plinth; must be attached to the wall; colour light grey (similar to RAL 7035); net weight 148 kg; max load "
                   "on one shelf 30 kg; suitable for storage of tools, accessories and labware; not for acids/alkali or flammable substances",
        "note": "Dimensions, construction, door hinge range, shelf grid, colour, mass and shelf load. Accessed 2026-10-26 (sibling sheets 371176-371181: "
                "same construction, 1-door / 900 mm / 370 mm deep versions).",
        "licence": "facts"},
    "dutscher_371182_picture": {
        "kind": "manufacturer",
        "reference": "Sample picture on the Dutscher datasheet 371182 (https://pdf.dutscher.com/doc/371182/371182_FTen.pdf)",
        "locator": "p.1 'Sample picture': dark plinth about 1/20 of the height; full-height framed glass doors; vertical bar handles near the meeting edge at "
                   "about mid height; 4 shelves per section",
        "note": "Read from the picture (photo estimate): plinth colour and height, handle place.",
        "licence": "facts"},
    "sls9083": {
        "kind": "manufacturer",
        "reference": "Scientific Laboratory Supplies listing SLS9083 'Clearline Tall Cabinet 2 Glass Doors W x D 1200X580MM H:1910MM' "
                     "(https://www.scientificlabs.com/en/product/cabinets/SLS9083)",
        "locator": "title: 2 glass doors, W x D 1200 x 580 mm, H 1910 mm",
        "note": "Same ClearLine cabinet at a UK distributor (read from the search-engine listing on 2026-10-26; the page itself did not load).",
        "licence": "facts"},
    "glassware_cabinet_assumption": {
        "kind": "assumption",
        "reference": "values the Dutscher datasheet 371182 does not give",
        "locator": "engineering value",
        "note": "Plinth 100 mm high (adjustable, not listed; ~90 mm in the sample picture), set back 30 mm. The 580 mm depth includes the doors (overlay doors). "
                "Door leaf 22 mm: 45 mm aluminium frame + 4 mm glass, 11.6 kg (glass 2500 kg/m3 + frame 0.6 kg/m). All panels, shelves and the back 19 mm "
                "board (the datasheet: 'made of 19 mm' board). Shelves on the 32 mm grid at 352 / 704 / 1056 / 1408 mm above the bottom board: "
                "compartments 352 / 333 / 333 / 333 / 345 mm clear. Positions: 5 across x 2 deep per compartment (pitch 114 x 270 mm) = 10 per "
                "compartment, 100 in all, named G01-G100 like the world's glassware_cabinet (left section bottom to top G01-G50, right section "
                "G51-G100; front row left to right, then back row). Handle bar 160 mm long, centre 1.00 m above the floor, 50 mm from the meeting "
                "edge. Carcass mass = 148 kg - 2 doors.",
        "licence": "n/a"},
}

# inventory place id -> furniture (the lead merges this into furniture.PLACE_MAP / the catalog's places)
PLACE_MAP = {PLACE_ID: {"furniture": TYPE_ID, "positions": "G01..G100", "slot_prefix": "", "reach": "room"}}

W, D, H = 1.200, 0.580, 1.910            # datasheet
T = 0.019                                # board thickness (datasheet)
PLINTH_H, PLINTH_SETBACK = 0.100, 0.030  # assumption
DOOR_T, DOOR_GAP = 0.022, 0.002          # assumption
FRAME_W, GLASS_T = 0.045, 0.004          # assumption
SHELF_BOTTOMS = (0.352, 0.704, 1.056, 1.408)   # above the bottom board top, on the 32 mm grid (11, 22, 33, 44 holes)
NX, NY = 5, 2


def _door_mass(width: float, height: float) -> float:
    glass = (width - 2 * FRAME_W) * (height - 2 * FRAME_W) * GLASS_T * 2500.0
    frame_ = 2 * (width + height) * 0.6
    return round(glass + frame_, 3)


def build_glassware_cabinet() -> LabwareAsset:
    src = dict(SOURCES)
    src["ral_srgb"] = APPEARANCE_SOURCES["ral_srgb"]
    a = LabwareAsset(SLUG, TYPE_ID, "Dutscher ClearLine 玻璃门高柜 371182（玻璃器皿柜，2 门 × 5 格 × 10 位 = 100 位）",
                     "Dutscher ClearLine high cabinet with glass doors, part number 371182 (glassware cabinet, 100 positions)", "furniture",
                     "furniture.storage.glassware_cabinet", "passive",
                     description_zh="默认实验室的玻璃器皿柜（世界的 glassware_cabinet，位置 G01–G100，放当天的干净玻璃器皿）。实物：Dutscher ClearLine 371182 玻璃门高柜，"
                                    "1200×580×1910 mm，19 mm 三聚氰胺饰面刨花板，两扇带框玻璃门（铰链可开 270°），中间竖隔板，每侧 4 块可调隔板（5 格，孔距 32 mm），"
                                    "钢拉手，可调踢脚，浅灰（近 RAL 7035），净重 148 kg，每块隔板最大载重 30 kg，适合存放工具、附件和实验器皿。"
                                    "每格 5×2 = 10 个位置；圆底烧瓶放在 witeg 软木圈里。", sources=src)
    grey = hex_rgba(RAL["RAL 7035"])
    dark = hex_rgba(RAL["RAL 7016"])
    steel = (0.72, 0.73, 0.75, 1.0)
    yf = -D / 2                       # door front face
    yc0 = yf + DOOR_T                 # carcass front (door back face)
    yb = D / 2                        # back face
    yi1 = yb - T                      # back board inner face
    z_bot = PLINTH_H                  # bottom board underside
    z_in0 = PLINTH_H + T              # bottom board top = compartment 1 floor
    z_in1 = H - T                     # top board underside
    sec_w = (W - 3 * T) / 2           # inner width of one section
    cd = yb - yc0                     # carcass depth
    panels = [
        box(0, (yc0 + yb) / 2, z_bot + T / 2, W - 2 * T, cd, T),                      # bottom board (between the sides)
        box(0, (yc0 + yb) / 2, H - T / 2, W, cd, T),                                  # top board
        box(0, yb - T / 2, (z_in0 + z_in1) / 2, W - 2 * T, T, z_in1 - z_in0),         # back board
        box(0, (yc0 + yi1) / 2, (z_in0 + z_in1) / 2, T, yi1 - yc0, z_in1 - z_in0),    # vertical partition
    ]
    for sx in (-1, 1):
        panels.append(box(sx * (W / 2 - T / 2), (yc0 + yb) / 2, (z_bot + H - T) / 2, T, cd, H - T - z_bot))   # side boards (plinth to top board)
    plinth = [box(0, (yc0 + PLINTH_SETBACK + yb) / 2, PLINTH_H / 2, W - 0.004, yb - yc0 - PLINTH_SETBACK, PLINTH_H)]
    shelves = []
    for s in SHELF_BOTTOMS:
        for sx in (-1, 1):
            shelves.append(box(sx * (T / 2 + sec_w / 2), (yc0 + yi1) / 2 + 0.002, z_in0 + s + T / 2, sec_w - 0.003, yi1 - yc0 - 0.010, T))
    body = panels + shelves
    vol = sum(p.mesh().volume for p in panels + shelves + plinth)
    door_w, door_h = W / 2 - DOOR_GAP / 2, H - PLINTH_H - DOOR_GAP
    m_door = _door_mass(door_w, door_h)
    m_body = round(148.0 - 2 * m_door, 3)
    a.add(Link("carcass", "柜体（侧板、顶底板、背板、竖隔板、8 块隔板、踢脚）", "存放干净的玻璃器皿；固定在墙上", "19 mm 三聚氰胺饰面刨花板柜体与隔板（可调踢脚）",
               visual=[(prims_mesh(panels), grey, {"ral": "RAL 7035", "source_id": "dutscher_371182", "roughness": 0.55}),
                       (prims_mesh(shelves), grey, {"name": "shelves", "ral": "RAL 7035", "source_id": "dutscher_371182", "roughness": 0.55}),
                       (prims_mesh(plinth), dark, {"name": "plinth", "ral": "RAL 7016", "source_id": "dutscher_371182_picture", "roughness": 0.6,
                                                   "note_zh": "踢脚颜色按数据表样图（深灰，照片估计）"})],
               collision=body + plinth, mass_kg=m_body, mass_evidence="documented",
               mass_note_zh=f"数据表净重 148 kg 减两扇门 {2 * m_door:.1f} kg（门重为假设）；按板件体积 × {CHIPBOARD:.0f} kg/m3 约 {vol * CHIPBOARD:.0f} kg，量级一致",
               material="melamine-faced chipboard", geometry_evidence="documented",
               geometry_note_zh="外形、板厚、隔板数与孔距按数据表；踢脚高、隔板具体高度为假设（32 mm 孔距上取等分）"))
    a.properties["_mass_sources"] = {"carcass": ["dutscher_371182"]}
    note = f"带框玻璃门：45 mm 铝框 + 4 mm 玻璃，{door_w * 1000:.0f}×{door_h * 1000:.0f} mm，约 {m_door:.1f} kg（假设）"
    for name, name_zh, hx, side in (("door_left", "左玻璃门", -W / 2, "left"), ("door_right", "右玻璃门", W / 2, "right")):
        door_link(a, name, name_zh, hinge_x=hx, hinge_y=yc0, z0=PLINTH_H + DOOR_GAP / 2, width=door_w, height=door_h, thick=DOOR_T, hinge_side=side,
                  open_rad=math.radians(270.0), mass=m_door, mass_note=note, rgba=grey, handle_z=1.00, handle_inset=0.050,
                  limit_evidence="documented", limit_source=["dutscher_371182"], handle_len=0.16, handle_offset=0.035)
        # visual: aluminium frame + glass pane + steel handle (collision stays the full leaf + handle from door_link)
        lk = a.link(name)
        sgn = 1.0 if side == "left" else -1.0
        fr = [box(sgn * door_w / 2, -DOOR_T / 2, FRAME_W / 2, door_w, DOOR_T, FRAME_W),
              box(sgn * door_w / 2, -DOOR_T / 2, door_h - FRAME_W / 2, door_w, DOOR_T, FRAME_W),
              box(sgn * FRAME_W / 2, -DOOR_T / 2, door_h / 2, FRAME_W, DOOR_T, door_h - 2 * FRAME_W),
              box(sgn * (door_w - FRAME_W / 2), -DOOR_T / 2, door_h / 2, FRAME_W, DOOR_T, door_h - 2 * FRAME_W)]
        pane = trimesh.creation.box(extents=[door_w - 2 * FRAME_W, GLASS_T, door_h - 2 * FRAME_W])
        pane.apply_translation([sgn * door_w / 2, -DOOR_T / 2, door_h / 2])
        handle = lk.visual[1][0]
        lk.visual = [(prims_mesh(fr), grey, {"ral": "RAL 7035", "source_id": "dutscher_371182", "roughness": 0.4, "metallic": 0.3}),
                     (pane, (0.86, 0.92, 0.94, 0.22), {"name": "glass", "source_id": "dutscher_371182", "roughness": 0.05,
                                                       "note_zh": "门玻璃（透明，厚度为假设）"}),
                     (handle, steel, {"name": "handle", "source_id": "dutscher_371182", "metallic": 0.8, "roughness": 0.3,
                                      "note_zh": "钢拉手（数据表）；长度与高度按样图估计"})]
        lk.material = "aluminium frame + glass"
        lk.geometry_evidence = "documented"
        lk.geometry_note_zh = "两扇带框玻璃门、270° 铰链按数据表；门厚、框宽、拉手位置为假设/样图估计"
    a.labware["frames"]["place_reference"] = frame([0, 0, 0], "base_link", rot=[0, 0, 0, 1], note_zh="资产原点：占地中心，地面 z=0；正面朝 −Y")
    # positions G01..G100: section (left, right) -> compartment 1..5 bottom to top -> front row left to right, back row
    floors = [z_in0] + [z_in0 + s + T for s in SHELF_BOTTOMS]
    ceilings = [z_in0 + s for s in SHELF_BOTTOMS] + [z_in1]
    pitch_x = sec_w / NX
    ys = [yc0 + 0.135, yc0 + 0.135 + 0.270]
    k = 1
    for sec, sx in (("L", -1), ("R", 1)):
        x0 = sx * (T / 2 + sec_w / 2) - sec_w / 2
        xs = [x0 + pitch_x * (i + 0.5) for i in range(NX)]
        for c, (zf, zc) in enumerate(zip(floors, ceilings), start=1):
            for y in ys:
                for x in xs:
                    a.ports.append({"name": "G%02d" % k, "place_id": PLACE_ID, "part": f"compartment_{sec}{c}", "kind": "storage",
                                    "position_m": [round(x, 5), round(y, 5), round(zf, 5)], "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.03,
                                    "radius_m": round(pitch_x / 2 - 0.002, 4), "moves_with": "carcass", "headroom_m": round(zc - zf, 4),
                                    "fits": ["beaker", "erlenmeyer", "flask", "round_bottom_flask", "cork_ring", "buchner_funnel", "filter_flask",
                                             "watch_glass", "bottle", "vial", "tube", "microwave_vial"],
                                    "access": ["door_left_joint" if sec == "L" else "door_right_joint"],
                                    "note_zh": f"{'左' if sec == 'L' else '右'}侧第 {c} 格（自下而上），5×2 位（{pitch_x:.3f} × 0.270 m）"})
                    k += 1
    _storage(a, [PLACE_ID], round(pitch_x - 0.001, 4), 0.30, ["G%02d" % i for i in range(1, 101)], "Dominique Dutscher SAS (ClearLine)",
             "High cabinet with glass doors, 2 doors, vertical partition, 4 shelves per section", "371182",
             "2 侧 × 5 格 × 10 位 = 100 位（G01–G50 左侧自下而上，G51–G100 右侧）；放取须先开对应的门；放在房间里（固定基座 Franka 不可达）")
    a.labware["storage"]["shelf_load_max_kg"] = 30.0
    a.prop("carcass", "outer_size_m", [W, D, H], "m", "外形 长×深×高（数据表）", "documented", ["dutscher_371182"])
    a.prop("carcass", "board_thickness_m", T, "m", "柜体板厚 19 mm（数据表）", "documented", ["dutscher_371182"])
    a.prop("carcass", "shelf_load_max_kg", 30.0, "kg", "每块隔板最大载重（数据表）", "documented", ["dutscher_371182"])
    a.prop("carcass", "shelf_hole_pitch_m", 0.032, "m", "隔板可调孔距 32 mm（数据表）", "documented", ["dutscher_371182"])
    a.prop("carcass", "plinth_height_m", PLINTH_H, "m", "踢脚高（可调，未公布；样图约 90 mm）", "assumption", ["glassware_cabinet_assumption"])
    a.prop("door_left", "open_limit_rad", round(math.radians(270.0), 5), "rad", "铰链最大开角 270°（数据表）", "documented", ["dutscher_371182"])
    a.prop("door_right", "open_limit_rad", round(math.radians(270.0), 5), "rad", "铰链最大开角 270°（数据表）", "documented", ["dutscher_371182"])
    a.labware["appearance"] = {"body": {"body": "light grey (similar to RAL 7035)", "plinth": "dark grey (sample picture; RAL 7016 shown)",
                                        "doors": "light grey frame, clear glass", "source_id": "dutscher_371182"},
                               "labels": [], "colour_source": APPEARANCE_SOURCES["ral_srgb"]["reference"],
                               "note_zh": "外观只影响显示；几何、碰撞、坐标与存放位不变。"}
    a.limitations_zh = ["外形、板厚、门数与 270° 铰链、竖隔板、每侧 4 块隔板（32 mm 孔距）、颜色、净重 148 kg、每块隔板 30 kg 按 Dutscher 数据表 371182；"
                        "踢脚高、门的框/玻璃构成与质量、隔板具体高度、每格 5×2 的位置网格、拉手位置为假设或样图估计。",
                        "柜子须固定在墙上（数据表）：仿真里柜体根固定；门是被动铰链（机器人拉手开门），锁与门磁未建模。",
                        "隔板是平板：圆底烧瓶放在 witeg 软木圈里，试管/离心管/核磁管（不能自立）需要试管架，本资产不含试管架。",
                        "放在房间里，固定基座 Franka 够不到（与其他房间柜子相同；第二阶段移动底座）。"]
    return a


BUILDERS = {SLUG: build_glassware_cabinet}


if __name__ == "__main__":
    import sys
    import verify_labware as V

    asset = build_glassware_cabinet()
    asset.export()
    asset.write_contract()
    r = V.verify_asset(asset.asset_dir)
    failed = [c["id"] for c in r["checks"] if c["status"] != "passed"]
    print(f"built {asset.asset_type_id} -> {asset.rel_dir}; verify {r['status']} ({len(r['checks'])} checks){' FAILED ' + str(failed) if failed else ''}")
    sys.exit(0 if r["status"] == "passed" else 1)
