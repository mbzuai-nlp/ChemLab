"""2D-coded sample storage tubes and their SBS rack for the tube / rack handling instruments (2026-10-28).

* labware.azenta_tube_7p6ml_66_9302 - Azenta Life Sciences 7.6 ml Tri-coded Tube, 24-format, External Thread, 2D code on the base,
  1D linear barcode and human-readable number on the side, capped with the automation-friendly screw cap (cat. 66-9302; uncapped
  65-9303; cap 66-9401).  Catalogue (Azenta "Sample Tubes, Consumables & Instruments", 40001-CAT-001, 2025, p.32): max working volume
  7.6 ml, tube height 77.4 mm, height with cap 83.6 mm, inner diameter 13.0 mm, outer diameter with cap 17.0 mm, centre-to-centre
  18.0 mm, minimum temperature -196 C, tube height in rack 84.7 mm, overall rack height with lid 88.5 mm; PP tubes (cap 66-9402 "suitable
  for 7.6ml PP Tubes", p.~53).  The cap (17 mm) is inside the 11-40 mm range of the IntelliXcap S1 decapper (user manual 393573 p.12);
  the 2D code on the base is what the Ziath DP5 Mirage reads through an open-bottom rack.
* labware.azenta_rack_24_66_9455 - Azenta 24-format rack, 1 piece rack base, with open bottom for reading on rack readers, for the
  7.6 ml external-thread Tri-coded tubes 66-9302 (cat. 66-9455, 10 racks per case; same catalogue p.32).  SBS footprint
  127.76 x 85.48 mm (ANSI/SLAS 1-2004), 4 x 6 positions at the documented 18.0 mm pitch.

Not published, therefore assumptions (stated per value): the tube body outside diameter below the thread (15.6 mm, a 1.3 mm PP wall
around the documented 13.0 mm bore), the thread zone and cap proportions, the flat base, the rack's frame height and wall thickness;
masses are modelled volume x PP density.  In the chemlab world the rack is a fixture of the DP5 bridge (world/bridges_handling.py,
positions A1-D6); the tube is an ordinary ledger container (family 'storage_tube').  No Isaac / USD conversion this round.

Register (material world COMMON: one small Edit): "storage_tubes" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from containers import CAP_ORANGE, PP_CLEAR, ScrewCapSpec, build_screwcap
from labware_kit import LabwareAsset, Link, Prim, frame
from sources import SOURCES as _GLOBAL_SOURCES

AZENTA_CATALOGUE = ("Azenta Life Sciences, Sample Tubes, Consumables & Instruments catalogue 40001-CAT-001 (2025), PDF downloaded 2026-10-28 "
                    "via https://meslo.com/wp-content/uploads/2025/03/40001-CAT-001-Sample-Tube-CnI-Catalog-Resized-1.pdf (local copy in the "
                    "a2handle work dir, not published)")
LOCAL = {
    "azenta_66_9302": {
        "kind": "manufacturer",
        "reference": AZENTA_CATALOGUE,
        "locator": "p.32 '7.6ml Tri-coded Tube, 24-format, External Thread': Max Working Volume 7.6 ml; Tube Height 77.4 mm; Tube Height with Cap "
                   "83.6 mm; Inner Diameter 13.0 mm; Outer Diameter with Cap 17.0 mm; Center to Center 18.0 mm; Minimum Temperature -196 C; Tube "
                   "Height in Rack 84.7 mm; Overall Rack Height including lid 88.5 mm; ordering 66-9302 (capped with Automation Friendly Screw "
                   "Cap, bulk, 240 per case), 65-9303 (uncapped); 2D code on base, 1D linear barcode and human readable number on side",
        "note": "Identity and documented dimensions of the 2D-coded storage tube.", "licence": "facts (page references)"},
    "azenta_66_9401": {
        "kind": "manufacturer", "reference": AZENTA_CATALOGUE,
        "locator": "p.32 'Large format Caps': 66-9401 Screw Cap, 24-format, External Thread, orange, automation friendly, suitable for 7.6ml "
                   "Tubes; cap list p.~53: 66-9402 clear 'suitable for 7.6ml PP Tubes' (tube material polypropylene)",
        "note": "The tube's cap and the tube material.", "licence": "facts"},
    "azenta_66_9455": {
        "kind": "manufacturer", "reference": AZENTA_CATALOGUE,
        "locator": "p.32 'Large format Racks': 66-9455 Rack, 24-format, 1 piece rack base, with open bottom for reading on rack readers, 10 racks "
                   "per case, suitable for 7.6ml External Thread, Tri-coded Tubes (part number 66-9302)",
        "note": "The SBS rack of the 7.6 ml tubes.", "licence": "facts"},
    "storage_tube_assumption": {
        "kind": "assumption", "reference": "tube body below the thread, thread zone, cap proportions, base, rack frame (not published)",
        "locator": "tube body OD 15.6 mm (1.3 mm PP wall around the documented 13.0 mm bore), thread zone 8 mm, cap 17.0 mm OD x 12 mm with a "
                   "1.5 mm top, flat base 1.2 mm; rack frame 40 mm high with 2 mm walls and a 3 mm deck at the top holding the tubes, holes 16.4 mm "
                   "(the 15.6 mm tube with clearance) on the documented 18.0 mm pitch, centred on the SBS footprint; masses = modelled volume x 900 "
                   "kg/m3 (PP)",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)

PP_RHO = 900.0
RACK_BLACK = (0.10, 0.10, 0.11, 1.0)


def tube_spec() -> ScrewCapSpec:
    return ScrewCapSpec(
        slug="azenta_tube_7p6ml_66_9302", type_id="labware.azenta_tube_7p6ml_66_9302",
        name_zh="Azenta 7.6 mL 三码储存管（24 格式，外螺纹，底部二维码，66-9302）",
        name_en="Azenta 7.6 ml Tri-coded Tube, 24-format, External Thread, 2D code on base (66-9302)",
        family="storage_tube", nominal_ml=7.6, od_m=0.0156, h_body_m=0.0774, h_total_m=0.0836,
        neck_r_m=0.0076, neck_in_r_m=0.0065, thread_zone_m=0.008, collar_r_m=None, collar_h_m=0.0, shoulder_dzdr=0.5,
        wall_m=0.0013, bottom_m=0.0012, body_material="pp", body_rgba=PP_CLEAR,
        cap_od_m=0.017, cap_h_m=0.012, cap_top_m=0.0015, cap_material="pp", cap_rgba=CAP_ORANGE, turns=1.5, pitch_m=0.0025,
        thread_name="Azenta 24-format external thread",
        sources=("azenta_66_9302", "azenta_66_9401", "storage_tube_assumption", "wall_assumption", "pp_hdpe_density", "closure_turns", "robot_access"),
        dims_source="azenta_66_9302", cap_source="azenta_66_9302", nominal_source="azenta_66_9302", labware_class="tube",
        fits=("storage_tube", "azenta_tube_7p6ml", "sbs_rack_24_7p6ml", "tube"),
        storage_note_zh="2D 编码储存管：放在 24 格式 SBS 管架（Azenta 66-9455）中，由 DP5 Mirage 读底部二维码", n_ring=12,
        maker="Azenta Life Sciences", model="7.6 ml Tri-coded Tube, 24-format, External Thread (automation-friendly screw cap)",
        catalogue_no="66-9302 (capped); 65-9303 uncapped; cap 66-9401",
        extra_limitations=("管身螺纹下外径 15.6 mm、螺纹区、盖比例与平底为假设（目录只给内径 13.0 mm、带盖外径 17.0 mm、高 77.4 / 83.6 mm）。",
                           "底部二维码、侧面一维码与人读号不建模几何；码值由 chemlab 世界的 DP5 桥按容器 id 登记。"),
        notes_zh="Azenta 7.6 mL 三码储存管（24 格式、外螺纹、自动化友好螺旋盖）：最大工作体积 7.6 mL，管高 77.4 mm，带盖 83.6 mm，内径 13.0 mm，"
                 "带盖外径 17.0 mm，中心距 18.0 mm（目录 p.32）。盖径 17 mm 在 IntelliXcap S1 的 11–40 mm 范围内。")


def build_tube() -> LabwareAsset:
    a = build_screwcap(tube_spec())
    a.labware["barcode"] = {"base_2d": "DataMatrix on the tube base (read through the open-bottom rack)", "side": "1D linear + human readable"}
    a.labware["instrument_fit"] = {"instrument.azenta_intellixcap_s1_46_0001": {"cap_diameter_m": 0.017, "note_zh": "盖径 17 mm，S1 兼容 11–40 mm"},
                                   "instrument.ziath_dp5_mirage_2023": {"rack": "labware.azenta_rack_24_66_9455", "note_zh": "24 格式开底管架读底码"}}
    a.labware["min_temperature_K"] = 77.15
    return a


RACK = dict(L=0.12776, W=0.08548, H=0.040, wall=0.002, deck_t=0.003, pitch=0.018, hole_d=0.0164, rows=4, cols=6)


def build_rack() -> LabwareAsset:
    s = RACK
    L, W, H, t, dt, p, hd = s["L"], s["W"], s["H"], s["wall"], s["deck_t"], s["pitch"], s["hole_d"]
    xs = [(-(s["cols"] - 1) / 2 + i) * p for i in range(s["cols"])]
    ys = [((s["rows"] - 1) / 2 - j) * p for j in range(s["rows"])]           # row A at +Y (the far side)
    rows = "ABCD"
    a = LabwareAsset("azenta_rack_24_66_9455", "labware.azenta_rack_24_66_9455",
                     "Azenta 24 格式管架（一体式底座，开底供读码器读取，66-9455）",
                     "Azenta Rack, 24-format, 1 piece rack base, open bottom for rack readers (66-9455), for 7.6 ml Tri-coded tubes",
                     "racks", "labware.rack.sbs_tube_rack", "passive",
                     description_zh="Azenta 66-9455 24 格式 SBS 管架：一体式底座、开底（二维码读码器透过底部读管底码），放 7.6 mL 外螺纹三码管 66-9302；"
                                    "4 行 × 6 列，中心距 18.0 mm（目录 p.32）；SBS 外形 127.76×85.48 mm。框高、壁厚与孔径为假设。",
                     sources={k: _GLOBAL_SOURCES[k] for k in ("azenta_66_9455", "azenta_66_9302", "ansi_slas_1_2004", "storage_tube_assumption")})
    deck = trimesh.creation.box([L - 2 * t, W - 2 * t, dt])
    deck.apply_translation([0, 0, H - dt / 2])
    cutters = []
    for y in ys:
        for x in xs:
            c = trimesh.creation.cylinder(radius=hd / 2, height=dt * 3, sections=32)
            c.apply_translation([x, y, H - dt / 2])
            cutters.append(c)
    deck_v = deck.difference(trimesh.util.concatenate(cutters))
    walls = [Prim("box", [L, t, H], [0, -(W - t) / 2, H / 2]), Prim("box", [L, t, H], [0, (W - t) / 2, H / 2]),
             Prim("box", [t, W - 2 * t, H], [-(L - t) / 2, 0, H / 2]), Prim("box", [t, W - 2 * t, H], [(L - t) / 2, 0, H / 2])]
    deck_c = []
    gx = p - hd
    for i in range(len(xs) + 1):
        x0 = xs[0] - p / 2 + i * p
        deck_c.append(Prim("box", [gx, W - 2 * t, dt], [x0, 0.0, H - dt / 2]))
    for j in range(len(ys) + 1):
        y0 = ys[0] + p / 2 - j * p
        deck_c.append(Prim("box", [L - 2 * t, gx, dt], [0.0, y0, H - dt / 2]))
    vol = float(deck_v.volume) + sum(pr.mesh().volume for pr in walls)
    vis = [(deck_v, RACK_BLACK), (trimesh.util.concatenate([pr.mesh() for pr in walls]), RACK_BLACK, {"name": "frame"})]
    a.add(Link("body", "管架（框与孔板，开底）", "竖直承放 24 支 7.6 mL 三码管；开底让读码器读管底二维码",
               "注塑 PP 框：四壁 + 顶部孔板（4 × 6 孔，18 mm 中心距），底部开放",
               visual=vis, collision=walls + deck_c, mass_kg=vol * PP_RHO, mass_evidence="assumption",
               mass_note_zh="建模 PP 体积 %.0f cm3 × 900 kg/m3（厂家未公布质量）" % (vol * 1e6), material="pp", geometry_evidence="documented",
               geometry_note_zh="SBS 外形与 18 mm 中心距按标准与目录；框高 40 mm、壁厚 2 mm、孔径 16.4 mm 为假设"))
    fr = {}
    for j, r in enumerate(rows):
        for i, x in enumerate(xs):
            name = "%s%d" % (r, i + 1)
            fr["slot_%s" % name] = frame([x, ys[j], 0.0011], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                                         note_zh="%s 位：管底中心（管在架中比自身带盖高度高 1.1 mm：84.7 − 83.6 mm）" % name)
    a.labware = {"type_id": a.asset_type_id, "family": "rack", "labware_class": "sbs_tube_rack", "fits": ["sbs", "sbs_tube_rack", "dp5_reader"],
                 "maker": "Azenta Life Sciences", "model": "Rack, 24-format, 1 piece rack base, open bottom for rack readers", "catalogue_no": "66-9455",
                 "holds": "labware.azenta_tube_7p6ml_66_9302", "positions_total": 24,
                 "grid": {"rows": list(rows), "columns": s["cols"], "pitch_x_m": p, "pitch_y_m": p, "hole_diameter_m": hd,
                          "pitch_evidence": "documented (centre to centre 18.0 mm)"},
                 "frames": fr, "size_m": [L, W, H], "empty_mass_kg": round(vol * PP_RHO, 5), "pack_count": 10,
                 "franka_grasp_ok": False, "franka_blocked_reason": "85.5 mm wide (> 74 mm grip): moved by the lab's PreciseFlex 400 arm",
                 "open_bottom": True, "closure": None}
    a.prop("body", "footprint_m", [L, W], "m", "SBS 外形（ANSI/SLAS 1-2004）", "documented", ["ansi_slas_1_2004"])
    a.prop("body", "positions", 24, "1", "孔位数 4 × 6", "documented", ["azenta_66_9455"])
    a.prop("body", "pitch_m", p, "m", "中心距 18.0 mm", "documented", ["azenta_66_9302"])
    a.prop("body", "frame_height_m", H, "m", "框高（假设）", "assumption", ["storage_tube_assumption"])
    a.limitations_zh = ["框高、壁厚、孔径与质量为假设；目录只给格式、开底与中心距。",
                        "chemlab 世界里管架是 DP5 桥的固定件（A1–D6 槽位），由 PreciseFlex 400 在甲板巢位与读码器之间搬运。"]
    return a


BUILDERS = {
    "azenta_tube_7p6ml_66_9302": build_tube,
    "azenta_rack_24_66_9455": build_rack,
}
