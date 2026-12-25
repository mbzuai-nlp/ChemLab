"""Sample pans of the METTLER TOLEDO HX204 halogen moisture analyzer (2026-10-27).

* labware.mt_hx_sample_pan_al_13865 - METTLER TOLEDO "Sample pan, aluminium", material no. 13865 (00013865), 80 pcs, for one-time
  use, Ø 90 mm, height 6 mm, fits into the sample-pan holder, oil-free and fat-free surface (HX204 reference manual, Accessories
  and Spare Parts, PDF p.133; HX204 datasheet "Accessories for Moisture Analyzers": Aluminium sample pans 00013865; delivered
  with the instrument: 80 aluminium sample pans, manual PDF p.30).  The HX204 takes one pan in its sample pan handler (Technical
  data, sample pan Ø 90 mm, maximum sample height 15 mm, manual PDF p.127); samples of 2-5 g are spread in a thin even layer over
  the whole pan (PDF p.44, p.65).

The chemlab world (chemlab/chemlab/world/bridges_thermal.py HX204Bridge) reads family 'hx_sample_pan'.

Documented: identity, material number, pack, one-time use, diameter and height.  Not published, therefore stated assumptions: the
sheet thickness (0.1 mm, a deep-drawn aluminium foil dish) and with it the mass (modelled sheet volume x 2700 kg/m3), the bottom
corner radius, and the robot's rim pinch (the operator lifts the pan by its edge, manual PDF p.42: "lift the pan slightly from
below and remove it from the handler").  Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion.

Register (wave-7 brief: one small Edit): "moisture_pans" in build_labware.registries().
"""
from __future__ import annotations

import math

from labware_kit import LabwareAsset, Link, Prim, frame, revolve, ring_boxes, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-27"
HX_MANUAL = ("Chemistry-Sim/references/manuals/mt_hx204/operating_manual__hx204_reference_manual.pdf (PDF page numbers; printed page = "
             "PDF page - 2)")
ALUMINIUM = 2700.0
ALU = (0.80, 0.81, 0.83, 1.0)

LOCAL = {
    "hx204_manual_pans": {
        "kind": "manufacturer",
        "reference": "METTLER TOLEDO HX204 Moisture Analyzer Reference Manual (local copy " + HX_MANUAL + ", never published)",
        "locator": "PDF p.133 Accessories and Spare Parts: 'Sample pan, aluminium 13865 ... Including: 80 pcs, For one-time use, Fits into the "
                   "sample-pan holder, ø: 90 mm; height: 6 mm, Oil-free and fat-free surface' (also 11113863 extrastrong, 214695 gold-coated "
                   "reusable); PDF p.127 Technical data: sample pan Ø 90 mm, maximum height of sample 15 mm; PDF p.30 standard equipment: "
                   "80 aluminium sample pans; PDF p.44 start weight: 2-5 g for most samples, cover the whole pan with a thin uniform layer; "
                   "PDF p.65: distribute the sample evenly over the sample pan",
        "note": "Identity, pack, size and use of the HX204 aluminium sample pan.",
        "licence": "facts (page references)"},
    "hx204_datasheet_pans": {
        "kind": "manufacturer",
        "reference": "METTLER TOLEDO HX204 datasheet (local copy Chemistry-Sim/references/manuals/mt_hx204/datasheet__hx204_datasheet.pdf)",
        "locator": "'Accessories for Moisture Analyzers', Sample Handling: Aluminium sample pans, Material No. 00013865 (" + ACCESS + ")",
        "note": "Material number on the maker's datasheet.",
        "licence": "facts"},
    "hx_pan_sheet_assumption": {
        "kind": "assumption",
        "reference": "sheet thickness, corner radius and mass of the aluminium sample pan (not published)",
        "locator": "deep-drawn aluminium foil dish 0.1 mm thick, 3 mm bottom corner radius; mass = modelled sheet volume x 2700 kg/m3 "
                   "(about 2.2 g); the robot pinches the rim (sheet + 2 mm finger clearance)",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


PAN = dict(d=0.090, h=0.006, t=0.0001, rc=0.003)


def build_hx_sample_pan() -> LabwareAsset:
    s = PAN
    R, h, t, rc = s["d"] / 2, s["h"], s["t"], s["rc"]
    # the dish as a thin revolved shell: floor, rounded corner, straight wall (outer profile, then back along the inside)
    outer = [(0.0, 0.0)] + [(R - rc + rc * math.sin(a), rc - rc * math.cos(a)) for a in [k * math.pi / 16 for k in range(9)]] + [(R, h)]
    inner = [(R - t, h)] + [(R - rc + (rc - t) * math.sin(a), rc - (rc - t) * math.cos(a)) for a in [k * math.pi / 16 for k in range(8, -1, -1)]] \
        + [(0.0, t)]
    shell = revolve(outer + inner, sections=72)
    area = math.pi * (R - rc) ** 2 + math.pi * rc * (2 * (R - rc) + math.pi / 2 * 2 * rc) / 2 + 2 * math.pi * R * (h - rc)
    m = area * t * ALUMINIUM
    a = LabwareAsset("mt_hx_sample_pan_al_13865", "labware.mt_hx_sample_pan_al_13865",
                     "METTLER TOLEDO 卤素水分仪铝样品盘（13865，Ø90 × 6 mm，一次性，80 个/包）",
                     "METTLER TOLEDO aluminium sample pan 13865 for HX/HS/HC moisture analyzers, Ø 90 mm",
                     "consumables", "labware.consumable.sample_pan", "passive",
                     sources=_src("hx204_manual_pans", "hx204_datasheet_pans", "hx_pan_sheet_assumption", "robot_access"),
                     description_zh="HX204 卤素水分仪的一次性铝样品盘（物料号 13865，80 个/包）：直径 90 mm、高 6 mm，无油无脂表面，放在样品盘支架上；"
                                    "2–5 g 样品薄而均匀地铺满盘面（手册 PDF p.44、p.65）。片厚 0.1 mm 与质量为假设。")
    col = [Prim("cylinder", [R, 0.0008], [0.0, 0.0, 0.0004])] + ring_boxes(R, 0.0, R, h, 0.0008, 24)
    a.add(Link("body", "铝样品盘", "盛放待干燥的样品（铺成薄层）", "深冲铝箔浅盘 Ø90 × 6 mm",
               visual=[(shell, ALU)], collision=col, solid_collision=[Prim("cylinder", [R, h], [0.0, 0.0, h / 2])],
               mass_kg=m, mass_evidence="assumption", mass_note_zh="0.1 mm 铝片面积 × 2700 kg/m3（片厚为假设）", material="aluminium",
               geometry_evidence="documented", geometry_note_zh="直径 90 mm、高 6 mm 按手册 PDF p.133；片厚与底部圆角为假设"))
    cap = math.pi * (R - t) ** 2 * (h - t)
    fr = top_down_frames(h - 0.002, h, 0.0021, yaw_free=False, xy=(R - 0.0005, 0.0), contact_z=(h - 0.004, h),
                         note_zh="俯身捏住盘沿（片厚 0.1 mm + 指间余量），手指沿 X 合拢；保持水平")
    fr["center"] = frame([0.0, 0.0, t], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="盘底中心（样品铺在这里）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "hx_sample_pan", "labware_class": "moisture_sample_pan",
        "fits": ["hx_sample_pan", "hx204_pan_holder", "balance_pan"],
        "maker": "METTLER TOLEDO", "model": "Sample pan, aluminium (HX / HS / HC moisture analyzers), Ø 90 mm, height 6 mm, one-time use",
        "catalogue_no": "13865 (material no. 00013865)", "pack_count": 80,
        "nominal_capacity_m3": round(cap, 9), "brim_capacity_m3": round(cap, 9),
        "nominal_capacity_evidence": "computed from the documented diameter and height (the maker gives no volume; samples are spread thin, at "
                                     "most 15 mm high in the chamber)",
        "interior": {"shape": "cylinder", "radius_m": round(R - t, 5), "floor_m": t, "height_m": h},
        "frames": fr, "empty_mass_kg": round(m, 6), "mass_evidence": "computed from the modelled sheet (0.1 mm thickness assumed)",
        "franka_grasp_ok": True, "grasp_note": "rim pinch (the pan is wider than the gripper opening)", "stands_upright": True,
        "closure": None, "single_use": True,
        "instrument_fit": {"instrument.mt_hx204": {"with": "the sample pan holder and handler (supplied with the HX204)",
                                                   "note_zh": "空盘放入盘支架、去皮，再铺样品；干燥后连盘取出、丢弃（一次性）"}}}
    a.prop("body", "diameter_m", s["d"], "m", "直径", "documented", ["hx204_manual_pans"])
    a.prop("body", "height_m", h, "m", "高度", "documented", ["hx204_manual_pans"])
    a.prop("body", "sheet_thickness_m", t, "m", "铝片厚度", "assumption", ["hx_pan_sheet_assumption"])
    a.contract_ports = {"tray": {"component_id": "body", "medium": "mechanical", "direction": "bidirectional", "frame": "frame:center",
                                 "meaning_zh": "盘内铺放样品", "connection_constraints": ["加样（药匙）与干燥失重由宿主记账（chemlab 世界 HX204Bridge）"]}}
    a.limitations_zh = ["直径与高度按手册；片厚、圆角与质量为假设。", "机器人捏盘沿（盘比夹爪最大开口宽）；样品为账本记账，不生成颗粒。"]
    return a


# ---------------------------------------------------------------------------------------------------------------------------
# Sample pan handler 30020852 (robot simulation).  The pan lies in the handler and goes into and out of
# the sample chamber with it (reference manual printed p.30 'Placing the accessories', p.31 'Remove sample').
HANDLER_LOCAL = {
    "hx204_manual_handler": {
        "kind": "manufacturer",
        "reference": "METTLER TOLEDO HX204 Moisture Analyzer Reference Manual (local copy " + HX_MANUAL + ", never published)",
        "locator": "PDF p.12 overview drying unit: 8 sample pan handler, 9 sample pan holder, 4 draft shield element; PDF p.17-18 setting up: "
                   "place the draft shield element, insert the sample pan holder, insert the sample pan handler; PDF p.32 'Placing the "
                   "accessories': '1 Place the empty accessories in the sample pan handler. 2 Place the sample pan handler in the sample "
                   "chamber. Ensure that the tongue of the pan handler fits exactly in the slot of the draft shield element. The accessories "
                   "must lie flat in the pan holder.' and the note that the handler is recommended at all times, ensures correct positioning "
                   "and protects against burns; PDF p.33 'Remove sample': 'Only remove the sample pan using the sample pan handler', "
                   "'Carefully remove the sample pan handler from the sample chamber', 'To remove the sample pan from the handler, lift the "
                   "pan slightly from below and remove it from the handler'; PDF p.64 the same in the software description; PDF p.135 spare "
                   "parts: 4 = 30020852 Sample pan handler, 5 = 11148108 Sample pan holder, 6 = 30106210 Draft-protection element; PDF p.126 "
                   "sample pan Ø 90 mm, maximum height of sample 15 mm",
        "note": "Identity (order no. 30020852) and use of the sample pan handler. The manual gives no dimension, mass or material of it.",
        "licence": "facts (page references)"},
    "hx_handler_assumption": {
        "kind": "assumption",
        "reference": "shape, dimensions, material and mass of the sample pan handler 30020852 (not published by METTLER TOLEDO)",
        "locator": "taken from the existing HX204 asset (Chemistry-Sim assets/expansion_batch04/t4_measure/mt_hx204 geometry_manifest "
                   "component pan_handler: a ring of mean radius 48.25 mm, 3.5 mm wide and 4 mm high round the Ø 90 mm pan, a 20 x 40.4 x 4 mm "
                   "tongue to the front and a 34 x 10 x 14 mm grip at its end, 'ring and handle shape estimated from the manual's part "
                   "drawing'); added here, not in that asset: three 1 mm tabs inside the ring that the pan lies on (pan floor 3 mm over the "
                   "underside, so the ring stands 1 mm over the pan's floor and the pan's rim 5 mm over the ring), three lugs 6 x 8 x 1.5 mm "
                   "on the ring's outside that rest on the draft shield element (with the tongue: four supports), the grip set with its "
                   "underside level with the ring's; stainless steel 7900 kg/m3 for ring, tongue, tabs and lugs, 1300 kg/m3 (a filled "
                   "plastic) for the grip; mass = modelled volume x density",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in HANDLER_LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)
    LOCAL.setdefault(_k, _v)

HANDLER = dict(ring_r=0.04825, ring_w=0.0035, ring_h=0.004,            # the asset's ring
               tongue=(0.020, 0.0404, 0.004), tongue_y=-0.0662,          # the asset's tongue (x, y, z) and its centre
               grip=(0.034, 0.010, 0.014), grip_y=-0.0894,               # the asset's grip
               grip_wall=0.004,                                          # its collision: two side plates (see build_hx_pan_handler)
               tab=(0.006, 0.008, 0.001), tab_r=0.044, tab_top=0.003, tab_deg=(30.0, 150.0, 270.0),
               lug=(0.006, 0.008, 0.0015), lug_r=0.053, lug_deg=(0.0, 90.0, 180.0))
STEEL_RHO, GRIP_RHO = 7900.0, 1300.0
STEEL_C, GRIP_C = (0.74, 0.75, 0.77, 1.0), (0.12, 0.12, 0.13, 1.0)


def build_hx_pan_handler() -> LabwareAsset:
    import trimesh

    s = HANDLER
    r_in, r_out, h = s["ring_r"] - s["ring_w"] / 2, s["ring_r"] + s["ring_w"] / 2, s["ring_h"]
    ring = trimesh.creation.annulus(r_min=r_in, r_max=r_out, height=h, sections=72)
    ring.apply_translation([0.0, 0.0, h / 2])
    tongue = trimesh.creation.box(extents=s["tongue"])
    tongue.apply_translation([0.0, s["tongue_y"], s["tongue"][2] / 2])
    grip = trimesh.creation.box(extents=s["grip"])
    grip.apply_translation([0.0, s["grip_y"], s["grip"][2] / 2])
    col = ring_boxes(r_out, 0.0, r_out, h, s["ring_w"], 12)
    col += [Prim("box", list(s["tongue"]), [0.0, s["tongue_y"], s["tongue"][2] / 2])]
    # the grip's collision is its two side plates (the faces the fingers close on), not the solid block: a physics engine that is
    # given only the body's mass spreads it evenly over the collision volume, and the solid plastic grip then counts like steel - the centre
    # of mass moves 59 mm toward the grip, beyond the draft shield's edge the tongue rests on, and the handler tips out of the chamber
    # (Isaac n123_a2 / a3: 25.5 deg, grip on the housing).  With the plates it lies 44 mm from the ring's axis; with the stated densities
    # (steel ring and tongue, plastic grip) the real one would lie at about 33 mm.
    gx, gy, gz = s["grip"]
    wt = s["grip_wall"]
    col += [Prim("box", [wt, gy, gz], [sx * (gx - wt) / 2, s["grip_y"], gz / 2]) for sx in (-1.0, 1.0)]
    small, vol_small = [], 0.0
    for key, r, z in (("tab", s["tab_r"], s["tab_top"] - s["tab"][2] / 2), ("lug", s["lug_r"], s["lug"][2] / 2)):
        for deg in s[key + "_deg"]:
            a_ = math.radians(deg)
            m = trimesh.creation.box(extents=s[key])
            m.apply_transform(trimesh.transformations.rotation_matrix(a_, [0, 0, 1]))
            m.apply_translation([r * math.cos(a_), r * math.sin(a_), z])
            small.append(m)
            vol_small += m.volume
            col.append(Prim("box", list(s[key]), [r * math.cos(a_), r * math.sin(a_), z], [0.0, 0.0, a_]))
    steel = trimesh.util.concatenate([ring, tongue] + small)
    m_steel = (ring.volume + tongue.volume + vol_small) * STEEL_RHO
    m_grip = grip.volume * GRIP_RHO
    a = LabwareAsset("mt_hx_pan_handler_30020852", "labware.mt_hx_pan_handler_30020852",
                     "METTLER TOLEDO HX204 样品盘托架（30020852）",
                     "METTLER TOLEDO sample pan handler 30020852 for the HX204 moisture analyzer",
                     "consumables", "labware.consumable.pan_handler", "passive",
                     sources=_src("hx204_manual_handler", "hx_handler_assumption", "hx204_manual_pans", "robot_access"),
                     description_zh="HX204 卤素水分仪的样品盘托架（订货号 30020852）：样品盘躺在托架里，提着把手连盘一起放入、取出样品室"
                                    "（手册 PDF p.32、p.33）。厂家未公布尺寸与质量：环、舌片与把手取自现有 HX204 资产，托片与搭耳为假设。")
    a.add(Link("body", "样品盘托架", "托住样品盘；提着把手把盘放入、取出样品室", "环（围住 Ø90 mm 样品盘）+ 前伸舌片 + 把手；环内三个托片承盘，环外三个搭耳搭在防风圈上",
               visual=[(steel, STEEL_C), (grip, GRIP_C, {"name": "grip"})], collision=col,
               solid_collision=[Prim("cylinder", [r_out, h], [0.0, 0.0, h / 2])],
               mass_kg=m_steel + m_grip, mass_evidence="assumption",
               mass_note_zh=f"建模体积 × 密度：钢件 {m_steel * 1e3:.1f} g（7900 kg/m3），把手 {m_grip * 1e3:.1f} g（1300 kg/m3）；材料与质量均为假设",
               material="stainless_steel", geometry_evidence="assumption",
               geometry_note_zh="厂家未公布尺寸；环、舌片、把手取自现有 HX204 资产的 pan_handler 构件，托片与搭耳为假设"))
    gz = s["grip"][2] - 0.005
    fr = top_down_frames(gz, s["grip"][2], s["grip"][0], yaw_free=False, xy=(0.0, s["grip_y"]), contact_z=(gz - 0.005, s["grip"][2]),
                         note_zh="俯抓把手（34 mm 宽），手指沿托架 X 轴合拢；保持水平")
    for _k in ("grasp", "pre_grasp", "post_grasp"):
        fr[_k]["rot_xyzw"] = [0.70710678, 0.70710678, 0.0, 0.0]   # top-down, turned 90 deg about z: the finger line along the handler's x
    fr["pan_seat"] = frame([0.0, 0.0, s["tab_top"]], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="样品盘底面中心（盘躺在三个托片上，环围住盘壁）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "hx_pan_handler", "labware_class": "pan_handler",
        "fits": ["hx_pan_handler", "hx204_draft_shield"],
        "maker": "METTLER TOLEDO", "model": "Sample pan handler (HX204 moisture analyzer)", "catalogue_no": "30020852",
        "nominal_capacity_m3": None, "nominal_capacity_evidence": None, "brim_capacity_m3": None,
        "holds": ["labware.mt_hx_sample_pan_al_13865"], "holds_families": ["hx_sample_pan"], "carried_with_load": True,
        "frames": fr, "empty_mass_kg": round(m_steel + m_grip, 6),
        "mass_evidence": "assumption: modelled volume x density (METTLER TOLEDO publishes no mass or material)",
        "franka_grasp_ok": True, "grasp_note": "top-down on the grip at the end of the tongue", "stands_upright": True, "closure": None,
        "instrument_fit": {"instrument.mt_hx204": {"slot": "handler", "with": "the draft shield element and the sample pan holder",
                                                   "note_zh": "空盘先放进托架，再连托架放入样品室；干燥后提托架连盘取出（手册 PDF p.32、p.33）"}}}
    a.prop("body", "order_no", 30020852, "1", "订货号（手册 PDF p.135）", "documented", ["hx204_manual_handler"])
    a.prop("body", "ring_mean_radius_m", s["ring_r"], "m", "环的平均半径（取自 HX204 资产）", "assumption", ["hx_handler_assumption"])
    a.prop("body", "grip_size_m", list(s["grip"]), "m", "把手尺寸（取自 HX204 资产）", "assumption", ["hx_handler_assumption"])
    a.limitations_zh = ["厂家只给出订货号与用法；全部尺寸、材料、质量为假设（环/舌片/把手取自现有 HX204 资产，托片与搭耳为新增假设）。",
                        "防风圈上的定位槽未建模：托架靠搭耳和舌片搭在防风圈上沿。", "被动器具：取放属于机器人技能。"]
    return a


BUILDERS = {
    "mt_hx_sample_pan_al_13865": build_hx_sample_pan,
    "mt_hx_pan_handler_30020852": build_hx_pan_handler,
}
