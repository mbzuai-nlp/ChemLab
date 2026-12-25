"""Calorimeter ware (robot simulation): the IKA C 6012 decomposition vessel of the C 6000 calorimeter.

* labware.ika_c6012_decomposition_vessel - IKA C 6012 decomposition vessel, halogen resistant (the vessel of C 6000 isoperibol
  Package 2/12, the lab's 'C6012-0001').  Two rigid parts, as the product opens (C 6010 / C 6012 operating instructions 20000004384,
  01/2019, p.14-15): the bottom part = union nut with the cover in it (the cover carries the two electrodes, the ignition wire and the
  crucible holder), and the pressure vessel (the bell with the oxygen valve on top) that is screwed into the union nut.  In the labware
  format the bottom part is link ``body`` and the pressure vessel is the screw closure, link ``cap``.

Documented (maker): the parts and how they open / close, where the crucible sits, volume 260 ml, PS 230 bar, PT 330 bar, material
2.4610.40 (C 6012), main seal O-ring 53.57 x 3.53 mm (-> the pressure vessel's bore at the seal is about 60 mm), "spherically shaped
decomposition vessel head".  NOT published and therefore stated assumptions: every outer dimension, the wall, the mass, the number of
thread turns, the positions and heights of the fittings on the cover.  They are read off the maker's spare-parts drawing (p.95), scaled
by the O-ring; see the source entries.

Register (one small Edit): "calor_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, revolve, ring_boxes, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

MAN = "Chemistry-Sim/references/manuals"
STEEL = (0.74, 0.75, 0.77, 1.0)
DARK = (0.55, 0.56, 0.58, 1.0)
RHO_24610 = 8640.0   # kg/m3, NiMo16Cr16Ti (2.4610, alloy C-4), material data sheet value

LOCAL = {
    "ika_c6012_manual": {
        "kind": "manufacturer",
        "reference": "IKA C 6010 / C 6012 operating instructions, doc 20000004384, issue 01/2019 (" + MAN + "/ika_c6000/"
                     "operating_manual__c6010_c6012_decomposition_vessel_012019.pdf, local copy; public copy "
                     "https://labfriendcoredataprod.blob.core.windows.net/labfriendcore-data-prod/files/IKA%20C%206010_C%206012%20Decomposition%20Vessel%20Instruction%20Manual.pdf)",
        "locator": "p.14 'Opening the decomposition vessel' (turn the pressure vessel, lift it off; parts: oxygen valve, pressure vessel, "
                   "ignition wire, ground electrode, crucible, crucible holder, ignition electrode, cover, union nut); p.15 'Place the cover "
                   "into the union nut. Screw the pressure vessel into the union nut until stop.'; p.19 technical data: PS max. 230 bar, PT 330 "
                   "bar, V 260 ml, TS max. 50 C, plate valve, crucible holder as in DIN 51900, material C 6010 1.4462 / C 6012 2.4610.40; "
                   "p.94-95 spare parts: item 11 O-ring 53,57 x 3,53 (on the cover), item 7 ground electrode, 8 crucible holder, 13 ignition "
                   "electrode, 41 ignition wire, 100 ring",
        "note": "The vessel's parts, how it opens, where the crucible sits, its volume and material.", "licence": "facts (page references)"},
    "ika_c6000_manual_vessel": {
        "kind": "manufacturer",
        "reference": "IKA C 6000 global standards / isoperibol operating instructions (" + MAN + "/ika_c6000/operating_manual__c6000_operating_instructions_en.pdf, local copy)",
        "locator": "PDF p.16 'Inserting a decomposition vessel': '1. Screw the decomposition vessel on finger-tight. 2. ... move the "
                   "decomposition vessel over the sensor area ... 3. Hang the decomposition vessel in the calorimeter cover. 4. Check if the "
                   "decompostion vessel is safely closed ... positioned centrally within the filling head of the inner cover ... click home'",
        "note": "How the closed vessel goes into the calorimeter.", "licence": "facts (page references)"},
    "ika_c6000_datasheet_head": {
        "kind": "manufacturer",
        "reference": "IKA Data Sheet C 6000 isoperibol Package 1/10 (" + MAN + "/ika_c6000/datasheet__c6000_isoperibol_package_1_10.pdf, local copy)",
        "locator": "p.1: 'spherically shaped decomposition vessel head'", "note": "The dome of the pressure vessel.", "licence": "facts (page references)"},
    "ika_c6012_assumption": {
        "kind": "assumption",
        "reference": "outer dimensions, wall, fittings and mass of the C 6012 (not published by IKA in the two manuals or the data sheets)",
        "locator": "read off the isometric spare-parts drawing (C 6010 / C 6012 instructions p.95) scaled by the cover at the item-11 O-ring "
                   "(53.57 + 2 x 3.53 = 60.6 mm): pressure vessel body about 68 mm, its threaded band about 72 mm, union nut about 80 mm "
                   "across (+-4 mm); bore 60 mm at the seal taken for the whole bore; cylinder length chosen so that the cavity is the "
                   "documented 260 ml; overall height about 157 mm (the C 6000 asset has a 168 mm photo estimate); feet ring 12 mm; electrodes 4 mm rods "
                   "60 mm long; crucible seat 30 mm above the cover on a 22 mm plate carried by one electrode, electrodes 20 mm either side of the axis in y (the real "
                   "holder is a wire clip 'as in DIN 51900': simplified); mass = modelled volume x 8640 kg/m3 (2.4610), about 2.0 kg "
                   "in all (a reseller listing gives 5 lb for the C 6010; not an IKA figure)",
        "note": "assumption", "licence": "n/a"},
    "ika_c6012_thread_assumption": {
        "kind": "assumption", "reference": "thread of the union nut (turns, pitch: not published)",
        "locator": "1.25 turns of a 4 mm pitch until the pressure vessel is free (not published; the value the catalog assumes for its other screw closures); 'finger-tight', no tool (C 6000 manual p.16)",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)

# ---------------------------------------------------------------------------------------------- geometry (m), body frame: base at z = 0
FEET_R, FEET_H = 0.033, 0.012            # ring item 100 with the feet
NUT_R, NUT_Z1 = 0.040, 0.048             # union nut 80 mm, top edge
COVER_Z0 = 0.024                         # underside of the cover plate (the nut is open underneath)
SEAT_Z = 0.036                           # where the pressure vessel's rim rests (cover flange in the nut)
SOCKET_T = 0.0025                        # nut wall round the threaded band
PLUG_R, PLUG_Z1 = 0.0295, 0.046          # the cover's sealing plug (O-ring item 11), 0.5 mm play in the 60 mm bore
ROD_R, ROD_X, ROD_L = 0.002, 0.020, 0.060
CRUC_SEAT_Z = 0.076                      # crucible base
RIM_R = 0.011                            # crucible plate, smaller than the 23 mm crucible (fingertips close past it); no rim
BELL_R, BAND_R, BAND_H = 0.034, 0.034, 0.020   # one 68 mm wall (the drawing shows a slightly wider threaded band, within the +-4 mm reading: not modelled)
BORE_R = 0.030
BELL_CYL = 0.082                         # cylinder length (local); the dome is a hemisphere of BELL_R on top
VALVE_R, VALVE_H = 0.011, 0.012
BELL_LEN = BELL_CYL + BELL_R + VALVE_H   # 0.132
TURNS, PITCH = 1.25, 0.004


def _arc(r, z0, a0, a1, n):
    return [(r * math.cos(a0 + (a1 - a0) * k / n), z0 + r * math.sin(a0 + (a1 - a0) * k / n)) for k in range(n + 1)]


def _bell_profile():
    outer = [(BORE_R, 0.0), (BAND_R, 0.0), (BAND_R, BAND_H), (BELL_R, BAND_H + 0.002)] + _arc(BELL_R, BELL_CYL, 0.0, math.acos(VALVE_R / BELL_R), 10)
    top = BELL_CYL + math.sqrt(BELL_R ** 2 - VALVE_R ** 2)
    outer += [(VALVE_R, top + VALVE_H * 0.6), (0.0, top + VALVE_H * 0.6)]
    inner = [(0.0, BELL_CYL + BORE_R)] + list(reversed(_arc(BORE_R, BELL_CYL, 0.0, math.pi / 2, 10)))[1:] + [(BORE_R, 0.0)]
    return outer, inner, top + VALVE_H * 0.6


def decomposition_vessel() -> LabwareAsset:
    slug = "ika_c6012_decomposition_vessel"
    a = LabwareAsset(slug, f"labware.{slug}", "IKA C 6012 氧弹（耐卤素分解容器，260 mL）", "IKA C 6012 decomposition vessel, halogen resistant, 260 ml",
                     "consumables", "labware.consumable.decomposition_vessel", "passive",
                     description_zh="IKA C 6000 量热仪的分解容器（氧弹）C 6012：底部 = 联管螺母 + 盖（带电极、点火丝、坩埚架），上部 = 压力容器（钟罩，顶部氧气阀）拧入联管螺母。",
                     sources={k: _GLOBAL_SOURCES[k] for k in LOCAL})
    # ---- body: union nut + cover + fittings
    # union nut ring on its feet ring, the cover plate (12 mm) in it with the sealing rim on top; open underneath
    prof = [(0.0, COVER_Z0), (FEET_R - 0.006, COVER_Z0), (FEET_R - 0.006, 0.0), (FEET_R, 0.0), (FEET_R, FEET_H), (NUT_R, FEET_H), (NUT_R, NUT_Z1),
            (NUT_R - SOCKET_T, NUT_Z1), (NUT_R - SOCKET_T, SEAT_Z), (PLUG_R, SEAT_Z), (PLUG_R, PLUG_Z1), (PLUG_R - 0.005, PLUG_Z1),
            (PLUG_R - 0.005, SEAT_Z), (0.0, SEAT_Z)]
    base_mesh = revolve(prof, sections=64)
    rods = []
    for sx in (-1.0, 1.0):
        m = trimesh.creation.cylinder(radius=ROD_R, height=ROD_L, sections=16)
        m.apply_translation([0.0, sx * ROD_X, SEAT_Z + ROD_L / 2])
        rods.append(m)
    plate = trimesh.creation.cylinder(radius=RIM_R, height=0.002, sections=32)
    plate.apply_translation([0.0, 0.0, CRUC_SEAT_Z - 0.001])
    arm = trimesh.creation.box(extents=[0.010, ROD_X, 0.002])
    arm.apply_translation([0.0, -ROD_X / 2, CRUC_SEAT_Z - 0.001])
    fit_mesh = trimesh.util.concatenate(rods + [plate, arm])
    body_vol = base_mesh.volume + sum(m.volume for m in rods) + plate.volume + arm.volume
    body_mass = body_vol * RHO_24610
    col = [Prim("cylinder", [FEET_R, FEET_H], [0, 0, FEET_H / 2]),
           Prim("cylinder", [NUT_R, SEAT_Z - FEET_H], [0, 0, (SEAT_Z + FEET_H) / 2]),
           Prim("cylinder", [0.0205, PLUG_Z1 - SEAT_Z], [0, 0, (PLUG_Z1 + SEAT_Z) / 2]),   # the sealing rim (its bounding box inside the 60 mm bore)
           Prim("cylinder", [ROD_R, ROD_L], [0, -ROD_X, SEAT_Z + ROD_L / 2]), Prim("cylinder", [ROD_R, ROD_L], [0, ROD_X, SEAT_Z + ROD_L / 2]),
           Prim("cylinder", [RIM_R, 0.002], [0, 0, CRUC_SEAT_Z - 0.001]),
           Prim("box", [0.010, ROD_X, 0.002], [0, -ROD_X / 2, CRUC_SEAT_Z - 0.001])]
    col += ring_boxes(NUT_R, SEAT_Z, NUT_R, NUT_Z1, SOCKET_T, 16)
    a.add(Link("body", "氧弹底部（联管螺母 + 盖）", "承载坩埚架、电极与点火丝；压力容器拧入其中",
               "联管螺母（带支脚环）与盖为一体；盖上两根电极、点火丝与坩埚架（坩埚座）",
               visual=[(base_mesh, STEEL), (fit_mesh, DARK, {"name": "fittings"})], collision=col,
               solid_collision=[Prim("cylinder", [NUT_R, NUT_Z1], [0, 0, NUT_Z1 / 2])], mass_kg=body_mass, mass_evidence="assumption",
               mass_note_zh=f"建模体积 {body_vol * 1e6:.1f} cm3 × 8640 kg/m3（2.4610）", material="alloy_2_4610", geometry_evidence="assumption",
               geometry_note_zh="外形按厂家备件图（p.95）以 O 形圈 53.57×3.53 定比例读出，±4 mm；电极与坩埚座位置为假设"))
    # ---- cap: the pressure vessel (bell)
    outer, inner, bell_top = _bell_profile()
    bell_mesh = _bell_mesh(outer, inner)
    bell_mass = bell_mesh.volume * RHO_24610
    ccol = ring_boxes(BAND_R, 0.0, BAND_R, BAND_H, BAND_R - BORE_R, 16)
    ccol += ring_boxes(BELL_R, BAND_H, BELL_R, BELL_CYL, BELL_R - BORE_R, 16)
    arc = _arc(BELL_R, BELL_CYL, 0.0, math.acos(VALVE_R / BELL_R), 4)
    for (r0, z0), (r1, z1) in zip(arc[:-1], arc[1:]):
        ccol += ring_boxes(r0, z0, r1, z1, BELL_R - BORE_R, 16)
    z_cap = BELL_CYL + math.sqrt(BELL_R ** 2 - VALVE_R ** 2)
    ccol += [Prim("cylinder", [VALVE_R + 0.004, 0.006], [0, 0, z_cap - 0.003]), Prim("cylinder", [VALVE_R, bell_top - z_cap], [0, 0, (bell_top + z_cap) / 2])]
    turns_rad = 2 * math.pi * TURNS
    a.add(Link("cap", "压力容器（钟罩）", "与底部构成 260 mL 的燃烧腔；顶部为氧气阀；拧入联管螺母",
               "耐卤素合金 2.4610 钟罩：筒体 Ø68 mm、球形顶、顶部氧气阀头；内孔 Ø60 mm",
               parent="body", origin_m=[0.0, 0.0, SEAT_Z],
               joint={"type": "revolute", "axis": [0, 0, 1], "limits": [0.0, round(turns_rad, 6)], "evidence": "assumption",
                      "source_ids": ["ika_c6012_thread_assumption"],
                      "note_zh": f"正方向 = 俯视逆时针 = 拧松；累计 {TURNS} 圈后压力容器脱离联管螺母（圈数为假设）"},
               visual=[(bell_mesh, STEEL)], collision=ccol,
               solid_collision=[Prim("cylinder", [BAND_R, bell_top], [0.0, 0.0, bell_top / 2])],
               mass_kg=bell_mass, mass_evidence="assumption", mass_note_zh=f"建模体积 {bell_mesh.volume * 1e6:.1f} cm3 × 8640 kg/m3（2.4610）",
               material="alloy_2_4610", geometry_evidence="assumption", detachable=True,
               geometry_note_zh="容积 260 mL 与 O 形圈处内孔 60 mm 为厂家数据；外径、壁厚、长度按备件图估计"))
    top = SEAT_Z + bell_top
    z_g = SEAT_Z + 0.064   # pads (50.9 mm) on the straight wall under the dome, the jaw clear of the valve head
    pad_half = 0.0509 / 2
    frames = top_down_frames(z_g, top, 2 * BELL_R, yaw_free=True, contact_z=(z_g - pad_half, min(z_g + pad_half, top)),
                             note_zh="俯抓钟罩球顶下方的筒体（Ø68 mm）；钟罩拧紧时才能这样提起整只氧弹（联管螺母 Ø80 mm 超出手爪开度）")
    frames["grasp"]["holds"] = "cap_closed_only"
    frames["grasp"]["closes_on"] = "pressure vessel (screwed on)"
    frames["cap_grasp"] = frame([0, 0, z_g], "base_link", width_m=round(2 * BELL_R, 5), franka_ok=True, yaw_free=True,
                                note_zh="钟罩筒体上端（球顶下方）；夹住后绕 +Z 正向转动 = 拧松")
    frames["cap_grasp_local"] = frame([0, 0, z_g - SEAT_Z], "cap", note_zh="同一抓取点，用钟罩自身坐标表示")
    frames["cap_pre_grasp"] = frame([0, 0, top + 0.08], "base_link")
    frames["cap_seat"] = frame([0, 0, SEAT_Z], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="钟罩下沿拧紧时在底部坐标中的位姿")
    frames["crucible_seat"] = frame([0, 0, CRUC_SEAT_Z], "body", rot=[0.0, 0.0, 0.0, 1.0],
                                    note_zh="坩埚座：C 710.2 坩埚底面中心；两电极在 ±Y 20 mm，手指沿 X 合拢")
    cavity = math.pi * BORE_R ** 2 * (BELL_CYL - (PLUG_Z1 - SEAT_Z)) + 2.0 / 3.0 * math.pi * BORE_R ** 3
    a.labware = {
        "type_id": a.asset_type_id, "family": "decomposition_vessel", "labware_class": "calorimeter_vessel",
        "fits": ["decomposition_vessel", "c6000_vessel_hanger", "c6010_organizer"],
        "maker": "IKA", "model": "C 6012 Decomposition vessel, halogen resistant", "catalogue_no": "C 6012",
        "nominal_capacity_m3": None, "nominal_capacity_evidence": None, "brim_capacity_m3": None,
        "cavity_m3": 260e-6, "cavity_modelled_m3": round(cavity, 9), "cavity_source_id": "ika_c6012_manual",
        "pressure": {"ps_max_bar": 230, "pt_bar": 330, "oxygen_fill_max_bar": 40, "ts_max_c": 50, "source_id": "ika_c6012_manual"},
        "outer": {"diameter_m": 2 * NUT_R, "height_with_cap_m": round(top, 5), "pressure_vessel_diameter_m": 2 * BELL_R, "source_id": "ika_c6012_assumption"},
        "closure": {"type": "screw_cap", "thread": "IKA union nut (pitch and turns assumed)", "link": "cap", "joint": "cap_joint", "axis": [0, 0, 1],
                    "unscrew_sign": 1, "turns": TURNS, "pitch_m": PITCH, "detach_after_rad": round(turns_rad, 6),
                    "lift_at_detach_m": round(TURNS * PITCH, 5), "cap_seat_z_m": SEAT_Z,
                    "clear_lift_m": round(ROD_L + 0.005, 5),
                    "rule_zh": "开 = 夹住压力容器 + 腕部绕轴正向累计转动 ≥ detach_after_rad → 压力容器与底部分离为独立刚体；须竖直提起 clear_lift_m "
                               "以上才能离开电极；合 = 对准 cap_seat + 反向转动同样角度。底部须被固定（整理座或另一只手）。",
                    "parts": {"body": "parts/body.urdf", "cap": "parts/cap.urdf"}},
        "frames": frames,
        "materials": {"body": "alloy_2_4610", "cap": "alloy_2_4610"},
        "empty_mass_kg": round(body_mass + bell_mass, 5), "mass_body_kg": round(body_mass, 5), "mass_cap_kg": round(bell_mass, 5),
        "mass_evidence": "assumption: modelled volume x 8640 kg/m3 (IKA publishes no mass)",
        "stands_upright": True, "franka_grasp_ok": bool(2 * BELL_R <= FRANKA_MAX_GRASP_M),
        "instrument_fit": {"instrument.ika_c6000": {"slot": "vessel", "note_zh": "氧弹在量热仪旁的整理座上准备；拧紧后挂入量热仪盖的充气头"}},
        "storage_note_zh": "立放在 C 6010 整理座上（量热仪旁）。",
    }
    a.prop("cap", "cavity_volume_m3", 260e-6, "m3", "燃烧腔容积（厂家）", "documented", ["ika_c6012_manual"])
    a.prop("cap", "bore_at_seal_m", 2 * BORE_R, "m", "密封处内孔（由 O 形圈 53.57×3.53 得出）", "documented", ["ika_c6012_manual"])
    a.prop("cap", "outer_diameter_m", 2 * BELL_R, "m", "压力容器外径（备件图估计）", "assumption", ["ika_c6012_assumption"])
    a.prop("body", "union_nut_diameter_m", 2 * NUT_R, "m", "联管螺母外径（备件图估计）", "assumption", ["ika_c6012_assumption"])
    a.prop("cap", "release_turns", TURNS, "1", "拧下所需圈数（假设）", "assumption", ["ika_c6012_thread_assumption"])
    a.limitations_zh = [
        "被动器具：开合、搬运属于机器人技能；充氧、点火、排气由 C 6000 运行层完成。",
        "厂家只公布容积、压力、材料与 O 形圈规格；外形尺寸、壁厚、质量、螺纹圈数、电极与坩埚座位置均为假设（按备件图估计）。",
        "坩埚架简化为 Ø22 mm 小托板（真实为 DIN 51900 式线夹）；点火丝与棉线不建模（无碰撞体）。",
        "挂入量热仪盖的卡口型式与取出方向厂家未说明，未建模。",
    ]
    return a


def _bell_mesh(outer, inner):
    """Hollow bell: inner profile from the axis down to the bottom rim, then the outer profile up to the axis ((r, z), local frame)."""
    return revolve(list(inner) + list(outer[1:]), sections=64)


BUILDERS = {"ika_c6012_decomposition_vessel": decomposition_vessel}
