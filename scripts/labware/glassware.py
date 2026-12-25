"""Synthesis / work-up labware (labware round 2, 2026-10-26): what a gram-scale synthesis needs besides vials and bottles.

* labware.radleys_rr99070_rbf_50ml / labware.radleys_rr99054_rbf_100ml - Radleys Carousel 6 Plus standard reaction flasks
  (B24/29 Rodaviss joint), the only round-bottom flasks the Mya 4 RBF inserts RR40436 / RR40438 take (Mya 4 manual p.56, p.166).
* labware.witeg_cork_ring_80mm - witeg 9 302 001 cork ring (80 / 30 mm) for 50-250 mL round-bottom flasks.
* labware.haldenwanger_buchner_127c1_55mm - Haldenwanger 127 C/1 porcelain Buechner funnel for 55 mm paper (DIN 12905).
* labware.duran_filter_flask_250ml - DWK DURAN 250 mL filtering flask (Erlenmeyer, glass hose olive) with a Deutsch & Neumann
  GuKo size 4 rubber adapter (link "adapter") that seals the funnel tube in the flask neck.
* labware.whatman_grade1_filter_55mm - Cytiva Whatman Grade 1 qualitative filter paper, 55 mm circles (1001-055).
* labware.azenta_trucool_ice_pan_4l - Azenta TruCool 4 L rectangular EVA-foam ice pan (BCS-113), fixed in the fume hood,
  with stand positions for vessels in the ice.
* labware.duran_watch_glass_60mm - DWK DURAN watch glass dish, fused rim, 60 mm (21 321 34 04), DIN 12341 curvature.

Dimensions are catalogue values (sources.py ids); what is not published is listed in each asset's limitations and in the
*_assumption source entries.  No closures (closure None).  Isaac/USD conversion is a later step.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

from labware_kit import (FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, fill_height, frame, inner_volume_below,
                         profile_volume, revolve, ring_boxes, top_down_frames)
from sources import pick

BORO = 2230.0                       # borosilicate glass 3.3 (ISO 3585)
PORCELAIN = 2400.0                  # Haldenwanger laboratory porcelain C 110 bulk density (catalogue 2014 p.4)
NR = 1100.0                         # natural rubber (filled), assumption
CORK = 250.0                        # agglomerated cork, assumption
EVA_FOAM = 50.0                     # EV50-class closed-cell EVA foam
GLASS_CLEAR = (0.86, 0.93, 0.96, 0.35)
PORCELAIN_WHITE = (0.95, 0.95, 0.93, 1.0)
CORK_BROWN = (0.66, 0.49, 0.31, 1.0)
RUBBER_GREY = (0.42, 0.43, 0.45, 1.0)
PAPER_WHITE = (0.97, 0.97, 0.95, 1.0)
EVA_GREEN = (0.33, 0.66, 0.36, 1.0)
TIP_BELOW_TCP_M = 0.0089            # Franka fingertip end below the TCP (franka_description, see racks.py)
FINGER_PAD_HALF_M = 0.009


def _arc(R: float, zc: float, th0: float, th1: float, n: int) -> list:
    """Points (r, z) on a circle of radius R centred on the axis at height zc; th measured from the bottom pole."""
    return [(R * math.sin(t), zc - R * math.cos(t)) for t in np.linspace(th0, th1, n)]


def _vol_table(interior, z0, z1, n=21):
    return [[round(h, 5), round(inner_volume_below(interior, h) * 1e6, 3)] for h in np.linspace(z0, z1, n)]


def _segments_rings(points, thickness, n, rmin=0.0015):
    out = []
    for (r0, z0), (r1, z1) in zip(points[:-1], points[1:]):
        if abs(z1 - z0) > 1e-6 and max(r0, r1) > rmin:
            out += ring_boxes(r0, z0, r1, z1, thickness, n)
    return out


# ================================================================================================ round-bottom flasks
RBF = {
    50: dict(slug="radleys_rr99070_rbf_50ml", cat="RR99070", R=0.025, H=0.110, wall=0.0015, insert="RR40436", working=30e-6,
             working_src="buchi_multivapor_guide", bar="RR98091 cross-shape stirring bar 16.5 mm RE",
             dims_src="buchi_multivapor_guide", dims_ev="documented"),
    100: dict(slug="radleys_rr99054_rbf_100ml", cat="RR99054", R=0.032, H=0.110, wall=0.0016, insert="RR40438", working=60e-6,
              working_src="radleys_cooled_c6_brochure", bar="RR99064 elliptical stirring bar 25 mm RE",
              dims_src="duran_rbf_iso1773", dims_ev="assumption"),
}
RBF_NECK_OD = 0.029
RBF_SOCKET_TOP_R = 0.0120            # ISO 383 24/29: large end 24.0 mm
RBF_SOCKET_BOT_R = 0.01055           # small end 21.1 mm (taper 1:10 over 29 mm)
RBF_SOCKET_L = 0.029


def rbf_geometry(ml: int) -> dict:
    s = RBF[ml]
    R, H, t = s["R"], s["H"], s["wall"]
    r_no, r_nt = RBF_NECK_OD / 2, RBF_SOCKET_BOT_R
    th_j = math.pi - math.asin(r_no / R)
    z_j = R - R * math.cos(th_j)
    Ri = R - t
    th_ji = math.pi - math.asin(r_nt / Ri)
    z_ji = R - Ri * math.cos(th_ji)
    outer = _arc(R, R, 0.0, th_j, 16) + [(r_no, H)]
    inner = [(RBF_SOCKET_TOP_R, H), (r_nt, H - RBF_SOCKET_L)] + _arc(Ri, R, th_ji, 0.0, 16)
    outer[0] = (0.0, 0.0)
    inner[-1] = (0.0, t)
    return dict(R=R, H=H, t=t, Ri=Ri, r_no=r_no, r_nt=r_nt, z_j=z_j, z_ji=z_ji, th_j=th_j, outer=outer, inner=inner)


def build_rbf(ml: int) -> LabwareAsset:
    s = RBF[ml]
    g = rbf_geometry(ml)
    R, H, t, r_no = g["R"], g["H"], g["t"], g["r_no"]
    src_ids = ["radleys_c6plus_glassware", "radleys_c6plus_brochure", "mya4_manual_rbf", "buchi_multivapor_guide", "iso383_joint",
               "rbf_assumption", "iso3585", "robot_access"]
    if ml == 100:
        src_ids += ["duran_rbf_iso1773", "radleys_cooled_c6_brochure"]
    a = LabwareAsset(s["slug"], f"labware.{s['slug']}", f"Radleys Carousel 6 Plus 圆底反应瓶 {ml} mL（{s['cat']}，B24/29 Rodaviss 磨口）",
                     f"Radleys Carousel 6 Plus {ml} ml reaction flask (round bottom, B24/29 Rodaviss joint), {s['cat']}", "glassware",
                     "labware.container.round_bottom_flask", "passive", sources=pick(*src_ids),
                     description_zh=(f"Radleys Carousel 6 Plus 标准圆底反应瓶 {ml} mL（{s['cat']}，6 支/包）：B24/29 Rodaviss 磨口，硼硅玻璃。"
                                     f"Mya 4 的 {ml} mL 圆底瓶插件 {s['insert']} 只接受这一系列烧瓶（Mya 4 说明书 p.56、p.166）。"
                                     f"球外径 {2 * R * 1000:.0f} mm、总高 {H * 1000:.0f} mm；"
                                     + ("尺寸取自 BUCHI Multivapor 适配指南（RR99070：50 × 110 mm）。" if ml == 50 else
                                        "Radleys 未公布 100 mL 瓶的尺寸：球外径取 DIN ISO 1773 的 100 mL 值（64 mm），总高取已公布的两种 Carousel 瓶的 110 mm。")))
    body_mesh = revolve(g["outer"] + g["inner"], sections=64)
    arc_pts = [p for p in _arc(R, R, 0.0, g["th_j"], 12) if p[0] >= 0.006]          # coarser arc for the collision rings
    col = [Prim("cylinder", [arc_pts[0][0] + 0.0005, max(t, arc_pts[0][1])], [0.0, 0.0, max(t, arc_pts[0][1]) / 2])]
    col += _segments_rings(arc_pts, max(t, 0.0015), 14)
    col += ring_boxes(r_no, g["z_j"], r_no, H - RBF_SOCKET_L, r_no - g["r_nt"], 12)
    col += ring_boxes(r_no, H - RBF_SOCKET_L, r_no, H, r_no - RBF_SOCKET_TOP_R, 12)
    mass = body_mesh.volume * BORO
    a.add(Link("body", "圆底瓶", "盛放反应混合物；颈部可抓取，磨口接回流管 / Easy-On 盖", f"硼硅玻璃 3.3 圆底瓶，球外径 {2 * R * 1000:.0f} mm",
               visual=[(body_mesh, GLASS_CLEAR)], collision=col,
               solid_collision=[Prim("sphere", [R], [0.0, 0.0, R]), Prim("cylinder", [r_no, H - g["z_j"]], [0.0, 0.0, (H + g["z_j"]) / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模玻璃体积 {body_mesh.volume * 1e6:.1f} cm3 × 2230 kg/m3（壁厚为假设）",
               material="borosilicate_3_3", geometry_evidence=s["dims_ev"],
               geometry_note_zh=("球外径 50 mm、总高 110 mm 按 BUCHI 指南；" if ml == 50 else "球外径按 DIN ISO 1773（64 mm）、总高按同系列 110 mm（假设）；")
                                + "颈外径 29 mm、壁厚为假设；磨口内径按 ISO 383 24/29"))
    interior = [(r, z) for r, z in reversed(g["inner"])]
    brim = profile_volume(interior + [(0.0, H)])
    nominal = round(ml * 1e-6, 9)
    z_g = H - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, H, RBF_NECK_OD, yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓瓶颈（外径 29 mm；球体不能自立，放 Mya 4 插件 / 软木圈 / 冰浴或由夹子固定）")
    fr["seat"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="球底最低点 = 资产原点：放进软木圈 / Mya 插件 / 冰浴时对准这里")
    fr["bulb_center"] = frame([0.0, 0.0, R], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="球心")
    fr["mouth"] = frame([0.0, 0.0, H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="B24/29 磨口口部中心（回流管 / Easy-On 盖接在这里）")
    fr["pour_lip"] = frame([r_no, 0.0, H], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧瓶口外缘：倾倒时的最低点")
    a.labware = {
        "type_id": a.asset_type_id, "family": "round_bottom_flask", "labware_class": "round_bottom_flask",
        "fits": ["round_bottom_flask", f"round_bottom_flask_{ml}ml", f"mya4_rbf_{ml}ml", "cork_ring", "ice_bath"],
        "maker": "Radleys", "model": f"Carousel 6 Plus {ml} ml reaction flask (standard round bottom, B24/29 Rodaviss joint), pack of 6",
        "catalogue_no": s["cat"], "joint": "NS 24/29", "joint_detail": "Rodaviss B24/29 socket (interchangeable with ISO 383 1:10 tapered joints, Mya 4 manual p.59); reflux tube RR99918",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (Radleys catalogue name)",
        "working_volume_m3": s["working"], "working_volume_source_id": s["working_src"],
        "brim_capacity_m3": round(brim, 9),
        "outer": {"bulb_diameter_m": 2 * R, "height_m": H, "neck_outer_diameter_m": RBF_NECK_OD, "source_id": s["dims_src"],
                  "evidence": s["dims_ev"]},
        "interior": {"shape": "sphere_neck", "sphere_radius_m": round(g["Ri"], 5), "sphere_center_z_m": R,
                     "neck_radius_m": g["r_nt"], "neck_length_m": round(H - g["z_ji"], 5), "neck_bottom_z_m": round(g["z_ji"], 5),
                     "joint_bore_top_radius_m": RBF_SOCKET_TOP_R,
                     "radius_m": round(g["Ri"], 5), "floor_m": t, "height_m": H,
                     "nominal_fill_height_m": round(fill_height(interior, nominal), 5),
                     "working_fill_height_m": round(fill_height(interior, s["working"]), 5),
                     "volume_table_m_ml": _vol_table(interior, t, H), "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "note_zh": "球 + 颈：液位 → 体积用 volume_table（高度 m → mL）；刮取固体 / 倒出只能经过颈部最窄处（neck_radius_m）"},
        "frames": fr, "empty_mass_kg": round(mass, 5), "mass_evidence": "computed from the modelled glass volume (wall thickness assumed)",
        "franka_grasp_ok": True, "stands_upright": False, "closure": None,
        "stirring_bar": s["bar"] + " (Mya 4 manual p.166)",
        "instrument_fit": {"instrument.radleys_mya4": {
            "insert": f"{s['insert']} Mya Insert for {ml} ml Round Bottom Flask", "slots": ["zone_01", "zone_02", "zone_03", "zone_04"],
            "source": "Mya 4 manual p.56 (RBF inserts only for Carousel 6 Plus RBFs), p.166 (flask -> insert table)",
            "bulb_radius_m": R, "matterix_zone_slot_radius_m": 0.03,
            "note_zh": "插件几何未建模；Matterix 的 zone 槽位（r 30 mm，fits vial/tube）需要接受 mya4_rbf_* 才能放圆底瓶（由主线 / Matterix 侧处理）"}},
        "storage_note_zh": "空瓶放耗材柜 / 台面软木圈；反应时放 Mya 4（插件）或冰浴，静置时放软木圈",
    }
    a.prop("body", "bulb_outer_diameter_m", 2 * R, "m", "球外径", s["dims_ev"], [s["dims_src"]] if ml == 50 else ["duran_rbf_iso1773", "rbf_assumption"])
    a.prop("body", "height_m", H, "m", "总高", s["dims_ev"], [s["dims_src"]] if ml == 50 else ["buchi_multivapor_guide", "rbf_assumption"])
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称容量", "documented", ["radleys_c6plus_glassware"])
    a.prop("body", "working_volume_m3", s["working"], "m3", "工作容量（厂家/适配指南给出）", "documented", [s["working_src"]])
    a.prop("body", "joint", "NS 24/29 (Rodaviss B24/29)", "1", "磨口规格", "documented", ["radleys_c6plus_brochure", "radleys_c6plus_glassware"])
    a.prop("body", "wall_thickness_m", t, "m", "球壁厚（假设）", "assumption", ["rbf_assumption"])
    a.prop("body", "brim_capacity_m3", round(brim, 9), "m3", "建模内腔满口容量", "assumption", ["rbf_assumption"])
    a.contract_ports = {"mouth": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:mouth",
                                  "meaning_zh": "B24/29 瓶口：加料、倒出、接回流管",
                                  "connection_constraints": ["倾倒与刮取属于机器人技能，转移量由宿主物质账本记录", "接回流管 / Easy-On 盖后口部封闭（场景状态）"]}}
    lim = ["被动容器：没有主动 API；加热搅拌由 Mya 4 完成，内容物由宿主账本记录。",
           "Radleys 不公布 Carousel 烧瓶尺寸：" + ("50 mL 的 50 × 110 mm 取自 BUCHI Multivapor 适配指南 p.7；" if ml == 50 else
                                                  "100 mL 的球外径按 DIN ISO 1773（DURAN 21 721 24 02：64 mm），总高取已公布的 50 mL / 170 mL Carousel 瓶的 110 mm（假设）；")
           + "颈外径 29 mm、壁厚为假设；Rodaviss 外螺纹与回流管未建模。",
           "圆底瓶不能自立（stands_upright = false）：必须放在 Mya 4 插件、软木圈或冰浴位上，或夹住颈部。",
           "model.urdf 为壁环盒碰撞（可装粒子液体）；model_solid.urdf 为球 + 颈实心碰撞（只记账时用）。"]
    a.limitations_zh = lim
    return a


# ================================================================================================ cork ring
CORK_OD, CORK_ID, CORK_H = 0.080, 0.030, 0.030
# round-bottom flasks of other modules that sit on the ring (its 50-250 mL range): the IKA RV 10 250 mL flasks
# (rotavap_glass.py R_250, DIN EN ISO 4797 250 mL bulb 85 mm; kept here because rotavap_glass imports this module)
OTHER_RBF_ON_CORK = {"labware.ika_rv10_82_evaporating_flask_250ml": 0.0425, "labware.ika_rv10_101_receiving_flask_250ml": 0.0425}


def cork_seat_z(bulb_r: float) -> float:
    """Height of a round-bottom flask's lowest point when its bulb (outer radius) rests on the top edge of the cork-ring bore."""
    rb = CORK_ID / 2
    return CORK_H - (bulb_r - math.sqrt(bulb_r * bulb_r - rb * rb))


def build_cork_ring() -> LabwareAsset:
    a = LabwareAsset("witeg_cork_ring_80mm", "labware.witeg_cork_ring_80mm", "witeg 软木圈 80 mm（9 302 001，内孔 30 mm，用于 50–250 mL 圆底瓶）",
                     "witeg cork laboratory ring, top d. 80 mm, bottom d. 30 mm, for round-bottom flasks 50-250 ml (9 302 001)", "racks",
                     "labware.rack.cork_ring", "passive", sources=pick("witeg_9302001", "cork_ring_80_height", "cork_assumption", "robot_access"),
                     description_zh="witeg 9 302 001 软木圈：外径 80 mm、内孔 30 mm、高 30 mm（高度按同规格 80/30 mm 软木圈），压制软木；"
                                    "50–250 mL 圆底瓶放在内孔上沿，靠球面定位，不接触台面。")
    ring = trimesh.creation.annulus(CORK_ID / 2, CORK_OD / 2, CORK_H, sections=64)
    ring.apply_translation([0.0, 0.0, CORK_H / 2])
    col = ring_boxes(CORK_OD / 2, 0.0, CORK_OD / 2, CORK_H, (CORK_OD - CORK_ID) / 2, 16)
    mass = ring.volume * CORK
    a.add(Link("body", "软木圈", "让圆底瓶稳定放在台面 / 通风橱底板上", "压制软木圆环：外径 80、内孔 30、高 30 mm",
               visual=[(ring, CORK_BROWN)], collision=col, solid_collision=[Prim("cylinder", [CORK_OD / 2, CORK_H], [0.0, 0.0, CORK_H / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"体积 {ring.volume * 1e6:.0f} cm3 × 250 kg/m3（压制软木，假设）", material="cork",
               geometry_evidence="documented", geometry_note_zh="外径 / 内孔按 witeg；高 30 mm 按同规格软木圈；内孔无倒角（假设）"))
    seats = {}
    for ml, s in RBF.items():
        z = cork_seat_z(s["R"])
        seats[f"labware.{s['slug']}"] = {"bulb_outer_radius_m": s["R"], "seat_z_m": round(z, 5), "bulb_center_z_m": round(z + s["R"], 5)}
    for tid, r in OTHER_RBF_ON_CORK.items():
        z = cork_seat_z(r)
        seats[tid] = {"bulb_outer_radius_m": r, "seat_z_m": round(z, 5), "bulb_center_z_m": round(z + r, 5)}
    xg = (CORK_ID / 2 + CORK_OD / 2) / 2
    fr = top_down_frames(CORK_H / 2, CORK_H, (CORK_OD - CORK_ID) / 2, yaw_free=False, xy=(0.0, xg), contact_z=(0.006, CORK_H),
                         note_zh="空圈时俯抓 +Y 侧圈壁（宽 25 mm）：一指伸进 30 mm 内孔，一指在外侧，手指沿 Y 合拢；圈上有瓶时不要抓圈")
    for ml, s in RBF.items():
        z = seats[f"labware.{s['slug']}"]["seat_z_m"]
        fr[f"rbf_{ml}ml_seat"] = frame([0.0, 0.0, z], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                                       note_zh=f"{ml} mL 圆底瓶放好后其原点（球底最低点）的位置：瓶的 seat 坐标对准这里")
    fr["bore_top"] = frame([0.0, 0.0, CORK_H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="内孔上沿中心（球面接触圆 r 15 mm 所在平面）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "cork_ring", "labware_class": "cork_ring", "fits": ["cork_ring", "bench", "fume_hood_floor"],
        "maker": "witeg Labortechnik", "model": "Cork laboratory ring, top d. 80 mm, bottom d. 30 mm, for flask round bottom 50-250 ml",
        "catalogue_no": "9 302 001",
        "inner_diameter_m": CORK_ID, "outer_diameter_m": CORK_OD, "height_m": CORK_H, "holds_rbf_m3": [5e-5, 2.5e-4],
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "rbf_seat_table": seats,
        "seat_rule_zh": "圆底瓶（球外半径 R）放在内孔上沿（半径 15 mm）：瓶底最低点高度 z = 30 mm − (R − √(R² − 15²))；瓶心在其上 R",
        "frames": fr, "empty_mass_kg": round(mass, 5), "franka_grasp_ok": True, "stands_upright": True, "closure": None,
        "storage_note_zh": "放通风橱底板 / 台面固定位置；圆底瓶静置、称量前后放在上面",
    }
    a.prop("body", "outer_diameter_m", CORK_OD, "m", "外径", "documented", ["witeg_9302001"])
    a.prop("body", "inner_diameter_m", CORK_ID, "m", "内孔直径", "documented", ["witeg_9302001", "cork_ring_80_height"])
    a.prop("body", "height_m", CORK_H, "m", "高度（同规格 80/30 mm 软木圈）", "documented", ["cork_ring_80_height"])
    a.prop("body", "holds_rbf_m3", [5e-5, 2.5e-4], "m3", "适用圆底瓶容量 50–250 mL", "documented", ["witeg_9302001"])
    a.contract_ports = {"seat": {"component_id": "body", "medium": "mechanical", "direction": "bidirectional", "frame": "frame:bore_top",
                                 "meaning_zh": "圆底瓶座", "connection_constraints": ["50–250 mL 圆底瓶；放瓶由机器人技能 + 宿主记录"]}}
    a.limitations_zh = ["外径 80 mm、内孔 30 mm 按 witeg 9 302 001；高度 30 mm 取自同规格软木圈（Usbeck / Fisher UK 10085471），witeg 未列出。",
                        "内孔按直孔无倒角建模；软木密度 250 kg/m3 为假设。",
                        "外径 80 mm 超出 Franka 张开宽度：只能空圈时捏住一侧圈壁搬运（grasp 帧）。"]
    return a


# ================================================================================================ Buechner funnel
BU = dict(H=0.129, tube_l=0.053, tube_od_bot=0.0165, tube_od_top=0.019, tube_bore=0.010, cup_od=0.068, cup_id=0.059, cone_top=0.080,
          plate_t=0.005, plate_top=0.1015, perf_d=0.044, hole_d=0.0015, hole_pitch=0.004, cap=75e-6)


def buchner_outer_radius(z: float) -> float:
    """Outer radius of the funnel at height z (funnel frame) - used for the seat in the filter flask adapter."""
    if z <= BU["tube_l"]:
        return BU["tube_od_bot"] / 2 + (BU["tube_od_top"] - BU["tube_od_bot"]) / 2 * z / BU["tube_l"]
    if z <= BU["cone_top"]:
        r0, r1 = BU["tube_od_top"] / 2, BU["cup_od"] / 2
        return r0 + (r1 - r0) * (z - BU["tube_l"]) / (BU["cone_top"] - BU["tube_l"])
    return BU["cup_od"] / 2


def buchner_height_at_radius(r: float) -> float:
    """Lowest height where the funnel's outer surface reaches radius r (cone / tube are monotonic)."""
    lo, hi = 0.0, BU["cone_top"]
    for _ in range(60):
        mid = (lo + hi) / 2
        if buchner_outer_radius(mid) < r:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def build_buchner() -> LabwareAsset:
    H, tl = BU["H"], BU["tube_l"]
    rco, rci = BU["cup_od"] / 2, BU["cup_id"] / 2
    rb = BU["tube_bore"] / 2
    slope = (rco - BU["tube_od_top"] / 2) / (BU["cone_top"] - tl)
    # closed loop (does not touch the axis): tube bore -> outer surface -> rim -> cup bore -> chamber cone -> tube bore
    z_ci = BU["plate_top"] - BU["plate_t"] - 0.012           # inner cone meets the cup bore 12 mm below the plate
    z_cb = z_ci - (rci - rb) / slope                          # ... and the tube bore here (parallel to the outer cone)
    loop = [(rb, 0.0), (BU["tube_od_bot"] / 2, 0.0), (BU["tube_od_top"] / 2, tl), (rco, BU["cone_top"]), (rco, H), (rci, H),
            (rci, z_ci), (rb, z_cb), (rb, 0.0)]
    shell = revolve(loop, sections=64)
    plate = trimesh.creation.cylinder(radius=rci - 0.0002, height=BU["plate_t"], sections=64)
    plate.apply_translation([0.0, 0.0, BU["plate_top"] - BU["plate_t"] / 2])
    dots = []                                                 # hole openings drawn as thin dark discs on the plate (no boolean backend here)
    p = BU["hole_pitch"]
    for i in range(-8, 9):
        for j in range(-8, 9):
            x, y = (i + 0.5 * (j % 2)) * p, j * p * math.sqrt(3) / 2
            if math.hypot(x, y) <= BU["perf_d"] / 2 - BU["hole_d"]:
                c = trimesh.creation.cylinder(radius=BU["hole_d"] / 2, height=0.0002, sections=8)
                c.apply_translation([x, y, BU["plate_top"] + 0.0001])
                dots.append(c)
    plate_v, n_holes = plate, len(dots)
    perf = trimesh.util.concatenate(dots)
    vol = shell.volume + plate_v.volume
    mass = vol * PORCELAIN
    col = [Prim("cylinder", [BU["tube_od_top"] / 2, tl], [0.0, 0.0, tl / 2])]
    col += ring_boxes(BU["tube_od_top"] / 2, tl, rco, BU["cone_top"], 0.004, 32)
    col += ring_boxes(rco, BU["cone_top"], rco, H, rco - rci, 16)
    col.append(Prim("cylinder", [rci, BU["plate_t"]], [0.0, 0.0, BU["plate_top"] - BU["plate_t"] / 2]))
    a = LabwareAsset("haldenwanger_buchner_127c1_55mm", "labware.haldenwanger_buchner_127c1_55mm",
                     "Haldenwanger 127 C/1 瓷布氏漏斗（55 mm 滤纸，75 mL，9.252 055）",
                     "Haldenwanger porcelain Buechner funnel 127 C/1 for 55 mm filter paper, 75 ml (DIN 12905, cat. 9.252 055)", "glassware",
                     "labware.tool.buchner_funnel", "passive",
                     sources=pick("haldenwanger_catalogue_2014", "scharlab_127c1", "coorstek_60240_plate", "buchner_assumption", "robot_access"),
                     description_zh="Haldenwanger 127 C/1 瓷布氏漏斗（DIN 12905）：配 55 mm 滤纸，筛板 Ø59 mm，板上容量约 75 mL，总高 129 mm，"
                                    "漏斗管长 53 mm、外径 16.5（下端）/ 19 mm（上端）。克级产物抽滤用；配 250 mL 抽滤瓶和 GuKo 4 号胶圈。")
    a.add(Link("body", "布氏漏斗", "铺滤纸、倒入悬浊液抽滤；滤饼留在筛板上", "实验室瓷 C 110：杯体 + 固定多孔筛板 + 漏斗管",
               visual=[(shell, PORCELAIN_WHITE), (plate_v, PORCELAIN_WHITE, {"name": "plate"}),
                       (perf, (0.35, 0.35, 0.35, 1.0), {"name": "perforation", "note_zh": "筛孔开口（视觉示意，Ø1.5 mm，孔区 Ø44 mm）"})], collision=col,
               solid_collision=[Prim("cylinder", [rco, H - BU["cone_top"]], [0.0, 0.0, (H + BU["cone_top"]) / 2]),
                                Prim("cylinder", [BU["tube_od_top"] / 2, BU["cone_top"]], [0.0, 0.0, BU["cone_top"] / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模瓷体积 {vol * 1e6:.1f} cm3 × 2400 kg/m3（C 110 体密度，目录 p.4）",
               material="porcelain_c110", geometry_evidence="documented",
               geometry_note_zh="总高 129、管长 53、管径 16.5/19 mm、筛板 Ø59、容量 75 mL 按目录；杯外径 68 mm、板厚、孔区为假设"))
    a.properties["_mass_sources"] = {"body": ["haldenwanger_catalogue_2014", "buchner_assumption"]}
    brim = math.pi * rci * rci * (H - BU["plate_top"])
    z_g = H - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, H, BU["cup_od"], yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓杯体外壁（外径 68 mm，假设值；≤ 74 mm）")
    z_contact = buchner_height_at_radius(GUKO["top_d"] / 2 - GUKO["wall"])
    fr["paper_seat"] = frame([0.0, 0.0, BU["plate_top"]], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="筛板上表面中心：滤纸放在这里（滤纸原点 = 底面中心）")
    fr["stem_tip"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="漏斗管下端（资产原点）")
    fr["adapter_contact"] = frame([0.0, 0.0, z_contact], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                                  note_zh="漏斗外锥面与 GuKo 4 号上口内孔（Ø33 mm）接触的高度：装入抽滤瓶时这里落在胶圈上沿")
    fr["pour_lip"] = frame([rco, 0.0, H], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧杯口外缘")
    perf_area = math.pi * BU["perf_d"] ** 2 / 4
    a.labware = {
        "type_id": a.asset_type_id, "family": "buchner_funnel", "labware_class": "buchner_funnel", "fits": ["buchner_funnel"],
        "maker": "Haldenwanger (Morgan Advanced Materials)", "model": "Buechner funnel 127 C, size 1, porcelain, DIN 12905, for 55 mm filter paper",
        "catalogue_no": "9.252 055 (127 C/1)",
        "filter_plate_diameter_m": BU["cup_id"], "filter_area_m2": round(perf_area, 7), "filter_area_evidence": "assumption (perforated O 44 mm = 0.75 x plate, CoorsTek 60240 ratio)",
        "plate_area_m2": round(math.pi * BU["cup_id"] ** 2 / 4, 7), "paper_diameter_m": 0.055, "paper_area_m2": round(math.pi * 0.055 ** 2 / 4, 7),
        "perforation": {"diameter_m": BU["perf_d"], "hole_diameter_m": BU["hole_d"], "hole_pitch_m": BU["hole_pitch"], "holes_drawn": n_holes,
                        "evidence": "assumption", "note": "holes are drawn as dark discs on a solid plate (visual only); flow through the plate is the host's filtration model"},
        "stem_od_m": BU["tube_od_bot"], "stem_od_top_m": BU["tube_od_top"], "stem_length_m": tl, "stem_bore_m": BU["tube_bore"],
        "nominal_capacity_m3": BU["cap"], "nominal_capacity_evidence": "documented (catalogue 'capacity approx. 75 ml' = volume above the plate)",
        "brim_capacity_m3": round(brim, 9),
        "outer": {"diameter_m": BU["cup_od"], "height_m": H, "source_id": "haldenwanger_catalogue_2014", "diameter_evidence": "assumption"},
        "interior": {"shape": "cylinder", "radius_m": rci, "floor_m": BU["plate_top"], "height_m": H, "depth_above_plate_m": round(H - BU["plate_top"], 5),
                     "note_zh": "板上为圆柱腔（Ø59 mm）；板下空腔经漏斗管通向抽滤瓶"},
        "frames": fr, "empty_mass_kg": round(mass, 5), "franka_grasp_ok": True, "stands_upright": True, "closure": None,
        "storage_note_zh": "洗净后倒放沥干；抽滤时装在 labware.duran_filter_flask_250ml 的 GuKo 上（该资产的 funnel_seat 帧）",
    }
    a.prop("body", "height_m", H, "m", "总高（目录 p.11）", "documented", ["haldenwanger_catalogue_2014"])
    a.prop("body", "tube_length_m", tl, "m", "漏斗管长", "documented", ["haldenwanger_catalogue_2014"])
    a.prop("body", "tube_od_m", [BU["tube_od_bot"], BU["tube_od_top"]], "m", "漏斗管外径（下端 / 上端）", "documented", ["haldenwanger_catalogue_2014"])
    a.prop("body", "filter_plate_diameter_m", BU["cup_id"], "m", "筛板直径", "documented", ["scharlab_127c1"])
    a.prop("body", "nominal_capacity_m3", BU["cap"], "m3", "容量约 75 mL", "documented", ["haldenwanger_catalogue_2014", "scharlab_127c1"])
    a.prop("body", "paper_diameter_m", 0.055, "m", "适用滤纸直径", "documented", ["haldenwanger_catalogue_2014", "scharlab_127c1"])
    a.prop("body", "cup_outer_diameter_m", BU["cup_od"], "m", "杯体外径（未公布，假设）", "assumption", ["buchner_assumption"])
    a.prop("body", "filter_area_m2", round(perf_area, 7), "m2", "孔区面积（未公布，按 CoorsTek 比例假设）", "assumption", ["coorstek_60240_plate", "buchner_assumption"])
    a.contract_ports = {"filtrate_outlet": {"component_id": "body", "medium": "liquid", "direction": "out", "frame": "frame:stem_tip",
                                            "meaning_zh": "滤液从漏斗管流入抽滤瓶",
                                            "connection_constraints": ["漏斗须装在抽滤瓶的 GuKo 上并抽真空；过滤速率与滤饼由宿主物理模型计算"]},
                        "slurry_in": {"component_id": "body", "medium": "liquid", "direction": "in", "frame": "frame:paper_seat",
                                      "meaning_zh": "倒入悬浊液 / 洗涤溶剂", "connection_constraints": ["须先铺滤纸并润湿；倒入量由宿主账本记录"]}}
    a.limitations_zh = ["总高、管长、管径、容量、筛板直径按 Haldenwanger 目录（2014 p.11）与 Scharlab；目录表的筛板列印为 50 mm（与 55 mm 滤纸矛盾，按 Scharlab 的 59 mm）；"
                        "Carl Roth 1581.1 列总高 110 mm / 管长 50 mm，与厂家表不符，取厂家值。",
                        "杯外径 68 mm、板厚 5 mm、板下空腔、孔区 Ø44 mm 与孔型为假设（厂家未公布）；若真实外径 > 74 mm，Franka 俯抓杯体不可行。",
                        "筛孔只作视觉；液体通过筛板由宿主过滤模型计算（不模拟粒子穿孔）。"]
    return a


# ================================================================================================ filter flask + GuKo
FF = dict(D=0.085, H=0.155, neck_od=0.034, neck_id=0.029, bead_od=0.036, neck_bottom=0.118, wall=0.0025, base=0.0035,
          arm_z=0.135, arm_od=0.011, arm_len=0.028, cap=250e-6)
GUKO = dict(bottom_d=0.0275, top_d=0.041, h=0.027, wall=0.004)


def guko_seat_depth() -> float:
    """How far the GuKo foot sits below the flask rim: where its outer cone equals the neck bore."""
    return (FF["neck_id"] - GUKO["bottom_d"]) / (GUKO["top_d"] - GUKO["bottom_d"]) * GUKO["h"]


def build_filter_flask() -> LabwareAsset:
    D, H = FF["D"], FF["H"]
    R, rn, rin, rb = D / 2, FF["neck_od"] / 2, FF["neck_id"] / 2, FF["bead_od"] / 2
    cone_top = (0.0195, 0.112)
    outer = [(0.0, 0.0), (R - 0.002, 0.0), (R, 0.003), (R, 0.010), cone_top, (rn, FF["neck_bottom"]), (rn, H - 0.003), (rb, H - 0.0025), (rb, H)]
    slope = (R - cone_top[0]) / (cone_top[1] - 0.010)                  # dr per dz of the cone
    off = FF["wall"] * math.sqrt(1 + slope * slope)
    r_in_at = lambda z: R - off - slope * (z - 0.010)                  # noqa: E731
    z_sh = FF["neck_bottom"] - 0.0055
    inner = [(rin, H), (rin, FF["neck_bottom"] + 0.0005), (r_in_at(z_sh), z_sh), (r_in_at(0.0075), 0.0075), (R - 0.004, FF["base"]), (0.0, FF["base"])]
    body = revolve(outer + inner, sections=64)
    arm = trimesh.creation.cylinder(radius=FF["arm_od"] / 2, height=FF["arm_len"] + 0.0015, sections=24)
    arm.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    arm_x0 = rn - 0.0015
    arm.apply_translation([arm_x0 + (FF["arm_len"] + 0.0015) / 2, 0.0, FF["arm_z"]])
    col = [Prim("cylinder", [R - 0.002, FF["base"]], [0.0, 0.0, FF["base"] / 2])]
    col += ring_boxes(R, 0.002, R, 0.010, FF["wall"], 16)
    col += ring_boxes(R, 0.010, cone_top[0], cone_top[1], FF["wall"], 16)
    col += ring_boxes(cone_top[0], cone_top[1], rn, FF["neck_bottom"], FF["wall"], 12)
    col += ring_boxes(rn, FF["neck_bottom"], rn, H, rn - rin, 12)
    col.append(Prim("cylinder", [FF["arm_od"] / 2, FF["arm_len"]], [rn + FF["arm_len"] / 2, 0.0, FF["arm_z"]], [0.0, math.pi / 2, 0.0]))
    m_body = (body.volume + arm.volume) * BORO
    a = LabwareAsset("duran_filter_flask_250ml", "labware.duran_filter_flask_250ml",
                     "DURAN 抽滤瓶 250 mL（锥形，玻璃软管接头，21 201 36 02）+ GuKo 4 号橡胶垫圈",
                     "DWK DURAN filtering flask 250 ml, Erlenmeyer shape, glass hose connection (21 201 36 02) with GuKo size 4 rubber adapter",
                     "glassware", "labware.container.filter_flask", "passive",
                     sources=pick("duran_filter_flask_250", "guko_dn_2010041", "filter_flask_assumption", "iso3585", "robot_access"),
                     description_zh="DWK DURAN 厚壁抽滤瓶 250 mL（锥形瓶型，DIN 12476 / ISO 6556）：外径 85、颈外径 34、高 155 mm，玻璃软管接头 d 11 mm。"
                                    "颈口装 Deutsch & Neumann GuKo 4 号锥形橡胶垫圈（下口 Ø27.5、上口 Ø41、高 27、壁厚 4 mm，2010041），"
                                    "把 Haldenwanger 127 C/1 布氏漏斗的漏斗管密封在瓶颈里；侧口接真空软管。")
    a.add(Link("body", "抽滤瓶", "收集滤液；侧口接真空", "厚壁硼硅玻璃 3.3 锥形瓶 + 玻璃软管接头（橄榄头）",
               visual=[(body, GLASS_CLEAR), (arm, GLASS_CLEAR, {"name": "hose_olive"})], collision=col,
               solid_collision=[Prim("cylinder", [R, 0.06], [0.0, 0.0, 0.03]), Prim("cylinder", [0.03, 0.058], [0.0, 0.0, 0.089]),
                                Prim("cylinder", [rb, H - 0.118], [0.0, 0.0, (H + 0.118) / 2]),
                                Prim("cylinder", [FF["arm_od"] / 2, FF["arm_len"]], [rn + FF["arm_len"] / 2, 0.0, FF["arm_z"]], [0.0, math.pi / 2, 0.0])],
               mass_kg=m_body, mass_evidence="assumption", mass_note_zh=f"建模玻璃体积 {(body.volume + arm.volume) * 1e6:.1f} cm3 × 2230 kg/m3（壁厚 2.5 mm 为假设）",
               material="borosilicate_3_3", geometry_evidence="documented",
               geometry_note_zh="外径 85、颈 34、高 155 mm、软管接头 11 mm 按 DWK 目录；壁厚、锥形轮廓、侧口位置为假设"))
    seat = guko_seat_depth()
    z_g0 = H - seat
    gk = [(GUKO["bottom_d"] / 2 - GUKO["wall"], 0.0), (GUKO["bottom_d"] / 2, 0.0), (GUKO["top_d"] / 2, GUKO["h"]),
          (GUKO["top_d"] / 2 - GUKO["wall"], GUKO["h"]), (GUKO["bottom_d"] / 2 - GUKO["wall"], 0.0)]
    guko = revolve(gk, sections=48)
    m_guko = guko.volume * NR
    a.add(Link("adapter", "GuKo 4 号橡胶垫圈", "把布氏漏斗的漏斗管密封在瓶颈中（抽真空时压紧）", "天然橡胶锥形套（灰，40 Shore A）",
               parent="body", origin_m=[0.0, 0.0, z_g0], visual=[(guko, RUBBER_GREY)],
               collision=ring_boxes(GUKO["bottom_d"] / 2, 0.0, GUKO["top_d"] / 2, GUKO["h"], GUKO["wall"], 24),
               solid_collision=[Prim("cylinder", [GUKO["top_d"] / 2, GUKO["h"]], [0.0, 0.0, GUKO["h"] / 2])],
               mass_kg=m_guko, mass_evidence="assumption", mass_note_zh=f"体积 {guko.volume * 1e6:.1f} cm3 × 1100 kg/m3（天然橡胶，假设）", material="natural_rubber",
               geometry_evidence="documented", geometry_note_zh="下口 27.5、上口 41、高 27、壁厚 4 mm 按 Faust / Deutsch & Neumann", detachable=True))
    top = z_g0 + GUKO["h"]
    interior = [(r, z) for r, z in reversed(inner)]
    brim = profile_volume(interior + [(0.0, H)])
    z_g = top - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, top, FF["bead_od"], yaw_free=False, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓瓶颈 / 颈口卷边（≤ 36 mm），手指沿 Y 合拢（侧口在 +X，不能绕 Z 随意转）；漏斗装上后不能用这个抓取位（手掌会碰漏斗）")
    z_funnel = top - buchner_height_at_radius(GUKO["top_d"] / 2 - GUKO["wall"])
    fr["funnel_seat"] = frame([0.0, 0.0, z_funnel], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                              note_zh="布氏漏斗 127 C/1 装好后其原点（漏斗管下端）的位置：漏斗外锥面落在 GuKo 上口内沿（Ø33 mm）")
    fr["adapter_top"] = frame([0.0, 0.0, top], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="GuKo 上口中心")
    fr["mouth"] = frame([0.0, 0.0, H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="瓶口中心（取下 GuKo 后倒出滤液）")
    fr["pour_lip"] = frame([rb, 0.0, H], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧瓶口外缘（侧口同侧；倒滤液时从 −X 侧倒更安全）")
    fr["vacuum_port"] = frame([rn + FF["arm_len"], 0.0, FF["arm_z"]], "base_link", rot=[0.0, 0.70710678, 0.0, 0.70710678],
                              note_zh="软管接头端口，轴线沿 +X（真空软管接这里）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "filter_flask", "labware_class": "filter_flask", "fits": ["filter_flask"],
        "maker": "DWK Life Sciences (DURAN)", "model": "DURAN filtering flask with glass hose connection, Erlenmeyer shape, 250 ml, DIN 12476 / ISO 6556",
        "catalogue_no": "21 201 36 02",
        "nominal_capacity_m3": FF["cap"], "nominal_capacity_evidence": "documented", "brim_capacity_m3": round(brim, 9),
        "outer": {"diameter_m": D, "height_m": H, "neck_outer_diameter_m": FF["neck_od"], "source_id": "duran_filter_flask_250"},
        "neck_inner_diameter_m": FF["neck_id"], "neck_inner_diameter_evidence": "assumption (34 mm neck O.D. - 2 x 2.5 mm heavy wall)",
        "side_arm_od_m": FF["arm_od"], "side_arm": {"axis": [1.0, 0.0, 0.0], "z_m": FF["arm_z"], "length_m": FF["arm_len"],
                                                     "hose": "vacuum tubing, 11 mm hose connection (DWK table)", "evidence": "documented size, assumed position"},
        "adapter": {"maker": "Deutsch & Neumann", "model": "GuKo rubber spacer (conical filter adapter), natural rubber, grey, size 4",
                    "catalogue_no": "2010041 (Faust 9052427)", "size": "bottom O 27.5 mm, top O 41 mm, height 27 mm, wall 4.0 mm",
                    "link": "adapter", "detachable": True, "bore_bottom_m": round(GUKO["bottom_d"] - 2 * GUKO["wall"], 5),
                    "bore_top_m": round(GUKO["top_d"] - 2 * GUKO["wall"], 5), "seated_depth_below_rim_m": round(seat, 5),
                    "top_z_m": round(top, 5), "source_id": "guko_dn_2010041",
                    "fits_funnels": {"labware.haldenwanger_buchner_127c1_55mm": {
                        "funnel_origin_z_m": round(z_funnel, 5), "stem_tip_below_side_arm_m": round(FF["arm_z"] - z_funnel, 5),
                        "collision_proxy_seat_offset_m": 0.001,
                        "note_zh": "funnel_origin_z_m 是真实曲面的落座高度；用 model.urdf 的壁环盒碰撞体时漏斗约高 1 mm 才不穿插（离线布尔检查 2026-10-26）"}}},
        "interior": {"shape": "revolved", "radius_m": round(R - off, 5), "floor_m": FF["base"], "height_m": H, "neck_radius_m": rin,
                     "nominal_fill_height_m": round(fill_height(interior, FF["cap"]), 5),
                     "max_fill_below_side_arm_m3": round(inner_volume_below(interior, FF["arm_z"] - FF["arm_od"] / 2 - 0.010), 9),
                     "volume_table_m_ml": _vol_table(interior, FF["base"], H), "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "note_zh": "滤液液面须低于侧口（max_fill_below_side_arm_m3，留 10 mm），否则会被抽进真空管"},
        "frames": fr, "empty_mass_kg": round(m_body + m_guko, 5), "mass_body_kg": round(m_body, 5), "mass_adapter_kg": round(m_guko, 5),
        "franka_grasp_ok": True, "stands_upright": True, "closure": None,
        "storage_note_zh": "通风橱内抽滤位；GuKo 可取下（parts/adapter.urdf）",
    }
    a.prop("body", "outer_diameter_m", D, "m", "外径", "documented", ["duran_filter_flask_250"])
    a.prop("body", "height_m", H, "m", "高度", "documented", ["duran_filter_flask_250"])
    a.prop("body", "neck_outer_diameter_m", FF["neck_od"], "m", "颈外径", "documented", ["duran_filter_flask_250"])
    a.prop("body", "hose_connection_m", FF["arm_od"], "m", "软管接头 d", "documented", ["duran_filter_flask_250"])
    a.prop("body", "nominal_capacity_m3", FF["cap"], "m3", "标称容量", "documented", ["duran_filter_flask_250"])
    a.prop("body", "wall_thickness_m", FF["wall"], "m", "壁厚（假设）", "assumption", ["filter_flask_assumption"])
    a.prop("adapter", "size_m", [GUKO["bottom_d"], GUKO["top_d"], GUKO["h"], GUKO["wall"]], "m", "GuKo 下口 / 上口 / 高 / 壁厚", "documented", ["guko_dn_2010041"])
    a.contract_ports = {"vacuum": {"component_id": "body", "medium": "gas", "direction": "out", "frame": "frame:vacuum_port",
                                   "meaning_zh": "侧口接真空（隔膜泵 / 水泵）", "connection_constraints": ["软管连接与真空度由宿主 / 泵资产记录"]},
                        "funnel_seat": {"component_id": "adapter", "medium": "mechanical", "direction": "bidirectional", "frame": "frame:funnel_seat",
                                        "meaning_zh": "布氏漏斗座（GuKo 上口）", "connection_constraints": ["漏斗管须穿过 GuKo；抽真空时 GuKo 压紧密封"]}}
    a.limitations_zh = ["外径、颈外径、高度、软管接头按 DWK 目录；壁厚 2.5 mm、颈内径 29 mm、锥形轮廓、侧口高度为假设。",
                        "GuKo 尺寸按 Deutsch & Neumann 2010041；它在颈口的坐深（3 mm）按外锥与颈内径相交计算，抽真空时的压缩未计。",
                        "锥形瓶外径 85 mm 超出 Franka 宽度：只能抓颈（不带漏斗时）。",
                        "侧口内孔未建模（实心橄榄头）；真空与滤液流量由宿主过滤模型计算。"]
    return a


# ================================================================================================ filter paper
def build_filter_paper() -> LabwareAsset:
    d, t, bw = 0.055, 1.8e-4, 0.087
    area = math.pi * d * d / 4
    disc = trimesh.creation.cylinder(radius=d / 2, height=t, sections=64)
    disc.apply_translation([0.0, 0.0, t / 2])
    t_col = 5e-4
    a = LabwareAsset("whatman_grade1_filter_55mm", "labware.whatman_grade1_filter_55mm", "Whatman 1 号定性滤纸 Ø55 mm（Cytiva 1001-055，100 张/盒）",
                     "Cytiva Whatman Grade 1 qualitative filter paper, 55 mm circles (1001-055), pack of 100", "consumables",
                     "labware.consumable.filter_paper", "passive", sources=pick("whatman_grade1_tds", "whatman_1001055", "robot_access"),
                     description_zh="Whatman 1 号定性滤纸（纤维素）55 mm 圆片：定量 87 g/m2、厚 180 µm、液体中颗粒截留 11 µm、Herzberg 过滤速度 150 s；"
                                    "铺在 Haldenwanger 127 C/1 布氏漏斗筛板上。")
    mass = bw * area
    a.add(Link("body", "滤纸", "截留固体（11 µm）；滤液透过", "纤维素滤纸圆片 Ø55 mm × 0.18 mm", visual=[(disc, PAPER_WHITE)],
               collision=[Prim("cylinder", [d / 2, t_col], [0.0, 0.0, t_col / 2])], mass_kg=mass, mass_evidence="documented",
               mass_note_zh="定量 87 g/m2 × 面积", material="cellulose", geometry_evidence="documented",
               geometry_note_zh="直径 55 mm、厚 180 µm 按 Cytiva；碰撞厚度加到 0.5 mm 便于物理稳定"))
    a.properties["_mass_sources"] = {"body": ["whatman_grade1_tds", "whatman_1001055"]}
    fr = top_down_frames(t / 2, t, d, yaw_free=True, contact_z=(0.0, t), note_zh="平铺的滤纸无法用 Franka 俯抓（指下没有空隙）")
    fr["grasp"]["franka_ok"] = False
    fr["grasp"]["franka_blocked_reason"] = "flat 0.18 mm paper lying on a surface: no finger clearance (place it from the pack with a suction cup / tweezers, or treat placing as a host action)"
    fr["center"] = frame([0.0, 0.0, t], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="上表面中心：在漏斗里时 = 漏斗 paper_seat + 厚度")
    a.labware = {
        "type_id": a.asset_type_id, "family": "filter_paper", "labware_class": "filter_paper", "fits": ["filter_paper_55mm", "buchner_funnel"],
        "maker": "Cytiva (Whatman)", "model": "Whatman Grade 1 qualitative filter paper, circles 55 mm", "catalogue_no": "1001-055",
        "diameter_m": d, "basis_weight_kg_m2": bw, "thickness_m": t, "particle_retention_m": 1.1e-5, "herzberg_flow_s": 150.0,
        "air_flow_s_per_100ml_in2": 13.0, "water_flow_ml_min": 57.0, "ash_fraction": 0.0006, "material": "cellulose", "pack_count": 100,
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "frames": fr, "empty_mass_kg": round(mass, 7), "franka_grasp_ok": False, "stands_upright": True, "closure": None,
        "fits_funnels": {"labware.haldenwanger_buchner_127c1_55mm": {"paper_on_plate": True, "covers_perforated_area": True, "plate_diameter_m": BU["cup_id"]}},
        "storage_note_zh": "盒装 100 张（包装盒未建模）；放耗材柜，保持干燥",
    }
    a.prop("body", "diameter_m", d, "m", "直径", "documented", ["whatman_1001055"])
    a.prop("body", "basis_weight_kg_m2", bw, "kg/m2", "定量 87 g/m2", "documented", ["whatman_grade1_tds"])
    a.prop("body", "thickness_m", t, "m", "厚度 180 µm", "documented", ["whatman_grade1_tds"])
    a.prop("body", "particle_retention_m", 1.1e-5, "m", "液体中颗粒截留 11 µm", "documented", ["whatman_grade1_tds"])
    a.prop("body", "herzberg_flow_s", 150.0, "s", "Herzberg 过滤速度 150 s", "documented", ["whatman_1001055"])
    a.prop("body", "pack_count", 100, "1", "每盒张数", "documented", ["whatman_1001055", "whatman_grade1_tds"])
    a.limitations_zh = ["性能数据为 Grade 1 的名义 / 典型值（Cytiva 数据表）；Herzberg 150 s 取自 Fisher 09-805B 列表。",
                        "单张圆片资产；100 张的包装盒未建模（库存 count 记账）。", "平铺的薄纸 Franka 无法俯抓（franka_ok = false），放滤纸作为宿主动作或用其他夹具。",
                        "润湿、吸液量与滤饼由宿主过滤模型记录。"]
    return a


# ================================================================================================ ice pan
ICE = dict(L=0.311, W=0.222, H=0.114, l=0.222, w=0.127, d=0.102)


def build_ice_pan() -> LabwareAsset:
    L, W, H, l, w, dd = ICE["L"], ICE["W"], ICE["H"], ICE["l"], ICE["w"], ICE["d"]
    floor = round(H - dd, 6)
    t_end, t_side = (L - l) / 2, (W - w) / 2
    outer = trimesh.creation.box([L, W, H])
    outer.apply_translation([0.0, 0.0, H / 2])
    cav = trimesh.creation.box([l, w, dd + 0.02])
    cav.apply_translation([0.0, 0.0, floor + (dd + 0.02) / 2])
    try:
        pan = outer.difference(cav)
    except Exception:
        pan = None
    col = [Prim("box", [L, W, floor], [0.0, 0.0, floor / 2]),
           Prim("box", [t_end, W, dd], [-(l / 2 + t_end / 2), 0.0, floor + dd / 2]), Prim("box", [t_end, W, dd], [l / 2 + t_end / 2, 0.0, floor + dd / 2]),
           Prim("box", [l, t_side, dd], [0.0, -(w / 2 + t_side / 2), floor + dd / 2]), Prim("box", [l, t_side, dd], [0.0, w / 2 + t_side / 2, floor + dd / 2])]
    if pan is None or not pan.is_watertight:
        pan = trimesh.util.concatenate([p.mesh() for p in col])
    vol = L * W * H - l * w * dd
    mass = vol * EVA_FOAM
    a = LabwareAsset("azenta_trucool_ice_pan_4l", "labware.azenta_trucool_ice_pan_4l", "Azenta TruCool 长方形冰盘 4 L（无盖，EVA 泡沫，BCS-113）",
                     "Azenta TruCool ice pan without lid, rectangle 4 l (EVA foam), BCS-113", "tools", "labware.tool.ice_bath", "passive",
                     sources=pick("azenta_trucool_4l", "evazote_ev50_k", "ice_pan_assumption", "robot_access"),
                     description_zh="Azenta TruCool 4 L 长方形冰盘（EVA 泡沫，-196 ~ +93 °C）：外形 311 × 222 × 114 mm，内腔 222 × 127 × 102 mm。"
                                    "固定在通风橱内做冰浴；50/100 mL 圆底瓶、100–250 mL 锥形瓶 / 烧杯放在 A、B（或单独放 C）位置。")
    a.add(Link("body", "冰盘", "盛碎冰 / 冰水，给反应瓶或结晶瓶降温", "闭孔 EVA 泡沫一体成型的保温盘", visual=[(pan, EVA_GREEN)], collision=col,
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"泡沫体积 {vol * 1e6:.0f} cm3 × 50 kg/m3（EV50 级 EVA 泡沫，假设）", material="eva_foam",
               geometry_evidence="documented", geometry_note_zh="外形 311×222×114、内腔 222×127×102 mm 按 Azenta；直壁为假设"))
    fits_small = ["labware.radleys_rr99070_rbf_50ml", "labware.radleys_rr99054_rbf_100ml", "labutopia.erlenmeyer_100ml", "labutopia.erlenmeyer_250ml",
                  "labutopia.beaker_50ml", "labutopia.beaker_100ml", "labutopia.beaker_150ml", "labutopia.beaker_250ml", "round_bottom_flask"]
    fits_center = fits_small + ["labutopia.beaker_600ml", "labutopia.erlenmeyer_500ml"]
    min_tcp = H - HAND_ABOVE_TCP_M + 0.005
    positions = [{"id": "A", "frame": "pos_A", "fits": fits_small, "max_footprint_diameter_m": 0.105, "excludes": ["C"], "base_z_m": floor},
                 {"id": "B", "frame": "pos_B", "fits": fits_small, "max_footprint_diameter_m": 0.105, "excludes": ["C"], "base_z_m": floor},
                 {"id": "C", "frame": "pos_C", "fits": fits_center, "max_footprint_diameter_m": 0.120, "excludes": ["A", "B"], "base_z_m": floor}]
    fr = top_down_frames(H / 2, H, W, yaw_free=False, contact_z=(0.0, H), note_zh="冰盘 311 × 222 mm：固定在通风橱内，不由 Franka 搬运")
    fr["grasp"]["franka_ok"] = False
    fr["pos_A"] = frame([-l / 4, 0.0, floor], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="A 位：容器底面中心 / 圆底瓶球底（−X 半边，容器直径 ≤ 105 mm）")
    fr["pos_B"] = frame([l / 4, 0.0, floor], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="B 位：+X 半边，容器直径 ≤ 105 mm")
    fr["pos_C"] = frame([0.0, 0.0, floor], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="C 位：中间单放一个容器（≤ 120 mm），与 A、B 互斥")
    fr["rim_center"] = frame([0.0, 0.0, H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="盘口中心")
    a_end, a_side, a_floor = 2 * w * dd, 2 * l * dd, l * w
    k = 0.0404
    ua = k * (a_end / t_end + a_side / t_side + a_floor / floor)
    a.labware = {
        "type_id": a.asset_type_id, "family": "ice_bath", "labware_class": "ice_bath", "fits": ["ice_bath", "fume_hood_floor"],
        "maker": "Azenta Life Sciences (TruCool)", "model": "TruCool ice pan without lid, rectangle 4 l, EVA foam",
        "catalogue_no": "BCS-113 (green) / BCS-113B (blue)",
        "outer": {"size_m": [L, W, H], "source_id": "azenta_trucool_4l"},
        "interior": {"shape": "box", "length_m": l, "width_m": w, "depth_m": dd, "floor_m": floor, "height_m": H, "radius_m": w / 2,
                     "note_zh": "内腔按厂家内尺寸建成直壁长方体（2.88 L）；厂家标称 4 L 见 catalogue_capacity_label_m3"},
        "nominal_capacity_m3": round(l * w * dd, 9), "brim_capacity_m3": round(l * w * dd, 9),
        "nominal_capacity_evidence": "computed from the documented inner dimensions (the catalogue's '4 liters' is more than the 2.88 L inner box: label kept separately)",
        "catalogue_capacity_label_m3": 0.004,
        "wall_material": "EVA foam (closed-cell ethylene-vinyl acetate), moulded", "wall_thickness_m": round(min(t_end, t_side), 5),
        "wall_thickness_detail_m": {"end_walls_x": round(t_end, 5), "side_walls_y": round(t_side, 5), "floor": round(floor, 5),
                                    "evidence": "computed: (outer - inner) / 2 from the documented sizes"},
        "insulation_conductivity_w_mk": k, "insulation_conductivity_source_id": "evazote_ev50_k",
        "wall_conductance_w_k": round(ua, 4),
        "wall_conductance_note_zh": "k × Σ(内表面积 / 壁厚)（端壁、侧壁、底）；敞口无盖，顶面换热另计",
        "temperature_range_c": [-196.0, 93.0],
        "positions": positions,
        "robot_access": {"min_grasp_tcp_z_m": round(min_tcp, 5),
                         "note_zh": "在盘内抓取容器时 TCP 须高于此值（手掌碰撞面在 TCP 上方 37 mm，须高出盘沿 5 mm）；圆底瓶在冰里需碎冰 / 夹子扶正（宿主或支架）"},
        "frames": fr, "empty_mass_kg": round(mass, 4), "franka_grasp_ok": False,
        "franka_blocked_reason": "311 x 222 mm pan (> 74 mm grip), fixed in the fume hood", "stands_upright": True, "closure": None,
        "storage_note_zh": "固定在通风橱内；冰 / 冰水量由宿主记录",
    }
    a.prop("body", "outer_size_m", [L, W, H], "m", "外形 L×W×H", "documented", ["azenta_trucool_4l"])
    a.prop("body", "inner_size_m", [l, w, dd], "m", "内腔 L×W×H", "documented", ["azenta_trucool_4l"])
    a.prop("body", "catalogue_capacity_m3", 0.004, "m3", "厂家标称 4 L", "documented", ["azenta_trucool_4l"])
    a.prop("body", "insulation_conductivity_w_mk", k, "W/(m K)", "EVA 泡沫导热系数（EV50 级）", "documented", ["evazote_ev50_k"])
    a.prop("body", "wall_thickness_m", [round(t_end, 5), round(t_side, 5), round(floor, 5)], "m", "端壁 / 侧壁 / 底厚（由内外尺寸算出）", "documented", ["azenta_trucool_4l"])
    a.contract_ports = {"bath": {"component_id": "body", "medium": "thermal", "direction": "bidirectional", "frame": "frame:rim_center",
                                 "meaning_zh": "冰浴：盘内冰水与容器换热", "connection_constraints": ["冰量、温度与换热由宿主冰浴模型计算"]}}
    a.limitations_zh = ["外形与内腔尺寸按 Azenta；厂家标称 4 L 大于内腔长方体 2.88 L（可能是斜壁的满口容积），这里按直壁内腔建模，标称值单独保留。",
                        "EVA 泡沫牌号与密度未公布：导热系数取 Zotefoams Evazote EV50（≈0.040 W/m·K），质量按 50 kg/m3 估算。",
                        "不由 Franka 搬运；A/B/C 位的布局与可放容器为按内腔尺寸给出的建议。"]
    return a


# ================================================================================================ watch glass
WG = dict(d=0.060, Rc=0.058, t=0.00125)


def build_watch_glass() -> LabwareAsset:
    d, Rc, t = WG["d"], WG["Rc"], WG["t"]
    a_o = d / 2
    h_o = Rc - math.sqrt(Rc * Rc - a_o * a_o)
    Ri = Rc - t
    a_i = math.sqrt(Ri * Ri - (Rc - h_o) ** 2)
    h_i = h_o - t
    th_o = math.asin(a_o / Rc)
    th_i = math.asin(a_i / Ri)
    outer = _arc(Rc, Rc, 0.0, th_o, 14)
    inner = [(a_i, h_o)] + _arc(Ri, Rc, th_i, 0.0, 14)[1:]
    outer[0], inner[-1] = (0.0, 0.0), (0.0, t)
    outer[-1] = (a_o, h_o)
    mesh = revolve(outer + inner, sections=64)
    mass = mesh.volume * BORO
    cap = math.pi * h_i * h_i * (3 * Ri - h_i) / 3
    tc = 0.0015
    rim_pts = [p for p in _arc(Rc, Rc, 0.0, th_o, 9) if p[0] >= 0.007]
    col = [Prim("cylinder", [rim_pts[0][0] + 0.0005, tc], [0.0, 0.0, tc / 2])]
    col += _segments_rings(rim_pts, tc, 12)
    a = LabwareAsset("duran_watch_glass_60mm", "labware.duran_watch_glass_60mm", "DURAN 表面皿 Ø60 mm（熔边，DIN 12341，21 321 34 04）",
                     "DWK DURAN watch glass dish, fused rim, 60 mm (21 321 34 04)", "glassware", "labware.container.watch_glass", "passive",
                     sources=pick("duran_watch_glass", "din12341_curvature", "watch_glass_assumption", "iso3585", "robot_access"),
                     description_zh=f"DURAN 表面皿 Ø60 mm（熔边，DIN 12341）：Franka 可抓的最大 DURAN 规格（下一档 80 mm）。DIN 12341 曲率半径 58 mm → "
                                    f"拱高 {h_o * 1000:.2f} mm，内腔约 {cap * 1e6:.1f} mL；用来晾干并称量滤饼。")
    a.add(Link("body", "表面皿", "盛放滤饼晾干、称量", "硼硅玻璃 3.3 球冠形浅皿，熔边", visual=[(mesh, GLASS_CLEAR)], collision=col,
               solid_collision=[Prim("cylinder", [a_o, h_o], [0.0, 0.0, h_o / 2])], mass_kg=mass, mass_evidence="assumption",
               mass_note_zh=f"建模玻璃体积 {mesh.volume * 1e6:.2f} cm3 × 2230 kg/m3（壁厚 1.25 mm 为假设）", material="borosilicate_3_3",
               geometry_evidence="documented", geometry_note_zh="直径 60 mm 按 DWK；曲率半径 58 mm 按 DIN 12341 表；壁厚为假设"))
    z_g = max(TIP_BELOW_TCP_M + 0.0006, h_o * 0.6)
    fr = top_down_frames(z_g, h_o, d, yaw_free=True, contact_z=(0.0, h_o),
                         note_zh="俯抓边沿（Ø60 mm ≤ 74 mm）：指尖几乎贴台面 / 秤盘，捏住熔边；装滤饼后保持水平")
    fr["center"] = frame([0.0, 0.0, t], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="凹面最低点：滤饼放在这里")
    fr["pour_lip"] = frame([a_o, 0.0, h_o], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧边沿")
    fr["seat"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="凸面最低点 = 资产原点（放在台面 / 秤盘上）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "watch_glass", "labware_class": "watch_glass", "fits": ["watch_glass", "balance_pan"],
        "maker": "DWK Life Sciences (DURAN)", "model": "DURAN watch glass dish with fused rim, 60 mm, DIN 12341", "catalogue_no": "21 321 34 04",
        "diameter_m": d, "depth_m": round(h_o, 6), "depth_evidence": "computed: sagitta of the DIN 12341 curvature radius 58 mm over 60 mm",
        "inner_depth_m": round(h_i, 6), "curvature_radius_m": Rc, "wall_thickness_m": t,
        "nominal_capacity_m3": round(cap, 10), "nominal_capacity_evidence": "computed: spherical cap of the inner surface up to the rim",
        "brim_capacity_m3": round(cap, 10),
        "interior": {"shape": "spherical_cap", "radius_m": round(a_i, 5), "curvature_radius_m": round(Ri, 5), "depth_m": round(h_i, 6),
                     "floor_m": t, "height_m": round(h_o, 6), "note_zh": "球冠形凹面：radius_m = 边沿处内半径"},
        "outer": {"diameter_m": d, "height_m": round(h_o, 6), "source_id": "duran_watch_glass"},
        "frames": fr, "empty_mass_kg": round(mass, 6), "franka_grasp_ok": True, "stands_upright": True, "closure": None,
        "sizes_in_series_m": [0.040, 0.050, 0.060, 0.080, 0.100, 0.125, 0.150, 0.200, 0.250],
        "storage_note_zh": "耗材柜；称量前放在干燥器或烘箱中恒重（宿主记录）",
    }
    a.prop("body", "diameter_m", d, "m", "直径", "documented", ["duran_watch_glass"])
    a.prop("body", "curvature_radius_m", Rc, "m", "曲率半径（DIN 12341 表）", "documented", ["din12341_curvature"])
    a.prop("body", "depth_m", round(h_o, 6), "m", "拱高（由直径与曲率半径算出）", "documented", ["duran_watch_glass", "din12341_curvature"])
    a.prop("body", "wall_thickness_m", t, "m", "壁厚（假设）", "assumption", ["watch_glass_assumption"])
    a.contract_ports = {"dish": {"component_id": "body", "medium": "mechanical", "direction": "bidirectional", "frame": "frame:center",
                                 "meaning_zh": "放滤饼 / 固体", "connection_constraints": ["刮取 / 转移固体与干燥失重由宿主记账"]}}
    a.limitations_zh = ["直径与型号按 DWK；拱高由 DIN 12341 曲率半径（58 mm，取自按 DIN 12341 制造的同尺寸表面皿表）计算；" f"壁厚 1.25 mm 为假设，质量由此计算（约 {mass * 1000:.1f} g）。",
                        "熔边未单独建模（平边沿）；碰撞壁厚 1.5 mm。"]
    return a


BUILDERS = {
    "radleys_rr99070_rbf_50ml": lambda: build_rbf(50),
    "radleys_rr99054_rbf_100ml": lambda: build_rbf(100),
    "witeg_cork_ring_80mm": build_cork_ring,
    "haldenwanger_buchner_127c1_55mm": build_buchner,
    "duran_filter_flask_250ml": build_filter_flask,
    "whatman_grade1_filter_55mm": build_filter_paper,
    "azenta_trucool_ice_pan_4l": build_ice_pan,
    "duran_watch_glass_60mm": build_watch_glass,
}
