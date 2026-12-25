"""Rotary-evaporator glass for the IKA RV 10 digital V (2026-10-26): the flasks the robot mounts on the rotavap.

* labware.ika_rv10_82_evaporating_flask_250ml - IKA RV 10.82 evaporating flask, NS 29/32, 250 mL (IKA no. 0003740300): goes
  directly on the RV 10.1 vapour duct (NS 29/32 cone, manual p.25).
* labware.ika_rv10_101_receiving_flask_250ml - IKA RV 10.101 receiving flask, KS 35/20, 250 mL (IKA no. 0003742300): the
  flask on the condenser outlet (spherical joint 35/20 with the RV 10 clamp, manual p.25).

The Radleys 50 / 100 mL flasks (glassware.py, B24/29) go on the vapour duct through a DWK DURAN expansion adapter (socket NS
29/32, cone NS 24/29, cat. 28 654 82 01) that stays with the rotavap; the adapter is an instrument accessory (named by the world
bridge chemlab/chemlab/world/bridges_rv10.py), not a separate asset here.

IKA publishes catalogue numbers, joints and capacities but no flask dimensions: the bulb is the 250 mL round-bottom flask of
DIN EN ISO 4797 (outer diameter 85 mm, Lenz-Laborglas DURAN 250 mL NS 29/32 listing); heights, neck diameters and walls are
assumptions (``ika_glass_assumption``).  Both flasks are round-bottom flasks (family round_bottom_flask): they do not stand,
they hang on the rotavap's joints or sit in a cork ring.  Isaac/USD conversion is a later step.

Register (lead): add "rotavap_glass" to the module list in build_labware.registries().
"""
from __future__ import annotations

import math

import numpy as np

from glassware import (BORO, FINGER_PAD_HALF_M, GLASS_CLEAR, _arc, _segments_rings, _vol_table)
from labware_kit import (HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, fill_height, frame, profile_volume, revolve, ring_boxes,
                         top_down_frames)
from sources import SOURCES

ACCESS = "accessed 2026-10-26"
LOCAL_SOURCES = {
    "ika_rv10_manual_glass": {
        "kind": "manufacturer",
        "reference": "IKA RV 10 basic / RV 10 digital operating instructions, doc. 36 785 00 (2009), public copy https://www.nist.gov/document/e136evaporatormanualpdf (local references/manuals/ika_rv10_digital_v, never published)",
        "locator": "printed p.25-26 'Accessories': RV 10.82 NS 29/32 evaporator piston 250 ml; RV 10.101 KS 35/20 receiving flask 250 ml; "
                   "RV 10.1 NS 29/32 vertical glassware; p.24: flask filled at most half; max. load 3 kg",
        "note": "catalogue numbers, joints and capacities of the IKA rotary-evaporator flasks",
        "licence": "facts (page references)"},
    "ika_rv10_82_listing": {
        "kind": "manufacturer",
        "reference": "LabFriend, 'IKA Evaporating Flask RV 10.82 NS 29/32, 250 ml, for RV 10' (https://www.labfriend.co.nz/evaporating-flask-rv-1082-ns-2932-250-ml-for-rv-10)",
        "locator": "product specifications: ground size NS29/32, borosilicate, nominal capacity 250 ml, type RV 10.82; IKA no. 0003740300",
        "note": "IKA article number and joint, read from the distributor listing as indexed by a web search, " + ACCESS,
        "licence": "facts"},
    "ika_rv10_101_listing": {
        "kind": "manufacturer",
        "reference": "LabFriend, 'IKA Receiving Flasks RV 10.101 250 ml, KS 35/20, for RV 10' (https://www.labfriend.co.nz/receiving-flasks-rv-10101-250-ml-ks-3520-for-rv-10)",
        "locator": "product specifications: ground size KS35/20, borosilicate 3.3, nominal capacity 250 ml; IKA no. 0003742300 (LabFriend 6.237 511)",
        "note": "IKA article number and joint, read from the distributor listing as indexed by a web search, " + ACCESS,
        "licence": "facts"},
    "iso4797_250ml": {
        "kind": "manufacturer",
        "reference": "Lenz-Laborglas round bottom flask 250 mL, NS 29/32, DURAN, DIN EN ISO 4797 (LabFriend listing https://www.labfriend.co.nz/round-bottom-flasks-250-ml-ns-2932-duran)",
        "locator": "diameter 85 mm, one neck, NS 29/32, standard DIN EN ISO 4797",
        "note": "bulb outer diameter of a 250 mL round-bottom flask with NS 29/32 joint, used for both IKA 250 mL flasks (IKA publishes no size); " + ACCESS,
        "licence": "facts"},
    "iso383_29_32": {
        "kind": "publication",
        "reference": "ISO 383:1976 Laboratory glassware - Interchangeable conical ground joints (DIN 12242)",
        "locator": "size 29/32: diameter at the large end 29.2 mm, ground length 32 mm, taper 1:10 (small end 26.0 mm)",
        "note": "socket bore of the evaporating flask",
        "licence": "facts"},
    "iso641_35_20": {
        "kind": "publication",
        "reference": "ISO 641:1975 Laboratory glassware - Interchangeable spherical ground joints",
        "locator": "size S 35/20: ball diameter 35 mm, bore 20 mm",
        "note": "spherical socket and bore of the receiving flask",
        "licence": "facts"},
    "ika_glass_assumption": {
        "kind": "assumption",
        "reference": "IKA rotary-evaporator flask heights, neck diameters and walls (not published)",
        "locator": "engineering values for a 250 mL round-bottom flask: height 135 mm (evaporating) / 125 mm (receiving), neck OD 34 mm / 24 mm, wall 1.8 mm",
        "note": "assumption", "licence": "n/a"},
}
SOURCE_IDS = ("iso3585", "robot_access")


def _sources(*ids):
    out = {}
    for i in ids:
        out[i] = LOCAL_SOURCES[i] if i in LOCAL_SOURCES else SOURCES[i]
    return out


R_250 = 0.0425                       # bulb outer radius, DIN EN ISO 4797 250 mL (85 mm)
WALL = 0.0018                        # assumption
FLASKS = {
    "evaporating": dict(slug="ika_rv10_82_evaporating_flask_250ml", cat="RV 10.82", ika_no="0003740300", H=0.135, neck_od=0.034,
                        joint="NS 29/32", listing="ika_rv10_82_listing", joint_src="iso383_29_32",
                        fits=["round_bottom_flask", "round_bottom_flask_250ml", "rv10_evaporating_flask", "cork_ring"],
                        name_zh="IKA RV 10.82 旋蒸蒸发瓶 250 mL（NS 29/32）", name_en="IKA RV 10.82 evaporating flask, NS 29/32, 250 ml"),
    "receiving": dict(slug="ika_rv10_101_receiving_flask_250ml", cat="RV 10.101", ika_no="0003742300", H=0.125, neck_od=0.024,
                      joint="KS 35/20", listing="ika_rv10_101_listing", joint_src="iso641_35_20",
                      fits=["round_bottom_flask", "round_bottom_flask_250ml", "rv10_receiving_flask", "cork_ring"],
                      name_zh="IKA RV 10.101 旋蒸接收瓶 250 mL（KS 35/20 球磨口）", name_en="IKA RV 10.101 receiving flask, KS 35/20, 250 ml"),
}
NS2932_TOP_R, NS2932_BOT_R, NS2932_L = 0.0146, 0.0130, 0.032     # ISO 383 29/32 socket bore
KS_BALL_R, KS_BORE_R, KS_CUP_OD_R = 0.0175, 0.010, 0.021          # ISO 641 S35/20 socket; cup outer radius assumption


def geometry(kind: str) -> dict:
    s = FLASKS[kind]
    R, H, t = R_250, s["H"], WALL
    r_no = s["neck_od"] / 2
    th_j = math.pi - math.asin(r_no / R)
    z_j = R - R * math.cos(th_j)
    Ri = R - t
    if kind == "evaporating":
        r_bore = NS2932_BOT_R
        th_ji = math.pi - math.asin(r_bore / Ri)
        z_ji = R - Ri * math.cos(th_ji)
        outer = _arc(R, R, 0.0, th_j, 18) + [(r_no, H)]
        inner = [(NS2932_TOP_R, H), (NS2932_BOT_R, H - NS2932_L)] + _arc(Ri, R, th_ji, 0.0, 18)
    else:
        r_bore = KS_BORE_R
        th_ji = math.pi - math.asin(r_bore / Ri)
        z_ji = R - Ri * math.cos(th_ji)
        z_cup = H - math.sqrt(KS_BALL_R ** 2 - KS_BORE_R ** 2)          # where the spherical socket meets the bore
        outer = _arc(R, R, 0.0, th_j, 18) + [(r_no, z_cup - 0.006), (KS_CUP_OD_R, z_cup), (KS_CUP_OD_R, H)]
        cup = [(KS_BALL_R * math.sin(a), H - KS_BALL_R * math.cos(a)) for a in np.linspace(math.pi / 2, math.asin(KS_BORE_R / KS_BALL_R), 8)]
        inner = cup + _arc(Ri, R, th_ji, 0.0, 18)                         # the cup ends at (bore, z_cup); the bore runs down to the bulb
    outer[0] = (0.0, 0.0)
    inner[-1] = (0.0, t)
    return dict(R=R, H=H, t=t, Ri=Ri, r_no=r_no, r_bore=r_bore, z_j=z_j, z_ji=z_ji, th_j=th_j, outer=outer, inner=inner)


def _ks_socket_rings(g: dict, r_no: float, H: float, n: int = 12, slices: int = 4) -> list:
    """The receiving flask's neck and its ISO 641 S 35/20 spherical socket as wall-ring boxes (labware 11-02: the collision was one straight
    neck tube up to the rim, 1 mm thick at r 10.9 - 11.9 mm inside the 35 mm cup, so a ball joint could not seat): the neck tube up to the
    flare (inner = the 20 mm bore), the flare to the cup's outer O 42 in slices (outer = the slice's smaller radius), the cup in slices
    with the outer face on O 42 and the inner face on the sphere at the slice top (its edges lie on the sphere: the ball seats where it
    should; never inside its path)."""
    z_cup = H - math.sqrt(KS_BALL_R ** 2 - KS_BORE_R ** 2)
    z_fl = z_cup - 0.006
    out = ring_boxes(r_no, g["z_j"], r_no, z_fl, max(r_no - KS_BORE_R, 0.002), 12)
    for k in range(2):                                            # the flare: outer r_no -> KS_CUP_OD_R
        z0, z1 = z_fl + k * (z_cup - z_fl) / 2, z_fl + (k + 1) * (z_cup - z_fl) / 2
        r_out = r_no + (KS_CUP_OD_R - r_no) * (k / 2)
        out += ring_boxes(r_out, z0, r_out, z1, r_out - KS_BORE_R, n)
    for k in range(slices):                                       # the cup: inner on the sphere centred at (0, H)
        z0, z1 = z_cup + k * (H - z_cup) / slices, z_cup + (k + 1) * (H - z_cup) / slices
        r_in = math.sqrt(max(KS_BALL_R ** 2 - (H - z1) ** 2, 0.0))
        out += ring_boxes(KS_CUP_OD_R, z0, KS_CUP_OD_R, z1, max(KS_CUP_OD_R - r_in, 0.0015), n)
    return out


def build(kind: str) -> LabwareAsset:
    s = FLASKS[kind]
    g = geometry(kind)
    R, H, t, r_no = g["R"], g["H"], g["t"], g["r_no"]
    src = _sources("ika_rv10_manual_glass", s["listing"], "iso4797_250ml", s["joint_src"], "ika_glass_assumption", *SOURCE_IDS)
    what = "蒸发瓶（装在旋转接头上）" if kind == "evaporating" else "接收瓶（接在冷凝器出口）"
    a = LabwareAsset(s["slug"], f"labware.{s['slug']}", s["name_zh"], s["name_en"], "glassware", "labware.container.round_bottom_flask",
                     "passive", sources=src,
                     description_zh=(f"IKA {s['cat']}（IKA 货号 {s['ika_no']}）：RV 10 旋转蒸发仪的 {what}，{s['joint']} 磨口，250 mL，硼硅玻璃 3.3"
                                     f"（说明书 p.25）。IKA 不公布尺寸：球外径取 DIN EN ISO 4797 的 250 mL 圆底瓶（85 mm），总高 {H * 1000:.0f} mm、"
                                     f"颈外径 {s['neck_od'] * 1000:.0f} mm、壁厚 1.8 mm 为假设。"))
    if kind == "receiving":
        a.asset_version = "1.0.1"   # fix (labware 11-02): the KS 35/20 socket cup in the collision (was a straight neck tube to the rim)
    body_mesh = revolve(g["outer"] + g["inner"], sections=64)
    arc_pts = [p for p in _arc(R, R, 0.0, g["th_j"], 12) if p[0] >= 0.006]
    col = [Prim("cylinder", [arc_pts[0][0] + 0.0005, max(t, arc_pts[0][1])], [0.0, 0.0, max(t, arc_pts[0][1]) / 2])]
    col += _segments_rings(arc_pts, max(t, 0.0015), 16)
    if kind == "evaporating":
        col += ring_boxes(r_no, g["z_j"], r_no, H, max(r_no - g["r_bore"], 0.002), 12)
    else:
        col += _ks_socket_rings(g, r_no, H)
    mass = body_mesh.volume * BORO
    a.add(Link("body", "烧瓶", "盛放待蒸发的溶液（蒸发瓶）或收集冷凝液（接收瓶）；颈部可抓取，磨口接在旋蒸上",
               f"硼硅玻璃 3.3 圆底瓶，球外径 {2 * R * 1000:.0f} mm，{s['joint']}",
               visual=[(body_mesh, GLASS_CLEAR)], collision=col,
               solid_collision=[Prim("sphere", [R], [0.0, 0.0, R]), Prim("cylinder", [r_no, H - g["z_j"]], [0.0, 0.0, (H + g["z_j"]) / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模玻璃体积 {body_mesh.volume * 1e6:.1f} cm3 × 2230 kg/m3（壁厚为假设）",
               material="borosilicate_3_3", geometry_evidence="assumption",
               geometry_note_zh="球外径按 DIN EN ISO 4797 250 mL（85 mm）；总高、颈外径、壁厚为假设；磨口内形按 ISO 383 / ISO 641"))
    interior = [(r, z) for r, z in reversed(g["inner"])]
    brim = profile_volume(interior + [(0.0, H)])
    nominal = 2.5e-4
    z_g = H - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, H, s["neck_od"], yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh=f"俯抓瓶颈（外径 {s['neck_od'] * 1000:.0f} mm；球体不能自立：挂在旋蒸接头上或放软木圈）")
    fr["seat"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="球底最低点 = 资产原点")
    fr["bulb_center"] = frame([0.0, 0.0, R], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="球心")
    fr["mouth"] = frame([0.0, 0.0, H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{s['joint']} 磨口口部中心（接旋蒸）")
    fr["pour_lip"] = frame([r_no, 0.0, H], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧瓶口外缘：倾倒时的最低点")
    a.labware = {
        "type_id": a.asset_type_id, "family": "round_bottom_flask", "labware_class": "round_bottom_flask", "fits": list(s["fits"]),
        "maker": "IKA", "model": s["name_en"], "catalogue_no": s["cat"], "maker_article_no": s["ika_no"],
        "joint": s["joint"], "joint_detail": ("ISO 383 conical socket 29/32: goes on the RV 10.1 vapour duct (NS 29/32 cone)" if kind == "evaporating"
                                              else "ISO 641 spherical socket S 35/20: held on the condenser outlet ball with the RV 10 clamp"),
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (IKA catalogue name, manual p.25)",
        "working_volume_m3": 1.25e-4 if kind == "evaporating" else None,
        "working_volume_note": "evaporating flask filled at most half its volume (RV 10 manual p.24)" if kind == "evaporating" else None,
        "brim_capacity_m3": round(brim, 9),
        "outer": {"bulb_diameter_m": 2 * R, "height_m": H, "neck_outer_diameter_m": s["neck_od"], "source_id": "iso4797_250ml",
                  "evidence": "documented bulb; height and neck assumption"},
        "interior": {"shape": "sphere_neck", "sphere_radius_m": round(g["Ri"], 5), "sphere_center_z_m": R,
                     "neck_radius_m": g["r_bore"], "neck_length_m": round(H - g["z_ji"], 5), "neck_bottom_z_m": round(g["z_ji"], 5),
                     "radius_m": round(g["Ri"], 5), "floor_m": t, "height_m": H,
                     "nominal_fill_height_m": round(fill_height(interior, nominal), 5),
                     "volume_table_m_ml": _vol_table(interior, t, H), "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "note_zh": "球 + 颈：液位 → 体积用 volume_table（高度 m → mL）"},
        "frames": fr, "empty_mass_kg": round(mass, 5), "mass_evidence": "computed from the modelled glass volume (wall thickness assumed)",
        "franka_grasp_ok": True, "stands_upright": False, "closure": None,
        "instrument_fit": {"instrument.ika_rv10_digital_v": {
            "slot": "flask" if kind == "evaporating" else "receiver",
            "source": "RV 10 manual p.25 (accessories: RV 10.1 NS 29/32 glassware, evaporating and receiving flasks)",
            "note_zh": "chemlab 世界桥 bridges_rv10.py：蒸发瓶装在旋转接头（槽 flask），接收瓶接在冷凝器出口（槽 receiver）"}},
        "storage_note_zh": "空瓶放玻璃器皿柜 / 台面软木圈；接收瓶通常一直接在旋蒸冷凝器上",
    }
    a.prop("body", "bulb_outer_diameter_m", 2 * R, "m", "球外径（DIN EN ISO 4797 250 mL）", "documented", ["iso4797_250ml"])
    a.prop("body", "height_m", H, "m", "总高（假设）", "assumption", ["ika_glass_assumption"])
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称容量", "documented", ["ika_rv10_manual_glass", s["listing"]])
    a.prop("body", "joint", s["joint"], "1", "磨口规格", "documented", ["ika_rv10_manual_glass", s["listing"], s["joint_src"]])
    a.prop("body", "wall_thickness_m", t, "m", "壁厚（假设）", "assumption", ["ika_glass_assumption"])
    a.prop("body", "brim_capacity_m3", round(brim, 9), "m3", "建模内腔满口容量", "assumption", ["ika_glass_assumption"])
    a.contract_ports = {"mouth": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:mouth",
                                  "meaning_zh": f"{s['joint']} 瓶口：装溶液 / 收冷凝液、倒出、接旋蒸",
                                  "connection_constraints": ["倾倒属于机器人技能，转移量由宿主物质账本记录",
                                                             "装在旋蒸上时由 chemlab 世界桥记录蒸发与冷凝"]}}
    a.limitations_zh = [
        "IKA 不公布烧瓶尺寸：球外径取 DIN EN ISO 4797 250 mL 圆底瓶（85 mm）；总高、颈外径、壁厚为假设。",
        "圆底瓶不能自立（stands_upright = false）：挂在旋蒸接头 / 冷凝器上，或放软木圈。",
        ("NS 29/32 磨口内形按 ISO 383；旋蒸的夹子（Keck clip）未建模。" if kind == "evaporating" else
         "KS 35/20 球磨口杯按 ISO 641 的球径 / 孔径简化为旋转体；旋蒸的球磨口夹未建模。"),
        "model.urdf 为壁环盒碰撞（可装粒子液体）；model_solid.urdf 为球 + 颈实心碰撞（只记账时用）。"]
    return a


BUILDERS = {
    FLASKS["evaporating"]["slug"]: lambda: build("evaporating"),
    FLASKS["receiving"]["slug"]: lambda: build("receiving"),
}
