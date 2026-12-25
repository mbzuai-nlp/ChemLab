"""Reflux parts of the Radleys Mya 4 (2026-10-27): what a round-bottom flask needs to reflux in the Mya 4.

* labware.radleys_rr99918_1_reflux_tube - Radleys B24/29 Reflux Tube + Connecting Set RR99918/1 (RR99918 = pack of 6): the
  standard reflux tube a standard Carousel 6 Plus round-bottom flask (RR99070 50 mL, RR99054 100 mL; glassware.py) needs to be
  connected to the Mya 4 Reflux Head (Mya 4 manual issue 16, printed p.58-61).  Its Rodaviss B24/29 cone goes into the flask
  neck; the red connecting cap screws onto the flask thread.  In the Reflux Head the tube is actively cooled and acts as the
  condenser (p.58); the Easy-On cap seals on its outside (24 mm O-ring, p.64).  It fits standard RBFs only (p.58).
* labware.radleys_mya4_reflux_insert - one of the four reflux inserts of the Mya 4 Reflux Head RR40402: the removable front
  piece of each zone's bore in the head (manual p.21 'Front of Reflux Head: Inert gas outlet, Reflux Insert'; p.35 photo: pulled
  out by its knob).  The glassware with its reflux tube is angled into the zone with the insert out (p.69 step 6), and "it is
  very important to ensure that all of the reflux inserts are inserted and fully seated" for refluxing (p.35).  Radleys does not
  sell it separately (component catalogue Oct 2023 p.8 lists RR40402 with connectors and bolts only): it is a part of the head.

The chemlab world (chemlab/chemlab/world/process_bridges.py Mya4Bridge, world/robot.py) reads family 'reflux_tube' /
'mya4_reflux_insert', the tube's joint and the flasks it fits.

Documented: identities, catalogue numbers and pack sizes, materials, the B24/29 Rodaviss cone (ISO 383 24/29 sizes, manual
p.60: interchangeable with 1:10 tapered joints), the 24 mm tube O.D. (the Easy-On cap seals on the tube's outside with the 24 mm
cap O-ring: manual p.64, catalogue p.26 RR98060).  Not published, therefore stated assumptions: the tube length and the
connecting-cap size (measured on the maker's catalogue photo p.27, scaled by the 24 mm tube O.D.; cross-checked on the manual
p.59 photo of the tube on a 250 mL flask scaled by its 85 mm bulb), the glass wall, the reflux insert's block size (manual p.35
photo, relative to the tube) and every mass (modelled volume x density).  Manufacturer documents read on this machine are not
copied.  No Isaac/USD conversion here.

Register (lead-authorised): "reflux_ware" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from glassware import BORO, FINGER_PAD_HALF_M, GLASS_CLEAR
from labware_kit import (FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, frame, revolve, ring_boxes,
                         top_down_frames)
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-27"
MYA4_MANUAL = "Chemistry-Sim/references/manuals/radleys_mya4/operating_manual__mya4_instructions_issue16.pdf (printed page numbers)"
PBT = 1310.0                        # polybutylene terephthalate, unfilled (typical 1.30-1.31 g/cm3), the connecting cap (assumption)
ALUMINIUM = 2700.0                  # the Reflux Head is anodised aluminium (catalogue p.8); the insert taken as the same metal
STAINLESS = 7900.0                  # the insert's knob (polished steel in the p.35 photo), assumption
CAP_RED = (0.80, 0.10, 0.08, 1.0)
ALU_GREY = (0.74, 0.75, 0.77, 1.0)
STEEL = (0.82, 0.82, 0.80, 1.0)

LOCAL = {
    "mya4_component_catalogue_2023": {
        "kind": "manufacturer",
        "reference": "Radleys, Mya 4 Reaction Station Component Catalogue, October 2023 (manufacturer PDF hosted by Heidolph, "
                     "https://prod.heidolph.com/_default_upload_bucket/Mya%204%20Component%20Catalogue.pdf; read on this machine, not copied)",
        "locator": "p.27 'Reflux Tubes': RR99918/1 B24/29 Reflux Tube + Connecting Set - material borosilicate glass, PBT, polypropylene & "
                   "nitrile; connections B24/29, Quick-Thread; pack qty 1; RR99918 same, pack qty 6; RR99044 B24/29 Rodaviss Connecting Set "
                   "(PBT, polypropylene & nitrile, pack 10); product photo of RR99918/1 (tube, red connecting cap, cone). p.8 'Reflux & "
                   "Manifold Heads': RR40402 Mya 4 Reflux Head 500 x 250 x 70 mm, anodised aluminium, 8.8 kg, includes 1 x RR40829, "
                   "2 x RR95525 quick-release connectors, 1 x RR40830 securing bolts (no separate reflux-insert part). p.26: RR98060 "
                   "O-rings for caps, nitrile 24 mm. p.43-44 compatibility guide: RR99070 50 ml / RR99054 100 ml reaction flasks -> "
                   "inserts RR40436 / RR40438 (" + ACCESS + ")",
        "note": "Identity, pack, materials and joints of the standard reflux tube; the Reflux Head part list (the reflux inserts are part of RR40402).",
        "licence": "facts"},
    "mya4_manual_reflux": {
        "kind": "manufacturer",
        "reference": "Radleys Mya 4 Reaction Station Instructions, October 2023 Issue 16 (local copy " + MYA4_MANUAL + ", never published)",
        "locator": "p.19: a head is required (unless only vials/tubes are used) to let the glassware stand securely, distribute inert gas, "
                   "minimise solvent evaporation and allow refluxing; p.21 photo 'Front of Reflux Head: Inert gas outlet, Reflux Insert'; "
                   "p.23: coolant flow in the Reflux Head is essential for refluxing; p.35: 'When using the Reflux Head, it is very important "
                   "to ensure that all of the reflux inserts are inserted and fully seated' (photo: insert pulled out by its knob, flask "
                   "with red connecting cap below the head); p.58: to connect RBFs to the Reflux Head you need a reflux tube; with the "
                   "Reflux Head it is actively cooled and acts as a condenser; standard reflux tube fits standard RBFs only; p.59-61: a "
                   "standard RBF needs the standard reflux tube RR99918/1 with a Rodaviss joint (cone through the red connecting cap, "
                   "O-ring over the cone shoulder, black loosening ring, cone into the flask neck, cap screwed onto the flask thread; "
                   "removal: unscrew the cap back onto the loosening ring); p.64: the Easy-On cap screws onto the tube, its nitrile "
                   "O-ring seals on the outside of the tube (RR98060 caps 24 mm); p.69 step 6: place the assembled glassware into the "
                   "insert - angle it as you place it, before standing upright",
        "note": "The reflux rule of the chemlab world and the parts it needs (page references only).",
        "licence": "facts (page references)"},
    "radleys_range_rr99918": {
        "kind": "manufacturer",
        "reference": "Radleys, Carousel 6 Plus glassware and accessories (https://www.radleys.com/range/carousel-6-plus-glassware-and-accessories/)",
        "locator": "'Standard Flasks and Reflux Tubes': RR99918 B24/29 Reflux Tube + Connecting Set, Pack 6; 'Flasks feature a B24/B29 "
                   "Rodaviss joint for connection to the detachable Reflux Tube'; 'Reflux Tubes feature a quick-thread for an excellent gas "
                   "tight seal up to 1 psi'; 'Flasks are NOT supplied with reflux tubes or PTFE caps' (" + ACCESS + ")",
        "note": "Catalogue number and pack of the tube on the maker's range page.",
        "licence": "facts"},
    "sls_fla1270": {
        "kind": "manufacturer",
        "reference": "Scientific Laboratory Supplies, 'Radleys B24/29 Reflux Tube with Connecting Set', FLA1270 "
                     "(https://www.scientificlabs.com/en/product/condensers/FLA1270)",
        "locator": "listing data: supplier part number RR99918, unit PK6, GBP 442.00 per pack, 'for use in conjunction with Radleys "
                   "Carousel 6 reaction stations' (" + ACCESS + ")",
        "note": "Distributor listing (kind: the maker's product as sold) confirming the part number of the six-pack.",
        "licence": "facts"},
    "reflux_tube_photo_estimate": {
        "kind": "assumption",
        "reference": "lengths of the RR99918/1 tube and cap (not published)",
        "locator": "measured on the maker's product photo (component catalogue p.27, 600 dpi): tube 104 px wide = 24 mm O.D. -> 0.231 mm/px; "
                   "overall length 509 px = 117 mm; red connecting cap 167 x 108 px = 38.5 x 25 mm; cone below the cap 75 px = 17 mm; "
                   "glass above the cap 326 px = 75 mm. Cross-check on the manual p.59 photo (RR99918 on a RR99041 250 mL flask, scaled by "
                   "its 85 mm bulb, DIN ISO 1773 / ISO 4797 250 mL): tube 23.8 mm, cap 38.5 mm. Glass wall 2.0 mm, cone wall 1.8 mm, "
                   "cap inner bore 29.6 mm (clears the 29 mm flask neck, glassware.py RBF_NECK_OD) and PBT 1310 kg/m3 are assumptions.",
        "note": "assumption", "licence": "n/a"},
    "mya4_reflux_insert_estimate": {
        "kind": "assumption",
        "reference": "size and mass of a Mya 4 Reflux Head reflux insert (not published, not sold separately)",
        "locator": "estimated on the manual p.35 photo (insert pulled out of the head, next to a flask with its 24 mm reflux tube) and the "
                   "p.21 head photo: anodised-aluminium block 32 mm wide x 30 mm deep x 36 mm high with a half-round notch of 12.5 mm "
                   "radius on its back face (closes around the 24 mm tube), polished knob 16 mm on an 8 mm stem 10 mm long at the front. "
                   "Mass = modelled volume x 2700 kg/m3 (block) + 7900 kg/m3 (knob).",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


# ================================================================================================ standard reflux tube RR99918/1
TUBE = dict(L=0.117, od=0.024, wall=0.0020, cone_l=0.029, cone_big=0.0240, cone_small=0.0211, cone_wall=0.0018,
            cap_od=0.0385, cap_h=0.025, cap_z0=0.017, cap_bore=0.0296, cap_top_bore=0.0250)
FLASKS = ["labware.radleys_rr99070_rbf_50ml", "labware.radleys_rr99054_rbf_100ml"]


def build_reflux_tube() -> LabwareAsset:
    s = TUBE
    L, cl = s["L"], s["cone_l"]
    r_o, r_i = s["od"] / 2, s["od"] / 2 - s["wall"]
    r_cb, r_cs = s["cone_big"] / 2, s["cone_small"] / 2
    r_ci = r_cs - s["cone_wall"]
    # glass: the B24/29 cone (ISO 383) from its small end (z 0) to the shoulder (z 29 mm), then the 24 mm tube to the top
    loop = [(r_ci, 0.0), (r_cs, 0.0), (r_cb, cl), (r_o, cl + 0.001), (r_o, L), (r_i, L), (r_i, cl + 0.002), (r_ci, cl - 0.004), (r_ci, 0.0)]
    glass = revolve(loop, sections=64)
    m_glass = glass.volume * BORO
    # connecting set: red PBT cap (screws onto the flask thread below the shoulder; its top lip rests over the loosening ring)
    z0, h = s["cap_z0"], s["cap_h"]
    r_co, r_cb2, r_ct = s["cap_od"] / 2, s["cap_bore"] / 2, s["cap_top_bore"] / 2
    lip = 0.004
    cap_loop = [(r_cb2, z0), (r_co, z0), (r_co, z0 + h), (r_ct, z0 + h), (r_ct, z0 + h - lip), (r_cb2, z0 + h - lip), (r_cb2, z0)]
    cap = revolve(cap_loop, sections=48)
    m_cap = cap.volume * PBT
    a = LabwareAsset("radleys_rr99918_1_reflux_tube", "labware.radleys_rr99918_1_reflux_tube",
                     "Radleys B24/29 回流管 + 连接套件（RR99918/1，Mya 4 / Carousel 6 Plus 标准回流管）",
                     "Radleys B24/29 Reflux Tube + Connecting Set, RR99918/1 (standard reflux tube for Mya 4 / Carousel 6 Plus flasks)",
                     "glassware", "labware.tool.reflux_tube", "passive",
                     sources=_src("mya4_component_catalogue_2023", "mya4_manual_reflux", "radleys_range_rr99918", "sls_fla1270",
                                  "reflux_tube_photo_estimate", "iso383_joint", "iso3585", "robot_access"),
                     description_zh="Radleys 标准回流管 RR99918/1（单支；RR99918 为 6 支装）：硼硅玻璃管，下端 Rodaviss B24/29 磨口芯插进 Carousel 6 Plus "
                                    "标准圆底瓶（RR99070 50 mL、RR99054 100 mL）的瓶口，红色 PBT 连接帽拧在瓶颈螺纹上压紧 O 圈；上端快速螺纹接 Easy-On 盖。"
                                    "装在 Mya 4 回流头上时由回流头冷却、充当冷凝管（说明书 p.58）；只配标准圆底瓶（p.58）。"
                                    "外径 24 mm（Easy-On 盖 24 mm O 圈密封在管外，p.64）；总长 117 mm、连接帽 38.5 × 25 mm 按厂家目录照片量取（假设）。")
    col = ring_boxes(r_cb, 0.0, r_cb, cl, r_cb - r_ci, 14)
    col += ring_boxes(r_o, cl, r_o, L, r_o - r_i, 16)
    a.add(Link("body", "回流管", "接在圆底瓶瓶口；在 Mya 4 回流头中被冷却，蒸汽冷凝回流", "硼硅玻璃 3.3 管：B24/29 磨口芯 + Ø24 mm 管",
               visual=[(glass, GLASS_CLEAR)], collision=col,
               solid_collision=[Prim("cylinder", [r_cb, cl], [0.0, 0.0, cl / 2]), Prim("cylinder", [r_o, L - cl], [0.0, 0.0, (cl + L) / 2])],
               mass_kg=m_glass, mass_evidence="assumption", mass_note_zh=f"建模玻璃体积 {glass.volume * 1e6:.1f} cm3 × 2230 kg/m3（壁厚、长度为假设）",
               material="borosilicate_3_3", geometry_evidence="assumption",
               geometry_note_zh="外径 24 mm 有据（Easy-On 盖 24 mm O 圈，说明书 p.64 / 目录 p.26）；磨口芯按 ISO 383 24/29；总长 117 mm 按目录照片量取；壁厚为假设"))
    a.add(Link("connecting_cap", "红色连接帽", "拧在瓶颈 Rodaviss 螺纹上，压紧 O 圈，使回流管与烧瓶连成刚性整体（p.60）",
               "PBT 螺帽 Ø38.5 × 25 mm，含黑色松脱环与丁腈 O 圈（未单独建模）", parent="body",
               visual=[(cap, CAP_RED)], collision=ring_boxes(r_co, z0, r_co, z0 + h, r_co - r_cb2, 16),
               solid_collision=[Prim("cylinder", [r_co, h], [0.0, 0.0, z0 + h / 2])],
               mass_kg=m_cap, mass_evidence="assumption", mass_note_zh=f"建模体积 {cap.volume * 1e6:.1f} cm3 × 1310 kg/m3（PBT 密度与尺寸为假设）",
               material="PBT", geometry_evidence="assumption", geometry_note_zh="尺寸按目录照片量取；内螺纹、松脱环与 O 圈未建模"))
    z_g = L - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, L, s["od"], yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓回流管上段（外径 24 mm）；磨口芯朝下")
    fr["cone_tip"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="B24/29 磨口芯小端（资产原点）")
    fr["flask_mouth_seat"] = frame([0.0, 0.0, cl], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                                   note_zh="磨口芯大端 / 肩部：插进 B24/29 瓶口后瓶口平面在这里（= 圆底瓶 frame mouth）")
    fr["top"] = frame([0.0, 0.0, L], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="管口快速螺纹：Easy-On 盖拧在这里，接回流头的惰性气体喷嘴")
    m_tot = m_glass + m_cap
    a.labware = {
        "type_id": a.asset_type_id, "family": "reflux_tube", "labware_class": "reflux_tube", "fits": ["reflux_tube", "reflux_tube_b24_29"],
        "maker": "Radleys", "model": "B24/29 Reflux Tube + Connecting Set (standard reflux tube)", "catalogue_no": "RR99918/1",
        "pack_count": 1, "catalogue_no_pack": "RR99918 (pack of 6)",
        "materials": "borosilicate glass, PBT, polypropylene & nitrile (catalogue p.27)",
        "joint": "NS 24/29 (Rodaviss B24/29 cone)", "joint_detail": "Rodaviss B24/29 cone, interchangeable with ISO 383 1:10 tapered joints "
                                                                  "(Mya 4 manual p.60); red connecting cap screws onto the flask's Rodaviss thread",
        "top_connection": "quick-thread for the Easy-On PTFE cap (RR91070), sealed by its 24 mm nitrile O-ring on the tube outside (manual p.64)",
        "fits_flasks": list(FLASKS), "fits_flask_joint": "NS 24/29",
        "fits_note": "standard round-bottom flasks only (manual p.58); wide-neck flasks and process vessels take RR99924, a reaction tube "
                     "RR40583 or the long-neck flask RR99919/1 has the tube built in (p.59)",
        "seat_depth_m": cl, "length_above_mouth_m": round(L - cl, 5),
        "outer": {"length_m": L, "tube_outer_diameter_m": s["od"], "cap_outer_diameter_m": s["cap_od"], "cap_height_m": s["cap_h"],
                  "evidence": "tube O.D. documented (24 mm cap O-ring); length and cap measured on the catalogue photo (assumption)"},
        "bore_diameter_m": round(2 * r_i, 5),
        "condenser": {"with": "Mya 4 Reflux Head RR40402 (the zone's reflux insert seated, coolant flowing)",
                      "source": "manual p.58 (actively cooled, acts as a condenser), p.35 (reflux inserts seated), p.23 (coolant essential)",
                      "manifold_head_note": "with a Manifold Head the tube is only air-cooled and not intended for full condensing (p.58)"},
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "frames": fr, "empty_mass_kg": round(m_tot, 5), "mass_evidence": "computed from the modelled glass and cap volumes (walls and sizes assumed)",
        "franka_grasp_ok": bool(s["od"] <= FRANKA_MAX_GRASP_M), "stands_upright": True,
        "stands_upright_note": "stands on its cone's small end, a flat open glass ring 21.1 mm O.D. (ISO 383 B24/29), centre of mass 49 mm up (glass 37.2 g at 57 mm, PBT cap 16.6 g at 30 mm): it tips over past 12.1 deg; it also stands on its flask",
        "closure": None,
        "instrument_fit": {"instrument.radleys_mya4": {
            "with": "a Carousel 6 Plus 50 / 100 mL flask in zone 3 / 4 (inserts RR40436 / RR40438)",
            "note_zh": "回流管先装到烧瓶上（p.59-61），拔出该区的回流插块，把烧瓶斜着放进铝插件再扶正（p.69），再插回回流插块（p.35）；"
                       "回流头通冷却水时回流管才是冷凝管（chemlab 世界 Mya4Bridge）"}},
        "storage_note_zh": "放玻璃器皿柜（平放）；用时装在圆底瓶上",
    }
    a.prop("body", "outer_diameter_m", s["od"], "m", "管外径 24 mm（Easy-On 盖 24 mm O 圈密封在管外）", "documented",
           ["mya4_manual_reflux", "mya4_component_catalogue_2023"])
    a.prop("body", "joint", "NS 24/29 (Rodaviss B24/29 cone)", "1", "下端磨口芯", "documented",
           ["mya4_component_catalogue_2023", "mya4_manual_reflux", "iso383_joint"])
    a.prop("body", "length_m", L, "m", "总长（目录照片量取，假设）", "assumption", ["reflux_tube_photo_estimate"])
    a.prop("body", "wall_thickness_m", s["wall"], "m", "管壁厚（假设）", "assumption", ["reflux_tube_photo_estimate"])
    a.prop("connecting_cap", "outer_diameter_m", s["cap_od"], "m", "连接帽外径（目录照片量取，假设）", "assumption", ["reflux_tube_photo_estimate"])
    a.prop("body", "pack_count", 1, "1", "每包支数（RR99918/1；RR99918 为 6 支）", "documented", ["mya4_component_catalogue_2023", "radleys_range_rr99918"])
    a.contract_ports = {
        "cone": {"component_id": "body", "medium": "gas", "direction": "bidirectional", "frame": "frame:flask_mouth_seat",
                 "meaning_zh": "B24/29 磨口芯：插进标准圆底瓶瓶口，连接帽拧紧", "connection_constraints": ["只配 B24/29 标准圆底瓶（说明书 p.58）",
                                                                                         "先装管、再把烧瓶放进 Mya 4（p.59-61、p.69）"]},
        "top": {"component_id": "body", "medium": "gas", "direction": "bidirectional", "frame": "frame:top",
                "meaning_zh": "管口快速螺纹：接 Easy-On 盖（惰性气体、隔垫取样 / 加料）", "connection_constraints": ["Easy-On 盖不单独建模"]}}
    a.limitations_zh = ["身份、货号、包装、材料、B24/29 磨口与 24 mm 外径有据；总长、连接帽尺寸按厂家目录照片量取，壁厚为假设，质量由建模体积计算。",
                        "冷凝能力不按几何计算：chemlab 世界只在回流头冷却、回流插块就位时把它当作冷凝管（说明书 p.58、p.35），否则不给冷凝。",
                        "连接帽内螺纹、黑色松脱环、O 圈和管口快速螺纹未建模；Easy-On 盖不属于本资产。"]
    return a


# ================================================================================================ Mya 4 Reflux Head reflux insert
INS = dict(w=0.032, d=0.030, h=0.036, notch_r=0.0125, knob_r=0.008, stem_r=0.004, stem_l=0.010)


def build_reflux_insert() -> LabwareAsset:
    s = INS
    w, dp, h, rn = s["w"], s["d"], s["h"], s["notch_r"]
    block = trimesh.creation.box(extents=[w, dp, h])
    block.apply_translation([0.0, 0.0, h / 2])
    notch = trimesh.creation.cylinder(radius=rn, height=h * 1.2, sections=48)
    notch.apply_translation([0.0, dp / 2, h / 2])                      # the back face (+Y) faces the tube in the head's bore
    try:
        body = block.difference(notch)
        if not body.is_volume:
            raise ValueError("boolean failed")
    except Exception:                                                  # noqa: BLE001 - no boolean engine: plain block, notch in the mass only
        body = block
    v_block = w * dp * h - math.pi * rn * rn / 2 * h
    stem = trimesh.creation.cylinder(radius=s["stem_r"], height=s["stem_l"], sections=24)
    stem.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    stem.apply_translation([0.0, -dp / 2 - s["stem_l"] / 2, h / 2])
    knob = trimesh.creation.icosphere(subdivisions=2, radius=s["knob_r"])
    knob.apply_translation([0.0, -dp / 2 - s["stem_l"], h / 2])
    knob_mesh = trimesh.util.concatenate([stem, knob])
    v_knob = math.pi * s["stem_r"] ** 2 * s["stem_l"] + 4 / 3 * math.pi * s["knob_r"] ** 3
    m_block, m_knob = v_block * ALUMINIUM, v_knob * STAINLESS
    a = LabwareAsset("radleys_mya4_reflux_insert", "labware.radleys_mya4_reflux_insert",
                     "Radleys Mya 4 回流头回流插块（RR40402 回流头的可拔出部件，每区一块）",
                     "Radleys Mya 4 Reflux Head reflux insert (removable part of the RR40402 Reflux Head, one per zone)",
                     "tools", "labware.tool.reflux_insert", "passive",
                     sources=_src("mya4_manual_reflux", "mya4_component_catalogue_2023", "mya4_reflux_insert_estimate", "robot_access"),
                     description_zh="Mya 4 回流头（RR40402，阳极氧化铝，500 × 250 × 70 mm，8.8 kg）每个反应区前侧的可拔出插块（说明书 p.21 照片）："
                                    "拔出后回流头该区的孔向前敞开，带回流管的烧瓶才能斜着放进 / 取出（p.69）；插回并完全就位后包住回流管，"
                                    "回流头冷却水经它冷却回流管（p.35：回流时所有回流插块必须插好并完全就位）。厂家不单独出售；尺寸、质量按照片估计（假设）。")
    a.add(Link("body", "回流插块", "插进回流头前侧缺口，包住回流管并把它与冷却的回流头相连", "铝块 32 × 30 × 36 mm，背面半圆槽 R12.5 mm",
               visual=[(body, ALU_GREY)], collision=[Prim("box", [w, dp, h], [0.0, 0.0, h / 2])],
               solid_collision=[Prim("box", [w, dp, h], [0.0, 0.0, h / 2])],
               mass_kg=m_block, mass_evidence="assumption", mass_note_zh=f"建模体积 {v_block * 1e6:.1f} cm3 × 2700 kg/m3（尺寸按照片估计）",
               material="aluminium_anodised", geometry_evidence="assumption", geometry_note_zh="按说明书 p.35 / p.21 照片相对 24 mm 回流管估计"))
    a.add(Link("knob", "拉钮", "手（或机器人）拉出 / 推入插块的把手", "抛光钢拉钮 Ø16 mm，杆 Ø8 × 10 mm", parent="body",
               visual=[(knob_mesh, STEEL)],
               collision=[Prim("cylinder", [s["knob_r"], s["stem_l"] + s["knob_r"]], [0.0, -dp / 2 - (s["stem_l"] + s["knob_r"]) / 2, h / 2],
                               rpy_rad=[math.pi / 2, 0.0, 0.0])],
               solid_collision=[Prim("cylinder", [s["knob_r"], s["stem_l"] + s["knob_r"]], [0.0, -dp / 2 - (s["stem_l"] + s["knob_r"]) / 2, h / 2],
                                     rpy_rad=[math.pi / 2, 0.0, 0.0])],
               mass_kg=m_knob, mass_evidence="assumption", mass_note_zh=f"建模体积 {v_knob * 1e6:.2f} cm3 × 7900 kg/m3", material="stainless_steel",
               geometry_evidence="assumption", geometry_note_zh="按照片估计"))
    z_g = h - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(max(z_g, h / 2), h, w, yaw_free=False, contact_z=(max(z_g, h / 2) - FINGER_PAD_HALF_M, max(z_g, h / 2) + FINGER_PAD_HALF_M),
                         note_zh="俯抓铝块两侧（32 mm）；真实操作是捏住前侧拉钮水平拉出 / 推入")
    fr["knob"] = frame([0.0, -dp / 2 - s["stem_l"], h / 2], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="拉钮中心：水平向 -Y 拉出")
    fr["seat"] = frame([0.0, dp / 2, h / 2], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="背面半圆槽中心：就位时对准回流头孔轴线（回流管轴）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "mya4_reflux_insert", "labware_class": "instrument_part", "fits": ["mya4_reflux_insert"],
        "maker": "Radleys", "model": "Mya 4 Reflux Head reflux insert (part of RR40402)", "catalogue_no": None,
        "catalogue_note": "not sold separately: the Oct 2023 component catalogue p.8 lists the Reflux Head RR40402 with its connectors and "
                          "securing bolts only; the four reflux inserts are part of the head (manual p.21, p.35)",
        "part_of": "Radleys Mya 4 Reflux Head RR40402 (anodised aluminium, 500 x 250 x 70 mm, 8.8 kg; catalogue p.8)",
        "outer": {"width_m": w, "depth_m": dp, "height_m": h, "notch_radius_m": rn, "evidence": "assumption (manual photos)"},
        "rule": "seated in its zone's bore for refluxing (manual p.35); out of the head while a flask with its reflux tube is angled in or "
                "out (p.35 photo, p.69 step 6)",
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "frames": fr, "empty_mass_kg": round(m_block + m_knob, 5), "mass_evidence": "computed from the modelled volumes (sizes assumed)",
        "franka_grasp_ok": bool(w <= FRANKA_MAX_GRASP_M), "stands_upright": True, "closure": None,
        "instrument_fit": {"instrument.radleys_mya4": {
            "slots": ["head_1", "head_2", "head_3", "head_4"],
            "note_zh": "chemlab 世界 Mya4Bridge 的 head_N 槽：插块在槽里 = 就位；拿走 = 该区孔敞开（可放 / 取带回流管的烧瓶，但不回流）。"
                       "Mya 4 资产的回流头还是一整块，没有前侧缺口和插块（待资产修正）"}},
        "storage_note_zh": "装在 Mya 4 回流头上；拔出时临时放在通风橱台面 / 架子上",
    }
    a.prop("body", "size_m", [w, dp, h], "m", "铝块尺寸（照片估计）", "assumption", ["mya4_reflux_insert_estimate"])
    a.prop("body", "material", "anodised aluminium", "1", "材料（与回流头相同，假设）", "assumption", ["mya4_component_catalogue_2023", "mya4_reflux_insert_estimate"])
    a.contract_ports = {"seat": {"component_id": "body", "medium": "thermal", "direction": "bidirectional", "frame": "frame:seat",
                                 "meaning_zh": "背面半圆槽：就位后贴住回流管，把回流头的冷却传给它",
                                 "connection_constraints": ["每区一块；回流时必须插好并完全就位（说明书 p.35）"]}}
    a.limitations_zh = ["厂家不单独出售、不公布尺寸：铝块与拉钮尺寸按说明书 p.21 / p.35 照片相对 24 mm 回流管估计，质量由建模体积计算。",
                        "导热 / 冷凝不按几何计算：chemlab 世界只用'是否就位'这一状态（说明书 p.35）。",
                        "Mya 4 仪器资产（basic40_batch02/t1_thermal/radleys_mya4）的回流头是一整块，没有前侧缺口与插块：机器人在 Isaac 中还不能拔插。"]
    return a


BUILDERS = {
    "radleys_rr99918_1_reflux_tube": build_reflux_tube,
    "radleys_mya4_reflux_insert": build_reflux_insert,
}


if __name__ == "__main__":                       # build these two only (no catalog write): python scripts/labware/reflux_ware.py
    for slug, fn in BUILDERS.items():
        asset = fn()
        asset.export()
        asset.write_contract()
        print(f"built {asset.asset_type_id:55s} -> {asset.rel_dir}")
