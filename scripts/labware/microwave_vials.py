"""Sealed microwave reaction vials of the Anton Paar Monowave 400 (2026-10-26): the vessels the Monowave bridge
(chemlab/chemlab/world/bridges_monowave.py) takes.

* labware.antonpaar_monowave_vial_g30 - Anton Paar Reaction Vial G30 (borosilicate glass 3.3, 30 mL, operation range
  6-20 mL; part number 82723, box of 20), with its reusable PEEK snap cap and PTFE-coated silicone septum.
* labware.antonpaar_monowave_vial_g10 - Anton Paar Reaction Vial G10 (borosilicate glass 3.3, 10 mL, operation range
  2-6 mL; part number 82724, box of 100), same snap cap and septum; in the Monowave 400 it needs the G10 adapter ring.

What is documented (sources below, ids ``mw_*``): vial material, nominal volume, operation (filling) range, outer diameter x
length (G10 17 x 94 mm, G30 28 x 94 mm), test pressure 54 bar and test temperature 310 C, maximum operation 300 C / 30 bar in
the Monowave 400, the snap-cap system (PEEK cap, PTFE-coated silicone septum, closed by the press of a thumb, reusable), the
22 mm septum shared by G4 / G10 / G30, the 10 x 3 mm PTFE stir bar, the adapter ring of the G10 and the SOP's filling ranges.
What is not published and therefore an assumption (``mw_vial_geometry_assumption``): wall and bottom thickness, the shape
of the bottom (rounded, photo impression), the neck finish (one rim for all three vials, sized from the 22 mm septum), the
cap's outer size and the masses that follow from them.  A vial with a rounded bottom does not stand alone: it goes in the
Monowave's vial holder, a rack or a beaker (``stands_upright`` False).

The thermal data the bridge needs for the reactor runtime: the vial's heat capacity = glass mass x the mean specific heat
of borosilicate glass 3.3 (0.83 kJ/(kg K), 20-100 C, ``mw_duran_cp``); the cap sits above the heated zone and is left out.

Build (the lead registers this module in build_labware.registries()):  BUILDERS = {slug: builder}.  ``provisional_types()``
gives the catalog entries the material world reads (catalog.json "types" format) without writing any file, for in-process
use before the catalog is rebuilt.
"""
from __future__ import annotations

import math

import numpy as np

from labware_kit import (FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, fill_height, frame, inner_volume_below,
                         profile_volume, revolve, ring_boxes, top_down_frames)

ACCESS = "accessed 2026-10-26"
BORO = 2230.0                     # borosilicate glass 3.3 density (ISO 3585, as sources.py "iso3585")
BORO_CP_J_KG_K = 830.0            # mean specific heat capacity of borosilicate glass 3.3, 20-100 C (mw_duran_cp)
PEEK = 1300.0                     # PEEK (unfilled) density, Victrex 450G data sheet (mw_peek)
SILICONE = 1150.0                 # silicone rubber, typical (assumption)
GLASS_CLEAR = (0.86, 0.93, 0.96, 0.35)
PEEK_TAN = (0.80, 0.70, 0.52, 1.0)
SEPTUM_BLUE = (0.25, 0.45, 0.85, 1.0)
FINGER_PAD_HALF_M = 0.009
MANUAL = "Chemistry-Sim/references/manuals/antonpaar_monowave400"

SOURCES = {
    "mw_spec_vials": {
        "kind": "manufacturer",
        "reference": "Anton Paar, 'Monowave 400 - Survey of Product Specifications' (reproduced in the annex of purchase contract 1904/24, "
                     "https://smlouvy.gov.cz/smlouva/soubor/38521236/anonym.pdf) - saved as " + MANUAL + "/datasheet__monowave400_specs_annex_purchase_contract_cz.pdf",
        "locator": "p.12 'Vials' table: standard glass vials, borosilicate glass (3.3); 4 mL (0.5-2 mL), 10 mL (2-6 mL), 30 mL (6-20 mL); "
                   "G4 17 to 9 mm (conical) x 94 mm, G10 17 mm x 94 mm, G30 28 mm x 94 mm, G30 Wide Neck 28 x 86 mm (D x L); test pressure 0-54 bar; "
                   "test temperature 0-310 C",
        "note": "Vial material, nominal volumes, operation ranges, outer diameter x length, test pressure and temperature.",
        "licence": "facts (manufacturer specification)"},
    "mw_spec_limits": {
        "kind": "manufacturer",
        "reference": "Anton Paar, 'Anton Paar Synthesis Reactors - Overview of Operation Parameters' XCAIE054EN-C (same annex)",
        "locator": "p.13: Monowave 400 - maximum operation limits 300 C, 30 bar; vessel size 4-30 mL; operation volume 0.5-20 mL; "
                   "vessel sealing 'Durable snap cap with silicone septum, PTFE septum (option)'; cooling by compressed air",
        "note": "Maximum operation pressure / temperature of a vial in the Monowave 400 and the sealing system.",
        "licence": "facts (manufacturer specification)"},
    "mw_sop": {
        "kind": "publication",
        "reference": "CEITEC Brno, 'MONOWAVE 400' standard operating procedure, version 1, 28.6.2021 (https://nano.ceitec.cz/download/809?lang=en) - "
                     "saved as " + MANUAL + "/quick_guide__ceitec_monowave400_sop.pdf",
        "locator": "p.1 NOTE a) filling of vials 10 mL (G10) 2-6 mL, 30 mL (G30) 6-20 mL; b) septa: silicone (blue) up, Teflon (white) down; "
                   "c) G10 needs an adaptor ring; d) cooling temperature lower than the solvent's boiling point; e) no acids / hydroxides as solvents",
        "note": "Filling ranges, septum orientation, the G10 adapter ring and the opening rule.",
        "licence": "facts"},
    "mw300_product_info": {
        "kind": "manufacturer",
        "reference": "Anton Paar, 'Product Information Monowave 300 - A valued Microwave Synthesis Reactor', C44IE03A (J. Kremsner), mirrored at "
                     "https://photos.labwrench.com/equipmentManuals/1806-439.pdf",
        "locator": "p.2: 10 mL and 30 mL vials (2 -> 20 mL), up to 300 C and 30 bar; 'sealing works by the press of a thumb with reusable snap caps. "
                   "The PEEK caps as well as the PTFE-coated silicone septa and the vials are reusable'; the caps allow depressurization while the "
                   "cavity lid opens; compressed-air cooling along the vial",
        "note": "Cap material (PEEK), septum (PTFE-coated silicone), snap closure by hand, reusability.  Same vial and cap system as the "
                "Monowave 400 (G10 / G30, 30 bar, 300 C). " + ACCESS + ".",
        "licence": "facts"},
    "mw_accessories": {
        "kind": "manufacturer",
        "reference": "Anton Paar, Monowave 400/200 product page, accessories (https://www.anton-paar.com/tw-zh/products/details/microwave-synthesis-monowave-400200/); "
                     "Fisher Scientific listings of Anton Paar Monowave consumables (https://www.fishersci.com/shop/products/stptem-50-pk/NC1527798)",
        "locator": "Reaction Vial G30 (20 pcs.) part number 82723; Reaction Vial G10 part number 82724 (box of 100); 'caps, septa and stir bars not "
                   "included'; Stir bar PTFE D = 3, L = 10 (10 pcs.) part number 89088 'for use with reaction vials G10, G30 and MG5'; "
                   "disposable PTFE septa 22 mm for G4, G10, G30 and C10",
        "note": "Part numbers and the shared 22 mm septum, read from the vendor page as indexed by a web search on 2026-10-26 (the vendor site "
                "answers automated fetches with a bot challenge; the numbers were not seen on the page itself).",
        "licence": "facts"},
    "mw_duran_cp": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences / SCHOTT, DURAN borosilicate glass 3.3 - physical properties (mean specific heat capacity cp(20; 100 C) = 0.83 kJ/(kg K)); "
                     "ISO 3585:1998 borosilicate glass 3.3",
        "locator": "properties table: mean specific heat capacity 0.83 kJ/(kg K) (20-100 C), density 2.23 g/cm3",
        "note": "Used for the vial's heat capacity in the Monowave runtime (glass mass x cp).",
        "licence": "facts"},
    "mw_peek": {
        "kind": "manufacturer",
        "reference": "Victrex PEEK 450G data sheet (unfilled PEEK)",
        "locator": "density 1.30 g/cm3",
        "note": "Density of the snap cap material for its mass.",
        "licence": "facts"},
    "mw_vial_geometry_assumption": {
        "kind": "assumption",
        "reference": "geometry Anton Paar does not publish for the G10 / G30 vials and snap caps",
        "locator": "engineering values",
        "note": "Wall 2.2 mm (G30) / 1.6 mm (G10) and bottom thickness (thick-walled pressure vials, 54 bar test); rounded (hemispherical) bottom "
                "(photo impression); one neck finish for G4 / G10 / G30 sized from the shared 22 mm septum (rim 20 mm across, bore 12 mm, rim "
                "height 4 mm); snap cap 24 mm across x 13 mm high (PEEK) with a 22 x 3 mm septum.  They set the interior (brim volume checked "
                "against the nominal capacity) and the masses.",
        "licence": "n/a"},
    "robot_access": {
        "kind": "code",
        "reference": "robot-access constraints of the Franka arm set-up for the storage tasks, 2026-10-22",
        "locator": "Franka gripper <= 80 mm open (grasp zones <= 74 mm), hand collision 37 mm above TCP, top-down access",
        "note": "Used to place grasp frames.",
        "licence": "project"},
}

RIM_R = 0.010                     # neck rim outer radius (assumption: the shared 22 mm septum sits on a ~20 mm rim)
BORE_R = 0.006                    # neck bore radius (assumption)
RIM_H = 0.004                     # rim (bead) height (assumption)
CAP_OD = 0.024                    # snap cap outer diameter (assumption)
CAP_H = 0.013                     # snap cap height (assumption)
CAP_TOP = 0.003                   # cap top thickness above the septum (assumption)
SEPTUM_D, SEPTUM_T = 0.022, 0.003 # septum 22 mm (documented, mw_accessories) x 3 mm (assumption)
CAP_SKIRT_DOWN = CAP_H - CAP_TOP - SEPTUM_T   # the cap skirt reaches 7 mm down over the rim: septum on the rim top, under the cap top

VIALS = {
    "g30": dict(slug="antonpaar_monowave_vial_g30", name="G30", nominal_ml=30.0, od=0.028, length=0.094, wall=0.0022, bottom=0.0030,
                fill=(6e-6, 20e-6), part="82723", pack="box of 20", neck_h=0.012, shoulder_h=0.008,
                fits=("microwave_vial", "monowave_vial", "monowave_g30")),
    "g10": dict(slug="antonpaar_monowave_vial_g10", name="G10", nominal_ml=10.0, od=0.017, length=0.094, wall=0.0016, bottom=0.0022,
                fill=(2e-6, 6e-6), part="82724", pack="box of 100", neck_h=0.006, shoulder_h=0.0,
                fits=("microwave_vial", "monowave_vial", "monowave_g10")),
}


def _profiles(v: dict):
    """(outer, inner, geo): (r, z) polylines of the glass body (no cap).  Outer from the bottom pole up to the rim top, inner from
    the rim top down to the inner bottom pole; the body top (cylinder end) at z_body, the rim from length - RIM_H to length."""
    R, L, t, tb = v["od"] / 2, v["length"], v["wall"], v["bottom"]
    z_rim0 = L - RIM_H
    z_neck0 = z_rim0 - v["neck_h"]                     # straight neck (G30) below the rim; G10: the rim beads out of the body
    z_body = z_neck0 - v["shoulder_h"]                 # top of the cylindrical body
    outer = [(0.0, 0.0)]
    for k in range(1, 9):                              # hemispherical bottom (outer radius R)
        a = k / 8 * math.pi / 2
        outer.append((R * math.sin(a), R * (1 - math.cos(a))))
    neck_r = max(RIM_R - 0.0015, BORE_R + 0.0015) if v["shoulder_h"] > 0 else R
    outer += [(R, z_body)]
    if v["shoulder_h"] > 0:
        outer += [(neck_r, z_neck0)]
    outer += [(neck_r, z_rim0), (RIM_R, z_rim0 + 0.0008), (RIM_R, L)]
    Ri = R - t
    inner = [(BORE_R, L), (BORE_R, z_neck0 if v["shoulder_h"] > 0 else z_rim0 - 0.004)]
    inner.append((Ri, (z_body - t * 0.5) if v["shoulder_h"] > 0 else z_rim0 - 0.004 - (Ri - BORE_R)))
    zc = tb + Ri                                       # centre of the inner hemisphere
    for k in range(8, -1, -1):
        a = k / 8 * math.pi / 2
        inner.append((Ri * math.sin(a), zc - Ri * math.cos(a)))
    inner[-1] = (0.0, tb)
    return outer, inner, dict(R=R, L=L, Ri=Ri, z_body=z_body, z_neck0=z_neck0, z_rim0=z_rim0, neck_r=neck_r, zc=zc)


def _body_collision(outer, v, geo) -> list:
    prims = [Prim("cylinder", [0.004, v["bottom"]], [0.0, 0.0, v["bottom"] / 2])]
    n = 14                                             # 14 boxes: their corners stay inside the cap skirt (10.4 mm) at the 10 mm rim
    pts = [p for p in outer if p[0] >= 0.004]
    for (r0, z0), (r1, z1) in zip(pts[:-1], pts[1:]):
        if abs(z1 - z0) > 1e-4:
            prims += ring_boxes(r0, z0, r1, z1, max(v["wall"], 0.0015), n)
    return prims


def build_vial(kind: str) -> LabwareAsset:
    v = VIALS[kind]
    outer, inner, geo = _profiles(v)
    body_mesh = revolve(outer + inner, sections=64)
    body_mass = body_mesh.volume * BORO
    # ---------------------------------------------------------------- snap cap (PEEK) with its septum
    ri = RIM_R + 0.0004
    cap_prof = [(0.0, CAP_H - CAP_TOP), (ri, CAP_H - CAP_TOP), (ri, 0.0), (CAP_OD / 2, 0.0), (CAP_OD / 2, CAP_H), (0.0, CAP_H)]
    cap_mesh = revolve(cap_prof, sections=48)
    sept_mesh = revolve([(0.0, 0.0), (SEPTUM_D / 2 - 0.0002, 0.0), (SEPTUM_D / 2 - 0.0002, SEPTUM_T), (0.0, SEPTUM_T)], sections=40)
    cap_z0 = v["length"] - CAP_SKIRT_DOWN                 # cap skirt bottom; the septum sits on the rim top, under the cap top
    sept_mesh.apply_translation([0.0, 0.0, v["length"] - cap_z0])
    cap_top_z = cap_z0 + CAP_H
    assert abs((v["length"] + SEPTUM_T) - (cap_z0 + CAP_H - CAP_TOP)) < 1e-9, "septum must fill the gap between rim and cap top"
    cap_mass = cap_mesh.volume * PEEK + sept_mesh.volume * SILICONE
    name = v["name"]
    src = dict(SOURCES)
    a = LabwareAsset(v["slug"], "labware.%s" % v["slug"],
                     "Anton Paar Monowave 反应瓶 %s（%g mL 硼硅玻璃，PEEK 卡扣盖 + PTFE 涂层硅胶隔垫）" % (name, v["nominal_ml"]),
                     "Anton Paar Reaction Vial %s (%g mL borosilicate glass) with PEEK snap cap and PTFE-coated silicone septum, part no. %s"
                     % (name, v["nominal_ml"], v["part"]), "containers", "labware.container.microwave_vial", "passive", sources=src,
                     description_zh=("Anton Paar Monowave 400 的密闭微波反应瓶 %s：硼硅玻璃 3.3，标称 %g mL，装液范围 %g-%g mL，外径 %.0f mm × 长 %.0f mm；"
                                     "测试压力 54 bar、测试温度 310 °C，在 Monowave 400 中最高 300 °C / 30 bar（规格书 p.12-13）。"
                                     "可重复使用的 PEEK 卡扣盖（拇指按压封口）+ PTFE 涂层硅胶隔垫（硅胶蓝面朝上、PTFE 白面朝下，SOP p.1）。"
                                     % (name, v["nominal_ml"], v["fill"][0] * 1e6, v["fill"][1] * 1e6, v["od"] * 1e3, v["length"] * 1e3)
                                     + ("在 Monowave 400 中使用需加 G10 适配环（SOP p.1 note c）。" if kind == "g10" else "")))
    col = _body_collision(outer, v, geo)
    a.add(Link("body", "反应瓶", "盛放反应混合物；密闭后在微波腔中加热、加压；颈部卡扣盖",
               "硼硅玻璃 3.3 厚壁瓶，外径 %.0f mm、长 %.0f mm，圆底" % (v["od"] * 1e3, v["length"] * 1e3),
               visual=[(body_mesh, GLASS_CLEAR)], collision=col,
               solid_collision=[Prim("cylinder", [geo["R"], v["length"]], [0.0, 0.0, v["length"] / 2])],
               mass_kg=body_mass, mass_evidence="assumption",
               mass_note_zh="建模玻璃体积 %.2f cm3 × 2230 kg/m3（壁厚为假设）" % (body_mesh.volume * 1e6),
               material="borosilicate_3_3", geometry_evidence="documented",
               geometry_note_zh="外径与长度按规格书 p.12；圆底、壁厚、颈部与瓶口为假设（mw_vial_geometry_assumption）"))
    cap_col = [Prim("cylinder", [CAP_OD / 2, CAP_TOP + SEPTUM_T], [0.0, 0.0, CAP_H - (CAP_TOP + SEPTUM_T) / 2])]
    cap_col += ring_boxes(CAP_OD / 2, 0.0, CAP_OD / 2, CAP_H - CAP_TOP - SEPTUM_T, CAP_OD / 2 - ri, 12)
    clear_lift = round(v["length"] - cap_z0 + 0.002, 5)
    a.add(Link("cap", "卡扣盖（含隔垫）", "密封瓶口：拇指按压卡上；取下时沿瓶轴向上拔出；隔垫可被针刺穿",
               "PEEK 卡扣盖 Ø%.0f×%.0f mm，内含 Ø22 mm PTFE 涂层硅胶隔垫" % (CAP_OD * 1e3, CAP_H * 1e3),
               parent="body", origin_m=[0.0, 0.0, cap_z0],
               joint={"type": "prismatic", "axis": [0, 0, 1], "limits": [0.0, clear_lift], "evidence": "assumption",
                      "source_ids": ["mw300_product_info", "mw_vial_geometry_assumption"],
                      "note_zh": "沿瓶轴向上 = 拔下卡扣盖；行程 %.1f mm 后盖离开瓶口（touch + intent：夹住盖 + 竖直上提即记账）" % (clear_lift * 1e3)},
               visual=[(cap_mesh, PEEK_TAN), (sept_mesh, SEPTUM_BLUE, {"name": "septum"})], collision=cap_col,
               solid_collision=[Prim("cylinder", [CAP_OD / 2, CAP_H], [0.0, 0.0, CAP_H / 2])],
               mass_kg=cap_mass, mass_evidence="assumption",
               mass_note_zh="PEEK 盖建模体积 %.2f cm3 × 1300 kg/m3 + 隔垫 %.2f cm3 × 1150 kg/m3" % (cap_mesh.volume * 1e6, sept_mesh.volume * 1e6),
               material="peek", geometry_evidence="assumption", detachable=True,
               geometry_note_zh="PEEK 与 PTFE 涂层硅胶按 Monowave 300 产品资料 p.2；隔垫直径 22 mm 按配件清单；盖外形尺寸为假设"))
    # ---------------------------------------------------------------- labware data
    interior = [(r, z) for r, z in reversed(inner)]                 # bottom -> lip
    brim = profile_volume(interior + [(0.0, v["length"])])
    nominal = round(v["nominal_ml"] * 1e-6, 9)
    vol_table = [[round(h, 5), round(inner_volume_below(interior, h) * 1e6, 3)] for h in np.linspace(v["bottom"], v["length"], 21)]
    top = cap_top_z
    z_g = min(top - HAND_ABOVE_TCP_M + 0.004, geo["z_body"] - 0.002) if kind == "g30" else top - HAND_ABOVE_TCP_M + 0.004
    width = v["od"] if z_g < geo["z_body"] + 1e-6 or kind == "g10" else max(v["od"], CAP_OD)
    if z_g + HAND_ABOVE_TCP_M < top:                                 # the hand must clear the cap top: grasp the neck / cap region instead
        z_g = top - HAND_ABOVE_TCP_M + 0.004
        width = max(CAP_OD, 2 * RIM_R) if z_g > geo["z_neck0"] else v["od"]
    frames = top_down_frames(z_g, top, width, yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                             note_zh="俯抓瓶颈/盖下部（手掌碰撞面在 TCP 上方 37 mm，须高于盖顶）；带盖与开盖后都可用")
    frames["grasp"]["holds"] = "body"
    cap_mid = cap_z0 + CAP_H / 2
    frames["cap_grasp"] = frame([0, 0, cap_mid], "base_link", width_m=CAP_OD, franka_ok=bool(CAP_OD <= FRANKA_MAX_GRASP_M), yaw_free=True,
                                note_zh="盖中心高度；夹住后沿 +Z 上提 = 拔下卡扣盖")
    frames["cap_grasp_local"] = frame([0, 0, CAP_H / 2], "cap", note_zh="同一抓取点，用盖自身坐标表示（盖已取下时）")
    frames["cap_seat"] = frame([0, 0, cap_z0], "body", rot=[0.0, 0.0, 0.0, 1.0],
                               note_zh="盖 link 原点（裙边底中心）卡紧时在瓶身坐标中的位姿；盖回 = 对准此位姿后竖直下压")
    frames["septum_pierce"] = frame([0, 0, cap_top_z], "base_link", note_zh="隔垫中心（针头竖直刺入点）")
    frames["pour_lip"] = frame([BORE_R, 0.0, v["length"]], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧瓶口内缘：倾倒时最低点（开盖后）")
    heat_capacity = body_mass * BORO_CP_J_KG_K
    a.labware = {
        "type_id": a.asset_type_id, "family": "microwave_vial", "labware_class": "vial", "fits": list(v["fits"]),
        "maker": "Anton Paar", "model": "Reaction Vial %s, borosilicate glass, %g mL (Monowave 200 / 400 / 450), with PEEK snap cap and PTFE-coated silicone septum"
                                        % (name, v["nominal_ml"]),
        "catalogue_no": "%s (vial, %s; caps, septa and stir bars sold separately)" % (v["part"], v["pack"]),
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented", "nominal_source_id": "mw_spec_vials",
        "working_volume_range_m3": [v["fill"][0], v["fill"][1]], "working_volume_source_ids": ["mw_spec_vials", "mw_sop"],
        "brim_capacity_m3": round(brim, 9),
        "pressure_rating_pa": 3.0e6, "pressure_rating_note": "maximum operation pressure in the Monowave 400 (30 bar, spec p.13); the vials are "
                                                              "tested to 54 bar (spec p.12)", "test_pressure_pa": 5.4e6,
        "max_temperature_K": 573.15, "test_temperature_K": 583.15, "pressure_source_ids": ["mw_spec_vials", "mw_spec_limits"],
        "heat_capacity_j_k": round(heat_capacity, 2),
        "heat_capacity_note": "glass mass %.1f g x 0.83 kJ/(kg K) (borosilicate 3.3, mw_duran_cp); cap and septum outside the heated zone, left out" % (body_mass * 1e3),
        "monowave": {"vial_type": name, "adapter_ring": kind == "g10", "operation_range_m3": [v["fill"][0], v["fill"][1]],
                     "opening_rule": "open only when cooled below the solvent's boiling point and depressurised (SOP p.1 note d); the cavity lid stays locked "
                                     "while hot or pressurised (the reactor's own lock)"},
        "stir_bar": {"model": "Anton Paar stir bar PTFE D = 3, L = 10 mm", "part_no": "89088 (10 pcs.)", "length_m": 0.010, "diameter_m": 0.003,
                     "note": "magnetic stir bar for G10 / G30 vials (mw_accessories); the material world takes every reaction vial as holding one"},
        "outer": {"diameter_m": v["od"], "length_m": v["length"], "height_with_cap_m": round(cap_top_z, 5), "source_id": "mw_spec_vials"},
        "interior": {"shape": "revolved", "radius_m": round(geo["Ri"], 5), "floor_m": v["bottom"], "height_m": v["length"],
                     "body_top_m": round(geo["z_body"], 5), "neck_radius_m": BORE_R,
                     "nominal_fill_height_m": round(fill_height(interior, nominal), 5) if nominal < brim else None,
                     "max_fill_height_m": round(fill_height(interior, v["fill"][1]), 5),
                     "volume_table_m_ml": vol_table, "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "note_zh": "LiquidContents 计数圆柱可取 radius_m / floor_m / height_m；精确液位用 volume_table（高度 m → 体积 mL）"},
        "closure": {"type": "snap_cap", "link": "cap", "joint": "cap_joint", "axis": [0, 0, 1], "material": "PEEK",
                    "septum": {"diameter_m": SEPTUM_D, "thickness_m": SEPTUM_T, "material": "PTFE-coated silicone",
                               "orientation": "silicone (blue) up, PTFE (white) down (SOP p.1 note b)"},
                    "cap_seat_z_m": round(cap_z0, 5), "clear_lift_m": clear_lift, "detach_after_m": clear_lift,
                    "rule_zh": "开盖 = 夹住盖（cap_grasp）+ 沿瓶轴竖直上提 ≥ clear_lift → 盖与瓶身分离为独立刚体（parts/cap.urdf）；"
                               "盖回 = 盖对准 cap_seat + 竖直下压到位（拇指按压封口，Monowave 300 产品资料 p.2）。热或有压时不得开盖（SOP p.1 note d）。",
                    "parts": {"body": "parts/body.urdf", "cap": "parts/cap.urdf"}},
        "frames": frames,
        "materials": {"body": "borosilicate_3_3", "cap": "peek", "septum": "ptfe_coated_silicone"},
        "empty_mass_kg": round(body_mass + cap_mass, 5), "mass_body_kg": round(body_mass, 5), "mass_cap_kg": round(cap_mass, 5),
        "mass_evidence": "computed from modelled wall volume x material density (wall thickness assumed)",
        "stands_upright": False, "franka_grasp_ok": bool(width <= FRANKA_MAX_GRASP_M),
        "storage_note_zh": "密闭微波反应瓶：放 Monowave 的瓶位、试管架或烧杯中（圆底不能自立）",
    }
    a.prop("body", "outer_diameter_m", v["od"], "m", "瓶身外径（规格书）", "documented", ["mw_spec_vials"])
    a.prop("body", "length_m", v["length"], "m", "瓶长（规格书 D × L）", "documented", ["mw_spec_vials"])
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称容量（规格书）", "documented", ["mw_spec_vials"])
    a.prop("body", "working_volume_min_m3", v["fill"][0], "m3", "最小装液量（规格书 p.12、SOP note a）", "documented", ["mw_spec_vials", "mw_sop"])
    a.prop("body", "working_volume_max_m3", v["fill"][1], "m3", "最大装液量（规格书 p.12、SOP note a）", "documented", ["mw_spec_vials", "mw_sop"])
    a.prop("body", "max_operation_pressure_pa", 3.0e6, "Pa", "Monowave 400 中的最高工作压力 30 bar（规格书 p.13）", "documented", ["mw_spec_limits"])
    a.prop("body", "test_pressure_pa", 5.4e6, "Pa", "瓶的测试压力 54 bar（规格书 p.12）", "documented", ["mw_spec_vials"])
    a.prop("body", "max_operation_temperature_k", 573.15, "K", "Monowave 400 中的最高工作温度 300 °C（规格书 p.13）", "documented", ["mw_spec_limits"])
    a.prop("body", "heat_capacity_j_k", round(heat_capacity, 2), "J/K", "瓶身热容 = 玻璃质量 × 0.83 kJ/(kg K)（质量由假设壁厚计算）", "assumption",
           ["mw_duran_cp", "mw_vial_geometry_assumption"])
    a.prop("body", "brim_capacity_m3", round(brim, 9), "m3", "建模内腔到瓶口的满口容量（由壁厚假设计算）", "assumption", ["mw_vial_geometry_assumption"])
    a.prop("body", "wall_thickness_m", v["wall"], "m", "壁厚（假设，厂家不公布）", "assumption", ["mw_vial_geometry_assumption"])
    a.prop("cap", "outer_diameter_m", CAP_OD, "m", "卡扣盖外径（假设）", "assumption", ["mw_vial_geometry_assumption"])
    a.prop("cap", "septum_diameter_m", SEPTUM_D, "m", "隔垫直径 22 mm（配件清单）", "documented", ["mw_accessories"])
    a.state_slots = {"closure.state": {
        "component_ids": ["cap"], "value_schema": {"type": "string", "enum": ["closed", "detached"]}, "unit": "1",
        "reference_conditions": None, "meaning_zh": "卡扣盖的场景状态：卡紧 / 已取下（由场景或宿主按 closure.rule 记录）",
        "origin": "scene", "access": "read_only", "visibility": "agent", "read_binding": None, "write_via": None,
        "sampling": {"mode": "instant", "time_domain": "simulation", "window_description": None}, "source_ids": ["mw300_product_info"]}}
    a.mechanisms = {"closure.snap": {
        "component_ids": ["body", "cap"], "state_ids": ["closure.state"],
        "meaning_zh": "卡扣盖的开合规则（touch + intent）：夹住盖并沿瓶轴上提超过 clear_lift 即脱离；对准 cap_seat 下压即卡紧。不模拟卡扣弹性力。",
        "implementation": "qualitative",
        "equations": ["state = detached if cap lifted >= clear_lift_m along +Z (cap grasped)", "state = closed if cap at cap_seat and pressed down"],
        "parameters": {"clear_lift_m": {"value": clear_lift, "unit": "m", "meaning_zh": "拔下所需上提行程", "evidence": "assumption",
                                        "source_ids": ["mw_vial_geometry_assumption"], "uncertainty": "±2 mm"}},
        "source_ids": ["mw300_product_info", "mw_vial_geometry_assumption"],
        "limitations": ["不计卡扣弹性与密封力；热或有压的瓶不得开盖（宿主/仪器锁负责）。"]}}
    a.contract_ports = {"mouth": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:pour_lip",
                                  "meaning_zh": "瓶口：加入或倒出液体（开盖后）；盖上时针头可经隔垫取样",
                                  "connection_constraints": ["盖必须为 detached 状态才能倒出或加入", "热或有压时不得开盖（SOP p.1 note d）"]}}
    a.limitations_zh = [
        "被动容器：没有主动硬件 API；开盖、加液、搬运属于机器人技能，内容物由宿主物质账本记录；加热、压力与冷却由 Monowave 400 运行时决定。",
        "材料、容量、装液范围、外径 × 长度、测试压力/温度与最高工作条件为厂家值；圆底、壁厚、颈部、瓶口与盖外形为假设（厂家不公布），空瓶质量与热容由此计算。",
        "圆底瓶不能单独直立：放 Monowave 瓶位、试管架或烧杯中。",
    ] + (["G10 在 Monowave 400 中需要 G10 适配环（SOP p.1 note c）；适配环未建模。"] if kind == "g10" else [])
    return a


BUILDERS = {VIALS[k]["slug"]: (lambda k=k: build_vial(k)) for k in VIALS}


def provisional_types() -> dict:
    """Catalog "types" entries for the vials, built in memory (no files): what build_labware.manifest_entry would list, minus the
    artifact paths.  For in-process use until the catalog is rebuilt with this module registered."""
    out = {}
    for slug, fn in BUILDERS.items():
        a = fn()
        b = a.bounds()
        e = {"source": "chemistry_sim", "reused": False, "provisional": True, "name_zh": a.name_zh, "name_en": a.name_en,
             "size_m": (b[1] - b[0]).round(5).tolist(), "total_mass_kg": round(sum(l.mass_kg for l in a.links), 5),
             "links": [l.id for l in a.links], "sources": [{"source_id": k, "kind": s["kind"], "reference": s["reference"], "locator": s["locator"],
                                                         "licence": s.get("licence")} for k, s in a.sources.items()]}
        e.update({k: v for k, v in a.labware.items() if k not in ("volume_table_m_ml",)})
        out[a.asset_type_id] = e
    return out


if __name__ == "__main__":
    import json
    for tid, e in provisional_types().items():
        print(tid, json.dumps({k: e[k] for k in ("size_m", "nominal_capacity_m3", "brim_capacity_m3", "empty_mass_kg", "mass_cap_kg",
                                                  "heat_capacity_j_k", "franka_grasp_ok")}))
