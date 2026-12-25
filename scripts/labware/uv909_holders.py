"""Metrohm 909 UV Digester sample holder (order no. 6.2041.240) as a loose labware item (robot simulation;
mounting bracket rebuilt 2026-11-20 after).

One asset: ``metrohm_909_sample_holder_6_2041_240`` - the stainless steel holder that carries the twelve 12 mL quartz sample vessels
(6.2414.000) round the UV lamp, taken into and out of the wet end as a whole by its mounting bracket.

Manufacturer facts (local copies, never published: Chemistry-Sim/references/manuals/metrohm_909uv/operating_manual__909_uv_digester_manual.pdf,
8.909.8001EN 01.2013, printed page = PDF page - 8; datasheet__909_uv_digester_brochure.pdf):
* p.47 (PDF p.55), 11.1 scope of delivery: '6.2041.240 Sample holder for 12 quartz sample vessels 12 mL, for 909 UV Digester; Material
  Stainless steel (AISI 304); Height (mm) 185; Outer diameter (mm) 100'; '6.2414.000 Quartz sample vessel 12 mL; Outer diameter (mm) 15.6;
  Length (mm) 125; Volume (mL) 12'; p.46 (PDF p.54) '6.1446.100 PTFE stopper for UV quartz sample vessel 12 mL; Height (mm) 35; Outer
  diameter (mm) 19' (new-490 11-20: the page numbers read again from the local copy - the holder and the vessel were cited as p.46);
* p.17 (PDF p.25) 3.5 'Inserting the sample holder': 'The sample holder has to be fully filled'; 'Guide the sample holder on the mounting
  bracket into the wet end so that the slot between sample positions 1 and 12 ends up located at the front at the lamp holder (2-4)';
  'Ensure that the cylindrical guide on the bottom of the sample holder's mounting bracket clicks in place in the holder (2-5)';
* the SHAPE of the mounting bracket, drawn in Fig. 17 / 18 (p.17) and Fig. 19 (p.18) and photographed in the brochure (p.2, p.6): a hook
  in the CENTRE of the holder - a sheet-metal strap bent to an inverted U, its long leg standing on a three-arm plate, a short free leg on
  the other side, a hole in its top over the holder's axis; the three-arm plate lies over the stopper heads on three thin rods that come up
  from the bottom plate inside the ring of vessels; the cylindrical guide hangs under the plate's centre.  No legs at the rim.  The top of
  the hook runs along the arm opposite the slot, the long leg stands on the slot's side (Fig. 17 / 18);
* p.18 (PDF p.26): the temperature sensor goes into the vessel at position 6;
* p.27 (PDF p.35) 5 'Preparing samples': 'If you use fewer than twelve samples, fill the remaining sample vessels with distilled water';
  p.28 (PDF p.36) after the digestion: 'Remove the sample holder with the samples from the wet end'.
* p.7 (PDF p.15) Fig. 2: the holder (2-5) for the sample holder sits on the lamp holder (2-4) at the centre of the wet end's top.

NOT published by Metrohm (assumptions, labelled, source id uv909_holder_assumption) - every size but the 185 mm height, the 100 mm outer
diameter and the vessels' / stoppers' sizes:
* the lower construction (new-457 / new-479, unchanged): a 2 mm bottom plate (bore 50 mm round the lamp base, cut open at the slot between
  positions 1 and 12 as Fig. 17 draws it: the slot runs through the plate and both rings, so the holder goes down past the lamp holder's
  arm; its width is the gap the hole walls of positions 1 and 12 leave, 16.5 mm) the vessels stand on, two hole rings (17 mm holes, 6 mm
  deep) 30 mm and 85 mm over it (the product has two thin wire rings near the vessels' tops), the positions on an 84 mm circle (radius
  42 mm; the PTFE stoppers, 19 mm, then stand 1.45 mm apart and 1.5 mm beyond the 100 mm frame) at a 28.18 deg pitch with the slot
  (50 deg) between 12 and 1 where the lamp holder's arm passes; numbered counter-clockwise seen from above (the product: clockwise);
* the mounting bracket (new-490, sizes scaled from the brochure photo p.6 and Fig. 18 against the published 100 mm / 185 mm): three
  4.4 mm rods on a 52 mm circle (67.27 / 180 / 292.73 deg) from the bottom plate to the three-arm plate; the three-arm plate 1.5 mm
  thick, its top 155 mm over the underside (3 mm over the modelled stopper heads, which end at 152 mm: vessel 125 mm on the 2 mm plate
  with the 35 mm stopper 10 mm in it), a 20 mm hub, three 8 mm arms to 4 mm past the rods and a web under the hook's long leg; the hook
  a 20 mm wide, 2 mm thick strap: long leg 30 mm from the plate to the published 185 mm, top 22 mm long (outer faces +-11 mm from the
  axis, along the slot's axis x), short leg 11 mm; the guide 15.5 mm x 10 mm under the plate's centre, its bottom 143.5 mm over the
  holder's underside; the hole in the hook's top and the sensor clip on one arm are not modelled;
* the mass from the modelled volumes x 7900 kg/m3.

Robot handling: the hook is the grip - the two fingers on the outer faces of its long and its short leg (22 mm apart, the pinch along the
holder's x: ``pinch_axis_xy`` [1, 0] in the Matterix index row), from above on the bench (the fingertips end 2 mm over the three-arm
plate) or level from the front through the UV shield's opening (the 909 asset's front is the holder's -y).  Register: "uv909_holders" in
build_labware.registries()."""
from __future__ import annotations

import math

import trimesh

from labware_kit import LabwareAsset, Link, Prim, frame, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

M_DIR = "Chemistry-Sim/references/manuals/metrohm_909uv"
LOCAL = {
    "metrohm_909_manual_holder": {
        "kind": "manufacturer",
        "reference": "Metrohm 909 UV Digester Manual 8.909.8001EN 01.2013 (local copy " + M_DIR + "/operating_manual__909_uv_digester_manual.pdf, never published)",
        "locator": "p.47 (PDF p.55) 11.1 scope of delivery: 6.2041.240 Sample holder for 12 quartz sample vessels 12 mL, stainless steel AISI 304, "
                   "height 185 mm, outer diameter 100 mm; 6.2414.000 quartz sample vessel 12 mL, OD 15.6 mm, length 125 mm; p.46 (PDF p.54) "
                   "6.1446.100 PTFE stopper, OD 19 mm, height 35 mm; p.17 (PDF p.25) 3.5 "
                   "Inserting the sample holder (mounting bracket, slot between positions 1 and 12 at the lamp holder, cylindrical guide clicks into "
                   "the holder 2-5; Fig. 17 / 18: the bracket is a hook in the centre on a three-arm plate on three rods, the guide under the "
                   "plate, no legs at the rim); p.18 (PDF p.26) Fig. 19, sensor at position 6; p.27 (PDF p.35) fully filled holder, distilled water in "
                   "unused vessels; p.28 (PDF p.36) remove the sample holder with the samples from the wet end",
        "note": "Identity, order number, material, height, outer diameter, 12 positions, the slot, the shape of the bracket and its guide, handling as a whole.",
        "licence": "facts (page references)"},
    "metrohm_909_brochure_holder": {
        "kind": "manufacturer",
        "reference": "Metrohm 909 UV Digester brochure (local copy " + M_DIR + "/datasheet__909_uv_digester_brochure.pdf, never published)",
        "locator": "p.6 'The 909 UV Digester in detail', photo 'Sample holder with quartz sample vessels' (and p.2): the hook-shaped mounting "
                   "bracket in the centre on a three-arm plate carried by three rods, the cylindrical guide under the plate, two wire rings, "
                   "the bottom plate; 'The rack holds 12 samples'",
        "note": "Shape and proportions of the mounting bracket (sizes scaled from the photo against the published 100 mm / 185 mm: assumptions).",
        "licence": "facts (page references)"},
    "uv909_holder_assumption": {
        "kind": "assumption",
        "reference": "inner construction of the Metrohm 909 sample holder 6.2041.240 (not published by Metrohm)",
        "locator": "2 mm bottom plate with a 50 mm bore, open at the slot between positions 1 and 12 (16.5 mm, flush with their hole walls); hole rings (17 mm holes, 6 mm deep) at 30 / 85 mm; three 4.4 mm rods "
                   "on a 52 mm circle up to the three-arm plate (1.5 mm thick, top 155 mm over the underside, 20 mm hub, 8 mm arms, web under the hook's long leg); hook = strap 20 mm wide, 2 mm thick, long leg "
                   "30 mm up to the 185 mm height, top 22 mm along the slot's axis, short leg 11 mm; guide 15.5 mm x 10 mm under the plate's centre, guide bottom 143.5 mm over the underside; positions on "
                   "an 84 mm circle at 28.18 deg pitch, 50 deg slot between 12 and 1, numbered counter-clockwise; mass = modelled volumes x 7900 kg/m3",
        "note": "assumption (shape after Fig. 17 / 18 / 19 of the manual and the brochure photo p.6; sizes scaled from them, none published)", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


H = dict(od=0.100, h=0.185, plate=0.002, bore_r=0.025, ring_r=0.042, pitch_deg=(360.0 - 50.0) / 11, first_deg=25.0, hole_r=0.0085, wall=0.001,
         ring_z=(0.030, 0.085), ring_h=0.006, rod_r=0.0022, rod_r_at=0.026, rod_deg=(67.27, 180.0, 292.73),
         top_t=0.0015, hub_r=0.010, arm_w=0.008, arm_over=0.004, hook_h=0.030, hook_w=0.020, hook_t=0.002, hook_l=0.022, hook_short=0.011,
         guide_r=0.00775, guide_h=0.010, tip_clear=0.002, n=12)
H["top_z1"] = H["h"] - H["hook_h"]                       # 0.155: the three-arm plate's top face (the hook stands on it)
H["guide_z0"] = H["top_z1"] - H["top_t"] - H["guide_h"]  # 0.1435: the guide's bottom face (on the 909's holder 2-5)
PAD_HALF_M = 0.0509 / 2
"""Half the gripper pad's length (the long fingers' 50.9 mm tip, Matterix chemlab_embodied/fingers.py): the fingertips end this far beyond the TCP."""
H["grip_z"] = H["top_z1"] + H["tip_clear"] + PAD_HALF_M  # 0.18245: the TCP of the grip from above - the fingertips 2 mm over the three-arm plate
STEEL_RHO = 7900.0
STEEL_C = (0.74, 0.75, 0.77, 1.0)
VESSEL_FITS = ["metrohm_909_vessel"]


def hook_prims() -> list:
    """The mounting bracket's hook (manual Fig. 17 / 18, brochure p.6): a strap hook_w wide and hook_t thick bent to an inverted U over the
    holder's axis - the long leg on the slot's side (+x) from the three-arm plate to the top, the top hook_l long along x, the short free
    leg on the other side.  Its two outer faces (x = +-hook_l / 2) are the grip."""
    u = H
    t, w, half = u["hook_t"], u["hook_w"], u["hook_l"] / 2
    z0, z1 = u["top_z1"], u["h"]
    return [Prim("box", [t, w, (z1 - t) - z0], [half - t / 2, 0.0, (z0 + z1 - t) / 2]),                                  # long leg
            Prim("box", [u["hook_l"], w, t], [0.0, 0.0, z1 - t / 2]),                                                    # top
            Prim("box", [t, w, u["hook_short"] - t], [-(half - t / 2), 0.0, z1 - t - (u["hook_short"] - t) / 2])]        # short leg


def top_plate_prims() -> list:
    """The three-arm plate over the stopper heads: a hub, one arm to each rod (arm_over past it) and the web the hook's long leg stands on."""
    u = H
    zc = u["top_z1"] - u["top_t"] / 2
    prims = [Prim("cylinder", [u["hub_r"], u["top_t"]], [0.0, 0.0, zc])]
    r1 = u["rod_r_at"] + u["arm_over"]
    for d in u["rod_deg"]:
        a = math.radians(d)
        prims.append(Prim("box", [r1, u["arm_w"], u["top_t"]], [r1 / 2 * math.cos(a), r1 / 2 * math.sin(a), zc], [0.0, 0.0, a]))
    prims.append(Prim("box", [u["hook_l"] / 2, u["hook_w"], u["top_t"]], [u["hook_l"] / 4, 0.0, zc]))
    return prims


def SLOT_HALF_W() -> float:
    """Half the width of the slot between positions 12 and 1 (+x): the outer faces of their hole walls (0.00825 m)."""
    return H["ring_r"] * math.sin(math.radians(H["first_deg"])) - (H["hole_r"] + H["wall"])


def slot_cheeks() -> list:
    """[(x0, x1, y0, y1)] of the bottom plate's two boxes on the +y side of the slot (mirrored for -y): the first lies along the slot's
    edge from the bore to the rim, the second on it up to the first radial box (45 deg); every corner stays inside the plate's annulus."""
    u = H
    s, r0, r1 = SLOT_HALF_W(), u["bore_r"], u["od"] / 2
    y1 = u["ring_r"] * math.sin(math.radians(u["first_deg"]))            # up to the axis of position 1
    xa0, xa1 = math.sqrt(r0 * r0 - s * s), math.sqrt(r1 * r1 - y1 * y1)
    y2 = y1 + u["hole_r"]                                                # ... and on to the far side of its hole
    xb0 = xa0 + (y1 - s) / 2
    xb1 = math.sqrt(r1 * r1 - y2 * y2)
    return [(xa0, xa1, s, y1), (xb0, xb1, y1, y2)]


def positions() -> dict:
    """{'pos_k': (x, y, angle rad)} in the holder's frame (origin: centre of the underside, +x = the slot between 12 and 1, -y = front)."""
    u = H
    out = {}
    for k in range(1, u["n"] + 1):
        a = math.radians(u["first_deg"] + u["pitch_deg"] * (k - 1))
        out[f"pos_{k}"] = (u["ring_r"] * math.cos(a), u["ring_r"] * math.sin(a), a)
    return out


def _vol(p: Prim) -> float:
    if p.shape == "box":
        return p.size_m[0] * p.size_m[1] * p.size_m[2]
    if p.shape == "cylinder":
        return math.pi * p.size_m[0] ** 2 * p.size_m[1]
    return 0.0


def holder_prims() -> list:
    u = H
    prims = []
    # bottom plate: an annulus bore_r .. od/2 of radial boxes, open at the slot between positions 12 and 1 (+x): manual p.17 'the slot
    # between sample positions 1 and 12 ends up located at the front at the lamp holder', Fig. 17 draws it through the bottom plate and
    # both rings - the holder is lowered past the lamp holder's arm (new-479, 11-20: the plate was a full annulus and could not pass it).
    # The slot is as wide as the gap the hole walls of positions 1 and 12 leave (SLOT_HALF_W()); the radial boxes within 45 deg of the
    # slot give way to two boxes per side along the slot's edge (their outer corners on the 100 mm circle).
    n_p = 24
    rl = u["od"] / 2 - u["bore_r"]
    for k in range(n_p):
        a = 2 * math.pi * k / n_p
        if min(a, 2 * math.pi - a) < math.radians(37.6):
            continue
        rc = u["bore_r"] + rl / 2
        prims.append(Prim("box", [rl, 2 * math.pi * (u["od"] / 2) / n_p * 1.05, u["plate"]], [rc * math.cos(a), rc * math.sin(a), u["plate"] / 2], [0.0, 0.0, a]))
    for (x0, x1, y0, y1) in slot_cheeks():
        for s in (-1.0, 1.0):
            prims.append(Prim("box", [x1 - x0, y1 - y0, u["plate"]], [(x0 + x1) / 2, s * (y0 + y1) / 2, u["plate"] / 2]))
    # hole walls at the two ring heights: 8 thin boxes round each position
    rw = u["hole_r"] + u["wall"] / 2
    for (x, y, _a) in positions().values():
        for z in u["ring_z"]:
            for j in range(8):
                b = 2 * math.pi * j / 8
                prims.append(Prim("box", [u["wall"], 2 * math.pi * rw / 8 * 1.1, u["ring_h"]], [x + rw * math.cos(b), y + rw * math.sin(b), z], [0.0, 0.0, b]))
    # the mounting bracket as manual Fig. 17 / 18 / 19 and the brochure photo p.6 show it, new-490 11-20; before: a bar
    # from rim to rim on two legs at the rim, a construction of its own): three rods inside the ring of vessels from the bottom plate up
    # to the three-arm plate over the stopper heads, the cylindrical guide under the plate's centre, the hook on it.  No legs at the rim.
    zr0, zr1 = u["plate"], u["top_z1"] - u["top_t"]
    for d in u["rod_deg"]:
        a = math.radians(d)
        prims.append(Prim("cylinder", [u["rod_r"], zr1 - zr0], [u["rod_r_at"] * math.cos(a), u["rod_r_at"] * math.sin(a), (zr0 + zr1) / 2]))
    prims.extend(top_plate_prims())
    prims.append(Prim("cylinder", [u["guide_r"], u["guide_h"]], [0.0, 0.0, u["guide_z0"] + u["guide_h"] / 2]))
    prims.extend(hook_prims())
    return prims


def build_uv909_holder() -> LabwareAsset:
    u = H
    prims = holder_prims()
    vol = sum(_vol(p) for p in prims)
    mass = vol * STEEL_RHO
    vis = trimesh.util.concatenate([p.mesh() for p in prims])
    a = LabwareAsset("metrohm_909_sample_holder_6_2041_240", "labware.metrohm_909_sample_holder_6_2041_240",
                     "Metrohm 909 UV 消解仪样品架（6.2041.240，12 位石英样品管）",
                     "Metrohm sample holder for 12 quartz sample vessels 12 mL (6.2041.240), 909 UV Digester", "racks", "labware.rack.tube", "passive",
                     sources=_src("metrohm_909_manual_holder", "metrohm_909_brochure_holder", "uv909_holder_assumption", "robot_access"),
                     description_zh="909 UV 消解仪的样品架（6.2041.240，不锈钢 AISI 304，高 185 mm、外径 100 mm；说明书第 47 页）：12 支石英样品管围着 UV 灯；"
                                    "按说明书第 3.5 节用安装支架把整架放进 wet end（1 与 12 号位之间的缺口对准灯座，支架底部的圆柱导向卡入 2-5 座），"
                                    "消解完整架取出（第 28 页）。安装支架按说明书图 17–19 和宣传册第 6 页：正中间的弯钩（倒 U 形薄板）立在三叉板上，"
                                    "三叉板由三根细杆撑着，圆柱导向在板下，边缘没有腿。除高 185 mm、外径 100 mm 外，所有尺寸（底板、孔环、杆、三叉板、弯钩、导向、位距）为假设。")
    a.add(Link("body", "样品架", "竖直承放 12 支石英样品管；按安装支架整架放入、取出 wet end",
               "不锈钢：底板、两层孔环、三根细杆、三叉板、板下圆柱导向、正中间的弯钩（倒 U 形薄板）",
               visual=[(vis, STEEL_C)], collision=prims,
               solid_collision=[Prim("cylinder", [u["od"] / 2, u["h"]], [0.0, 0.0, u["h"] / 2])],
               mass_kg=mass, mass_evidence="assumption",
               mass_note_zh=f"建模体积 {vol * 1e6:.1f} cm3 × 7900 kg/m3 = {mass:.3f} kg（假设）",
               material="stainless_steel", geometry_evidence="assumption",
               geometry_note_zh="高 185 mm、外径 100 mm、材料、12 位、缺口、导向和支架形状按说明书与宣传册；其余尺寸为假设"))
    fr = top_down_frames(u["grip_z"], u["h"], u["hook_l"], yaw_free=False, xy=(0.0, 0.0), contact_z=(u["h"] - u["hook_short"], u["h"]),
                         note_zh="抓安装支架的弯钩：两指夹在长腿和短腿的外侧面上（相距 22 mm，沿样品架的 x 轴夹）；台面上从上方抓（指尖停在三叉板上方 2 mm），"
                                 "在仪器里从前方经防护罩开口水平伸入")
    for n, (x, y, ang) in positions().items():
        q = [0.0, 0.0, 0.0, 1.0]  # (upright, yaw 0 as the vessels stand everywhere: a turned seat pose made the stack joints wrench the holder round, n457_uv1j)
        fr[f"{n}_seat"] = frame([x, y, u["plate"]], "base_link", rot=q, note_zh=f"{n}：样品管底中心（底板上）")
        a.ports.append({"name": n, "part": "body", "kind": "storage", "position_m": [round(x, 5), round(y, 5), u["plate"]],
                        "rot_xyzw": [round(v, 6) for v in q],
                        "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.008, "radius_m": u["hole_r"], "moves_with": "body", "headroom_m": None,
                        "fits": list(VESSEL_FITS), "note_zh": f"{n}：石英样品管底中心；1–12 号位自缺口逆时针（俯视），6 号位放温度传感器"})
    a.labware = {
        "type_id": a.asset_type_id, "family": "uv_sample_holder", "labware_class": "sample_holder",
        "fits": ["metrohm_909_holder"],
        "maker": "Metrohm", "model": "Sample holder for 12 quartz sample vessels 12 mL (909 UV Digester)", "catalogue_no": "6.2041.240",
        "nominal_capacity_m3": None, "nominal_capacity_evidence": None, "brim_capacity_m3": None,
        "holds": ["labware.metrohm_quartz_vessel_12ml"], "holds_families": list(VESSEL_FITS), "carried_with_load": True,
        "frames": fr, "empty_mass_kg": round(mass, 6),
        "mass_evidence": "assumption: modelled volumes x 7900 kg/m3 (Metrohm publishes no mass)",
        "franka_grasp_ok": True, "grasp_note": "by the mounting bracket's hook (22 mm across its two legs, pinch along x)", "stands_upright": True, "closure": None,
        "instrument_fit": {"instrument.metrohm_909uv": {"slot": "holder", "note_zh": "整架放入 wet end：缺口对准灯座，导向卡入 2-5 座（说明书 3.5）"}}}
    a.prop("body", "order_no", "6.2041.240", "1", "货号（说明书第 47 页）", "documented", ["metrohm_909_manual_holder"])
    a.prop("body", "height_m", u["h"], "m", "高 185 mm（说明书第 47 页）", "documented", ["metrohm_909_manual_holder"])
    a.prop("body", "outer_diameter_m", u["od"], "m", "外径 100 mm（说明书第 47 页）", "documented", ["metrohm_909_manual_holder"])
    a.prop("body", "positions", u["n"], "1", "12 位（说明书第 47 页）", "documented", ["metrohm_909_manual_holder"])
    a.prop("body", "pitch_deg", u["pitch_deg"], "deg", "位距与缺口（假设）", "assumption", ["uv909_holder_assumption"])
    a.prop("body", "bracket_shape", "centre hook on a three-arm plate on three rods, guide under the plate", "1",
           "安装支架形状（说明书图 17–19，宣传册第 6 页）", "documented", ["metrohm_909_manual_holder", "metrohm_909_brochure_holder"])
    a.prop("body", "guide_bottom_height_m", u["guide_z0"], "m", "导向底面离样品架底面的高度（假设）", "assumption", ["uv909_holder_assumption"])
    a.prop("body", "hook_grip_width_m", u["hook_l"], "m", "弯钩两腿外侧面的间距（假设）", "assumption", ["uv909_holder_assumption"])
    a.limitations_zh = ["外形、材料、位数、缺口、导向和安装支架的形状按说明书与宣传册；底板、孔环、杆、三叉板、弯钩、导向的尺寸与质量为假设。",
                        "两层孔环是假设的带壁孔环（真实产品是靠近管口的两圈细钢丝环）；位号按俯视逆时针（真实产品为顺时针）。",
                        "弯钩顶上的孔和三叉板一臂上的温度传感器夹未建模；温度传感器（6.1110.010）插入 6 号位的动作未建模。"]
    return a


BUILDERS = {
    "metrohm_909_sample_holder_6_2041_240": build_uv909_holder,
}
