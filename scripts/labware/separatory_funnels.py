"""Separatory funnel for the chemlab material world wave 7c, 2026-10-27): batch liquid-liquid extraction.

* labware.dwk_duran_separating_funnel_250ml - DWK Life Sciences DURAN separating funnel, conical form, graduated, with PTFE key
  (stopcock), 250 mL, socket NS 29/32, DIN ISO 4800; DWK no. 1064806 (distributor part 6.236 520).  Height 280 mm (DWK variant
  table: "1064806 | 250 | 280 | 29/32", capacity mL / height mm / socket).  The stopper (NS 29/32, polyethylene) is a stated
  assumption: the listings name no stopper; the world's stopper is the funnel's closure ('stopper': robot uncap / recap; robot vent
  opens the stopcock of the stoppered, inverted funnel for a moment; robot drain runs liquid out through the stopcock).

The chemlab world (world/robot.py drain / vent / swirl = shaking the stoppered funnel, world/lle.py two liquid phases) reads family
'separatory_funnel'.  NOT in the default lab stock (the L5 instructions say the lab has no separatory funnel; washes run on the
FLLEX): task worlds add it (labtasks/l4_extraction.py).

Documented: identity, capacity, conical form, graduation, PTFE key, NS 29/32 socket, DIN ISO 4800, overall height 280 mm.  Not
published, therefore stated assumptions: the body diameter and the split of the 280 mm into stem, stopcock, cone, shoulder and
neck (a conical 250 mL funnel holding ~300 mL to the brim), the 1.6 mm glass wall, the stopcock key / stopper masses.  The PTFE
key is a side bar in the real stopcock; here it is a round bulge of the stem (geometry only).  Grasped by the robot at its neck
(34.5 mm across), not at the 86 mm body.  It does not stand on its own: it hangs in a funnel ring on a stand at the work pad
(assumption: the pad positions carry such a ring for it).  Manufacturer documents are not copied.  No Isaac/USD conversion.

Register (one small Edit): "separatory_funnels" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

import consumables as CS
from containers import GLASS_CLEAR
from glassware import FINGER_PAD_HALF_M
from labware_kit import HAND_ABOVE_TCP_M, Link, Prim, frame, revolve, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-27"
LOCAL = {
    "dwk_separating_funnel_1064806": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, DURAN Separating Funnel, with PTFE Key (https://www.dwk.com/duran-separating-funnel-with-ptfe-key)",
        "locator": "variant table row '1064806 | 250 | 280 | 29/32' (article no., nominal capacity mL, height mm, socket NS) - read in a web "
                   "search result of the page (" + ACCESS + "); the page itself did not load in full here",
        "note": "Height and socket of the 250 mL funnel.", "licence": "facts"},
    "labfriend_6236520": {
        "kind": "publication",
        "reference": "LabFriend, 'DWK Separating Funnel, 250 mL, DURAN, Conical Form, With PTFE Cock, Graduated' "
                     "(https://www.labfriend.co.za/dwk-separating-funnel-250ml-duran-conical-form-with-ptfe-cock-graduated)",
        "locator": "product specifications: Brand DWK Life Sciences; Nominal capacity 250 ml; Socket NS 29/32; Material DURAN glass; Material "
                   "stopcock PTFE key; Shape Conical; Standard DIN ISO 4800; With graduation Yes; Manufacturer P/N 1064806; Part Number "
                   "6.236 520 (" + ACCESS + ")",
        "note": "Distributor listing of the maker's product: identity, form, stopcock, socket, standard.", "licence": "facts"},
    "hermes_6236520": {
        "kind": "publication",
        "reference": "Hermes LabSystems catalogue, 'Separating funnel, conical, DURAN, with PTFE key' "
                     "(https://katalog.hermeslab.sk/en/Separating-funnel-conical-DURAN-sup-R-sup-with-PTFE-key-p)",
        "locator": "'The conical shape makes it suited for phase separation. With easy-to-read double graduated scale.'; variants 6236521 / "
                   "1064805 100 ml NS 19/26, 6236520 / 1064806 250 ml NS 29/32, 6803253 / 1064807 500 ml, 4652492 / 1064809 1000 ml; pack 1 "
                   "(" + ACCESS + ")",
        "note": "Second distributor listing: the 250 mL variant, NS 29/32, pack of one.", "licence": "facts"},
    "separating_funnel_geometry_assumption": {
        "kind": "assumption",
        "reference": "separating funnel body diameter, stem / stopcock / neck lengths, wall, stopper and key masses (not published)",
        "locator": "of the documented 280 mm: stem 75 mm (OD 8 mm), stopcock 20 mm (key housing modelled as a 22 mm round bulge), cone "
                   "120 mm to an 86 mm shoulder, shoulder 25 mm, NS 29/32 neck 40 mm (OD 34.5 mm, bore 29.2 mm); glass wall 1.6 mm; brim "
                   "volume ~300 mL (the cone from its apex, the stem bore not counted); masses: glass = modelled volume x 2230 kg/m3, PTFE "
                   "key 12 g, PE stopper 6 g (assumptions)",
        "note": "assumption", "licence": "n/a"},
    "nichols_extraction_procedure": {
        "kind": "publication",
        "reference": "L. Nichols, Organic Chemistry Laboratory Techniques, LibreTexts, 4.6 'Step-by-Step Procedures For Extractions' "
                     "(https://chem.libretexts.org/Bookshelves/Organic_Chemistry/Organic_Chemistry_Lab_Techniques_(Nichols)/04%3A_Extraction/"
                     "4.06%3A_Step-by-Step_Procedures_For_Extractions)",
        "locator": "single extraction, step 8: 'Pressure may build up inside the separatory funnel when solutions are mixed'; step 9: "
                   "'periodically stopping to vent the system'; step 10: 'The interface between the layers should settle rather quickly, "
                   "often within 10 seconds or so'; step 15: 'It is proper technique to drain the bottom layer through the stopcock' and "
                   "'to pour out the top layer from the top of the funnel' (" + ACCESS + ")",
        "note": "How a separatory funnel is used (venting, settling, draining) - the world's rules.", "licence": "facts (quotes)"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)

H = 0.280                    # documented overall height
WALL = 0.0016
PTFE_WHITE = (0.95, 0.95, 0.93, 1.0)
PE_WHITE = (0.92, 0.92, 0.90, 1.0)
KEY_KG = 0.012               # PTFE stopcock key (assumption)
STOPPER_KG = 0.006           # PE stopper NS 29/32 (assumption)


def separating_funnel_250() -> object:
    z_cock0, z_apex, z_sh, z_neck = 0.075, 0.095, 0.215, 0.240
    r_stem, r_cock, r_sh, r_neck = 0.004, 0.011, 0.043, 0.01725
    outer = [(0.0, 0.0), (r_stem, 0.0), (r_stem, z_cock0), (r_cock, z_cock0 + 0.003), (r_cock, z_apex - 0.003), (0.006, z_apex),
             (r_sh, z_sh), (r_neck, z_neck), (r_neck, H)]
    inner = [(r_neck - 0.0026, H), (r_neck - 0.0026, z_neck), (r_sh - WALL, z_sh), (0.0, z_apex + 0.0025)]
    a = CS._open_revolved("dwk_duran_separating_funnel_250ml", "DWK DURAN 分液漏斗 250 mL（锥形，带刻度，PTFE 活塞，NS 29/32，1064806）",
                          "DWK DURAN separating funnel 250 mL, conical, graduated, PTFE key, NS 29/32 (1064806)",
                          "separatory_funnel", "separatory_funnel", outer, inner, "borosilicate_3_3", GLASS_CLEAR, 250e-6,
                          "documented (DWK 1064806: nominal capacity 250 mL)", ("separatory_funnel", "funnel_ring"), "DWK Life Sciences",
                          "DURAN separating funnel, conical form, graduated, with PTFE key, 250 mL, NS 29/32, DIN ISO 4800",
                          "1064806 (distributor part 6.236 520)",
                          ("dwk_separating_funnel_1064806", "labfriend_6236520", "hermes_6236520", "separating_funnel_geometry_assumption",
                           "nichols_extraction_procedure", "robot_access"), "dwk_separating_funnel_1064806",
                          ["高 280 mm、250 mL、NS 29/32、PTFE 活塞、锥形带刻度按 DWK/经销商资料；直径、各段长度、壁厚与质量为假设。",
                           "不能自立：挂在工作台面的漏斗圈上（假设）；机器人夹瓶颈（34.5 mm），不夹 86 mm 的瓶身。",
                           "塞子（PE，NS 29/32）为假设；摇动（swirl）时须塞上，摇后排气（robot vent）；放液（robot drain）前取下塞子。"],
                          "间歇液液萃取用 DWK DURAN 250 mL 锥形分液漏斗（PTFE 活塞，NS 29/32，DIN ISO 4800，1064806）。",
                          n_ring=16, min_t=0.0016, upright=False)
    glass = a.links[0].mass_kg
    # PTFE stopcock key: a horizontal bar through the stopcock barrel (fixed part; 12 g assumption)
    key_len, key_r = 0.050, 0.0045
    key_vis = trimesh.creation.cylinder(radius=key_r, height=key_len, sections=24)
    key_vis.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    a.add(Link("stopcock_key", "PTFE 活塞芯", "转动开关放液", "PTFE 活塞芯（横穿活塞套；质量 12 g 为假设）", parent="body",
               origin_m=[0.0, 0.0, 0.085], visual=[(key_vis, PTFE_WHITE)],
               collision=[Prim("cylinder", [key_r, key_len], [0.0, 0.0, 0.0], [math.pi / 2, 0.0, 0.0])],
               solid_collision=[Prim("cylinder", [key_r, key_len], [0.0, 0.0, 0.0], [math.pi / 2, 0.0, 0.0])],
               mass_kg=KEY_KG, mass_evidence="assumption", mass_note_zh="PTFE 活塞芯 12 g（假设）", material="ptfe",
               geometry_evidence="assumption", geometry_note_zh="真实为侧向手柄；此处为横向圆柱"))
    # PE stopper NS 29/32: a tapered plug in the socket and a flat head (detachable part = the world's cap: uncap / recap)
    plug_h, head_h = 0.030, 0.012
    r_top, r_bot, r_head = 0.01460, 0.01310, 0.0185
    st_vis = revolve([(0.0, -plug_h), (r_bot, -plug_h), (r_top, 0.0), (r_head, 0.0), (r_head, head_h), (0.0, head_h)], sections=48)
    a.add(Link("stopper", "NS 29/32 塞子", "塞住瓶口：摇动前塞上，放液前取下", "PE 塞子 NS 29/32（塞子为假设：资料未列）",
               parent="body", origin_m=[0.0, 0.0, H],
               joint={"type": "prismatic", "axis": [0, 0, 1], "limits": [0.0, plug_h + 0.002], "evidence": "assumption",
                      "note_zh": "沿 +Z 拔出；行程超过塞长后与瓶身分离（world: uncap / recap）"},
               visual=[(st_vis, PE_WHITE)], collision=[Prim("cylinder", [r_head, head_h], [0.0, 0.0, head_h / 2]),
                                                      Prim("cylinder", [r_bot, plug_h], [0.0, 0.0, -plug_h / 2])],
               solid_collision=[Prim("cylinder", [r_head, head_h + plug_h], [0.0, 0.0, (head_h - plug_h) / 2])],
               mass_kg=STOPPER_KG, mass_evidence="assumption", mass_note_zh="PE 塞子 6 g（假设）", material="pe",
               geometry_evidence="assumption", detachable=True))
    top = H + head_h
    # top-down grasp at the neck (34.5 mm across; the 86 mm body is wider than the gripper opens): the palm (HAND_ABOVE_TCP_M above
    # the TCP) clears the stopper head
    z_g = top - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, top, 2 * 0.01725, yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓 NS 29/32 瓶颈（34.5 mm）；瓶身 86 mm 超出夹爪")
    fr["grasp"]["holds"] = "neck"
    fr["stopper_grasp"] = frame([0, 0, H + head_h / 2], "base_link", width_m=round(2 * r_head, 5), franka_ok=True, yaw_free=True,
                                note_zh="塞子头中心；夹住后沿 +Z 拔出")
    a.labware.update({
        "frames": fr,
        "closure": {"type": "stopper", "thread": "NS 29/32 ground-glass socket, PE stopper (assumption)", "link": "stopper",
                    "joint": "stopper_joint", "axis": [0, 0, 1], "detach_after_m": round(plug_h + 0.002, 4), "cap_seat_z_m": H,
                    "parts": {"body": "parts/body.urdf", "stopper": "parts/stopper.urdf"},
                    "rule_zh": "开塞 = 夹住塞子头沿 +Z 拔出 → 独立刚体；塞回 = 对准瓶口压入。world: uncap / recap。"},
        "mass_cap_kg": STOPPER_KG,
        "empty_mass_kg": round(glass + KEY_KG + STOPPER_KG, 5),
        "mass_body_kg": round(glass + KEY_KG, 5),
        "mass_evidence": "assumption (modelled glass volume x 2230 kg/m3 + PTFE key 12 g + PE stopper 6 g, each a part)",
        "materials": {"body": "borosilicate_3_3", "stopcock_key": "ptfe", "stopper": "pe"},
        "franka_grasp_ok": True,
        "grasp_note": "grasped at the NS 29/32 neck (34.5 mm across); the 86 mm body is wider than the gripper opens",
        "stopcock": {"key": "PTFE", "drain": "lower phase first", "source_id": "labfriend_6236520"},
        "socket": "NS 29/32",
        "standard": "DIN ISO 4800",
        "height_m": H,
        "height_with_stopper_m": round(top, 4),
    })
    return a


BUILDERS = {
    "dwk_duran_separating_funnel_250ml": separating_funnel_250,
}
