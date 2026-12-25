"""Flash-chromatography and rotavap consumables the world bridges use (labware round 3, 2026-10-26).

* labware.chromatographydirect_tt_b_13100 - Chromatography Direct TT-B-13100 test tube 10 mL, 13 x 100 mm, borosilicate glass
  5.1 (pack of 1000): the Biotage Selekt fraction tube (chemlab/chemlab/world/bridges_selekt.py ``TUBE``).
* labware.biotage_fsrd_0445_0005 / _0010 / _0025 / _0050 - Biotage Sfär Silica D - Duo 60 um 5 / 10 / 25 / 50 g prepacked flash
  columns, with the Duo top (Sfär cap SFCAP-0010 / -0025 / -0100: insert, o-ring and male luer plug) as the screw cap
  (bridges_selekt.py ``SFAR`` / ``make_cartridge``).
* labware.biotage_selekt_rack_416301sp - Biotage 13 x 100 mm RFID rack for the Selekt (48 positions, part 416301SP, pack of 3):
  the racks A, B, C of the Selekt collection bed (bridge positions A1 ... C48).
* labware.duran_expansion_adapter_286548201 - DWK DURAN expansion adapter, socket NS 29/32, cone NS 24/29 (cat. 28 654 82 01):
  puts an NS 24/29 flask (Radleys Carousel 6 Plus) on the NS 29/32 vapour duct of the IKA RV 10 (bridges_rv10.py ``ADAPTER``).

What is documented is cited per value (``LOCAL`` sources below; vendor PDFs and pages read on this machine are not copied).
Not published, therefore stated assumptions: the tube wall (a comparable Scherf 13 x 100 mm boro 5.1 tube, 0.5-0.6 mm), every
outer size of the Sfär columns (the 50 g column is measured on the maker's side-view photo, scaled by its ISO male-luer tip; the
5 / 10 / 25 g housings are scaled from it around the documented bed sizes), the rack frame (layout 8 x 6 from the maker's rows
and the Selekt runtime, 18 mm pitch, frame sizes), the adapter's length and walls, and every mass (modelled volume x density).
No Isaac/USD conversion here.

Register (lead): add "flash_ware" to the module list in build_labware.registries().
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

from labware_kit import (FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, fill_height, frame, inner_volume_below,
                         profile_volume, revolve, ring_boxes, top_down_frames)
from racks import FINGER_BASE, FINGER_TIP, TIP_BELOW_TCP          # Franka finger collision sizes (franka_description)
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-26"
SELEKT_MANUAL = "Chemistry-Sim/references/manuals/biotage_selekt/operating_manual__biotage_selekt_user_manual.pdf"
BORO33 = 2230.0                     # borosilicate glass 3.3 (ISO 3585)
BORO51 = 2340.0                     # borosilicate glass 5.1 class (SCHOTT FIOLAX clear 2.34 g/cm3), assumption for TT-B-13100
PP = 900.0                          # polypropylene (pp_hdpe_density)
SILICA = 2300.0                     # silica density of the chemlab world (substances: silica 2300 kg/m3): the packed silica volume
GLASS_CLEAR = (0.86, 0.93, 0.96, 0.35)
PP_WHITE = (0.93, 0.94, 0.94, 0.55)          # translucent PP housing (PPS497 photos)
SILICA_WHITE = (0.97, 0.97, 0.95, 1.0)
SFAR_ORANGE = (0.96, 0.52, 0.12, 1.0)        # Duo cap colour (PPS497 photos: orange flower cap)
RACK_GREY = (0.78, 0.79, 0.80, 1.0)          # light-grey rack frame (Selekt manual Figure 3)
FINGER_PAD_HALF_M = 0.009

LOCAL = {
    # ------------------------------------------------------------------ fraction tube
    "cd_tt_b_13100": {
        "kind": "manufacturer",
        "reference": "Chromatography Direct, 'Test tube 10ml, 13mm x 100mm, Borosilicate Glass 5.1' (https://www.chromatographydirect.com/product/test-tube-10ml-13mm-x-100mm-5063)",
        "locator": "product table: Part No. TT-B-13100, Unit/Measure PK/1000, Volume 10ml, Type Test Tube, Vial Height 100mm, Vial Width 13mm, "
                   "Vial Material Borosilicate Glass 5.1, Label No; product photo 5063_1 (rimless, round bottom)",
        "note": "Identity, capacity, outer size, glass and pack size of the Selekt fraction tube; page saved by the selekt agent and read " + ACCESS + ".",
        "licence": "facts"},
    "scherf_13x100_wall": {
        "kind": "manufacturer",
        "reference": "Scherf test tubes 100 x 13 mm, wall 0.5-0.6 mm, boro 5.1 glass, without rim, round bottom, pack of 250 (LabFriend listing "
                     "https://www.labfriend.com.au/scherf-test-tubes-100x13mm-boro-51-glass-without-rim-round-bottom-pack-250)",
        "locator": "listing title: wall 0.5-0.6 mm, boro 5.1, without rim, round bottom (search-indexed " + ACCESS + ")",
        "note": "Wall thickness of a comparable rimless 13 x 100 mm borosilicate 5.1 tube from another maker (Chromatography Direct publishes "
                "none): 0.55 mm is used for TT-B-13100 (assumption, stated).",
        "licence": "facts"},
    "schott_fiolax_clear": {
        "kind": "manufacturer",
        "reference": "SCHOTT FIOLAX clear (borosilicate tubing glass, expansion 4.9e-6/K) data sheet (media.schott.com)",
        "locator": "density at 25 C 2.34 g/cm3; mean linear expansion 20-300 C 4.9e-6 /K (ISO 7991) (search-indexed " + ACCESS + ")",
        "note": "Density of a borosilicate tubing glass of the 5.1 expansion class; used for the tube mass (the tube maker does not name its glass grade).",
        "licence": "facts"},
    # ------------------------------------------------------------------ Selekt racks
    "selekt_manual_racks": {
        "kind": "manufacturer",
        "reference": "Biotage Selekt User Manual P/N 416183 (c) 2020 (public copy https://bpm-wiki.cnsi.ucsb.edu/dokuwiki/lib/exe/fetch.php?media=biotage_selekt_user_manual.pdf; "
                     "local " + SELEKT_MANUAL + ", never published)",
        "locator": "printed p.1 'Racks and Vessels': 48 positions for 13 x 100 mm tubes with a vessel volume of 9 mL; collection tray with up to three racks "
                   "(Figure 3); all racks carry an RFID tag; printed p.1 'Columns': columns on the right side and on the front (up to 50 g); "
                   "printed p.12 'Collection Order': racks used in alphabetical order, dispensing left to right starting with the front vessel row; "
                   "printed p.26 'Rack Parameters': name, columns, rows, vessel volume (only the vessel volume can be lowered)",
        "note": "Rack capacity, vessel volume, fill order and the column positions of the Selekt.",
        "licence": "facts (page references)"},
    "selekt_br01_racks": {
        "kind": "manufacturer",
        "reference": "Biotage Selekt Family brochure BR01 (https://www.biotage.com/hubfs/BR01-Biotage-Selekt-brochure-digital.pdf; local copy in the same manual folder)",
        "locator": "p.10 ordering table: 416301SP 13 x 100 mm RFID rack, quantity 3 (also 416302SP 16 x 100, 416303SP 16 x 150, 416305SP 18 x 150, 416306SP 25 x 150 mm)",
        "note": "Catalogue number and pack size of the 13 x 100 mm rack.",
        "licence": "facts"},
    "selekt_pps494": {
        "kind": "manufacturer",
        "reference": "Biotage Selekt Technical Specifications PPS494 (c) 2018 (local copy in the same manual folder)",
        "locator": "p.1: max number of fractions 144 with no rack change using 13 x 100 mm racks; rack types 13 x 100 ... 480 mL; single-bed footprint 335 x 393 mm",
        "note": "Three 48-position racks per collection tray.",
        "licence": "facts"},
    "selekt_rack_assumption": {
        "kind": "assumption",
        "reference": "Biotage 416301SP rack frame (no drawing or size published)",
        "locator": "engineering values; layout from the maker's rows + the Selekt runtime / instrument asset",
        "note": "48 positions as 8 columns x 6 rows: the manual dispenses by rows (p.12), the Selekt runtime and the instrument asset "
                "(assets/expansion_batch03/t2_vacuum/biotage_selekt, rack_0..2) use rows of 8 at 18 mm, and the manual's Figure 3 shows the same "
                "frame with 7 x 5 positions for 16 mm tubes.  Pitch 18 mm both ways, holes 14 mm, frame 148 x 108 x 58 mm (2 mm walls, 3 mm floor "
                "and hole plate) so three racks fit the instrument asset's 108 mm rack spacing; light-grey PP after Figure 3; mass = modelled "
                "volume x 900 kg/m3.",
        "licence": "n/a"},
    # ------------------------------------------------------------------ Sfär columns
    "sfar_pps497": {
        "kind": "manufacturer",
        "reference": "Biotage Sfär Columns brochure PPS497.V.2 (c) 2020 (https://www.biotage.com/hubfs/bynder/Document/PPS497.V.2-biotage-sfar-columns-brochure.pdf)",
        "locator": "p.16-17 'Biotage Sfär Product Specifications': FSRD-0445-0005/0010/0025/0050 = Silica, Duo - Samplet Support, Silica D, "
                   "weight 5/10/25/50 g, silica 60 um; capacity 50-500 mg / 100-1000 mg / 200-2000 mg / 0.5-5 g; flow rate 18/40/80/120 mL/min; "
                   "CV 9/15/42/80 mL; pressure 17 bar; pack size 20/20/20/10.  p.5: the Duo cap is the orange flower-shaped cap that can be "
                   "opened (cap wrench for 50 g and up).  p.8: side-view photo of FSRD-0445-0050 (label: 17 bar/250 psi, 120 mL/min, 0.5-5 g, "
                   "CV 80 mL).  p.18 ordering information (pack sizes)",
        "note": "Part numbers, packed silica mass, CV, capacity, flow and pressure limits, cap design; photo for the 50 g outer shape.",
        "licence": "facts (page references; no figure copied)"},
    "sfar_pps385": {
        "kind": "manufacturer",
        "reference": "Biotage 'Scale-up and method development resources' PPS385.V.10 (c) 2026 "
                     "(https://www.biotage.com/hubfs/bynder/Document/PPS385.V.10-biotage-flash-purification-scale-up-method-development-resources.pdf)",
        "locator": "p.5 'Column dimensions for calculations': Sfär 5 g 1.55 x 4.4 cm (7 mL), 10 g 2.05 x 5.50 cm (18 mL), 25 g 2.91 x 7.40 cm "
                   "(49 mL), 50 g 3.85 x 7.90 cm (92 mL) (inner diameter x length, cylinder volume); p.7 'CV values': SFAR (60 micron) "
                   "9 / 15 / 42 / 80 mL",
        "note": "Packed-bed inner diameter and length and the column volume per size.",
        "licence": "facts"},
    "sfar_ui391": {
        "kind": "manufacturer",
        "reference": "Biotage Sfär Flash Columns User Guide UI391 v1 (2018) (distributor copy https://www.technoprocur.cz/data/files/Tomas/ui391_v1_-_biotage_sfr_user_guide.pdf)",
        "locator": "p.3: remove the Luer-slip adapter on the outlet for Biotage systems; liquid loading through the inlet Luer; direct-on-frit "
                   "loading = remove the cap of the Duo column and its insert, load, screw the cap back on; p.5 Table 5 'Volume and weight "
                   "for bulk dry load media': usable volume 3 / 3 / 14 / 28 mL and silica mass 1.5 / 1.5 / 7 / 14 g for the 5 / 10 / 25 / 50 g columns",
        "note": "The Duo top cavity a dry load can fill, and how the cap and insert come off.",
        "licence": "facts"},
    "sfar_caps": {
        "kind": "manufacturer",
        "reference": "Biotage Sfär accessories page (https://www.biotage.com/products/sfar-accessories)",
        "locator": "'Caps': SFCAP-0010 Biotage Sfar Cap 5/10g with insert, o-ring and Male luer plug (pack 20); SFCAP-0025 Cap 25g (20); "
                   "SFCAP-0100 Cap 50/100g (20); SFCAP-0350 Cap 200/350g (4)",
        "note": "Catalogue numbers of the Duo tops (the screw cap of each column); the 5 and 10 g columns share one cap size. Page read " + ACCESS + ".",
        "licence": "facts"},
    "iso80369_7_luer": {
        "kind": "publication",
        "reference": "ISO 80369-7:2021 Small-bore connectors for liquids and gases in healthcare applications - Part 7: Connectors for intravascular "
                     "or hypodermic applications (Luer 6 % taper; successor of ISO 594-1)",
        "locator": "male conical fitting: diameter at the end of the tip about 3.93 mm, 6 % taper",
        "note": "Used only as the length scale of the PPS497 p.8 photo (the outlet Luer-slip tip of the 50 g column).",
        "licence": "facts"},
    "sfar_photo_estimate": {
        "kind": "photo",
        "reference": "PPS497.V.2 p.8 side-view photo of FSRD-0445-0050 (Sfär Silica D Duo 50 g), rendered at 300 dpi on this machine",
        "locator": "silhouette in pixels along the axis: inlet luer 89 px (dia 58), cap 345 (dia 600), neck 130 (dia 390), flange 30 (dia 441), "
                   "body 795 (dia 369), outlet nozzle 70 (dia 91/50), Luer-slip tip 81 (dia 33-36); total 1540 px; scale 8.2 px/mm from the "
                   "ISO male-luer tip (8.1-8.2) - the same scale gives the body 45.0 mm = documented bed 38.5 mm + 2 x 3.25 mm wall",
        "note": "Outer shape of the 50 g column (total 188 mm, body O 45 mm, cap O 73 mm x 42 mm, flange O 54 mm); +-3 % from the scale.",
        "licence": "n/a"},
    "sfar_assumption": {
        "kind": "assumption",
        "reference": "Sfär Duo housing details not published",
        "locator": "engineering values",
        "note": "Housing wall 3.25 mm for every size (photo of the 50 g); body length = bed length + 17.95 mm (the 50 g photo); cap, neck and "
                "flange of the 10 / 25 g scaled from the 50 g by the body diameter (the 5 g column shares the 10 g cap SFCAP-0010, so it gets the "
                "10 g cap, neck and flange); outlet nozzle and Luer-slip tip as the 50 g; inner bore = bed diameter up to the housing rim, rim "
                "at 55 % of the cap height; the cap's insert/spacer is not a separate part; cap release 1 turn; masses = modelled PP volume x "
                "900 kg/m3, the ribbed flower cap counted half solid.",
        "licence": "n/a"},
    # ------------------------------------------------------------------ expansion adapter
    "duran_286548201": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, 'DURAN Expansion Adapter, socket NS 29/32, cone NS 24/29' (https://www.dwk.com/duran-expansion-adapter-socket-ns-2932-cone-ns-2429-286548201); "
                     "family table also on labmallx.com/shop/duran-expansion-adapter-socket-cone and apg-pharma.com (art. 286548201)",
        "locator": "cat. 28 654 82 01: socket NS 29/32, cone NS 24/29, borosilicate glass 3.3, pack of 10, no DIN 12257 remark (siblings 286548004 / "
                   "286548107 comply with DIN 12257); no length published (search-indexed " + ACCESS + ")",
        "note": "Identity, joints, glass and pack size of the adapter that carries an NS 24/29 flask on the RV 10 vapour duct.",
        "licence": "facts"},
    "eisco_ch0820e_length": {
        "kind": "manufacturer",
        "reference": "Eisco Labs CH0820E 'Expansion Adapter, 29/32 Socket Size, 24/29 Cone Size, Borosilicate Glass' (https://www.eiscolabs.com/products/ch0820e)",
        "locator": "listing: overall length 3.5 in (89 mm) (search-indexed " + ACCESS + ")",
        "note": "Overall length of a same-size expansion adapter from another maker; used for the DURAN adapter, whose length DWK does not publish (assumption).",
        "licence": "facts"},
    "iso383_joints": {
        "kind": "publication",
        "reference": "ISO 383:1976 Laboratory glassware - Interchangeable conical ground joints (DIN 12242)",
        "locator": "taper 1:10; size 24/29: large end 24.0 mm, ground length 29 mm (small end 21.1 mm); size 29/32: large end 29.2 mm, ground "
                   "length 32 mm (small end 26.0 mm)",
        "note": "Cone and socket of the expansion adapter.",
        "licence": "facts"},
    "adapter_assumption": {
        "kind": "assumption",
        "reference": "DURAN expansion adapter walls and transition (not published)",
        "locator": "engineering values",
        "note": "Overall 89 mm (Eisco CH0820E) = cone 29 mm + transition 28 mm (O 26 mm) + socket 32 mm; socket wall 3.0 mm (O 35.2 mm), cone "
                "wall 2.2 mm (bore 16.7 mm); mass = modelled glass volume x 2230 kg/m3.",
        "licence": "n/a"},
}
for _k, _v in LOCAL.items():                   # make them known to the catalog's sources_licences (same pattern as racks.py)
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def _arc(R: float, zc: float, th0: float, th1: float, n: int) -> list:
    """Points (r, z) on a circle of radius R centred on the axis at zc; th from the bottom pole."""
    return [(R * math.sin(t), zc - R * math.cos(t)) for t in np.linspace(th0, th1, n)]


def _vol_table(interior, z0, z1, n=21):
    return [[round(h, 5), round(inner_volume_below(interior, h) * 1e6, 3)] for h in np.linspace(z0, z1, n)]


def _radius_at(profile, z):
    """Largest radius of an outer (r, z) polyline at height z."""
    best = 0.0
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        lo, hi = min(z0, z1), max(z0, z1)
        if lo - 1e-9 <= z <= hi + 1e-9:
            best = max(best, r0, r1) if abs(z1 - z0) < 1e-12 else max(best, r0 + (r1 - r0) * (z - z0) / (z1 - z0))
    return best


# ================================================================================================ fraction tube TT-B-13100
TUBE = dict(od=0.013, h=0.100, wall=0.00055, cap=10e-6, selekt_ml=9.0)


def tube_profiles():
    R, H, t = TUBE["od"] / 2, TUBE["h"], TUBE["wall"]
    Ri = R - t
    outer = _arc(R, R, 0.0, math.pi / 2, 10) + [(R, H)]
    inner = [(Ri, H)] + _arc(Ri, R, math.pi / 2, 0.0, 10)
    outer[0], inner[-1] = (0.0, 0.0), (0.0, t)
    return outer, inner


def build_tube() -> LabwareAsset:
    R, H, t = TUBE["od"] / 2, TUBE["h"], TUBE["wall"]
    outer, inner = tube_profiles()
    mesh = revolve(outer + inner, sections=48)
    mass = mesh.volume * BORO51
    a = LabwareAsset("chromatographydirect_tt_b_13100", "labware.chromatographydirect_tt_b_13100",
                     "Chromatography Direct 试管 10 mL，13 × 100 mm，硼硅玻璃 5.1（TT-B-13100，1000 支/包）",
                     "Chromatography Direct test tube 10 mL, 13 x 100 mm, borosilicate glass 5.1 (TT-B-13100, pack of 1000)", "consumables",
                     "labware.container.test_tube", "passive",
                     sources=_src("cd_tt_b_13100", "scherf_13x100_wall", "schott_fiolax_clear", "selekt_manual_racks", "robot_access"),
                     description_zh="Chromatography Direct TT-B-13100 一次性试管：10 mL，外径 13 mm、长 100 mm，硼硅玻璃 5.1，无翻边、圆底（产品照片），1000 支/包。"
                                    "Biotage Selekt 的 13 × 100 mm 管架（416301SP，48 位）用它收集馏分，Selekt 的预设收集体积 9 mL（手册 p.1）。"
                                    "壁厚 0.55 mm 取自同规格 Scherf 试管（0.5–0.6 mm，假设）。")
    col = [Prim("cylinder", [R * 0.7, 0.002], [0.0, 0.0, 0.001])]
    col += ring_boxes(R, R * 0.35, R, H, max(t, 0.0008), 12)
    a.add(Link("body", "试管", "收集一份馏分；可夹住管身上部搬运", "硼硅玻璃 5.1 圆底试管 Ø13 × 100 mm，壁厚 0.55 mm（假设）",
               visual=[(mesh, GLASS_CLEAR)], collision=col, solid_collision=[Prim("cylinder", [R, H], [0.0, 0.0, H / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模玻璃体积 {mesh.volume * 1e6:.2f} cm3 × 2340 kg/m3（壁厚为假设）",
               material="borosilicate_5_1", geometry_evidence="documented",
               geometry_note_zh="外径 13、长 100 mm、10 mL 按厂家；圆底无翻边按产品照片；壁厚 0.55 mm 按同类产品（假设）；碰撞壁厚 0.8 mm"))
    interior = [(r, z) for r, z in reversed(inner)]
    brim = profile_volume(interior + [(0.0, H)])
    nominal = TUBE["cap"]
    selekt = TUBE["selekt_ml"] * 1e-6
    z_g = H - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, H, TUBE["od"], yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓管身上部（Ø13 mm）；在 Selekt 管架里时手指沿 Y 合拢会碰到前后相邻位的试管（见管架 robot_access）")
    fr["seat"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="圆底最低点 = 资产原点：放进管架孔时对准孔底")
    fr["mouth"] = frame([0.0, 0.0, H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="管口中心（收集针在其上方滴入）")
    fr["pour_lip"] = frame([R, 0.0, H], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="+X 侧管口外缘：倾倒时的最低点")
    a.labware = {
        "type_id": a.asset_type_id, "family": "test_tube", "labware_class": "tube", "fits": ["test_tube", "tube_13x100mm", "selekt_rack_13x100"],
        "maker": "Chromatography Direct", "model": "Test tube 10 ml, 13 mm x 100 mm, borosilicate glass 5.1 (rimless, round bottom)",
        "catalogue_no": "TT-B-13100", "pack_count": 1000, "material": "borosilicate glass 5.1",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (Chromatography Direct: volume 10 ml)",
        "brim_capacity_m3": round(brim, 9),
        "selekt_vessel_volume_m3": selekt, "selekt_vessel_volume_source": "Selekt manual printed p.1 (13 x 100 mm tubes, vessel volume 9 mL)",
        "outer": {"diameter_m": TUBE["od"], "height_m": H, "source_id": "cd_tt_b_13100"},
        "wall_thickness_m": t, "wall_thickness_evidence": "assumption (Scherf 13 x 100 mm boro 5.1 tube: 0.5-0.6 mm)",
        "interior": {"shape": "revolved", "radius_m": round(R - t, 5), "floor_m": t, "height_m": H,
                     "nominal_fill_height_m": round(fill_height(interior, nominal), 5),
                     "selekt_fill_height_m": round(fill_height(interior, selekt), 5),
                     "volume_table_m_ml": _vol_table(interior, t, H), "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "note_zh": "圆底 + 直管；液位 → 体积用 volume_table（高度 m → mL）"},
        "frames": fr, "empty_mass_kg": round(mass, 6), "mass_evidence": "computed from the modelled glass volume (wall assumed) x 2340 kg/m3",
        "franka_grasp_ok": True, "stands_upright": False,
        "stands_upright_note": "round bottom: stands only in a rack hole (Selekt rack, tube rack) or a beaker",
        "closure": None,
        "instrument_fit": {"instrument.biotage_selekt": {
            "slots": "A1 ... C48 (racks A, B, C of 48 on the collection bed)", "rack": "labware.biotage_selekt_rack_416301sp",
            "vessel_volume_m3": selekt, "source": "Selekt manual printed p.1, p.12; PPS494 p.1 (144 fractions with 13 x 100 mm racks)"}},
        "storage_note_zh": "整包（1000 支）放耗材柜；用过的馏分管放在 Selekt 管架或台面试管架中",
    }
    a.prop("body", "outer_diameter_m", TUBE["od"], "m", "外径 13 mm", "documented", ["cd_tt_b_13100"])
    a.prop("body", "height_m", H, "m", "长 100 mm", "documented", ["cd_tt_b_13100"])
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称容量 10 mL", "documented", ["cd_tt_b_13100"])
    a.prop("body", "selekt_vessel_volume_m3", selekt, "m3", "Selekt 13 × 100 mm 管架的预设收集体积 9 mL", "documented", ["selekt_manual_racks"])
    a.prop("body", "wall_thickness_m", t, "m", "壁厚（同类产品 0.5–0.6 mm，假设）", "assumption", ["scherf_13x100_wall"])
    a.prop("body", "pack_count", 1000, "1", "每包支数", "documented", ["cd_tt_b_13100"])
    a.properties["_mass_sources"] = {"body": ["scherf_13x100_wall", "schott_fiolax_clear"]}
    a.contract_ports = {"mouth": {"component_id": "body", "medium": "liquid", "direction": "bidirectional", "frame": "frame:mouth",
                                  "meaning_zh": "管口：Selekt 收集针滴入馏分；取样、倾倒",
                                  "connection_constraints": ["馏分体积由 Selekt 运行层 / 世界桥记账", "倾倒与移液属于机器人技能"]}}
    a.limitations_zh = ["外径、长度、10 mL、硼硅玻璃 5.1 与包装按 Chromatography Direct；圆底无翻边按产品照片。",
                        "壁厚 0.55 mm 取自同规格 Scherf 试管（0.5–0.6 mm），质量按 FIOLAX clear 密度 2.34 g/cm3 计算（假设）。",
                        "圆底试管不能自立（stands_upright = false）：放在管架孔里或烧杯中。"]
    return a


# ================================================================================================ Biotage Sfär Silica D Duo columns
# documented: part, silica g, bed ID x L (PPS385 p.5), CV (PPS385 p.7 = PPS497 p.17), dry-load cavity (UI391 Table 5), capacity, flow,
# pressure and pack (PPS497 p.17/18), cap part (accessories page), Selekt column type (runtime COLUMN_TYPES name for this part)
SFAR = {
    5: dict(part="FSRD-0445-0005", id=0.0155, L=0.044, cyl_ml=7, cv_ml=9.0, cav_ml=3.0, cav_g=1.5, cap_lo=0.05e-3, cap_hi=0.5e-3, flow=18.0,
            pack=20, cap_part="SFCAP-0010", runtime="Sfar Silica D 5g"),
    10: dict(part="FSRD-0445-0010", id=0.0205, L=0.055, cyl_ml=18, cv_ml=15.0, cav_ml=3.0, cav_g=1.5, cap_lo=0.1e-3, cap_hi=1.0e-3, flow=40.0,
             pack=20, cap_part="SFCAP-0010", runtime="Sfar Silica D 10g"),
    25: dict(part="FSRD-0445-0025", id=0.0291, L=0.074, cyl_ml=49, cv_ml=42.0, cav_ml=14.0, cav_g=7.0, cap_lo=0.2e-3, cap_hi=2.0e-3, flow=80.0,
             pack=20, cap_part="SFCAP-0025", runtime="Sfar Silica D 25g"),
    50: dict(part="FSRD-0445-0050", id=0.0385, L=0.079, cyl_ml=92, cv_ml=80.0, cav_ml=28.0, cav_g=14.0, cap_lo=0.5e-3, cap_hi=5.0e-3, flow=120.0,
             pack=10, cap_part="SFCAP-0100", runtime="Sfar Silica D 50g"),
}
SFAR_MAX_PRESSURE_PA = 17e5            # PPS497 p.17 (Silica D rows: 17 bar) and the p.8 label of FSRD-0445-0050 (17 bar / 250 psi)
SFAR_PARTICLE_M = 60e-6
# the 50 g column measured on PPS497 p.8 (pixels at 300 dpi) and the scale from its ISO male-luer tip
PX = dict(inlet_len=89, inlet_d=58, cap_len=345, cap_d=600, neck_len=130, neck_d=390, flange_len=30, flange_d=441, body_len=795, body_d=369,
          nozzle_len=70, nozzle_d1=91, nozzle_d2=50, tip_len=81)
PX_PER_MM = 8.2
WALL = round((PX["body_d"] / PX_PER_MM * 1e-3 - SFAR[50]["id"]) / 2, 5)           # 3.25 mm
D50 = SFAR[50]["id"] + 2 * WALL
TIP_R = 0.0020                                                                       # Luer-slip tip ~3.93-4.4 mm (ISO 80369-7)


def _mm(px):
    return px / PX_PER_MM * 1e-3


def sfar_geometry(g: int) -> dict:
    s = SFAR[g]
    D = s["id"] + 2 * WALL
    kc = (SFAR[10]["id"] + 2 * WALL) / D50 if g in (5, 10) else D / D50              # 5 g shares the 10 g cap (SFCAP-0010)
    tip_l, noz_l = _mm(PX["tip_len"]), _mm(PX["nozzle_len"])
    z_body0 = tip_l + noz_l
    z_floor = z_body0 + 0.003                                                         # bottom wall + frit (assumption)
    body_len = s["L"] + (_mm(PX["body_len"]) - SFAR[50]["L"])
    z_b = z_body0 + body_len                                                          # top of the body = bottom of the flange
    fl_l = _mm(PX["flange_len"])
    neck_l = _mm(PX["neck_len"]) * kc
    z_c0 = z_b + fl_l + neck_l                                                        # cap bottom
    cap_l = _mm(PX["cap_len"]) * kc
    z_rim = z_c0 + 0.55 * cap_l
    inlet_l = _mm(PX["inlet_len"])
    top = z_c0 + cap_l + inlet_l
    return dict(D=D, kc=kc, Rf=_mm(PX["flange_d"]) * kc / 2, Rn=_mm(PX["neck_d"]) * kc / 2, Rc=_mm(PX["cap_d"]) * kc / 2,
                r_in=s["id"] / 2, tip_l=tip_l, noz_l=noz_l, z_body0=z_body0, z_floor=z_floor, z_bed=z_floor + s["L"], body_len=body_len,
                z_b=z_b, fl_l=fl_l, neck_l=neck_l, z_c0=z_c0, cap_l=cap_l, z_rim=z_rim, inlet_l=inlet_l, inlet_r=_mm(PX["inlet_d"]) / 2,
                top=top, r_noz1=_mm(PX["nozzle_d2"]) / 2, r_noz2=_mm(PX["nozzle_d1"]) / 2)


def build_sfar(g: int) -> LabwareAsset:
    s = SFAR[g]
    q = sfar_geometry(g)
    D, Rf, Rn, Rc, r_in = q["D"], q["Rf"], q["Rn"], q["Rc"], q["r_in"]
    slug = "biotage_" + s["part"].lower().replace("-", "_")
    ev_dims = "photo_estimate" if g == 50 else "assumption"
    a = LabwareAsset(slug, f"labware.{slug}", f"Biotage Sfär Silica D Duo 60 µm {g} g 快速色谱柱（{s['part']}，Duo 可开顶盖 {s['cap_part']}）",
                     f"Biotage Sfär Silica D - Duo 60 um {g} g prepacked flash column ({s['part']}) with Duo top", "consumables",
                     "labware.consumable.flash_cartridge", "passive",
                     sources=_src("sfar_pps497", "sfar_pps385", "sfar_ui391", "sfar_caps", "selekt_manual_racks", "iso80369_7_luer",
                                  "sfar_photo_estimate", "sfar_assumption", "pp_hdpe_density", "closure_turns", "robot_access"),
                     description_zh=(f"Biotage Sfär Silica D – Duo 60 µm {g} g 预装快速色谱柱（{s['part']}，{s['pack']} 支/箱）：球形硅胶 {g} g，"
                                     f"填料床内径 {s['id'] * 1000:.1f} mm × 长 {s['L'] * 1000:.0f} mm，柱体积 CV {s['cv_ml']:g} mL，载样量 "
                                     f"{s['cap_lo'] * 1e3:g}–{s['cap_hi'] * 1e3:g} g，最大流速 {s['flow']:g} mL/min，17 bar。橙色花瓣形 Duo 顶盖（{s['cap_part']}）可拧下，"
                                     f"取出内衬后把样品直接倒在填料上或做干法上样（顶部空腔可装 {s['cav_ml']:g} mL 干粉）。外形："
                                     + ("按厂家侧视照片测量（以 ISO 鲁尔接头为比例尺）。" if g == 50 else "由 50 g 照片按床径缩放（假设）。")))
    # ---------------------------------------------------------------- body (housing + packed bed)
    outer = [(0.0, 0.0), (TIP_R, 0.0), (TIP_R, q["tip_l"]), (q["r_noz1"], q["tip_l"]), (q["r_noz1"], q["tip_l"] + q["noz_l"] / 2),
             (q["r_noz2"], q["tip_l"] + q["noz_l"] / 2), (q["r_noz2"], q["z_body0"]), (D / 2, q["z_body0"]), (D / 2, q["z_b"]),
             (Rf, q["z_b"]), (Rf, q["z_b"] + q["fl_l"]), (Rn, q["z_b"] + q["fl_l"]), (Rn, q["z_rim"])]
    inner = [(r_in, q["z_rim"]), (r_in, q["z_floor"]), (0.0, q["z_floor"])]
    body_mesh = revolve(outer + inner, sections=64)
    bed = trimesh.creation.cylinder(radius=r_in - 0.0002, height=s["L"], sections=48)
    bed.apply_translation([0.0, 0.0, q["z_floor"] + s["L"] / 2])
    m_housing = body_mesh.volume * PP
    m_silica = g * 1e-3
    n = 24
    col = [Prim("cylinder", [TIP_R, q["tip_l"]], [0.0, 0.0, q["tip_l"] / 2]),
           Prim("cylinder", [q["r_noz2"], q["noz_l"]], [0.0, 0.0, q["tip_l"] + q["noz_l"] / 2]),
           Prim("cylinder", [D / 2, q["z_bed"] - q["z_body0"]], [0.0, 0.0, (q["z_bed"] + q["z_body0"]) / 2])]   # housing + packed bed (solid)
    col += ring_boxes(D / 2, q["z_bed"], D / 2, q["z_b"], D / 2 - r_in, n)
    col += ring_boxes(Rf, q["z_b"], Rf, q["z_b"] + q["fl_l"], Rf - r_in, n)
    col += ring_boxes(Rn, q["z_b"] + q["fl_l"], Rn, q["z_rim"], Rn - r_in, n)
    a.add(Link("body", "柱体（PP 外壳 + 硅胶填料床）", "装填硅胶的色谱柱；底部鲁尔出口接 Selekt 的出口管；柱夹夹在柱身",
               f"半透明 PP 柱管 Ø{D * 1000:.1f} mm，内装 {g} g 60 µm 球形硅胶（床 Ø{s['id'] * 1000:.1f} × {s['L'] * 1000:.0f} mm），上部为螺纹颈与 Duo 空腔",
               visual=[(body_mesh, PP_WHITE), (bed, SILICA_WHITE, {"name": "silica_bed", "note_zh": "填料床（视觉；硅胶质量记在宿主账本）"})],
               collision=col, solid_collision=[Prim("cylinder", [D / 2, q["z_rim"] - q["z_body0"]], [0.0, 0.0, (q["z_rim"] + q["z_body0"]) / 2]),
                                               Prim("cylinder", [q["r_noz2"], q["z_body0"]], [0.0, 0.0, q["z_body0"] / 2])],
               mass_kg=m_housing + m_silica, mass_evidence="assumption",
               mass_note_zh=f"PP 外壳建模体积 {body_mesh.volume * 1e6:.1f} cm3 × 900 kg/m3 = {m_housing * 1000:.1f} g（假设）+ 硅胶 {g} g（厂家）",
               material="polypropylene + silica", geometry_evidence=ev_dims,
               geometry_note_zh=("外形按 PPS497 p.8 侧视照片（8.2 px/mm，鲁尔头比例尺）；" if g == 50 else "外形由 50 g 照片按床径缩放（假设）；")
                                + "床径、床长按 PPS385 p.5；壁厚 3.25 mm 为照片估计"))
    # ---------------------------------------------------------------- Duo top (cap)
    Lc, r_ci = q["cap_l"], Rn + 0.001
    ceil = (q["z_rim"] - q["z_c0"]) + 0.002
    cap_loop = [(r_ci, 0.0), (Rc, 0.0), (Rc, 0.54 * Lc), (0.93 * Rc, 0.70 * Lc), (0.75 * Rc, 0.85 * Lc), (0.45 * Rc, 0.97 * Lc),
                (0.28 * Rc, Lc), (q["inlet_r"], Lc), (q["inlet_r"], Lc + q["inlet_l"]), (0.0015, Lc + q["inlet_l"]), (0.0015, ceil),
                (r_ci, ceil), (r_ci, 0.0)]
    cap_mesh = revolve(cap_loop, sections=64)
    m_cap = cap_mesh.volume * PP * 0.5
    turns = 1.0
    cap_col = ring_boxes(Rc, 0.0, Rc, ceil, Rc - r_ci, n)
    cap_col += [Prim("cylinder", [0.85 * Rc, Lc - ceil], [0.0, 0.0, (Lc + ceil) / 2]),
                Prim("cylinder", [q["inlet_r"], q["inlet_l"]], [0.0, 0.0, Lc + q["inlet_l"] / 2])]
    a.add(Link("cap", f"Duo 顶盖（{s['cap_part']}）", "封住柱顶；中心是进样鲁尔口（接 Selekt 进液管）；拧下后取出内衬可直接上样 / 干法上样",
               f"橙色 PP 花瓣形螺旋盖 Ø{2 * Rc * 1000:.0f} × {Lc * 1000:.0f} mm，顶部鲁尔进样口；带内衬、O 形圈与公鲁尔堵头（{s['cap_part']}）",
               parent="body", origin_m=[0.0, 0.0, q["z_c0"]],
               joint={"type": "revolute", "axis": [0, 0, 1], "limits": [0.0, round(2 * math.pi * turns, 6)], "evidence": "assumption",
                      "source_ids": ["closure_turns", "sfar_assumption"],
                      "note_zh": "正方向 = 俯视逆时针 = 拧松；累计 1 圈后顶盖脱离（touch + intent：夹住盖 + 腕部转动即记账）"},
               visual=[(cap_mesh, SFAR_ORANGE)], collision=cap_col,
               solid_collision=[Prim("cylinder", [Rc, Lc], [0.0, 0.0, Lc / 2]), Prim("cylinder", [q["inlet_r"], q["inlet_l"]], [0.0, 0.0, Lc + q["inlet_l"] / 2])],
               mass_kg=m_cap, mass_evidence="assumption", mass_note_zh=f"建模体积 {cap_mesh.volume * 1e6:.1f} cm3 × 900 kg/m3 × 0.5（花瓣肋为空心，假设）",
               material="polypropylene", geometry_evidence=ev_dims, detachable=True,
               geometry_note_zh="花瓣形顶盖简化为回转体；外径、高度按 50 g 照片" + ("" if g == 50 else "缩放（假设）")))
    # ---------------------------------------------------------------- labware data
    interior = [(r_in, q["z_floor"]), (r_in, q["z_rim"])]
    brim = math.pi * r_in * r_in * (q["z_rim"] - q["z_floor"])
    uptake = (s["cv_ml"] + s["cav_ml"]) * 1e-6
    nominal = uptake + g * 1e-3 / SILICA                     # the world container holds the silica (ledger) + a liquid load
    top = q["top"]
    z_g = top - HAND_ABOVE_TCP_M + 0.004
    prof = outer[:-1] + [(Rn, q["z_c0"])] + [(Rc, q["z_c0"]), (Rc, q["z_c0"] + Lc), (q["inlet_r"], q["z_c0"] + Lc), (q["inlet_r"], top)]
    width = max(_radius_at(prof, z) for z in np.linspace(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M, 13)) * 2
    fr = top_down_frames(z_g, top, width, yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh=f"俯抓 Duo 顶盖（Ø{2 * Rc * 1000:.0f} mm ≤ 74 mm；盖拧紧时整柱可提起）；柱竖直（进口在上）")
    fr["grasp"]["holds"] = "cap_closed"
    cap_mid = q["z_c0"] + Lc / 2
    fr["cap_grasp"] = frame([0, 0, cap_mid], "base_link", width_m=round(2 * Rc, 5), franka_ok=bool(2 * Rc <= FRANKA_MAX_GRASP_M), yaw_free=True,
                            note_zh="顶盖中段；夹住后绕 +Z 正向转动 = 拧松")
    fr["cap_grasp_local"] = frame([0, 0, Lc / 2], "cap", note_zh="同一抓取点，用顶盖自身坐标表示（已取下时）")
    fr["cap_pre_grasp"] = frame([0, 0, top + 0.08], "base_link")
    fr["cap_seat"] = frame([0, 0, q["z_c0"]], "body", rot=[0.0, 0.0, 0.0, 1.0], note_zh="顶盖原点（盖底中心）拧紧时在柱体坐标中的位姿")
    z_o = q["z_rim"] - HAND_ABOVE_TCP_M + 0.004
    w_open = 2 * max(Rn, Rf if q["z_b"] + q["fl_l"] >= z_o - FINGER_PAD_HALF_M else 0.0)
    fr["open_grasp"] = frame([0, 0, z_o], "body", width_m=round(w_open, 5), franka_ok=bool(w_open <= FRANKA_MAX_GRASP_M), yaw_free=True,
                             note_zh="顶盖取下后俯抓螺纹颈 / 法兰（手掌须高于颈口）")
    fr["inlet"] = frame([0, 0, top], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="进样鲁尔口（顶盖顶端）：Selekt 进液管 / 注射器接这里")
    fr["outlet"] = frame([0, 0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="出口鲁尔头末端（资产原点）：接 Selekt 出口管（先取下 Luer-slip 接头，UI391 p.3）")
    fr["bed_top"] = frame([0, 0, q["z_bed"]], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="填料床顶面中心：直接上样 / 干法上样落在这里")
    fr["holder_clamp"] = frame([0, 0, q["z_body0"] + q["body_len"] / 2], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                               note_zh="柱身中点：Selekt 柱夹（右侧或正面）夹在这里")
    a.labware = {
        "type_id": a.asset_type_id, "family": "flash_cartridge", "labware_class": "flash_column",
        "fits": ["flash_cartridge", "sfar_duo", f"sfar_{g}g", "selekt_column_holder"],
        "maker": "Biotage", "model": f"Biotage Sfär Silica D - Duo 60 um {g} g (prepacked silica flash column, Duo opening top, Samplet support)",
        "catalogue_no": s["part"], "pack_count": s["pack"], "selekt_column_type": s["runtime"],
        "stationary_phase": {"media": "spherical silica (Sfär Silica)", "particle_size_m": SFAR_PARTICLE_M, "mass_kg": m_silica,
                             "source_id": "sfar_pps497"},
        "packed_silica_kg": m_silica,
        "bed": {"inner_diameter_m": s["id"], "length_m": s["L"], "cylinder_volume_m3": s["cyl_ml"] * 1e-6, "bottom_z_m": round(q["z_floor"], 5),
                "top_z_m": round(q["z_bed"], 5), "source_id": "sfar_pps385"},
        "column_volume_m3": s["cv_ml"] * 1e-6, "column_volume_source": "PPS385 p.7 (SFAR 60 micron) = PPS497 p.17",
        "dry_load_cavity_m3": s["cav_ml"] * 1e-6, "dry_load_silica_kg": s["cav_g"] * 1e-3, "dry_load_source": "UI391 p.5 Table 5 (usable volume / silica mass for bulk dry load)",
        "sample_capacity_kg": [s["cap_lo"], s["cap_hi"]], "max_flow_m3_s": round(s["flow"] * 1e-6 / 60, 12), "max_pressure_pa": SFAR_MAX_PRESSURE_PA,
        "max_pressure_note": "17 bar (PPS497 p.17 Silica D rows and the p.8 column label); the Sfär Silica D product page gives 0-300 psi (20 bar) for 5-100 g",
        "liquid_uptake_m3": round(uptake, 9),
        "liquid_uptake_note": "documented sum: column volume CV (pores of the dry bed) + usable Duo top cavity (UI391) = the liquid a dry column takes up",
        "nominal_capacity_m3": round(nominal, 9),
        "nominal_capacity_evidence": "ledger capacity = packed silica volume (packed_silica_kg / 2300 kg/m3, the chemlab world's silica density) + "
                                     "liquid_uptake_m3: what the column holds as a world container (its silica is ledger content) before a load overflows",
        "brim_capacity_m3": round(brim, 9),
        "outer": {"diameter_m": round(D, 5), "height_m": round(top, 5), "cap_diameter_m": round(2 * Rc, 5), "cap_height_m": round(Lc, 5),
                  "flange_diameter_m": round(2 * Rf, 5), "neck_diameter_m": round(2 * Rn, 5), "wall_thickness_m": WALL,
                  "evidence": ev_dims, "source_id": "sfar_photo_estimate" if g == 50 else "sfar_assumption"},
        "interior": {"shape": "packed_column", "radius_m": r_in, "floor_m": round(q["z_floor"], 5), "height_m": round(q["z_rim"], 5),
                     "bed_top_m": round(q["z_bed"], 5), "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "note_zh": "内径 = 床径；floor_m 以上为填料床（到 bed_top_m），其上到颈口为 Duo 顶部空腔（含内衬位置）；干法上样可用体积见 dry_load_cavity_m3"},
        "closure": {"type": "screw_cap", "thread": "Sfär Duo top thread (not published)", "link": "cap", "joint": "cap_joint", "axis": [0, 0, 1],
                    "unscrew_sign": 1, "turns": turns, "pitch_m": None, "detach_after_rad": round(2 * math.pi * turns, 6),
                    "cap_seat_z_m": round(q["z_c0"], 5), "clear_lift_m": round(ceil, 5), "cap_catalogue_no": s["cap_part"],
                    "cap_contents": "insert (spacer), o-ring and male luer plug (Biotage accessories page)",
                    "rule_zh": "开盖 = 夹住顶盖（cap_grasp）+ 腕部绕柱轴正向累计转动 ≥ detach_after_rad → 顶盖与柱体分离（parts/cap.urdf）；"
                               "取出内衬后可直接上样 / 干法上样（UI391 p.3），再盖回并反向转动同样角度拧紧。50 g 及以上可用盖扳手（PPS497 p.5）。",
                    "parts": {"body": "parts/body.urdf", "cap": "parts/cap.urdf"}},
        "frames": fr,
        "empty_mass_kg": round(m_housing + m_cap, 5), "mass_body_kg": round(m_housing, 5), "mass_cap_kg": round(m_cap, 5),
        "mass_new_kg": round(m_housing + m_cap + m_silica, 5),
        "mass_evidence": "housing and cap: modelled PP volume x 900 kg/m3 (assumption); empty_mass_kg leaves out the packed silica, which is ledger content (packed_silica_kg)",
        "franka_grasp_ok": bool(width <= FRANKA_MAX_GRASP_M), "stands_upright": False,
        "stands_upright_note": f"the outlet nozzle and Luer-slip tip stick out {q['z_body0'] * 1000:.0f} mm below the body: the column hangs in a column holder "
                               "or lies in its box; it does not stand on a bench",
        "instrument_fit": {"instrument.biotage_selekt": {
            "slots": ["column_1", "column_2"], "runtime_column_type": s["runtime"], "qr_code": True,
            "source": "Selekt manual printed p.1 (two channels; columns on the right side and on the front up to 50 g; QR reader for Sfär columns)",
            "note_zh": "chemlab 世界桥 bridges_selekt.py：column_1 / column_2 柱夹位"}},
        "storage_note_zh": "整箱放耗材柜（平放在箱中）；用前竖直挂在 Selekt 柱夹上",
    }
    a.prop("body", "packed_silica_kg", m_silica, "kg", f"硅胶装填量 {g} g", "documented", ["sfar_pps497"])
    a.prop("body", "bed_inner_diameter_m", s["id"], "m", "填料床内径", "documented", ["sfar_pps385"])
    a.prop("body", "bed_length_m", s["L"], "m", "填料床长度", "documented", ["sfar_pps385"])
    a.prop("body", "column_volume_m3", s["cv_ml"] * 1e-6, "m3", "柱体积 CV", "documented", ["sfar_pps385", "sfar_pps497"])
    a.prop("body", "dry_load_cavity_m3", s["cav_ml"] * 1e-6, "m3", "Duo 顶部空腔可装干粉体积", "documented", ["sfar_ui391"])
    a.prop("body", "max_flow_m3_s", round(s["flow"] * 1e-6 / 60, 12), "m3/s", f"最大流速 {s['flow']:g} mL/min", "documented", ["sfar_pps497"])
    a.prop("body", "max_pressure_pa", SFAR_MAX_PRESSURE_PA, "Pa", "最高压力 17 bar", "documented", ["sfar_pps497"])
    a.prop("body", "sample_capacity_kg", [s["cap_lo"], s["cap_hi"]], "kg", "载样量范围", "documented", ["sfar_pps497"])
    a.prop("body", "outer_diameter_m", round(D, 5), "m", "柱身外径（床径 + 2 × 3.25 mm）", "photo_estimate" if g == 50 else "assumption",
           ["sfar_photo_estimate", "sfar_pps385"] if g == 50 else ["sfar_assumption", "sfar_pps385"])
    a.prop("body", "height_m", round(top, 5), "m", "总高（出口鲁尔头到进口鲁尔头）", "photo_estimate" if g == 50 else "assumption",
           ["sfar_photo_estimate"] if g == 50 else ["sfar_assumption"])
    a.prop("cap", "outer_diameter_m", round(2 * Rc, 5), "m", "Duo 顶盖外径", "photo_estimate" if g == 50 else "assumption",
           ["sfar_photo_estimate"] if g == 50 else ["sfar_assumption"])
    a.prop("cap", "catalogue_no", s["cap_part"], "1", "顶盖备件号", "documented", ["sfar_caps"])
    a.prop("cap", "release_turns", turns, "1", "拧下所需圈数", "assumption", ["closure_turns", "sfar_assumption"])
    a.properties["_mass_sources"] = {"body": ["sfar_pps497", "sfar_assumption", "pp_hdpe_density"]}
    a.state_slots = {"closure.state": {
        "component_ids": ["cap"], "value_schema": {"type": "string", "enum": ["closed", "loosened", "detached"]}, "unit": "1",
        "reference_conditions": None, "meaning_zh": "Duo 顶盖的场景状态：拧紧 / 已拧松未脱离 / 已取下（由场景或宿主按 closure.rule 记录）",
        "origin": "scene", "access": "read_only", "visibility": "agent", "read_binding": None, "write_via": None,
        "sampling": {"mode": "instant", "time_domain": "simulation", "window_description": None}, "source_ids": ["closure_turns"]}}
    a.mechanisms = {"closure.thread": {
        "component_ids": ["body", "cap"], "state_ids": ["closure.state"],
        "meaning_zh": "Duo 顶盖的开合规则（touch + intent）：夹住盖并转动的累计角度达到阈值即脱离；反向同角度即拧紧。不模拟螺纹接触力与 O 形圈。",
        "implementation": "qualitative",
        "equations": ["state = detached if cumulative_unscrew_rad >= detach_after_rad (cap grasped)",
                      "state = closed if cap at cap_seat and cumulative_screw_rad >= detach_after_rad"],
        "parameters": {"detach_after_rad": {"value": round(2 * math.pi * turns, 6), "unit": "rad", "meaning_zh": "拧下所需累计转角", "evidence": "assumption",
                                            "source_ids": ["closure_turns", "sfar_assumption"], "uncertainty": "±0.5 圈"}},
        "source_ids": ["closure_turns"], "limitations": ["不计螺纹摩擦、O 形圈与扭矩；单臂开盖要求柱被柱夹固定。"]}}
    a.contract_ports = {
        "inlet": {"component_id": "cap", "medium": "liquid", "direction": "in", "frame": "frame:inlet", "meaning_zh": "进样鲁尔口：流动相与液体样品进入",
                  "connection_constraints": ["接 Selekt 的 C1/C2 进液管或注射器", "压力 ≤ 17 bar，流速 ≤ 最大流速（PPS497 p.17）"]},
        "outlet": {"component_id": "body", "medium": "liquid", "direction": "out", "frame": "frame:outlet", "meaning_zh": "出口鲁尔头：洗脱液去 UV 检测器与收集器",
                   "connection_constraints": ["接 Selekt 前先取下 Luer-slip 接头（UI391 p.3）"]},
        "top_cavity": {"component_id": "body", "medium": "mechanical", "direction": "in", "frame": "frame:bed_top", "meaning_zh": "Duo 顶部空腔：拧下顶盖、取出内衬后直接上样或干法上样",
                       "connection_constraints": ["顶盖必须为 detached；干粉体积 ≤ dry_load_cavity_m3（UI391 Table 5）", "运行中不得开盖"]}}
    a.limitations_zh = [
        "厂家只公布床径、床长、CV、硅胶量、流速、压力与载样量；柱子外形不公布。" + ("50 g 外形按 PPS497 p.8 侧视照片测量（以 ISO 鲁尔头为比例尺，±3 %）。" if g == 50 else
                                                                        "此规格外形由 50 g 照片按床径缩放（假设）；5 g 与 10 g 共用 SFCAP-0010 顶盖，故 5 g 用 10 g 的盖、颈与法兰。"),
        "花瓣形顶盖简化为回转体；内衬、O 形圈和公鲁尔堵头不单独建模；顶盖 1 圈拧下为假设。",
        "填料床在视觉上是一根实心圆柱；硅胶质量记在宿主账本（packed_silica_kg），empty_mass_kg 不含硅胶。",
        "出口鲁尔头伸出柱身下方：柱子不能直立放在台面（stands_upright = false），只挂在柱夹上或平放在箱中。"]
    return a


# ================================================================================================ Selekt 13 x 100 mm rack 416301SP
RACK = dict(L=0.148, W=0.108, H=0.058, wall=0.002, floor=0.003, plate_t=0.003, hole_d=0.014, pitch=0.018, nx=8, ny=6)


def rack_positions():
    """Position n (1..48) -> (x, y): dispensing left to right starting with the front vessel row (Selekt manual p.12); front = -Y."""
    p, nx, ny = RACK["pitch"], RACK["nx"], RACK["ny"]
    out = {}
    for n in range(1, nx * ny + 1):
        row, colm = (n - 1) // nx, (n - 1) % nx
        out[n] = ((colm - (nx - 1) / 2) * p, (row - (ny - 1) / 2) * p)
    return out


def tube_finger_gap(target, occupied, open_w, tcp_z, tube_h=TUBE["h"], tube_r=TUBE["od"] / 2) -> float:
    """Smallest XY gap between the Franka fingers (closing along Y, top-down, opened to open_w, TCP tcp_z above the tube bottoms)
    around the tube at `target` and the tubes at `occupied`; a finger part counts where it reaches below the neighbours' tops."""
    worst = 1.0
    tip_z = tcp_z - TIP_BELOW_TCP
    for part in (FINGER_TIP, FINGER_BASE):
        if tip_z + part["z0"] >= tube_h or tip_z + part["z1"] <= 0.0:
            continue
        for sgn in (-1, 1):
            y_in, y_out = target[1] + sgn * open_w / 2, target[1] + sgn * (open_w / 2 + part["thick"])
            ylo, yhi = min(y_in, y_out), max(y_in, y_out)
            xlo, xhi = target[0] - part["width"] / 2, target[0] + part["width"] / 2
            for nb in occupied:
                if abs(nb[0] - target[0]) < 1e-9 and abs(nb[1] - target[1]) < 1e-9:
                    continue
                dx = max(xlo - nb[0], 0.0, nb[0] - xhi)
                dy = max(ylo - nb[1], 0.0, nb[1] - yhi)
                worst = min(worst, math.hypot(dx, dy) - tube_r)
    return round(worst, 5)


def build_selekt_rack() -> LabwareAsset:
    L, W, H, w, fl, pt, hd = RACK["L"], RACK["W"], RACK["H"], RACK["wall"], RACK["floor"], RACK["plate_t"], RACK["hole_d"]
    pos = rack_positions()
    a = LabwareAsset("biotage_selekt_rack_416301sp", "labware.biotage_selekt_rack_416301sp",
                     "Biotage Selekt 13 × 100 mm RFID 管架（416301SP，48 位，3 个/包）",
                     "Biotage 13 x 100 mm RFID rack for Biotage Selekt, 48 positions (416301SP, pack of 3)", "racks", "labware.rack.tube", "passive",
                     sources=_src("selekt_manual_racks", "selekt_br01_racks", "selekt_pps494", "selekt_rack_assumption", "cd_tt_b_13100",
                                  "franka_finger", "robot_access"),
                     description_zh="Biotage Selekt 的 13 × 100 mm 收集管架（RFID，416301SP，3 个/包）：48 位，预设每管收集 9 mL；收集托盘上放 3 个（A、B、C，共 144 份馏分）。"
                                    "收集顺序：按字母顺序用管架，每架从前排开始自左向右（手册 p.12）。厂家未公布管架尺寸：按 8 列 × 6 排、孔距 18 mm 建模"
                                    "（与 Selekt 运行层及仪器资产一致），外形 148 × 108 × 58 mm 为假设。")
    base = Prim("box", [L, W, fl], [0.0, 0.0, fl / 2])
    walls = [Prim("box", [L, w, H], [0.0, -(W - w) / 2, H / 2]), Prim("box", [L, w, H], [0.0, (W - w) / 2, H / 2]),
             Prim("box", [w, W - 2 * w, H], [-(L - w) / 2, 0.0, H / 2]), Prim("box", [w, W - 2 * w, H], [(L - w) / 2, 0.0, H / 2])]
    plate = trimesh.creation.box([L - 2 * w, W - 2 * w, pt])
    plate.apply_translation([0.0, 0.0, H - pt / 2])
    cutters = []
    for n, (x, y) in pos.items():
        c = trimesh.creation.cylinder(radius=hd / 2, height=pt * 3, sections=32)
        c.apply_translation([x, y, H - pt / 2])
        cutters.append(c)
    plate_v = plate.difference(trimesh.util.concatenate(cutters))
    frame_v = trimesh.util.concatenate([p.mesh() for p in [base] + walls])
    # hole-plate collision: strips between the holes (square openings of the hole diameter), as racks.py
    p = RACK["pitch"]
    xs = sorted({round(v[0], 6) for v in pos.values()})
    ys = sorted({round(v[1], 6) for v in pos.values()})
    zc = H - pt / 2
    plate_c = []
    edges_x = [-(L / 2 - w)] + [x + s * hd / 2 for x in xs for s in (-1, 1)] + [L / 2 - w]
    edges_y = [-(W / 2 - w)] + [y + s * hd / 2 for y in ys for s in (-1, 1)] + [W / 2 - w]
    for x0, x1 in zip(edges_x[0::2], edges_x[1::2]):
        if x1 - x0 > 1e-6:
            plate_c.append(Prim("box", [x1 - x0, W - 2 * w, pt], [(x0 + x1) / 2, 0.0, zc]))
    for y0, y1 in zip(edges_y[0::2], edges_y[1::2]):
        if y1 - y0 > 1e-6:
            plate_c.append(Prim("box", [L - 2 * w, y1 - y0, pt], [0.0, (y0 + y1) / 2, zc]))
    vol = float(plate_v.volume) + sum(q.mesh().volume for q in [base] + walls)
    mass = vol * PP
    a.add(Link("body", "管架（底板、侧壁、孔板）", "竖直承放 48 支 13 × 100 mm 馏分管；侧壁带 RFID 标签",
               "注塑 PP 框架：底板 + 四壁 + 48 孔顶板（孔 Ø14 mm，8 × 6，孔距 18 mm）",
               visual=[(plate_v, RACK_GREY), (frame_v, RACK_GREY, {"name": "frame"})], collision=[base] + walls + plate_c,
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模 PP 体积 {vol * 1e6:.0f} cm3 × 900 kg/m3（厂家未公布质量）",
               material="pp", geometry_evidence="assumption",
               geometry_note_zh="48 位、13 × 100 mm 管、9 mL 按厂家手册；8 × 6 布局按 Selekt 运行层与仪器资产；孔距、孔径、外形与高度为假设"))
    seat_z = fl
    open_w = TUBE["od"] + 0.004
    tcp_above_bottom = TUBE["h"] - HAND_ABOVE_TCP_M + 0.004          # the tube's own grasp frame (labware.chromatographydirect_tt_b_13100)
    occupied_all = list(pos.values())
    rows = lambda keep: [pos[n] for n in pos if (n - 1) // RACK["nx"] + 1 in keep]          # noqa: E731
    gap = lambda occ, keep: min(tube_finger_gap(pos[n], occ, open_w, tcp_above_bottom) for n in pos if (n - 1) // RACK["nx"] + 1 in keep)  # noqa: E731
    gap_full = gap(occupied_all, range(1, 7))
    gap_alt = gap(rows((1, 3, 5)), (1, 3, 5))                                                # every other row filled
    gap_14 = gap(rows((1, 4)), (1, 4))                                                       # rows 1 and 4 only (54 mm apart)
    gap_xy = tube_finger_gap(pos[20], [pos[n] for n in (19, 21, 11, 13, 27, 29)], open_w, tcp_above_bottom)   # side + diagonal neighbours
    fr = {}
    for n, (x, y) in pos.items():
        name = str(n)
        a.ports.append({"name": name, "part": "body", "kind": "storage", "position_m": [round(x, 5), round(y, 5), seat_z],
                        "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.006, "radius_m": hd / 2, "moves_with": "body", "headroom_m": None,
                        "fits": ["test_tube", "tube_13x100mm"], "row": (n - 1) // RACK["nx"] + 1, "column": (n - 1) % RACK["nx"] + 1,
                        "tube_grasp_tcp_m": [round(x, 5), round(y, 5), round(seat_z + tcp_above_bottom, 5)], "tube_grasp_rot_xyzw": [1.0, 0.0, 0.0, 0.0],
                        "finger_axis": [0.0, 1.0, 0.0],
                        "note_zh": "试管底（孔底）中心；位号 = 前排起自左向右（手册 p.12）"})
        fr[f"slot_{n}"] = frame([x, y, seat_z], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{n} 号位：试管底中心")
    g = top_down_frames(H / 2, H, L, yaw_free=False, contact_z=(0.0, H), note_zh="管架 148 mm 宽：不由 Franka 搬运（随收集托盘手动取放）")
    g["grasp"]["franka_ok"] = False
    g["grasp"]["franka_blocked_reason"] = "148 x 108 mm rack (> 74 mm grip): it goes on and off the Selekt collection tray by hand / host action"
    fr.update(g)
    fr["rfid_label"] = frame([0.0, -W / 2, H * 0.6], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="前侧 RFID 标签 / 名牌位置（示意）")
    a.labware = {
        "type_id": a.asset_type_id, "family": "rack", "labware_class": "tube_rack", "fits": ["selekt_collection_tray", "bench"],
        "maker": "Biotage", "model": "13 x 100 mm RFID rack for Biotage Selekt (48 positions, vessel volume 9 mL)",
        "catalogue_no": "416301SP (pack of 3)", "pack_count": 3, "rfid": True,
        "holds": "labware.chromatographydirect_tt_b_13100", "positions_total": 48, "vessel_volume_m3": 9e-6,
        "grid": {"columns": RACK["nx"], "rows": RACK["ny"], "pitch_x_m": p, "pitch_y_m": p, "hole_diameter_m": hd,
                 "evidence": "assumption (Biotage publishes no rack drawing; 8 x 6 = the runtime's rows of 8)"},
        "numbering": {"order": "left to right starting with the front vessel row (Selekt manual p.12)", "front": "-Y",
                      "position_xy_m": {str(n): [round(x, 5), round(y, 5)] for n, (x, y) in pos.items()},
                      "bridge_names": "rack letter + position: A1 ... A48 (rack A), B1 ... B48, C1 ... C48 (chemlab bridges_selekt.tube_name)"},
        "instrument_fit": {"instrument.biotage_selekt": {"tray_racks": ["A", "B", "C"], "fractions_per_tray": 144,
                                                         "source": "Selekt manual p.1 (three racks per collection tray, Figure 3), PPS494 p.1 (144 fractions)",
                                                         "note_zh": "仪器资产 rack_0..2 的托盘位间距 108 mm；本管架外形与之相容"}},
        "seat_z_m": seat_z, "hole_plate_top_m": H, "frames": fr, "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "empty_mass_kg": round(mass, 5), "franka_grasp_ok": False,
        "franka_blocked_reason": "148 x 108 mm (> 74 mm grip): the rack stays on the Selekt tray; the robot moves single tubes",
        "stands_upright": True, "closure": None,
        "storage": {"min_pitch_m": p - 1e-5, "expected_positions": [str(n) for n in pos]},
        "robot_access": {"gripper": "Franka Hand", "approach": "top-down", "finger_axis": [0.0, 1.0, 0.0], "approach_open_width_m": open_w,
                         "tube_diameter_m": TUBE["od"], "tube_grasp_tcp_above_tube_bottom_m": round(tcp_above_bottom, 5),
                         "finger_tip_m": FINGER_TIP, "finger_base_m": FINGER_BASE, "tip_below_tcp_m": TIP_BELOW_TCP,
                         "min_finger_gap_full_rack_m": gap_full, "min_finger_gap_rows_1_3_5_only_m": gap_alt,
                         "min_finger_gap_rows_1_4_only_m": gap_14, "min_finger_gap_side_and_diagonal_neighbours_m": gap_xy,
                         "fingertip_end_above_hole_plate_m": round(seat_z + tcp_above_bottom - TIP_BELOW_TCP - H, 5),
                         "rule_zh": "18 mm 孔距只留 5 mm 管间隙：Franka 手指（指尖厚 16.5 mm，指根厚 26.2 mm，沿 Y 合拢）放不进前后相邻的试管之间，"
                                    "指根还会碰到隔一排的试管。只有同一列前后各两排都空着时才能俯抓一支试管（例：只用第 1、4 排）；"
                                    "左右和斜向的邻管不碍事（min_finger_gap_side_and_diagonal_neighbours_m）。满架或隔排放管时间隙为负：取管须用其他夹具或作为宿主动作。",
                         "source_ids": ["franka_finger", "robot_access", "selekt_rack_assumption"]},
    }
    a.prop("body", "positions", 48, "1", "孔位数（13 × 100 mm 管）", "documented", ["selekt_manual_racks", "selekt_pps494"])
    a.prop("body", "vessel_volume_m3", 9e-6, "m3", "预设每管收集体积 9 mL", "documented", ["selekt_manual_racks"])
    a.prop("body", "catalogue_no", "416301SP", "1", "货号（3 个/包）", "documented", ["selekt_br01_racks"])
    a.prop("body", "pitch_m", p, "m", "孔距（未公布，假设）", "assumption", ["selekt_rack_assumption"])
    a.prop("body", "size_m", [L, W, H], "m", "外形（未公布，假设）", "assumption", ["selekt_rack_assumption"])
    a.contract_ports = {"positions": {"component_id": "body", "medium": "mechanical", "direction": "bidirectional", "frame": "frame:slot_1",
                                      "meaning_zh": "48 个试管位（1 号 = 前排最左）",
                                      "connection_constraints": ["运行中不得取放管架或试管（手册 p.15），需先暂停", "放管、取管由机器人技能 + 世界桥记录"]}}
    a.limitations_zh = ["厂家只公布 48 位、13 × 100 mm 管、9 mL、RFID、3 个/包和收集顺序；管架尺寸、孔距、孔径与高度为假设（与 Selekt 运行层 / 仪器资产的 8 × 6、18 mm 一致）。",
                        "RFID 标签只作标注；管架类型识别由 Selekt 运行层记录。",
                        "Franka 只能在同列前后各两排都空时抓取试管（robot_access）；满架取管须用其他夹具或作为宿主动作。"]
    return a


# ================================================================================================ DURAN expansion adapter 28 654 82 01
AD = dict(L=0.089, cone_l=0.029, cone_big=0.0240, cone_small=0.0211, cone_wall=0.0022, mid_od=0.026, sock_l=0.032, sock_big=0.0292,
          sock_small=0.0260, sock_wall=0.0030)


def build_expansion_adapter() -> LabwareAsset:
    L, cl, sl = AD["L"], AD["cone_l"], AD["sock_l"]
    r_cb, r_cs = AD["cone_big"] / 2, AD["cone_small"] / 2
    r_bore = r_cs - AD["cone_wall"]
    r_mid = AD["mid_od"] / 2
    r_sb, r_ss = AD["sock_big"] / 2, AD["sock_small"] / 2
    r_so = r_sb + AD["sock_wall"]
    z_s0 = L - sl                                  # socket ground zone bottom
    loop = [(r_bore, 0.0), (r_cs, 0.0), (r_cb, cl), (r_mid, cl + 0.002), (r_mid, z_s0 - 0.006), (r_so, z_s0), (r_so, L), (r_sb, L),
            (r_ss, z_s0), (r_bore, z_s0 - 0.004), (r_bore, 0.0)]
    mesh = revolve(loop, sections=64)
    mass = mesh.volume * BORO33
    a = LabwareAsset("duran_expansion_adapter_286548201", "labware.duran_expansion_adapter_286548201",
                     "DURAN 扩口转接头 NS 29/32 磨口套 / NS 24/29 磨口芯（28 654 82 01）",
                     "DWK DURAN expansion adapter, socket NS 29/32, cone NS 24/29 (cat. 28 654 82 01)", "glassware", "labware.tool.joint_adapter",
                     "passive", sources=_src("duran_286548201", "iso383_joints", "eisco_ch0820e_length", "adapter_assumption", "iso3585", "robot_access"),
                     description_zh="DWK DURAN 扩口转接头（硼硅玻璃 3.3，10 个/包，28 654 82 01）：上端 NS 29/32 磨口套、下端 NS 24/29 磨口芯。"
                                    "IKA RV 10 的蒸汽导管是 NS 29/32 磨口芯：把它插进本转接头的磨口套，转接头的 NS 24/29 磨口芯再插进 Radleys Carousel 6 Plus "
                                    "圆底瓶（B24/29）的瓶口，就能在旋蒸上蒸发这些反应瓶。厂家不公布长度：取同规格 Eisco CH0820E 的 89 mm（假设）。")
    col = ring_boxes(r_cb, 0.0, r_cb, cl, r_cb - r_bore, 16)
    col += ring_boxes(r_mid, cl, r_mid, z_s0, r_mid - r_bore, 16)
    col += ring_boxes(r_so, z_s0, r_so, L, r_so - r_sb, 24)
    a.add(Link("body", "转接头", "连接 NS 29/32 磨口芯（旋蒸蒸汽导管）与 NS 24/29 磨口瓶", "硼硅玻璃 3.3 管件：下端磨口芯 24/29，上端磨口套 29/32",
               visual=[(mesh, GLASS_CLEAR)], collision=col,
               solid_collision=[Prim("cylinder", [r_cb, cl], [0.0, 0.0, cl / 2]), Prim("cylinder", [r_mid, z_s0 - cl], [0.0, 0.0, (cl + z_s0) / 2]),
                                Prim("cylinder", [r_so, sl], [0.0, 0.0, z_s0 + sl / 2])],
               mass_kg=mass, mass_evidence="assumption", mass_note_zh=f"建模玻璃体积 {mesh.volume * 1e6:.1f} cm3 × 2230 kg/m3（壁厚与长度为假设）",
               material="borosilicate_3_3", geometry_evidence="documented",
               geometry_note_zh="磨口尺寸按 ISO 383（24/29：24.0→21.1 mm × 29；29/32：29.2→26.0 mm × 32）；总长 89 mm、壁厚、中段外径为假设"))
    z_g = L - HAND_ABOVE_TCP_M + 0.004
    width = 2 * max(r_so if z_g + FINGER_PAD_HALF_M >= z_s0 - 0.006 else 0.0, r_mid)
    fr = top_down_frames(z_g, L, width, yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M),
                         note_zh="俯抓磨口套下部 / 中段（≤ 35 mm）；磨口芯朝下")
    fr["cone_tip"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="NS 24/29 磨口芯小端（资产原点）")
    fr["flask_mouth_seat"] = frame([0.0, 0.0, cl], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                                   note_zh="磨口芯大端（Ø24.0 mm）：插进 B24/29 瓶口后，瓶口平面在这里")
    fr["socket_mouth"] = frame([0.0, 0.0, L], "base_link", rot=[0.0, 0.0, 0.0, 1.0],
                               note_zh="NS 29/32 磨口套口部（Ø29.2 mm）：旋蒸蒸汽导管的磨口芯大端插到这里")
    a.labware = {
        "type_id": a.asset_type_id, "family": "joint_adapter", "labware_class": "adapter", "fits": ["joint_adapter", "rv10_vapour_duct_adapter"],
        "maker": "DWK Life Sciences (DURAN)", "model": "DURAN expansion adapter, socket NS 29/32, cone NS 24/29, borosilicate glass 3.3",
        "catalogue_no": "28 654 82 01", "pack_count": 10, "adapter_type": "expansion", "joint_socket": "NS 29/32", "joint_cone": "NS 24/29",
        "joints_source": "DWK 286548201 product page; ISO 383 sizes",
        "connects": {"flask_joint": "NS 24/29", "to_joint": "NS 29/32",
                     "use": "Radleys Carousel 6 Plus flasks (B24/29) on the IKA RV 10.1 vapour duct (NS 29/32 cone, RV 10 manual p.25)"},
        "flask_mouth_offset_m": round(L - cl, 5),
        "flask_mouth_offset_note": "the flask mouth sits this far further from the vapour duct than an NS 29/32 flask on the bare duct "
                                   "(socket mouth to cone large end, ground joints fully engaged)",
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
        "outer": {"length_m": L, "socket_outer_diameter_m": round(2 * r_so, 5), "cone_large_end_m": AD["cone_big"],
                  "length_evidence": "assumption (Eisco CH0820E 3.5 in, same sizes)"},
        "bore_diameter_m": round(2 * r_bore, 5),
        "frames": fr, "empty_mass_kg": round(mass, 5), "mass_evidence": "computed from the modelled glass volume (walls assumed)",
        "franka_grasp_ok": bool(width <= FRANKA_MAX_GRASP_M), "stands_upright": False,
        "stands_upright_note": "rests on the 21 mm cone tip only: it stays on the rotavap or lies in the glassware drawer",
        "closure": None,
        "instrument_fit": {"instrument.ika_rv10_digital_v": {
            "slot": "flask", "adds_mass_kg": round(mass, 5),
            "note_zh": "chemlab bridges_rv10.py ADAPTER：NS 24/29 的瓶经此转接头装到蒸汽导管上（随旋蒸保存）"}},
        "storage_note_zh": "随旋蒸放在通风橱 / 玻璃器皿抽屉",
    }
    a.prop("body", "joint_socket", "NS 29/32", "1", "上端磨口套", "documented", ["duran_286548201", "iso383_joints"])
    a.prop("body", "joint_cone", "NS 24/29", "1", "下端磨口芯", "documented", ["duran_286548201", "iso383_joints"])
    a.prop("body", "length_m", L, "m", "总长（同规格 Eisco 产品，假设）", "assumption", ["eisco_ch0820e_length", "adapter_assumption"])
    a.prop("body", "socket_outer_diameter_m", round(2 * r_so, 5), "m", "磨口套外径（假设）", "assumption", ["adapter_assumption"])
    a.prop("body", "pack_count", 10, "1", "每包个数", "documented", ["duran_286548201"])
    a.contract_ports = {"socket": {"component_id": "body", "medium": "gas", "direction": "bidirectional", "frame": "frame:socket_mouth",
                                   "meaning_zh": "NS 29/32 磨口套：接旋蒸蒸汽导管", "connection_constraints": ["磨口须插到底；真空密封由宿主记录"]},
                        "cone": {"component_id": "body", "medium": "gas", "direction": "bidirectional", "frame": "frame:flask_mouth_seat",
                                 "meaning_zh": "NS 24/29 磨口芯：插进圆底瓶瓶口", "connection_constraints": ["只配 NS 24/29 / B24/29 磨口瓶"]}}
    a.limitations_zh = ["磨口规格、材料与包装按 DWK；DWK 不公布长度与壁厚：总长取同规格 Eisco CH0820E（89 mm），壁厚与中段外径为假设。",
                        "磨口按光滑锥面建模；Keck 夹与真空油脂不建模。"]
    return a


BUILDERS = {
    "chromatographydirect_tt_b_13100": build_tube,
    **{"biotage_" + SFAR[g]["part"].lower().replace("-", "_"): (lambda g=g: build_sfar(g)) for g in SFAR},
    "biotage_selekt_rack_416301sp": build_selekt_rack,
    "duran_expansion_adapter_286548201": build_expansion_adapter,
}
