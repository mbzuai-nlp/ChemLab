"""Build the labware / storage-furniture assets and assets/labware/catalog.json.

    python scripts/labware/build_labware.py                 # build everything, verify, write catalog.json
    python scripts/labware/build_labware.py --only duran_gl45_500ml_clear --no-verify
    python scripts/labware/build_labware.py --catalog-only  # rewrite catalog.json from the existing manifests

catalog.json lists
  * "types": every container / consumable / tool type: our new assets (source chemistry_sim) and the reused LabUtopia /
    Matterix assets (source labutopia / matterix, MIT, pointing at the existing USD) with frames, interior, capacity, mass;
  * "furniture": storage furniture with its storage slots and doors;
  * "places": the default-lab inventory's storage places (chemlab/chemlab/inventory.py) -> furniture type + position names;
  * "inventory_type_map": the inventory's provisional container type ids -> catalog types.
The Isaac Sim storage scene reads this file; chemlab reads it for capacities and storage hints.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from labware_kit import FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LABWARE_DIR, ROOT  # noqa: E402
from sources import SOURCES  # noqa: E402

MATTERIX_DATA = ROOT.parent / "Matterix" / "source" / "matterix_assets" / "data"

# the inventory's provisional container type ids (chemlab/chemlab/inventory.py PROVISIONAL_TYPES, 2026-10-22) -> catalog types.
# status: exact = the asset is that item; packaging_of = the unit item is built, the box/bag is not modelled (count = units per pack);
# substitute = a built asset stands in with a stated difference; not_built = no asset yet (reason).
INVENTORY_TYPE_MAP = {
    "bottle_gl45_1000ml_clear": {"type": "labware.duran_gl45_1000ml_clear", "status": "exact"},
    "bottle_gl45_500ml_clear": {"type": "labware.duran_gl45_500ml_clear", "status": "exact"},
    "bottle_gl45_2500ml_amber": {"type": "labware.winchester_2500ml_amber", "status": "substitute",
                                 "note": "2.5 L amber Winchester (38 mm screw neck); DURAN makes no 2.5 L GL45 bottle"},
    "bottle_hdpe_500ml": {"type": "labware.nalgene_nm_hdpe_500ml", "status": "exact"},
    "bottle_hdpe_1000ml": {"type": "labware.nalgene_nm_hdpe_1000ml", "status": "exact"},
    "jar_hdpe_500g": {"type": "labware.nalgene_wm_hdpe_500ml", "status": "exact"},
    "bottle_glass_crm_unit": {"type": "labware.duran_gl45_100ml_amber", "status": "substitute",
                              "note": "CRM unit bottles are small amber glass bottles of the issuing body; the 100 mL amber GL45 bottle stands in"},
    "plate_96_flat_ps": {"type": "labware.corning_96_wellplate_360ul_flat", "status": "exact", "carrier": "labware.sbs_plate_carrier"},
    "box_microplates_96_flat_ps": {"type": "labware.corning_96_wellplate_360ul_flat", "status": "packaging_of", "count": 25,
                                   "note": "sleeve of 25 plates; sleeve not modelled"},
    "tiprack_flex_1000ul": {"type": "labware.opentrons_flex_tiprack_1000ul", "status": "exact", "carrier": "labware.sbs_plate_carrier"},
    "tiprack_flex_200ul": {"type": "labware.opentrons_flex_tiprack_200ul", "status": "exact", "carrier": "labware.sbs_plate_carrier"},
    "bag_tubes_1p5ml": {"type": "labware.eppendorf_safelock_1p5ml", "status": "packaging_of", "count": 500, "note": "bag of 500 tubes; bag not modelled"},
    "bag_tubes_conical_15ml": {"type": "labware.falcon_tube_15ml", "status": "packaging_of", "count": 50, "note": "bag of 50; bag not modelled"},
    "bag_tubes_conical_50ml": {"type": "labware.falcon_tube_50ml", "status": "packaging_of", "count": 25, "note": "bag of 25; bag not modelled"},
    "box_vials_2ml_screw": {"type": "labware.agilent_vial_2ml_screw", "status": "packaging_of", "count": 100, "note": "Agilent 5182-0715 is sold 100/pk"},
    "box_vials_2ml_crimp": {"type": "labware.agilent_vial_2ml_screw", "status": "substitute", "count": 100,
                            "note": "crimp-top vial has the same 12 x 32 mm body; crimp cap not modelled (screw vial stands in)"},
    "box_vials_20ml_headspace": {"type": "labware.agilent_hs_vial_20ml", "status": "packaging_of", "count": 100, "note": "Agilent 5188-2753 is sold 100/pk"},
    "cylinder_50l_200bar": {"type": "labware.gas_cylinder_50l_200bar", "status": "exact"},
    "cylinder_10l_200bar": {"type": "labware.gas_cylinder_10l_200bar", "status": "exact"},
    "cylinder_10l_co2_liquefied": {"type": "labware.gas_cylinder_10l_200bar", "status": "substitute",
                                   "note": "same 10 L steel shell; liquefied CO2 at ~57 bar (20 C) is a ledger property, no dip tube modelled"},
    "cylinder_10l_acetylene": {"type": "labware.gas_cylinder_10l_200bar", "status": "substitute",
                               "note": "acetylene cylinders hold a porous mass + acetone at ~19 bar and are wider; shape of the 10 L cylinder stands in until a sourced model is built"},
    "vial_bead_standard": {"type": "labware.agilent_vial_2ml_screw", "status": "substitute", "note": "small reagent vial stands in"},
    "vial_protein_ladder": {"type": "labware.eppendorf_safelock_1p5ml", "status": "substitute", "note": "ladders ship in 0.5-1.5 mL tubes"},
    "vial_crm_metal_shot": {"type": "labware.agilent_hs_vial_20ml", "status": "substitute", "note": "metal-shot CRM unit (small glass vial) stands in"},
    "ampoule_box_crm": {"type": "labware.hach_tl2300_sample_cell_25mm", "status": "packaging_of",
                        "note": "box of sealed standards; the unit depends on the record (per_record_units); the box itself is not modelled",
                        "per_record_units": {
                            "turbidity_stablcal_kit": {"type": "labware.hach_tl2300_sample_cell_25mm", "status": "exact", "count": 6,
                                                       "note": "StablCal standards are sealed 95 x 25 mm cells (TL23 data sheet p.3)"},
                            "aw_standard_0_760": {"type": "labware.agilent_hs_vial_20ml", "status": "substitute", "count": 5,
                                                  "note": "METER verification standards are small sealed vials emptied into a disposable sample cup"},
                            "aw_standard_0_250": {"type": "labware.agilent_hs_vial_20ml", "status": "substitute", "count": 5,
                                                  "note": "as aw_standard_0_760"},
                            "osmolality_cal_400": {"type": "labware.agilent_vial_2ml_screw", "status": "substitute", "count": 12,
                                                   "note": "Knauer calibration solution: 12 small vials per box (K7400S brochure p.11)"}}},
    "xrd_holder_zero_background": {"type": "labware.rigaku_glass_holder_0p2mm", "status": "substitute",
                                   "note": "glass 0.2 mm well plate for the MiniFlex standard stage; a zero-background Si plate has the same role, its outer size is not published"},
    "ir_film_card": {"type": "labware.sigma_ir_polystyrene_card_z804290", "status": "exact"},
    "case_reference_plate": {"type": "labware.gelpak_ad1135_case", "status": "exact",
                             "note": "Gel-Pak AD-1135 hinged case; the reference item inside (sapphire disc, foils, quartz plate, dummy cell) is ledger content"},
    "box_pcr_plates_96_skirted": {"type": "labware.biorad_hardshell_pcr_plate_96", "status": "packaging_of", "count": 50, "note": "HSP9655 pkg of 50 (CFX Opus flier p.2)"},
    "bag_tubes_12x75mm_ps": {"type": "labware.falcon_352052_tube_12x75", "status": "packaging_of", "count": 125, "note": "125 per bag (FACSAria guide p.286)"},
    "box_dsc_pans_tzero": {"type": "labware.ta_tzero_pan_lid", "status": "packaging_of", "count": 100, "note": "pkg of 100 pans + 100 lids (DSC guide p.64)"},
    "box_tin_capsules": {"type": "labware.elementar_tin_capsule_11x8", "status": "packaging_of", "count": 100, "note": "100 pcs package (Elementar 200006458)"},
    "box_cuvettes_ps_10mm": {"type": "labware.brand_ps_macro_cuvette_759005", "status": "packaging_of", "count": 100, "note": "pack of 100"},
    "cuvette_quartz_10mm_case": {"type": "labware.hellma_100_10_40_quartz_cuvette", "status": "packaging_of", "count": 4, "note": "cuvette case not modelled"},
    "box_nmr_tubes_5mm": {"type": "labware.norell_nmr_tube_5mm_7in", "status": "packaging_of", "count": 25},
    "box_gels_precast_10well": {"type": "labware.biorad_tgx_gel_4_20_10well", "status": "packaging_of", "count": 10, "note": "box of 10 gels (4561094)"},
    "roll_heat_seal_film": {"type": "labware.azenta_seal_roll_4ti0520", "status": "exact", "note": "mesh reused from the a4S asset's film_roll part"},
    "box_sensor_chips_spr": {"type": "labware.cytiva_series_s_sensor_chip_cm5", "status": "packaging_of", "count": 3, "note": "BR100530 = pack of 3"},
    "kit_ce_reagents": {"type": "labware.sciex_universal_vial_2ml", "status": "packaging_of",
                        "note": "SDS-MW kit 390953 (box not modelled); its liquids are run from PA 800 universal vials (A62251 + caps A62250)"},
    "quantos_dosing_head": {"type": "labware.mt_quantos_qh016_bnmw", "status": "exact",
                            "note": "QH016-BNMW 16 mL powder head (Quantos manual p.102/p.107); geometry from the mt_quantos_q2 asset's dosing_head part"},
    "quantos_head_container": {"type": "labware.mt_quantos_head_container", "status": "exact",
                               "note": "plastic container supplied with each head (manual p.27/p.94); holds one head upright on the bench shelf"},
    "quantos_target_vial": {"type": "labware.agilent_hs_vial_20ml", "status": "exact",
                            "note": "fits the Quantos sample-container limits (manual p.103); the instrument asset's sample_container part is an authored placeholder"},
    "vial_rack_20ml": {"type": "labware.mn_702503_vial_rack_23mm", "status": "exact",
                       "note": "MACHEREY-NAGEL 702503 36-position rack for 23.1 mm headspace vials (20 mL Agilent vials); robot slots A01-A12 and C01-C12 "
                               "(fingers close along Y), row B stays empty; needs >= 0.25 m free above the vial tops (bench top)"},
    "in_instrument_item": {"type": None, "status": "not_applicable", "note": "items already inside instruments are not spawned on shelves"},
}


def registries() -> dict:
    regs = {}
    import containers
    regs.update(containers.ALL_CONTAINER_BUILDERS)
    for mod in ("sbs", "tools", "furniture", "consumables", "quantos", "racks", "glassware", "microwave_vials", "rotavap_glass", "flash_ware", "glassware_cabinet", "filter_media", "reflux_ware", "moisture_pans", "syringes", "polarimeter_cells", "thermal_ware", "separatory_funnels", "props_ware", "powder_ware", "echem_ware", "digestion_ware", "storage_tubes", "sep_ware", "spectroscopy_cells", "heat_ware", "form_ware", "mix_ware", "poly_ware", "react_ware", "gasan_ware", "size_ware", "quant_ware", "chrom_ware", "photo_ware", "storage_holders", "calor_ware", "ce_trays", "e916_trays", "uv909_holders"):
        try:
            m = __import__(mod)
            regs.update(getattr(m, "BUILDERS"))
        except ModuleNotFoundError:
            pass
    return regs


LABUTOPIA_REFERENCE = {
    # the real product each LabUtopia vessel stands for (labware 11-02): the mesh decides the collision and the grasp; these are the gaps
    "beaker_50ml": ("DURAN beaker, low form, with spout, 50 mL (DIN 12331 / ISO 3819)", 0.042, 0.060, None,
                    "Hermes Labor catalogue, DURAN beakers low form, 211061706: 42 x 60 mm (https://katalog.hermeslab.sk/en/Beakers-glass-DURAN-sup-R-sup-low-form-p)"),
    "beaker_100ml": ("DURAN beaker, low form, with spout, 100 mL (DIN 12331 / ISO 3819), DWK 211062402", 0.050, 0.070, None,
                     "esslab / LabFriend DWK DURAN low form beaker 100 mL: 50 x 70 mm (https://www.labfriend.co.nz/dwk-duran-low-form-beaker-100ml)"),
    "beaker_opaque_100ml": ("DURAN beaker, low form, with spout, 100 mL (DIN 12331 / ISO 3819), DWK 211062402", 0.050, 0.070, None,
                            "the same LabUtopia mesh as beaker_100ml (shorter, opaque material); DWK 100 mL low form: 50 x 70 mm"),
    "beaker_150ml": ("DURAN beaker, low form, with spout, 150 mL (DIN 12331 / ISO 3819)", 0.060, 0.080, None,
                     "esslab 7200183 DURAN low form 150 mL: 60 x 80 mm (https://esslabshop.com/products/7200183-beakers-duran-low-form-white-grad)"),
    "beaker_250ml": ("DURAN beaker, low form, with spout, 250 mL (DIN 12331 / ISO 3819)", 0.070, 0.095, None,
                     "Carl Roth C114.1 DURAN low form 250 mL: 70 x 95 mm (https://www.carlroth.com/com/en/beakers/beaker-duran-low-form/p/c114.1)"),
    "beaker_600ml": ("DURAN beaker, low form, with spout, 600 mL (DIN 12331 / ISO 3819)", 0.090, 0.125, None,
                     "DURAN Super Duty low form 600 mL listing: 90 x 125 mm (distributor listing)"),
    "erlenmeyer_100ml": ("DURAN Erlenmeyer flask, narrow neck, 100 mL (DIN ISO 1773)", 0.064, 0.105, 0.022,
                         "Hermes Labor catalogue 9141024: base 64 mm, height 105 mm, neck 22 mm (https://katalog.hermeslab.sk/en/Erlenmeyer-flasks-narrow-neck-DURAN-sup-R-sup-p)"),
    "erlenmeyer_250ml": ("DURAN Erlenmeyer flask, narrow neck, 250 mL (DIN ISO 1773)", 0.085, 0.145, 0.034,
                         "LabFriend DWK DURAN 250 mL narrow neck: base 85 mm, height 145 mm, neck 34 mm (https://www.labfriend.co.za/dwk-duran-250ml-narrow-neck-erlenmeyer-flask)"),
    "erlenmeyer_1000ml": ("DURAN Erlenmeyer flask, narrow neck, 1000 mL (DIN ISO 1773)", 0.131, 0.220, 0.042,
                          "LabFriend DWK DURAN 1000 mL narrow neck: base 131 mm, height 220 mm, neck 42 mm (https://www.labfriend.co.za/dwk-duran-1000ml-narrow-neck-erlenmeyer-flask)"),
}
"""(name, outer diameter m, height m, neck outer diameter m or None, source).  Not identified: erlenmeyer_500ml (no DURAN table found in
the sources checked), erlenmeyer_wide_1000ml (its mesh is the 500 mL flask's size, 113 x 197 mm, not a 1000 mL flask), the wide
beakers and the graduated cylinder."""


def _labutopia_grasp(name: str, e: dict) -> dict | None:
    """The catalog grasp frame of a LabUtopia vessel from the index's mesh section at the grasp height (labware 11-02): without it
    crosswalk.grip_width fell back to the bounding box's narrow side, lip and spout included (60.3 mm vs the 55.8 mm body)."""
    gb = e.get("grasp_body")
    if not gb:
        return None
    sx, sy, h = e["size_m"]
    w = float(gb["width_max_contact_m"])     # what the pads meet over their contact range (a cone is wider at their lower edge)
    neck = w < 0.7 * min(sx, sy)
    return {"link": "base_link", "pos_m": [0.0, 0.0, gb["z_m"]], "rot_xyzw": [1.0, 0.0, 0.0, 0.0], "width_m": w,
            "franka_ok": bool(w <= FRANKA_MAX_GRASP_M), "yaw_free": True, "hand_bottom_z_m": round(gb["z_m"] + HAND_ABOVE_TCP_M, 5),
            "finger_contact_z_m": gb["contact_z_m"], "width_at_grasp_height_m": gb["width_m"], "width_min_at_grasp_height_m": gb["width_min_m"],
            "holds": "neck" if neck else "body", "evidence": gb["source"],
            "note_zh": ("俯抓%s：宽度为 LabUtopia 网格在指垫接触范围（抓取高度 ±9 mm）内、按闭合方向取最大的截面宽度；抓取高度处 %.1f mm"
                        % ("瓶颈" if neck else "杯身", gb["width_m"] * 1000))}


def labutopia_types() -> dict:
    """Reused assets: LabUtopia glassware / props (MIT) and the Matterix / Chemistry-Sim accessories already in Matterix."""
    out = {}
    idx_p = MATTERIX_DATA / "labutopia" / "labutopia_index.json"
    idx = json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.exists() else {}
    nominal = {"beaker_50ml": 50, "beaker_100ml": 100, "beaker_150ml": 150, "beaker_250ml": 250, "beaker_600ml": 600, "beaker_wide_500ml": 500,
               "beaker_wide_1000ml": 1000, "beaker_opaque_100ml": 100, "erlenmeyer_100ml": 100, "erlenmeyer_250ml": 250, "erlenmeyer_500ml": 500,
               "erlenmeyer_1000ml": 1000, "erlenmeyer_wide_1000ml": 1000, "graduated_cylinder_500ml": 500}
    for name, e in idx.items():
        if e.get("category") not in ("labware", "prop", "appliance"):
            continue
        sx, sy, h = e["size_m"]
        entry = {"source": "labutopia", "licence": e.get("license", "CC BY-NC 4.0 (LabUtopia)"), "reused": True,
                 "usd": f"Matterix:source/matterix_assets/data/{e['usd']}", "name_en": name.replace("_", " "), "note_zh": e.get("note_zh", ""),
                 "size_m": e["size_m"], "empty_mass_kg": e.get("mass_kg"), "mass_evidence": "LabUtopia index value (not weighed)",
                 "frames_index": e.get("frames"), "grasp_height_m": e.get("grasp_height_m"), "category": e.get("category"),
                 "source_detail": e.get("source")}
        if name in nominal:
            r = min(sx, sy) / 2
            wall = 0.0025 if h > 0.06 else 0.0015
            entry.update({"family": "open_vessel", "labware_class": name.split("_")[0] if not name.startswith("graduated") else "cylinder",
                          "nominal_capacity_m3": nominal[name] * 1e-6, "nominal_capacity_evidence": "documented (name of the LabUtopia asset)",
                          "interior": {"shape": "cylinder_estimate", "radius_m": round(max(r - wall, 0.004), 5), "floor_m": 0.004, "height_m": round(h, 5),
                                       "note_zh": "与 Matterix chemsim_slots.labware_spec 相同的估计（外径 − 壁厚 2.5/1.5 mm，底 4 mm）；锥形瓶/量筒的实际内腔不是圆柱"},
                          "franka_grasp_ok": bool(min(sx, sy) <= FRANKA_MAX_GRASP_M) or name.startswith("erlenmeyer"),
                          "closure": None, "storage_class_hint": "labware (empty glassware: consumables cabinet / bench)"})
            g = _labutopia_grasp(name, e)
            if g:
                entry["frames"] = {"grasp": g}
                # the flag follows the grasp body, not the bounding box (lip and spout included): 11-02
                entry["franka_grasp_ok"] = bool(g["width_m"] <= FRANKA_MAX_GRASP_M)
            ref = LABUTOPIA_REFERENCE.get(name)
            if ref and g:
                body = float(e["grasp_body"]["width_m"])
                entry["reference_product"] = {"name": ref[0], "outer_diameter_m": ref[1], "height_m": ref[2], "neck_outer_diameter_m": ref[3],
                                              "source": ref[4],
                                              "mesh_vs_product": {"height_m": [round(h, 4), ref[2]], "width_at_grasp_m": round(body, 4),
                                                                  "note": "the LabUtopia mesh decides collision and grasp; the product is the closest catalogue size"}}
        out[f"labutopia.{name}"] = entry
    geo_p = MATTERIX_DATA / "chemsim" / "geometry_index.json"
    geo = json.loads(geo_p.read_text(encoding="utf-8")) if geo_p.exists() else {}
    for tid in ("labware.gc_sample_vial", "labware.gc_syringe"):
        if tid in geo:
            g = geo[tid]
            out[f"matterix.{tid.split('.', 1)[1]}"] = {
                "source": "matterix (Chemistry-Sim accessory)", "licence": "project", "reused": True,
                "usd": f"Matterix:source/matterix_assets/data/{g['usd']}", "size_m": g["size_m"], "empty_mass_kg": g.get("mass_kg"),
                "frames_index": g.get("frames"), "note_zh": "Chemistry-Sim GC 附件（已在 Matterix 中转换）；origin 在包围盒中心（base_offset = −bbox_min z）",
                "family": "vial" if "vial" in tid else "syringe"}
    for name, usd in (("beaker500ml", "labware/beaker500ml/beaker-500ml-inst.usda"),
                      ("table_thorlabs_75x90", "infrastructure/tables/table-thorlabs-75x90/table-inst.usda")):
        if (MATTERIX_DATA / usd).exists():
            out[f"matterix.{name}"] = {"source": "matterix", "licence": "Matterix (BSD-3-Clause)", "reused": True,
                                       "usd": f"Matterix:source/matterix_assets/data/{usd}",
                                       "family": "open_vessel" if "beaker" in name else "furniture",
                                       "nominal_capacity_m3": 5e-4 if "beaker" in name else None,
                                       "note_zh": "Matterix 自带资产（matterix_assets/labware/beakers.py / infrastructure）"}
    return out


def manifest_entry(d: Path) -> dict:
    man = json.loads((d / "geometry_manifest.json").read_text(encoding="utf-8"))
    lw = man.get("labware") or {}
    rel = d.relative_to(ROOT).as_posix()
    srcs = [{"source_id": s["source_id"], "kind": s["kind"], "reference": s["reference"], "locator": s["locator"],
             "licence": s.get("licence") or SOURCES.get(s["source_id"], {}).get("licence")} for s in man.get("sources", [])]
    arts = {k: (f"{rel}/{v}" if v else None) for k, v in man["artifacts"].items() if k != "meshes_dir"}
    e = {"source": "chemistry_sim", "licence": "project asset (dimensions: cited facts; Opentrons-derived data Apache-2.0)", "reused": False,
         "dir": rel, "contract": f"{rel}/asset.contract.json", "manifest": f"{rel}/geometry_manifest.json", **arts,
         "name_zh": man["name_zh"], "name_en": man.get("name_en"), "size_m": man["overall_dimensions_m"], "total_mass_kg": man["total_mass_kg"],
         "links": [c["id"] for c in man["components"]],
         "joints": {k: {kk: v[kk] for kk in v if kk in ("type", "axis", "limits_rad", "limits_m", "note_zh")} for k, v in man["joint_definitions"].items()},
         "sources": srcs}
    e.update({k: v for k, v in lw.items() if k not in ("volume_table_m_ml",)})
    if man.get("ports"):
        e["slots"] = man["ports"]
    return e


CATALOG_ALIASES = {
    # alias type id -> the built type it names (same product built twice before; the alias keeps ids chemlab and its golds use)
    "labware.bd_luer_lok_syringe_10ml_302995": "labware.bd_luerlok_syringe_10ml_302995",   # BD REF 302995 (round E2 fix)
}


MESH_GRASP_WIDTH = {
    # type id -> what the pads meet, from the converted visual mesh over the long pads' span (labware-2 11-02, lead-approved): the catalogue
    # width_m was wider than the product (the Metrohm vessel is O 15.6 mm).  Tapered crucibles keep their rim width: a raised grip's long
    # pads span z 1.5-52 mm and meet the rim.
    "labware.metrohm_quartz_vessel_12ml": (0.0156, "mesh width over the pads' span = the product's O 15.6 mm (Metrohm 6.2414.000)"),
}
GRASP_FRAME_OVERRIDE = {
    # type id -> (grasp z, contact range on the item, why): a fingertip grip (the long pads reach 25 mm below the TCP) for an item that is
    # taken out of a holder around its lower part
    "labware.microtrac_turbiscan_vial_20ml": (0.085, [0.05955, 0.0725], "fingertip grip: TCP 12.5 mm over the rim, the long pads' tips 59.55 mm over the base (top 12.95 mm of the wall): how the vial is lowered into the TURBISCAN LAB's narrow chamber (bore ring r 15.2 mm, 60-66 mm over the seat; asset 1.2.5); labware-3 11-02, stations-2b"),
    "labware.hellma_100_10_40_quartz_cuvette": (0.0515, [0.02605, 0.045], "fingertip grip: TCP 6.5 mm over the rim, the long pads' tips 26.05 mm over the base, over the deepest holder wall the cell is seated in (HACH DR6000 cuvette_slot walls 28.0 mm, JASCO FP-8350 holder posts 26.7 mm over the cell floor; Isaac a1 dr_c2: live 0.014 pick-out times out, 0.0515 OK); analysis-1 11-03, as Brand 759005"),
    "labware.hellma_101_10_40_fluorescence_cell": (0.0515, [0.02605, 0.045], "fingertip grip: TCP 6.5 mm over the rim, the long pads' tips 26.05 mm over the base, over the deepest holder wall the cell is seated in (HACH DR6000 cuvette_slot walls 28.0 mm, JASCO FP-8350 holder posts 26.7 mm over the cell floor; Isaac a1 dr_c2: live 0.014 pick-out times out, 0.0515 OK); analysis-1 11-03, as Brand 759005"),
    "labware.chi_chi104_gc_disk_3mm": (0.058, [0.03255, 0.055], "upper-end grip (11-03, labware-5; real dimensions new-208 11-13, CH Instruments brochure p.41: 6.35 mm Kel-F body 0-55 mm, 1.6 mm brass lead 55-80 mm): TCP 58 mm from the working tip = 3 mm over the top of the body, the long pads hold the top 22.4 mm of the 6.35 mm body, the brass lead stands free between them (was TCP 72 mm on the assumed 75 mm rod)"),
    "labware.chi_chi150_sce": (0.09, [0.06455, 0.093], "upper-end grip (11-03, labware-5): TCP 90 mm from the working tip (L 93 mm - 3 mm), the long pads hold the pin and the top 22.4 mm of the 9 mm body; with the tip in a Gamry port (8 mm over the cell base) the fingertips are 72.55 mm over the cell base, 2.55 mm over the 70 mm rim of the real-size 100 mL DURAN cell beaker"),
    "labware.chi_chi115_pt_wire_counter": (0.060, [0.03455, 0.057], "upper-end grip (11-03, labware-5; real dimensions new-208 11-13, CH Instruments brochure p.41: 0.5 mm Pt wire 0-32 mm, 6.35 mm Teflon body 32-57 mm, 1.3 mm pin 57-65 mm): TCP 60 mm from the wire's end = 3 mm over the top of the body, the long pads hold the top 22.4 mm of the 6.35 mm body, the pin stands free between them (was TCP 112 mm on the assumed 115 mm rod)"),
    "labware.brand_ps_macro_cuvette_759005": (0.050, [0.0245, 0.045], "fingertip grip: TCP 5 mm over the rim, tips 24.5 mm over the base, above the "
                                              "Litesizer DLS holder jaws (23 mm over the seat; manual D51IB001EN-C Fig. 9-3); stations-2b B11"),
}


def apply_grasp_frame_override(types: dict) -> list:
    """frames.grasp and the frames that follow it (pre_grasp, post_grasp, place, pre_place) moved up to the override's grasp z."""
    done = []
    for tid, (z, contact, why) in GRASP_FRAME_OVERRIDE.items():
        fr = (types.get(tid) or {}).get("frames") or {}
        g = fr.get("grasp")
        if not g:
            continue
        dz = z - float(g["pos_m"][2])
        for n in ("grasp", "pre_grasp", "post_grasp", "place", "pre_place"):
            if n in fr:
                fr[n]["pos_m"] = [fr[n]["pos_m"][0], fr[n]["pos_m"][1], round(float(fr[n]["pos_m"][2]) + dz, 5)]
        if g.get("hand_bottom_z_m") is not None:
            g["hand_bottom_z_m"] = round(float(g["hand_bottom_z_m"]) + dz, 5)
        g["finger_contact_z_m"] = contact
        g["grasp_frame_evidence"] = why
        done.append(tid)
    return done


def apply_mesh_grasp_width(types: dict) -> list:
    """frames.grasp.width_m := MESH_GRASP_WIDTH (the old value kept as catalogue_width_m); franka_grasp_ok follows the grasp width."""
    done = []
    for tid, (w, why) in MESH_GRASP_WIDTH.items():
        g = ((types.get(tid) or {}).get("frames") or {}).get("grasp")
        if not g:
            continue
        g.setdefault("catalogue_width_m", g.get("width_m"))
        g["width_m"] = w
        g["width_evidence"] = why
        types[tid]["franka_grasp_ok"] = bool(types[tid].get("franka_grasp_ok", True)) and w <= FRANKA_MAX_GRASP_M
        done.append(tid)
    return done


def write_catalog() -> dict:
    types, furniture, keyed = {}, {}, []
    for m in sorted(LABWARE_DIR.glob("*/*/geometry_manifest.json")):
        d = m.parent
        e = manifest_entry(d)
        tid = json.loads(m.read_text(encoding="utf-8"))["asset_type_id"]
        if d.parent.name == "furniture":
            furniture[tid] = e
        else:
            keyed.append((m.as_posix(), tid, e))
    by_id = {tid: (k, e) for k, tid, e in keyed}
    for alias, target in CATALOG_ALIASES.items():
        if target in by_id:
            k, e = by_id[target]
            # the alias takes the place its own directory would sort to (the catalog keeps the order it always had)
            ak = k.replace("/" + target.split(".", 1)[1] + "/", "/" + alias.split(".", 1)[1] + "/")
            keyed.append((ak, alias, dict(e, type_id=alias, alias_of=target,
                                          alias_note="same product as %s (one model; this id kept for chemlab and its golds)" % target)))
    for _, tid, e in sorted(keyed, key=lambda r: r[0]):
        types[tid] = e
    types.update(labutopia_types())
    apply_mesh_grasp_width(types)
    apply_grasp_frame_override(types)
    places = {}
    for mod in ("furniture", "glassware_cabinet"):          # each furniture module contributes its place map
        try:
            places.update(getattr(__import__(mod), "PLACE_MAP", {}))
        except ModuleNotFoundError:
            pass
    cat = {
        "schema_version": "1.0.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "scripts/labware/build_labware.py",
        "description_zh": "实验室容器、耗材、器具与存放家具目录：新建资产（assets/labware/，几何+合同+抓取坐标+内腔）与复用资产（LabUtopia CC BY-NC 4.0 / Matterix）。"
                          "chemlab 的 configs/inventory_default.json 用 type id 引用这里的类型，用 place id 引用 places。",
        "conventions": {"units": "SI (m, kg, m3, rad)", "up_axis": "+Z", "front": "-Y", "origin": "footprint centre, base at z = 0",
                        "quaternion": "(x, y, z, w)", "frames": "TCP target positions in the asset frame (closed state); rot (1,0,0,0) = top-down",
                        "frame_names": ["grasp", "pre_grasp", "post_grasp", "place", "pre_place", "cap_grasp", "cap_seat", "pour_lip", "sbs_grasp", "handle_<door>"]},
        "robot_constraints": {"gripper": "Franka Hand", "max_open_m": 0.08, "max_grasp_width_m": FRANKA_MAX_GRASP_M, "hand_above_tcp_m": HAND_ABOVE_TCP_M,
                              "approach": "top-down", "source": "robot set-up constraints, 2026-10-22"},
        "types": types, "furniture": furniture, "places": places, "inventory_type_map": INVENTORY_TYPE_MAP,
        "sources_licences": {k: v.get("licence") for k, v in SOURCES.items()},
    }
    (LABWARE_DIR / "catalog.json").write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    return cat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--catalog-only", action="store_true")
    a = ap.parse_args()
    if not a.catalog_only:
        for slug, fn in registries().items():
            if a.only and slug not in a.only:
                continue
            asset = fn()
            asset.export()
            asset.write_contract()
            print(f"built {asset.asset_type_id:55s} -> {asset.rel_dir}", flush=True)
    cat = write_catalog()
    print(f"catalog: {len(cat['types'])} types, {len(cat['furniture'])} furniture, {len(cat['places'])} places")
    if not a.no_verify:
        import verify_labware as V
        reports = [V.verify_asset(d) for d in V.asset_dirs(a.only)]
        bad = [r for r in reports if r["status"] != "passed"]
        for r in reports:
            failed = [c["id"] for c in r["checks"] if c["status"] != "passed"]
            print(f"{r['status']:6s} {r['asset']:55s} {len(r['checks']):2d} checks" + (f" FAILED {failed}" if failed else ""))
        if not a.only:
            (LABWARE_DIR / "verification_report.json").write_text(json.dumps(
                {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": "scripts/labware/verify_labware.py",
                 "assets": reports}, ensure_ascii=False, indent=1), encoding="utf-8")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
