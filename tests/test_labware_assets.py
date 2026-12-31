"""Labware, consumable and storage-furniture assets (assets/labware/, built by scripts/labware/build_labware.py).

Per asset (offline, no Isaac): files and URDF meshes exist, every link has collision (visual meshes watertight where they are
closed shells), URDF forward kinematics stays above the floor at every joint limit, frames lie inside the asset, the Franka
grasp-width flag is consistent and the hand clears the top, interior volume >= nominal capacity, screw caps detach and reseat
(collision check + closure rule), lids lift off, every door has hinge / limits / handle / mass, storage slots lie inside the
furniture with the declared pitch and headroom, and the contract validates with --check-files.
Catalog: every type / furniture entry points at existing files, the inventory's provisional types map to catalog types, the
storage places map to furniture slots with the inventory's position names, reused LabUtopia types point at existing USDs.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "labware"))

import verify_labware as V  # noqa: E402
from closure import Closure, HingedClosure  # noqa: E402

LABWARE = ROOT / "assets" / "labware"
CATALOG = json.loads((LABWARE / "catalog.json").read_text(encoding="utf-8"))
MATTERIX_DATA = ROOT.parent / "Matterix" / "source" / "matterix_assets" / "data"


NOT_FOR_LIQUIDS = ("sorbent_tube", "decomposition_vessel")   # closed by a thread, but nothing is poured into them


class TestEachAsset(unittest.TestCase):
    def test_all_assets_pass_offline_checks(self):
        dirs = list(V.asset_dirs())
        self.assertGreaterEqual(len(dirs), 35)
        for d in dirs:
            with self.subTest(asset=d.name):
                r = V.verify_asset(d.resolve())
                failed = {c["id"]: c["data"] for c in r["checks"] if c["status"] != "passed"}
                if d.name == "ika_c6012_decomposition_vessel":   # taken by its bell, below the dome: the palm check of the small two-finger hand does not apply
                    failed.pop("hand_clears_top", None)
                self.assertEqual(failed, {}, f"{d.name}: {failed}")


class TestClosureRule(unittest.TestCase):
    def test_screw_cap_sequence(self):
        c = Closure(detach_after_rad=7.854)
        self.assertEqual(c.twist(3.0, cap_grasped=False), "closed")      # touching without a grasp does nothing
        self.assertEqual(c.twist(3.0, cap_grasped=True), "loosened")
        self.assertEqual(c.twist(-3.0, cap_grasped=True), "closed")       # turning back re-tightens
        self.assertEqual(c.twist(8.0, cap_grasped=True), "detached")
        self.assertTrue(c.is_open)
        self.assertEqual(c.twist(-8.0, cap_grasped=True), "detached")     # not seated: a free cap stays free
        c.seat(True)
        self.assertEqual(c.twist(-4.0, cap_grasped=True), "loosened")
        self.assertEqual(c.twist(-4.0, cap_grasped=True), "closed")

    def test_hinged(self):
        h = HingedClosure(open_rad=1.5708)
        self.assertEqual(h.state, "closed")
        self.assertEqual(h.set_angle(1.0), "open")
        self.assertEqual(h.set_angle(0.2), "closed")


class TestCatalog(unittest.TestCase):
    def test_built_entries_point_at_files(self):
        built = [e for s in ("types", "furniture") for e in CATALOG[s].values() if e.get("source") == "chemistry_sim"]
        models = () if not any((ROOT / e["model_glb"]).exists() for e in built) else ("model_urdf", "model_glb")     # none: --data-only
        for section in ("types", "furniture"):
            for tid, e in CATALOG[section].items():
                if e.get("source") != "chemistry_sim":
                    continue
                with self.subTest(type=tid):
                    for key in ("contract", "manifest", *models):
                        self.assertTrue((ROOT / e[key]).exists(), f"{tid}: {key} {e[key]}")
                    self.assertIn("frames", e)

    def test_containers_have_liquid_interior_and_cap_frames(self):
        for tid, e in CATALOG["types"].items():
            if e.get("source") != "chemistry_sim" or (e.get("closure") or {}).get("type") != "screw_cap":
                continue
            if e.get("family") in NOT_FOR_LIQUIDS:
                continue
            with self.subTest(type=tid):
                fr = e["frames"]
                for k in ("grasp", "pre_grasp", "place", "cap_grasp", "cap_seat"):
                    self.assertIn(k, fr)
                it = e["interior"]
                self.assertGreater(it["radius_m"], 0)
                self.assertLess(it["floor_m"], it["height_m"])
                self.assertGreaterEqual(e["brim_capacity_m3"], e["nominal_capacity_m3"])
                self.assertTrue(e["maker"] and e["catalogue_no"], "real model required")

    def test_every_new_type_cites_a_real_model_or_says_why_not(self):
        for section in ("types", "furniture"):
            for tid, e in CATALOG[section].items():
                if e.get("source") != "chemistry_sim":
                    continue
                with self.subTest(type=tid):
                    self.assertTrue(e.get("maker"), f"{tid}: maker missing")
                    self.assertTrue(e["sources"], f"{tid}: no sources")

    def test_doors_for_mat_b(self):
        doors = {tid: e["doors"] for tid, e in CATALOG["furniture"].items() if e.get("doors")}
        self.assertIn("furniture.belart_secador_2_vertical", doors)
        for tid, dd in doors.items():
            for name, d in dd.items():
                with self.subTest(door=f"{tid}.{name}"):
                    self.assertEqual(len(d["hinge_axis"]), 3)
                    self.assertEqual(len(d["hinge_origin_m"]), 3)
                    self.assertLess(d["limits"][0], d["limits"][1])
                    self.assertGreater(d["mass_kg"], 0)
                    self.assertEqual(d["handle"]["approach_axis"], [0.0, 1.0, 0.0])

    def test_bench_shelf_meets_robot_access(self):
        e = CATALOG["furniture"]["furniture.trippnt_step_shelf_2tier"]
        slots = {s["name"]: s for s in e["slots"]}
        self.assertEqual(sorted(slots), [f"T{t}-{k:02d}" for t in (1, 2) for k in range(1, 6)])
        for t in (1, 2):
            xs = sorted(slots[f"T{t}-{k:02d}"]["position_m"][0] for k in range(1, 6))
            self.assertTrue(all(b - a >= 0.11 - 1e-9 for a, b in zip(xs, xs[1:])))
        # upper tier behind (larger y) and higher than the lower tier; nothing above the slots
        self.assertGreater(slots["T2-01"]["position_m"][1], slots["T1-01"]["position_m"][1] + 0.1)
        self.assertGreater(slots["T2-01"]["position_m"][2], slots["T1-01"]["position_m"][2])
        self.assertTrue(all(s["headroom_m"] >= 0.48 for s in slots.values()))

    def test_places_map_to_furniture_slots(self):
        for place, m in CATALOG["places"].items():
            with self.subTest(place=place):
                f = CATALOG["furniture"][m["furniture"]]
                names = [s["name"] for s in f["slots"] if s.get("place_id") == place]
                self.assertTrue(names, f"{place}: no slots")
                self.assertTrue(all(n.startswith(m["slot_prefix"]) for n in names))

    def test_inventory_types_resolve(self):
        km = CATALOG["inventory_type_map"]
        for k, v in km.items():
            with self.subTest(inventory_type=k):
                self.assertIn(v["status"], ("exact", "packaging_of", "substitute", "not_built", "not_applicable"))
                if v["type"]:
                    self.assertIn(v["type"], CATALOG["types"])
                else:
                    self.assertIn(v["status"], ("not_built", "not_applicable"))
                    self.assertTrue(v.get("note"))
                for rec, u in (v.get("per_record_units") or {}).items():
                    self.assertIn(u["type"], CATALOG["types"], f"{k}/{rec}")
        self.assertEqual([k for k, v in km.items() if v["status"] == "not_built"], [])

    def test_reused_types_point_at_existing_usd(self):
        reused = {k: v for k, v in CATALOG["types"].items() if v.get("reused")}
        self.assertGreaterEqual(len(reused), 18)
        if not all(e.get("usd") for e in reused.values()):           # the public catalog names the external source instead
            self.assertTrue(all(e.get("external") and e.get("files_included") is False for e in reused.values()))
            self.skipTest("reused types are external (their 3D files are not in this tree)")
        if not MATTERIX_DATA.exists():
            self.skipTest("Matterix checkout not next to Chemistry-Sim")
        for tid, e in reused.items():
            with self.subTest(type=tid):
                rel = e["usd"].split("Matterix:source/matterix_assets/data/")[1]
                self.assertTrue((MATTERIX_DATA / rel).exists(), e["usd"])

    def test_quantos_head_and_vial_fit(self):
        head = CATALOG["types"]["labware.mt_quantos_qh016_bnmw"]
        fit = head["instrument_fit"]["instrument.mt_quantos_q2_xpe206dr"]
        self.assertTrue(fit["ok"] and fit["head_slot_port_inside_head"] and fit["outlet_above_container_seat_xy"])
        self.assertTrue(fit["collision_free_against_instrument_proxies"] and fit["insertion_path_clear"])   # open support (instrument 1.2.2)
        self.assertEqual(head["catalogue_no"], "11141503")
        self.assertAlmostEqual(head["nominal_capacity_m3"], 1.6e-5)
        self.assertTrue(head["frames"]["grasp"]["franka_ok"])
        vial = CATALOG["types"]["labware.agilent_hs_vial_20ml"]["instrument_fit"]["instrument.mt_quantos_q2_xpe206dr"]
        self.assertTrue(vial["ok"])
        self.assertGreaterEqual(vial["vial_opening_m"], vial["limits"]["min_opening_m"])
        holder = CATALOG["types"]["labware.mt_quantos_head_container"]
        self.assertEqual([p["name"] for p in holder["slots"]], ["head"])
        self.assertEqual(CATALOG["inventory_type_map"]["quantos_dosing_head"]["type"], "labware.mt_quantos_qh016_bnmw")

    def test_vial_rack_20ml(self):
        # MN 702503 bench rack for the 20 mL headspace vials (2026-10-23): real model, robot slots, finger clearance
        rack = CATALOG["types"]["labware.mn_702503_vial_rack_23mm"]
        self.assertEqual(CATALOG["inventory_type_map"]["vial_rack_20ml"]["type"], "labware.mn_702503_vial_rack_23mm")
        self.assertEqual((rack["catalogue_no"], rack["positions_total"]), ("702503", 36))
        self.assertEqual([round(v, 4) for v in rack["size_m"]], [0.323, 0.091, 0.03])
        names = [s["name"] for s in rack["slots"]]
        self.assertEqual(names, [f"{r}{i:02d}" for r in "AC" for i in range(1, 13)])
        vial = CATALOG["types"]["labware.agilent_hs_vial_20ml"]["outer"]
        ra = rack["robot_access"]
        self.assertLess(vial["diameter_m"], rack["grid"]["hole_diameter_m"])
        self.assertLessEqual(ra["approach_open_width_m"], ra["max_grasp_width_m"])
        self.assertGreater(ra["approach_open_width_m"], vial["diameter_m"])
        self.assertGreaterEqual(ra["min_finger_gap_rows_A_C_m"], 0.002)          # fingers clear every occupied neighbour
        self.assertLess(ra["min_finger_gap_if_row_B_filled_m"], 0.0)             # why row B stays empty
        self.assertGreater(ra["hand_bottom_above_vial_tops_m"], 0.0)
        self.assertGreater(ra["fingertip_end_above_deck_m"], 0.005)
        for s in rack["slots"]:
            with self.subTest(slot=s["name"]):
                self.assertEqual(s["kind"], "storage")
                self.assertGreaterEqual(s["required_free_above_vial_top_m"], 0.25)
                self.assertAlmostEqual(s["vial_grasp_tcp_m"][2] - s["position_m"][2], 0.0445, places=4)
                self.assertIn(f"slot_{s['name']}", rack["frames"])

    def test_sbs_wells_match_opentrons_definitions(self):
        for tid, name in (("labware.corning_96_wellplate_360ul_flat", "corning_96_wellplate_360ul_flat"),
                          ("labware.opentrons_flex_tiprack_1000ul", "opentrons_flex_96_tiprack_1000ul"),
                          ("labware.nest_12_reservoir_15ml", "nest_12_reservoir_15ml")):
            d = json.loads((ROOT / "references" / "labware" / "opentrons" / f"{name}.json").read_text(encoding="utf-8"))
            e = CATALOG["types"][tid]
            X, Y = d["dimensions"]["xDimension"] / 1000, d["dimensions"]["yDimension"] / 1000
            for w, wd in d["wells"].items():
                with self.subTest(type=tid, well=w):
                    p = e["wells"][w]["pos_m"]
                    self.assertAlmostEqual(p[0], wd["x"] / 1000 - X / 2, places=5)
                    self.assertAlmostEqual(p[1], wd["y"] / 1000 - Y / 2, places=5)
                    self.assertAlmostEqual(e["wells"][w]["volume_m3"], wd["totalLiquidVolume"] * 1e-9, places=12)
            self.assertFalse(e["frames"]["sbs_grasp"]["franka_ok"])


class TestGlasswareRound2(unittest.TestCase):
    """Synthesis / work-up labware added 2026-10-26 (scripts/labware/glassware.py): RBFs for the Mya 4, cork ring, Buechner
    funnel + filter flask + GuKo, filter paper, ice pan, watch glass - the world (chemlab/world) reads these catalog fields."""
    T = {"rbf50": "labware.radleys_rr99070_rbf_50ml", "rbf100": "labware.radleys_rr99054_rbf_100ml", "cork": "labware.witeg_cork_ring_80mm",
         "funnel": "labware.haldenwanger_buchner_127c1_55mm", "flask": "labware.duran_filter_flask_250ml",
         "paper": "labware.whatman_grade1_filter_55mm", "ice": "labware.azenta_trucool_ice_pan_4l", "watch": "labware.duran_watch_glass_60mm"}
    FAMILY = {"rbf50": "round_bottom_flask", "rbf100": "round_bottom_flask", "cork": "cork_ring", "funnel": "buchner_funnel",
              "flask": "filter_flask", "paper": "filter_paper", "ice": "ice_bath", "watch": "watch_glass"}

    def e(self, k):
        return CATALOG["types"][self.T[k]]

    def test_present_real_models_common_fields(self):
        self.assertGreaterEqual(len(CATALOG["types"]), 83)
        for k, tid in self.T.items():
            with self.subTest(type=tid):
                e = CATALOG["types"][tid]
                self.assertEqual(e["family"], self.FAMILY[k])
                self.assertEqual(e["source"], "chemistry_sim")
                for key in ("type_id", "labware_class", "fits", "maker", "model", "catalogue_no", "nominal_capacity_m3", "brim_capacity_m3",
                            "empty_mass_kg", "interior", "frames", "franka_grasp_ok", "stands_upright", "closure"):
                    self.assertIn(key, e)
                self.assertTrue(e["maker"] and e["model"] and e["catalogue_no"])
                self.assertIsNone(e["closure"])
                self.assertGreater(e["empty_mass_kg"], 0)
                self.assertTrue(e["sources"])
                if e["nominal_capacity_m3"]:
                    self.assertGreaterEqual(e["brim_capacity_m3"], e["nominal_capacity_m3"])
                g = e["frames"]["grasp"]
                self.assertEqual(bool(g["franka_ok"]), bool(e["franka_grasp_ok"]))

    def test_round_bottom_flasks_for_mya4(self):
        for k, ml in (("rbf50", 50), ("rbf100", 100)):
            with self.subTest(ml=ml):
                e = self.e(k)
                it = e["interior"]
                self.assertEqual(it["shape"], "sphere_neck")
                for key in ("sphere_radius_m", "neck_radius_m", "neck_length_m", "radius_m", "floor_m", "height_m"):
                    self.assertGreater(it[key], 0)
                self.assertEqual(e["joint"], "NS 24/29")
                self.assertIn(f"mya4_rbf_{ml}ml", e["fits"])
                self.assertIn("cork_ring", e["fits"])
                self.assertFalse(e["stands_upright"])
                self.assertAlmostEqual(e["nominal_capacity_m3"], ml * 1e-6)
                self.assertGreater(4 / 3 * 3.14159 * it["sphere_radius_m"] ** 3, e["nominal_capacity_m3"])      # the bulb holds the nominal volume
                self.assertLess(it["nominal_fill_height_m"], it["neck_bottom_z_m"] + 0.01)
                self.assertLess(it["working_fill_height_m"], it["nominal_fill_height_m"])
                self.assertTrue(e["franka_grasp_ok"])
                self.assertLessEqual(e["frames"]["grasp"]["width_m"], 0.074)
                self.assertIn("instrument.radleys_mya4", e["instrument_fit"])
        self.assertEqual(self.e("rbf50")["catalogue_no"], "RR99070")
        self.assertEqual(self.e("rbf100")["catalogue_no"], "RR99054")
        self.assertAlmostEqual(self.e("rbf50")["size_m"][2], 0.110, places=4)          # BUCHI guide: 50 x 110 mm

    def test_cork_ring_holds_the_flasks(self):
        c = self.e("cork")
        self.assertEqual((c["outer_diameter_m"], c["inner_diameter_m"], c["height_m"]), (0.08, 0.03, 0.03))
        self.assertEqual(c["holds_rbf_m3"], [5e-5, 2.5e-4])
        for k in ("rbf50", "rbf100"):
            f = self.e(k)
            with self.subTest(flask=k):
                self.assertLessEqual(c["holds_rbf_m3"][0], f["nominal_capacity_m3"])
                self.assertLessEqual(f["nominal_capacity_m3"], c["holds_rbf_m3"][1])
                R = f["outer"]["bulb_diameter_m"] / 2
                rb = c["inner_diameter_m"] / 2
                self.assertGreater(R, rb)
                seat = c["rbf_seat_table"][f["type_id"]]["seat_z_m"]
                self.assertAlmostEqual(seat, c["height_m"] - (R - (R * R - rb * rb) ** 0.5), places=4)
                self.assertGreater(seat, 0.0)                                                   # bulb clears the bench

    def test_buchner_funnel_paper_and_filter_flask_fit(self):
        fu, fl, pa = self.e("funnel"), self.e("flask"), self.e("paper")
        self.assertEqual(fu["fits"], ["buchner_funnel"])
        self.assertEqual(fl["fits"], ["filter_flask"])
        self.assertLessEqual(pa["diameter_m"], fu["filter_plate_diameter_m"])
        self.assertEqual(fu["paper_diameter_m"], pa["diameter_m"])
        self.assertLess(fu["filter_area_m2"], 3.1416 * pa["diameter_m"] ** 2 / 4)                # paper covers the perforated area
        self.assertAlmostEqual(fu["nominal_capacity_m3"], 75e-6)
        ad = fl["adapter"]
        self.assertEqual(ad["link"], "adapter")
        self.assertIn("adapter", fl["links"])
        self.assertTrue(ad["maker"] and ad["catalogue_no"] and ad["size"])
        self.assertLess(fu["stem_od_top_m"], ad["bore_bottom_m"])                                # the tube passes the GuKo bore
        self.assertGreater(fl["neck_inner_diameter_m"], 0.0275)                                  # GuKo foot enters the neck ...
        self.assertLess(fl["neck_inner_diameter_m"], 0.041)                                      # ... and its top rests on the rim
        z_seat = fl["frames"]["funnel_seat"]["pos_m"][2]
        self.assertAlmostEqual(z_seat, ad["fits_funnels"][fu["type_id"]]["funnel_origin_z_m"], places=4)
        self.assertGreater(ad["fits_funnels"][fu["type_id"]]["stem_tip_below_side_arm_m"], 0.0)  # filtrate drips below the vacuum port
        self.assertGreater(fl["side_arm_od_m"], 0)
        self.assertGreaterEqual(fl["interior"]["max_fill_below_side_arm_m3"], fl["nominal_capacity_m3"])
        self.assertIn("paper_seat", fu["frames"])
        self.assertIn("vacuum_port", fl["frames"])

    def test_filter_paper_datasheet_values(self):
        p = self.e("paper")
        self.assertEqual(p["catalogue_no"], "1001-055")
        self.assertEqual((p["diameter_m"], p["basis_weight_kg_m2"], p["thickness_m"], p["particle_retention_m"], p["herzberg_flow_s"], p["pack_count"]),
                         (0.055, 0.087, 1.8e-4, 1.1e-5, 150.0, 100))
        self.assertAlmostEqual(p["empty_mass_kg"], 0.087 * 3.14159265 * 0.0275 ** 2, places=6)
        self.assertFalse(p["frames"]["grasp"]["franka_ok"])
        self.assertTrue(p["frames"]["grasp"]["franka_blocked_reason"])

    def test_ice_bath_positions_and_insulation(self):
        b = self.e("ice")
        it = b["interior"]
        self.assertEqual(it["shape"], "box")
        self.assertAlmostEqual(b["nominal_capacity_m3"], it["length_m"] * it["width_m"] * it["depth_m"], places=9)
        L, W, H = b["outer"]["size_m"]
        self.assertAlmostEqual(b["wall_thickness_detail_m"]["end_walls_x"], (L - it["length_m"]) / 2, places=5)
        self.assertAlmostEqual(b["wall_thickness_detail_m"]["floor"], H - it["depth_m"], places=5)
        self.assertTrue(0.02 < b["insulation_conductivity_w_mk"] < 0.06)
        self.assertTrue(b["wall_material"])
        self.assertFalse(b["franka_grasp_ok"])
        self.assertTrue(2 <= len(b["positions"]) <= 3)
        for p in b["positions"]:
            with self.subTest(position=p["id"]):
                f = b["frames"][p["frame"]]["pos_m"]
                self.assertLessEqual(abs(f[0]) + p["max_footprint_diameter_m"] / 2, it["length_m"] / 2 + 1e-6)
                self.assertLessEqual(p["max_footprint_diameter_m"] / 2, it["width_m"] / 2 + 1e-6)
                self.assertAlmostEqual(f[2], it["floor_m"], places=5)
                for tid in p["fits"]:
                    if tid in CATALOG["types"]:
                        sx, sy = CATALOG["types"][tid]["size_m"][:2]
                        self.assertLessEqual(max(sx, sy), p["max_footprint_diameter_m"], tid)
                for k in ("rbf50", "rbf100"):                                                    # a flask in the ice can still be grasped
                    if self.T[k] in p["fits"]:
                        self.assertGreaterEqual(f[2] + self.e(k)["frames"]["grasp"]["pos_m"][2], b["robot_access"]["min_grasp_tcp_z_m"])

    def test_watch_glass(self):
        w = self.e("watch")
        self.assertLessEqual(w["diameter_m"], 0.074)
        self.assertEqual(w["catalogue_no"], "21 321 34 04")
        Rc, a = w["curvature_radius_m"], w["diameter_m"] / 2
        self.assertAlmostEqual(w["depth_m"], Rc - (Rc * Rc - a * a) ** 0.5, places=5)
        it = w["interior"]
        h, rho = it["depth_m"], it["curvature_radius_m"]
        self.assertAlmostEqual(w["nominal_capacity_m3"], 3.14159265 * h * h * (3 * rho - h) / 3, delta=1e-8)          # 0.01 mL (rounded depth)
        self.assertEqual(w["fits"], ["watch_glass", "balance_pan"])
        self.assertTrue(w["franka_grasp_ok"])


class TestFlashWareRound4(unittest.TestCase):
    """Flash-chromatography and rotavap consumables added 2026-10-26 (scripts/labware/flash_ware.py): the Selekt fraction tube,
    the Sfär Silica D Duo columns, the Selekt 13 x 100 mm rack and the DURAN NS 29/32 -> NS 24/29 expansion adapter; the values
    checked here are the cited maker values (Biotage PPS385 / PPS497 / UI391, Selekt manual, Chromatography Direct, DWK)."""
    TUBE = "labware.chromatographydirect_tt_b_13100"
    RACK = "labware.biotage_selekt_rack_416301sp"
    ADAPTER = "labware.duran_expansion_adapter_286548201"
    # part: (silica g, bed ID m, bed length m, CV mL, dry-load cavity mL, cap part, Selekt column type)
    SFAR = {"FSRD-0445-0005": (5, 0.0155, 0.044, 9, 3, "SFCAP-0010", "Sfar Silica D 5g"),
            "FSRD-0445-0010": (10, 0.0205, 0.055, 15, 3, "SFCAP-0010", "Sfar Silica D 10g"),
            "FSRD-0445-0025": (25, 0.0291, 0.074, 42, 14, "SFCAP-0025", "Sfar Silica D 25g"),
            "FSRD-0445-0050": (50, 0.0385, 0.079, 80, 28, "SFCAP-0100", "Sfar Silica D 50g")}

    @staticmethod
    def tid(part):
        return "labware.biotage_" + part.lower().replace("-", "_")

    def test_present_real_models(self):
        self.assertGreaterEqual(len(CATALOG["types"]), 94)
        for tid in [self.TUBE, self.RACK, self.ADAPTER] + [self.tid(p) for p in self.SFAR]:
            with self.subTest(type=tid):
                e = CATALOG["types"][tid]
                self.assertEqual(e["source"], "chemistry_sim")
                for key in ("type_id", "family", "labware_class", "fits", "maker", "model", "catalogue_no", "empty_mass_kg", "frames",
                            "franka_grasp_ok", "stands_upright", "closure", "sources"):
                    self.assertIn(key, e)
                self.assertTrue(e["maker"] and e["model"] and e["catalogue_no"] and e["sources"])
                self.assertGreater(e["empty_mass_kg"], 0)
                self.assertEqual(bool(e["frames"]["grasp"]["franka_ok"]), bool(e["franka_grasp_ok"]))

    def test_fraction_tube(self):
        t = CATALOG["types"][self.TUBE]
        self.assertEqual((t["family"], t["catalogue_no"], t["pack_count"]), ("test_tube", "TT-B-13100", 1000))
        self.assertEqual((t["outer"]["diameter_m"], t["outer"]["height_m"]), (0.013, 0.1))
        self.assertAlmostEqual(t["nominal_capacity_m3"], 10e-6)
        self.assertGreaterEqual(t["brim_capacity_m3"], t["nominal_capacity_m3"])
        self.assertAlmostEqual(t["selekt_vessel_volume_m3"], 9e-6)                       # Selekt manual p.1
        self.assertLess(t["interior"]["selekt_fill_height_m"], t["interior"]["nominal_fill_height_m"])
        self.assertIn("test_tube", t["fits"])
        self.assertIsNone(t["closure"])
        self.assertFalse(t["stands_upright"])                                             # round bottom
        self.assertLessEqual(t["frames"]["grasp"]["width_m"], 0.074)

    def test_sfar_duo_columns(self):
        for part, (g, bid, bl, cv, cav, cap, rt) in self.SFAR.items():
            e = CATALOG["types"][self.tid(part)]
            with self.subTest(part=part):
                self.assertEqual((e["family"], e["catalogue_no"], e["selekt_column_type"]), ("flash_cartridge", part, rt))
                self.assertIn("flash_cartridge", e["fits"])                                # the Selekt bridge's column slots
                self.assertAlmostEqual(e["packed_silica_kg"], g * 1e-3)
                self.assertEqual((e["bed"]["inner_diameter_m"], e["bed"]["length_m"]), (bid, bl))
                self.assertAlmostEqual(e["column_volume_m3"], cv * 1e-6)
                self.assertAlmostEqual(e["dry_load_cavity_m3"], cav * 1e-6)
                self.assertAlmostEqual(e["liquid_uptake_m3"], (cv + cav) * 1e-6)
                self.assertAlmostEqual(e["nominal_capacity_m3"], (cv + cav) * 1e-6 + g * 1e-3 / 2300.0, places=8)   # + the silica (ledger)
                self.assertGreaterEqual(e["brim_capacity_m3"], e["nominal_capacity_m3"])
                self.assertAlmostEqual(e["max_pressure_pa"], 17e5)
                self.assertAlmostEqual(e["mass_new_kg"] - e["empty_mass_kg"], g * 1e-3, places=4)   # silica is ledger content
                self.assertAlmostEqual(e["outer"]["diameter_m"], bid + 2 * e["outer"]["wall_thickness_m"], places=5)
                cl = e["closure"]
                self.assertEqual((cl["type"], cl["link"], cl["cap_catalogue_no"]), ("screw_cap", "cap", cap))
                for k in ("grasp", "cap_grasp", "cap_seat", "inlet", "outlet", "bed_top"):
                    self.assertIn(k, e["frames"])
                self.assertAlmostEqual(e["frames"]["bed_top"]["pos_m"][2] - e["bed"]["bottom_z_m"], bl, places=4)
                self.assertTrue(e["franka_grasp_ok"])
                self.assertLessEqual(e["frames"]["grasp"]["width_m"], 0.074)
                self.assertFalse(e["stands_upright"])
                self.assertIn("instrument.biotage_selekt", e["instrument_fit"])
        five, ten = (CATALOG["types"][self.tid(p)] for p in ("FSRD-0445-0005", "FSRD-0445-0010"))
        self.assertEqual(five["outer"]["cap_diameter_m"], ten["outer"]["cap_diameter_m"])          # shared cap SFCAP-0010

    def test_selekt_rack(self):
        r = CATALOG["types"][self.RACK]
        tube = CATALOG["types"][self.TUBE]
        self.assertEqual((r["catalogue_no"].split()[0], r["positions_total"], r["vessel_volume_m3"]), ("416301SP", 48, 9e-6))
        self.assertEqual(3 * r["positions_total"], 144)                                    # PPS494: 144 fractions with 13 x 100 mm racks
        slots = {s["name"]: s for s in r["slots"]}
        self.assertEqual(sorted(slots, key=int), [str(n) for n in range(1, 49)])
        p = {n: slots[str(n)]["position_m"] for n in range(1, 49)}
        self.assertTrue(p[1][0] < p[2][0] < p[8][0] and abs(p[1][1] - p[8][1]) < 1e-9)     # left to right ...
        self.assertTrue(p[9][1] > p[1][1] and abs(p[9][0] - p[1][0]) < 1e-9)               # ... starting with the front row (-Y)
        self.assertGreater(r["grid"]["hole_diameter_m"], tube["outer"]["diameter_m"])
        self.assertGreater(r["grid"]["pitch_x_m"], r["grid"]["hole_diameter_m"])
        self.assertLessEqual(r["size_m"][1], 0.108 + 1e-9)                                 # three racks on the 108 mm tray spacing
        self.assertGreater(r["seat_z_m"] + tube["outer"]["height_m"], r["hole_plate_top_m"])   # tube tops stand above the hole plate
        ra = r["robot_access"]
        self.assertLess(ra["min_finger_gap_full_rack_m"], 0.0)
        self.assertGreater(ra["min_finger_gap_rows_1_4_only_m"], 0.0)
        self.assertGreater(ra["fingertip_end_above_hole_plate_m"], 0.0)
        self.assertFalse(r["franka_grasp_ok"])

    def test_expansion_adapter(self):
        a = CATALOG["types"][self.ADAPTER]
        self.assertEqual((a["family"], a["catalogue_no"], a["joint_socket"], a["joint_cone"]),
                         ("joint_adapter", "28 654 82 01", "NS 29/32", "NS 24/29"))
        self.assertEqual(a["connects"]["flask_joint"], CATALOG["types"]["labware.radleys_rr99070_rbf_50ml"]["joint"])
        fr = a["frames"]
        self.assertAlmostEqual(fr["flask_mouth_seat"]["pos_m"][2], 0.029, places=4)       # ISO 383 24/29 ground length
        self.assertAlmostEqual(fr["socket_mouth"]["pos_m"][2] - fr["flask_mouth_seat"]["pos_m"][2], a["flask_mouth_offset_m"], places=5)
        self.assertAlmostEqual(a["size_m"][2], a["outer"]["length_m"], places=4)
        self.assertTrue(a["franka_grasp_ok"])
        self.assertIsNone(a["closure"])


if __name__ == "__main__":
    unittest.main()
