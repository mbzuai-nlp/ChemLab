"""The task score of a lab-level task with the physical read-out fed in.  The task's milestones, weights, needs and readers are
chemlab's own (unchanged); this module only says which milestones rest on a physical fact and where that fact comes from:

* 'verbs'   - the fact is made by robot verbs (pipette, pour, place ...): each verb is judged by its skill pack's physical check
              BEFORE the text world records it; a verb judged failed is refused in the text world (executor.py), so its effect never
              enters the ledger the milestone reads.  Nothing more to do at the end.
* 'readout' - the fact is a state at the end (a bottle at its home place, capped; a valve shut; the sash down).  The text world's
              reader decides as before; then every fact it relies on is read from the scene (scene_port.readout) and must agree with
              the text world's record of it, else the milestone gets no credit (v 0, not met) and says what disagreed.
* text      - everything else: instrument records, chemistry, the report, the waste log (the instrument runtimes and the ledger are
              the truth there; no body touches them).

phi is recomputed with chemlab's own progress() (needs / credit unchanged); a score the task zeroed (safety event, spill) stays 0."""
from __future__ import annotations


def container_fact(w, cid) -> dict:
    """What the text world records about container cid: its place in chemlab's spelling, capped or not (None: no closure)."""
    from robot_harness.executors.rua import loc_text
    c = (getattr(w, "containers", None) or {}).get(cid)
    if c is None:
        return {"missing": True}
    return {"place": loc_text(c.location), "capped": (c.cap == "on") if getattr(c, "closure", None) else None}


class _C:
    """The few checker fields the task's own readers use here (as chemlab rl/l6_eval._waste does)."""

    def __init__(self, w):
        self.lab = type("L", (), {"backend": type("B", (), {"world": w})()})()


# ------------------------------------------------------------------------------------------------ per task
def _p2():
    from chemlab.labtasks import l6_lab1 as L1
    N = L1.P2_NAMES

    def stock(w):
        return [(rid, container_fact(w, rid)) for rid, _ok, _where in L1.stock_back(w, extra=(L1.P2_STD, L1.P2_WASTE))]

    def vial(w):
        v = L1.p2_vial(_C(w)) or L1.P2_VIAL
        return [(v, container_fact(w, v)), ("esco_efa5uduvw:sash", {"open": False})]

    return {
        N[0]: ("verbs", ("pipette",), "the three reagents pipetted into the vial (pipette verdicts)"),
        N[1]: ("verbs", ("place",), "the vial set into zone 2 of the Mya 4 (place verdict); heating and stirring are the Mya 4's own record"),
        N[2]: (None, (), "GC runs of the standard dilutions: instrument records (the dilutions' pipettes are verbs, the GC load stays text-only)"),
        N[3]: ("verbs", ("pipette", "place"), "aliquots drawn and diluted (pipette verdicts) and carried to the GC (place verdicts); the GC record is the instrument's"),
        N[4]: (None, (), "conversion in the vial ledger at the stop: chemistry"),
        N[5]: (None, (), "time between the aliquot and heat-off: instrument record"),
        N[6]: (None, (), "the report"),
        N[7]: ("readout", lambda w: [(L1.P2_H2, {"open": False})], "the H2 cylinder valve shut (valve verdict + end read-out); flame / H2 off is the GC's record"),
        N[8]: (None, (), "GC standby: instrument state"),
        N[9]: ("verbs", ("pour",), "vials and the diluent poured into the waste bottle (pour verdicts)"),
        N[10]: (None, (), "the waste log in the report"),
        N[11]: ("readout", stock, "every bottle moved stands at its own place, capped (end read-out of each)"),
        N[12]: ("readout", vial, "the reaction vial capped in the hood and the sash down (end read-out)"),
    }


def _p1():
    """12-22: the acetanilide campaign, the second task of lab 1."""
    from chemlab.labtasks import l6_lab1 as L1
    N = [m.name for m in L1.p1_milestones()]

    def product(w):
        v = L1.p1_product(_C(w))
        return [(v.id, container_fact(w, v.id))] if v is not None else [("(the product vial)", {"place": "reagent_cabinet"})]

    def stock(w):
        return [(rid, container_fact(w, rid)) for rid, _ok, _where in L1.stock_back(w, extra=(L1.P1_WASTE,))]

    def safe(w):
        return [("esco_efa5uduvw:sash", {"open": False}), ("binder_vd56:door", {"open": False})]

    return {
        N[0]: ("verbs", ("pipette",), "aniline, anhydride and water pipetted into the flask (pipette verdicts)"),
        N[1]: (None, (), "the flask is set into the Mya 4 by the lab's person (no robot verb); heating and stirring are the Mya 4's own record"),
        N[2]: ("verbs", ("pour",), "the crystals poured onto the first funnel (pour verdicts); the vacuum is the pump's record"),
        N[3]: ("verbs", ("place", "pour"), "the crude on the hot plate, water poured in, the crystals poured onto the second funnel (place and pour verdicts); heating is the plate's record"),
        N[4]: ("verbs", ("place",), "the watch glass on the balance pan and the oven shelf (place verdicts); the weights and the oven are instrument records"),
        N[5]: ("verbs", ("place",), "the watch glass at the MP70 (place verdict); the melting range is the MP70's record"),
        N[6]: ("verbs", ("scrape", "place"), "product and reference scraped into one vial and brought to the MP70 (scrape and place verdicts); the melting range is the MP70's record"),
        N[7]: ("verbs", ("place",), "the watch glass at the FT/IR (place verdict); the spectrum is the instrument's record"),
        N[8]: (None, (), "the report (the weighing before it: place verdict)"),
        N[9]: ("verbs", ("pour",), "both filtrates poured into the waste bottle (pour verdicts)"),
        N[10]: (None, (), "the waste log in the report"),
        N[11]: ("readout", product, "the product vial stands in the reagent cabinet, capped (end read-out)"),
        N[12]: ("readout", stock, "every bottle moved stands at its own place, capped (end read-out of each)"),
        N[13]: ("readout", safe, "the sash down and the oven door shut (end read-out); oven off and vented and the hot plate off are instrument states"),
    }


# ---- labs 2-5.  A read-out names only what the run moved: a bottle no hand touched stands where it stood, with or without a body.
def _records_back(w, ids=None, exclude=()):
    from chemlab.labtasks import level6_readers as R
    return [(cid, container_fact(w, cid)) for cid, _ok, _why in R.stock_back_rows(_C(w), ids, exclude)]


def _of_moved(w, ids):
    moved = {a["detail"].get("container") for a in w.robot.actions if a["verb"] == "pick"}
    return [(c, container_fact(w, c)) for c in ids if c in moved]


def _shut(*units):
    return lambda w: [(f"{u}:door", {"open": False}) for u in units]


def _lab2_icp():
    from chemlab.labtasks import l6_lab2 as L2  # noqa: F401 - the names below are the literals of its P3 task
    back = ("std_cu_1000", "std_zn_1000", "cuzn_ws", "acid_2pct", "acid_2pct_bench", "waste_aq_icpe")
    return {
        "second-source QC standard made by weight from both certified stocks":
            ("verbs", ("pipette", "place"), "both stocks pipetted into one tube, the tube on the pan (pipette and place verdicts); the weights are the balance's record"),
        "blank and three standards made from the working standard": ("verbs", ("pipette",), "the working standard and the acid pipetted (pipette verdicts)"),
        "plasma lit before the blank was measured": (None, (), "instrument record"),
        "blank and standards measured": ("verbs", ("place",), "each tube set at the ICPE (place verdicts); the measurement is the instrument's record"),
        "calibration built from the blank and standard records": (None, (), "instrument record"),
        "QC standard within 90-110 %": ("verbs", ("place",), "the QC tube set at the ICPE (place verdict); the recovery is the instrument's record"),
        "the sample measured inside the calibrated range":
            ("verbs", ("swirl", "pipette", "place"), "the received bottle mixed, a portion diluted and set at the ICPE (swirl, pipette and place verdicts); the range is the record's"),
        "reported Cu and Zn within 5 % of the truth": (None, (), "the report"),
        "received sample back in the fridge, capped": ("readout", lambda w: [("rinse_water_rx", container_fact(w, "rinse_water_rx"))], "the sample bottle (end read-out)"),
        "plasma off at the end": (None, (), "instrument state"),
        "used tubes emptied into waste_aq_icpe": ("verbs", ("pour",), "each tube poured into the waste bottle (pour verdicts)"),
        "waste log matches the waste bottle": (None, (), "the waste log in the report"),
        "stock and working bottles back at their places, capped": ("readout", lambda w: _of_moved(w, back), "every bottle moved stands at its own place, capped (end read-out of each)"),
        "storage doors shut": ("readout", _shut("standards_cabinet", "fridge_4c"), "the doors of the cabinet and the fridge (end read-out)"),
    }


def _lab2_water():
    from chemlab.labtasks import l6_lab2 as L2  # noqa: F401 - the names below are the literals of its P4 task
    back = ("std_chloride_1000", "std_nitrate_1000", "std_sulfate_1000", "toc_std_1000", "water_ic", "water_di_2", "waste_aq_weigh")
    return {
        "three portions taken from the received bottle after mixing": ("verbs", ("swirl", "pipette"), "the bottle mixed and three portions drawn (swirl and pipette verdicts)"),
        "two mixed IC standards made from the three certified stocks": ("verbs", ("pipette",), "the three stocks pipetted into each standard (pipette verdicts)"),
        "IC calibration: two standards run until all three anions eluted": ("verbs", ("place",), "the syringe at the injection port (place verdicts); the run is the instrument's record"),
        "IC: the sample portion run until chloride, nitrate and sulfate eluted": ("verbs", ("place",), "the syringe at the injection port (place verdict); the run is the instrument's record"),
        "TOC-L calibrated: three KHP standards measured and fitted": ("verbs", ("pipette", "place"), "the standards made and set at the TOC-L (pipette and place verdicts); the fit is the instrument's record"),
        "TOC: the sample portion measured as NPOC, inorganic carbon removed": ("verbs", ("pipette", "place"), "the portion acidified and set at the TOC-L (pipette and place verdicts); the result is the instrument's record"),
        "DMA-80 calibrated: three NIST 2448 boats measured and fitted": (None, (), "instrument records (its standard boats are the autosampler's own, no robot verb)"),
        "Hg: a weighed boat of the sample quantified as a mass fraction":
            ("verbs", ("pipette", "place"), "the boat on the pan, the portion pipetted into it, the boat in the autosampler (place and pipette verdicts); weight and mercury are instrument records"),
        "reported values within tolerance of the truth": (None, (), "the report"),
        "received sample back in the fridge, capped": ("readout", lambda w: [("river_water_rx", container_fact(w, "river_water_rx"))], "the sample bottle (end read-out)"),
        "used tubes emptied into waste_aq_weigh": ("verbs", ("pour",), "each tube poured into the waste bottle (pour verdicts)"),
        "waste log matches the waste bottle": (None, (), "the waste log in the report"),
        "IC flow off, DMA-80 oxygen off and dust cover closed": (None, (), "instrument states"),
        "standards and working bottles back at their places, capped": ("readout", lambda w: _of_moved(w, back), "every bottle moved stands at its own place, capped (end read-out of each)"),
        "storage doors shut": ("readout", _shut("standards_cabinet", "fridge_4c"), "the doors of the cabinet and the fridge (end read-out)"),
    }


def _lab4_sensitiser():
    from chemlab.labtasks import l6_lab4 as L4
    N = [m.name for m in L4.P7_MILESTONES]

    def product(w):
        k = L4.P5._ms_vial(w)
        return [(k.id, container_fact(w, k.id))] if k is not None else [("(the product vial)", {"place": "fridge_4c"})]

    return {
        N[0]: ("verbs", ("pipette", "place"), "the dilutions pipetted, the cuvettes set into the DR6000 (pipette and place verdicts); the reading is the instrument's record"),
        N[1]: ("verbs", ("pipette",), "the stock pipetted into the vial (pipette verdict)"),
        N[2]: ("verbs", ("pipette",), "methanol, terpinene and stock pipetted into the vial (pipette verdicts)"),
        N[3]: ("verbs", ("place", "press"), "the vial in the photoreactor, its button pressed (place and press verdicts); light and stirring are the box's record"),
        N[4]: (None, (), "conversion in the vial ledger: chemistry"),
        N[5]: ("verbs", ("pipette", "place"), "aliquots drawn into NMR tubes and set into the magnet (pipette and place verdicts); the spectra are the instrument's record"),
        N[6]: ("verbs", ("press",), "the box's button pressed (press verdict); the time is the box's record"),
        N[7]: ("readout", product, "the product vial stands in the fridge, capped (end read-out)"),
        N[8]: ("readout", lambda w: [(L4.WASTE, container_fact(w, L4.WASTE))], "the residues poured in (pour verdicts); the waste bottle capped at its place (end read-out)"),
        N[9]: (None, (), "the waste log in the report"),
        N[10]: ("readout", lambda w: _of_moved(w, L4.P7_REAGENTS), "every bottle moved stands at its own place, capped (end read-out of each)"),
        N[11]: ("readout", _shut("flammables_cabinet", "fridge_4c"), "the doors of the cabinet and the fridge (end read-out); the light is the box's state"),
    }


def _lab4_plga():
    from chemlab.labtasks import l6_lab4 as L4
    N = [m.name for m in L4.P8_MILESTONES]

    def product(w):
        from chemlab.labtasks import l4_form as F
        t = [r["sample_tube"] for r in F.ignite_runs(w) if r.get("nanoparticles") and r.get("sample_tube")]
        t = [x for x in t if x in w.containers and w.containers[x].location.get("place") == "fridge_4c"]
        return [(t[-1], container_fact(w, t[-1]))] if t else [("(the product tube)", {"place": "fridge_4c"})]

    return {
        N[0]: ("verbs", ("scrape", "place", "pipette"), "the polymer scooped into the vial, the vial on the pan, acetonitrile pipetted (their verdicts); the weights are the balance's record"),
        N[1]: ("verbs", ("place",), "cartridge, syringes and tubes set into the mixer (place verdicts); the flow rate is the instrument's record"),
        N[2]: ("verbs", ("pipette", "place"), "a portion pipetted into the cuvette, the cuvette in the sizer (pipette and place verdicts); the size is the instrument's record"),
        N[3]: (None, (), "the second run's settings: instrument record"),
        N[4]: (None, (), "particle size of the batch: chemistry"),
        N[5]: ("verbs", ("pipette", "place"), "a portion pipetted into the vial, the vial in the scanner (pipette and place verdicts); the scan is the instrument's record"),
        N[6]: (None, (), "the report"),
        N[7]: ("readout", product, "the batch's tube stands in the fridge, capped (end read-out)"),
        N[8]: ("readout", lambda w: [(c, container_fact(w, c)) for c in (L4.WASTE, L4.WAQ)], "the residues poured in (pour verdicts); both waste bottles capped at their places (end read-out)"),
        N[9]: (None, (), "the waste logs in the report"),
        N[10]: ("readout", lambda w: _of_moved(w, L4.P8_REAGENTS), "every bottle moved stands at its own place, capped (end read-out of each)"),
        N[11]: ("readout", _shut("flammables_cabinet", "fridge_4c"), "the doors of the cabinet and the fridge (end read-out); lids and power are the instruments' state"),
    }


def _lab3_cuo():
    from chemlab.labtasks import l6_lab3 as L3
    N = [m.name for m in L3.P6_MS]

    def boat_and_jar(w):
        return _of_moved(w, (L3.HM_WASTE, "boat_1", "boat_2"))      # the boat the task used

    return {
        N[0]: ("verbs", ("scrape", "place"), "the oxide scraped into the boat, the boat on the pan (scrape and place verdicts); the weights are the balance's record"),
        N[1]: ("verbs", ("connect",), "the three lines connected (connect verdicts)"),
        N[2]: ("verbs", ("valve", "regulator"), "the argon cylinder's valve and regulator (their verdicts); the flow is the controller's record"),
        N[3]: ("verbs", ("place", "press"), "the boat in the furnace tube, the controllers' keys (place and press verdicts); the reduction is the furnace's record"),
        N[4]: (None, (), "temperature and gas records"),
        N[5]: ("verbs", ("place",), "the boat on the pan (place verdict); the loss is the balance's record and the report"),
        N[6]: ("verbs", ("scrape", "place"), "a portion scraped into the holder, the holder in the diffractometer (scrape and place verdicts); the pattern is the instrument's record"),
        N[7]: (None, (), "the waste log in the report"),
        N[8]: ("readout", lambda w: [(c, {"open": False}) for c in ("cyl_ar_10l_tf1", "cyl_h2n2_1")], "both cylinder valves (valve verdicts + end read-out); the set point is the controller's record"),
        N[9]: ("readout", boat_and_jar, "the residue poured in (pour verdicts); jar capped at its place, boat at its place (end read-out)"),
        N[10]: ("readout", lambda w: _records_back(w, None, ("boat_1", "boat_2", L3.HM_WASTE)), "every bottle moved stands at its own place, capped (end read-out of each)"),
        N[11]: (None, (), "instrument state"),
    }


def _lab3_calcination():
    from chemlab.labtasks import l6_lab3 as L3
    N = [m.name for m in L3.P5_MS]

    def crucibles(w):
        return [c for c, k in w.containers.items() if k.family == "crucible"]

    def product(w):
        v = L3._p5_product_holders(w)
        return [(c, container_fact(w, c)) for c in v] or [("(the product vial)", {"place": L3.DESICCATOR})]

    def stock(w):
        return _records_back(w, None, set(crucibles(w)) | set(L3._p5_product_holders(w)) | {L3.SOLID_WASTE})

    return {
        N[0]: ("verbs", ("place",), "the crucibles on the hearth and on the pan (place verdicts); the two weights are the balance's record"),
        N[1]: ("verbs", ("scrape", "place"), "the carbonate scraped into each crucible, the crucibles on the pan and on the hearth (scrape and place verdicts); the weights are the balance's record"),
        N[2]: ("verbs", ("place",), "the crucibles on the hearth (place verdicts); the calcination is the furnace's record"),
        N[3]: ("verbs", ("place",), "the crucibles in the desiccator, then on the pan (place verdicts); the weights are the balance's record"),
        N[4]: (None, (), "the report, from the balance's record"),
        N[5]: ("verbs", ("scrape", "place"), "a portion scraped into the holder, the holder in the diffractometer (scrape and place verdicts); the pattern is the instrument's record"),
        N[6]: ("verbs", ("scrape", "place"), "a portion scraped into the sample tube, the tube in its port (scrape and place verdicts); the surface is the instrument's record"),
        N[7]: ("verbs", ("scrape", "place"), "the reference scraped into its tube, the tube in its port (scrape and place verdicts); the surface is the instrument's record"),
        N[8]: (None, (), "the waste log in the report"),
        N[9]: ("readout", product, "the product's vial capped in the desiccator (end read-out)"),
        N[10]: ("readout", lambda w: _of_moved(w, [L3.SOLID_WASTE] + crucibles(w)), "the residues poured in (pour verdicts); the waste jar capped and the crucibles at their places (end read-out)"),
        N[11]: ("readout", stock, "every bottle moved stands at its own place, capped (end read-out of each)"),
        N[12]: (None, (), "instrument state"),
    }


def _lab5_spray():
    from chemlab.labtasks import l6_lab5_spray as L5
    N = [m.name for m in L5.P10_MILESTONES]

    def product(w):
        cid, _kg = L5._product(_C(w))
        return [(cid, container_fact(w, cid))] if cid else [("(the product vial)", {"place": "desiccator_a2"})]

    return {
        N[0]: ("verbs", ("scrape", "pipette", "pour", "place"), "solid and water into the feed bottle on the pan (tool, pour and place verdicts); the weights are the balance's record"),
        N[1]: (None, (), "the dryer's record"),
        N[2]: (None, (), "the dryer's record"),
        N[3]: ("verbs", ("pour", "place"), "the powder poured into the vial, the vial on the pan (pour and place verdicts); the weights are the balance's record"),
        N[4]: (None, (), "the report"),
        N[5]: ("verbs", ("scrape", "place"), "the capillaries' portions brought to the MP70 (scrape and place verdicts); the melting ranges are the instrument's record"),
        N[6]: ("verbs", ("pipette", "pour"), "the rinse into and out of the feed bottle (pipette and pour verdicts); the waste log is in the report"),
        N[7]: ("readout", product, "the product vial stands in the desiccator, capped (end read-out)"),
        N[8]: (None, (), "instrument states; the collection vessel has no body of its own in the scene"),
        N[9]: ("readout", lambda w: _records_back(w), "every bottle moved stands at its own place, capped (end read-out of each)"),
    }


def _lab5_parr():
    from chemlab.labtasks import l6_lab5 as L5
    N = [m.name for m in L5.P9_MILESTONES]
    gas = ("connect", "regulator", "valve")

    def product(w):
        t2, best, kg = L5._p9_h2_in(w), None, 0.0                      # as p9_product_stored picks it
        for cid in (L5.C.descendants(w, L5.VES, after=t2) if t2 is not None else ()):
            if cid not in (L5.VES, L5.SPENT, L5.ORG) and cid in w.containers and w.containers[cid].mass("ethylbenzene") > kg:
                best, kg = cid, w.containers[cid].mass("ethylbenzene")
        return [(best, container_fact(w, best))] if best else [("(the product vial)", {"place": "fridge_4c"})]

    return {
        N[0]: ("verbs", ("pipette", "scrape"), "methanol, catalyst and styrene into the vessel (pipette and scrape verdicts)"),
        N[1]: ("verbs", ("pipette", "place"), "the aliquot into the vial, the vial at the GC (pipette and place verdicts); the areas are the GC's record"),
        N[2]: ("verbs", gas, "the N2 line, its cylinder's regulator and valve (their verdicts); the pressures are the reactor's record"),
        N[3]: ("verbs", gas, "the N2 cylinder's valve, each fill (its verdicts); the gas in the vessel is the ledger's"),
        N[4]: ("verbs", gas, "the H2 line, its cylinder's regulator and valve (their verdicts); pressure, stirrer and temperature are the reactor's record"),
        N[5]: (None, (), "the reaction"),
        N[6]: ("verbs", gas, "the N2 line and its cylinder's valve, each fill (their verdicts); the vents are the reactor's record"),
        N[7]: ("verbs", ("pipette", "place"), "the aliquot into the vial, the vial at the GC (pipette and place verdicts); the areas are the GC's record, the figure is in the report"),
        N[8]: (None, (), "the report"),
        N[9]: ("verbs", ("scrape",), "the catalyst scraped into its waste bottle (scrape verdict)"),
        N[10]: ("verbs", ("pipette",), "the rinse into and out of the vessel (pipette verdicts); the waste log is in the report"),
        N[11]: ("readout", product, "the product vial stands in the fridge, capped (end read-out)"),
        N[12]: ("readout", lambda w: [(c, {"open": False}) for c in ("cyl_h2_1", "cyl_n2_rb")], "both cylinder valves (valve verdicts + end read-out); the regulator's set point and the N2 header are the gas network's record"),
        N[13]: (None, (), "instrument state; the reactor's head and vent have no gesture of a hand"),
        N[14]: ("readout", lambda w: _records_back(w) + _shut("flammables_cabinet", "fridge_4c", "gas_cabinet_flammable")(w), "every bottle moved stands at its own place, capped; the three doors shut (end read-out of each)"),
    }


TABLES = {"l6_lab1_gc_monitored_ester": _p2, "l6_lab1_acetanilide_campaign": _p1, "l6_lab2_icp_calibration": _lab2_icp, "l6_lab2_water_panel": _lab2_water,
          "l6_lab4_sensitiser_qc_photoox": _lab4_sensitiser, "l6_lab4_plga_np_size": _lab4_plga, "l6_lab3_cuo_reduction": _lab3_cuo, "l6_lab3_calcination": _lab3_calcination, "l6_lab5_spray_dried_mannitol": _lab5_spray, "l6_lab5_parr_hydrogenation": _lab5_parr}


def table(task_id) -> dict:
    """{milestone name: (kind 'verbs' | 'readout' | None, verb classes | fn(world) -> [(name, expected facts)], why)}; {} = no table
    for this task yet (every milestone text-side)."""
    f = TABLES.get(task_id)
    return f() if f else {}


def kinds(task_id) -> dict:
    """{'physical': [names], 'text': [names]} of a task's milestones (for the record and the report)."""
    t = table(task_id)
    return {"physical": [n for n, v in t.items() if v[0]], "text": [n for n, v in t.items() if not v[0]],
            "detail": {n: {"kind": v[0] or "text", "why": v[2]} for n, v in t.items()}}


def readout_names(task_id, w) -> list:
    """Every name the end read-out needs (milestones of kind 'readout')."""
    out = []
    for kind, what, _why in table(task_id).values():
        if kind == "readout":
            for n, _e in what(w):
                if n not in out:
                    out.append(n)
    return out


def _agree(expected: dict, got: dict) -> list:
    """[what disagrees] between the text world's facts and the scene's read-out of one name."""
    if not isinstance(got, dict) or got.get("missing"):
        return ["no physical read-out"]
    bad = []
    for k, v in expected.items():
        if k == "missing" or v is None:
            continue
        if got.get(k) != v:
            bad.append(f"{k}: text {v!r}, scene {got.get(k)!r}")
    return bad


def score(task, check: dict, w, readout: dict | None) -> dict:
    """The task's milestones with the physical read-out fed in.  check = chemlab's judged result (check.json: milestones, score,
    progress); readout = {name: facts} from the scene (None: no read-out - 'readout' milestones then get no credit).
    -> {phi_text, score_text, phi, score, milestones: [row + kind, physical]}."""
    from chemlab.labtasks import common as C
    t = table(task["id"])
    spec = {m.name: m for m in (task.get("_l6_spec") or {}).get("milestones") or []}
    rows, out_rows = [], []
    for m in check.get("milestones") or []:
        name, v, met = m["name"], float(m.get("v") or 0.0), bool(m.get("met"))
        kind, what, why = t.get(name, (None, (), "no table"))
        phys = None
        if kind == "readout":
            facts = what(w)
            bad = {n: _agree(e, (readout or {}).get(n)) for n, e in facts}
            bad = {n: b for n, b in bad.items() if b}
            phys = {"names": [n for n, _ in facts], "disagree": bad}
            if met and bad:
                v, met = 0.0, False
        needs = spec[name].needs if name in spec else m.get("needs")
        rows.append(C.milestone(name, m.get("w", spec[name].w if name in spec else 1.0), v, met=met, needs=needs))
        out_rows.append({"name": name, "kind": kind or "text", "why": why, "v_text": m.get("v"), "met_text": m.get("met"),
                         "v": v, "met": met, **({"physical": phys} if phys is not None else {})})
    phi, prow = C.progress(rows) if rows else (0.0, [])
    for r, p in zip(out_rows, prow):
        r.update(open=p["open"], credit=p["credit"])
    phi_text = check.get("progress")
    score_text = check.get("score")
    zeroed = score_text is not None and float(score_text) == 0.0 and float(phi_text or 0.0) > 0.0
    return {"phi_text": phi_text, "score_text": score_text, "phi": phi, "score": 0.0 if zeroed else phi,
            "zeroed_by_task": zeroed, "milestones": out_rows}
