"""12-17: (1) a pour / pipette / scrape step's sentence names its source, receiver and asked amount (the verbs are typed with
options only, so the args wording gave "Pour ."); (2) the general facts state the measured-contact stop and the press refusal
when - and only when - the host says the part is on in its build."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rua.isaac import index as IX
from rua.xh import facts as F

POUR = {"container": "water_ultrapure_1l", "source": "water_ultrapure_1l", "target": "erlenmeyer_100ml_1", "all": False,
        "asked_m3": 4.5e-05, "volume_m3": 4.63045010478298e-05, "kg": 0.0462}
PIPETTE = {"container": "vinegar_sample", "source": "vinegar_sample", "target": "beaker_100ml_1", "asked_m3": 2e-06,
           "volume_m3": 2.0128818475315544e-06, "layer": None}
SCRAPE = {"container": "csa_reference", "source": "csa_reference", "target": "bottle_100ml_1", "mass_kg": 5e-05,
          "fraction": 0.0644944560869977, "kind": "dry portion", "kg": 6.449445608699771e-05}
CR = {"on": True, "hand_stop_n": 20.0, "joint_stop_nm": [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0], "operate_n": 100.0,
      "held_slip_m": 0.005, "contact_flag_n": 5.0}
INFO = {"body": "franka_panda_2f", "gripper": {"width_max_m": 0.08}, "cameras": {}}


def test_transfer_sentences_name_source_target_and_the_asked_amount():
    assert IX.instruction("pour", {"args": []}, None, None, POUR) == "Pour 45 mL from water_ultrapure_1l (in the hand) into erlenmeyer_100ml_1."
    assert IX.instruction("pipette", {"args": []}, None, None, PIPETTE) == "Pipette 2 mL from vinegar_sample into beaker_100ml_1."
    assert IX.instruction("scrape", {"args": []}, None, None, SCRAPE) == "Scrape 50 mg of the solid from csa_reference into bottle_100ml_1."


def test_the_amount_is_the_asked_one_not_what_the_world_will_move():
    for cls, plan in (("pour", POUR), ("pipette", PIPETTE), ("scrape", SCRAPE)):
        s = IX.instruction(cls, {"args": []}, None, None, plan)
        assert "46.3" not in s and "2.01" not in s and "64.4" not in s


def test_variants():
    assert IX.transfer_instruction("pour", dict(POUR, all=True, asked_m3=None)) == \
        "Pour all of the liquid from water_ultrapure_1l (in the hand) into erlenmeyer_100ml_1."
    assert IX.transfer_instruction("pipette", dict(PIPETTE, layer="upper", asked_m3=2.5e-07)) == \
        "Pipette 0.25 mL of the upper layer from vinegar_sample into beaker_100ml_1."
    assert IX.transfer_instruction("scrape", dict(SCRAPE, mass_kg=None)) == "Scrape the solid from csa_reference into bottle_100ml_1."
    assert IX.transfer_instruction("scrape", dict(SCRAPE, mass_kg=0.0025)).startswith("Scrape 2.5 g of the solid")
    assert IX.transfer_instruction("pick", POUR) is None
    assert IX.transfer_instruction("pour", {"source": "a"}) is None


def test_without_a_plan_no_hanging_space():
    for cls in ("pour", "pipette", "scrape"):
        s = IX.instruction(cls, {"args": []}, None, None)
        assert " ." not in s and s.endswith(".")


def test_other_classes_unchanged():
    assert IX.instruction("pick", {"args": ["x"]}, None, None) == "Pick up x."
    assert IX.instruction("place", {"args": ["bench_pad:P1"]}, "x", None) == "Place x at bench_pad:P1."


def test_executor_sentence_reads_the_plan():
    R = pytest.importorskip("robot_harness.executors.rua")
    for cls, plan in (("pour", POUR), ("pipette", PIPETTE), ("scrape", SCRAPE)):
        s = R.instruction_for({"verb_class": cls, "verb": cls, "args": [], "plan": plan})
        assert plan["source"] in s and plan["target"] in s and " ." not in s


def test_index_rows_of_these_classes_are_the_ones_the_host_restates():
    """The stored index sentence of these rows cannot be rebuilt offline (the recorded rows carry no plan); the host restates
    it from the intercepted call's plan at the reset.  Guard: the classes with an object-less stored sentence are exactly these."""
    data = Path(IX.__file__).parent / "data"
    bad = set()
    for name in ("step_tasks.jsonl", "step_tasks_extra.jsonl"):
        f = data / name
        if not f.exists():
            pytest.skip("index files not here")
        for ln in f.open():
            r = json.loads(ln)
            if r["instruction"].rstrip(".").strip().lower() == r["verb_class"]:
                bad.add(r["verb_class"])
    assert bad <= {"pour", "pipette", "scrape"}


