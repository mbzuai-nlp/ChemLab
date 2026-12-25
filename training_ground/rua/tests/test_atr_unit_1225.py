"""(HOST2_ATR_SAMPLE, rua/host2/room/atr_unit.py): the infrared sample onto the ATR crystal.  Pure parts: where the bodies stand, which command gets the hand step, the inventory, the switch off."""
import math
import types

import pytest

from rua.host2.room import atr_unit as A
from rua.skills.scrape import instruction as I

WORLD = types.SimpleNamespace(task_id="l6_lab1_acetanilide_campaign", containers={"watch_glass_1": types.SimpleNamespace(location={"instrument": "jasco_ftir4700", "slot": "atr"}),
                                                                                    "other": types.SimpleNamespace(location={"place": "bench_pad", "position": "P1"})})
INV = {"task": "l6_lab1_acetanilide_campaign", "uses": [["watch_glass_1", "jasco_ftir4700:atr"]], "tools": {"pads_bench": "bench"}, "arrange": {"pads_bench": {"at": {}}}}


def test_off_nothing_changes(monkeypatch):
    monkeypatch.delenv(A.ENV, raising=False)
    assert A.step_after(WORLD, "jasco_ftir4700", {"capability": "sample.load"}) is None
    assert A.inventory(INV) is INV
    assert A.install(None, INV) == {}


def test_the_simulators_word_counts(monkeypatch):
    monkeypatch.setenv(A.ENV, "1")
    assert A.step_after(WORLD, "jasco_ftir4700", {"capability": "sample.load"}, "0") is None
    monkeypatch.setenv(A.ENV, "0")
    assert A.step_after(WORLD, "jasco_ftir4700", {"capability": "sample.load"}, "1")["target"] == A.CID


@pytest.mark.parametrize("iid,cap,task", [("jasco_ftir4700", "lid.set_angle", None), ("mt_mp70", "sample.load", None), ("jasco_ftir4700", "sample.load", "l6_lab4_sensitiser_qc_photoox")])
def test_only_this_command_of_this_task(monkeypatch, iid, cap, task):
    monkeypatch.setenv(A.ENV, "1")
    w = types.SimpleNamespace(**{**vars(WORLD), "task_id": task or WORLD.task_id})
    assert A.step_after(w, iid, {"capability": cap}) is None


def test_no_glass_there_no_step(monkeypatch):
    monkeypatch.setenv(A.ENV, "1")
    w = types.SimpleNamespace(task_id=WORLD.task_id, containers={"other": WORLD.containers["other"]})
    assert A.step_after(w, "jasco_ftir4700", {"capability": "sample.load"}) is None


def test_the_sentence_says_no_amount():
    p = {"verb": "scrape", "source": "watch_glass_1", "target": A.CID}
    assert A.sentence(p) == "Scrape a little of the solid from watch_glass_1 onto the ATR crystal of jasco_ftir4700 (ftir4700_atr_crystal)."
    assert A.sentence({"verb": "scrape", "source": "watch_glass_1", "target": "hs_vial_20ml_2"}) is None
    assert I.instruction({"args": []}, None, None, plan=p) == A.sentence(p)


def test_the_rack_beside_the_instrument(monkeypatch):
    monkeypatch.setenv(A.ENV, "1")
    inv = A.inventory(INV)
    assert inv["tools"] == {"pads_bench": "bench", "jasco_ftir4700": "analysis:rack"} and INV["tools"] == {"pads_bench": "bench"}
    assert list(inv["arrange"]["jasco_ftir4700"]["at"]) == ["tools analysis"]
    assert A.inventory({**INV, "task": "l6_lab4_sensitiser_qc_photoox"})["tools"] == INV["tools"]


def test_the_bodies_stand_in_the_compartment():
    """The instrument's frame turned by a quarter: the crystal's top 160 mm over the foot, the press aside, everything under the shut lid (its underside at 251.6 mm) and inside the walls (+-106 mm)."""
    bs = {b[0]: b for b in A.bodies((0.4751, 5.2459, 0.9), math.pi / 2)}
    assert set(bs) == {"base", "plate", "post", "arm", "crystal", "press", "press_knob"}
    c = bs["crystal"][2]
    assert c[0] == pytest.approx(0.5901, abs=1e-4) and c[1] == pytest.approx(5.2459, abs=1e-4) and c[2] + bs["crystal"][3][1] / 2 == pytest.approx(1.060, abs=1e-6)
    assert math.dist(bs["press_knob"][2][:2], c[:2]) > 0.08
    for lo, hi in A.BOXES.values():
        assert -0.106 < lo[0] and hi[0] < 0.106 and hi[2] < 0.2516
    assert all(z1 < 0.2516 for _xy, _r, _z0, z1 in A.ROUNDS.values())


def test_the_place_beside_the_lid_in_every_target():
    class Scene:
        def __init__(self):
            self.start_targets, self._target_cache = {}, {"k": types.SimpleNamespace(key=A.PLACE, rest_w=(0, 0, 0))}

        def _target(self, loc, cid=None):
            return types.SimpleNamespace(key=A.PLACE if loc.get("slot") == "atr" else "analysis_pad:P1", rest_w=(1.0, 2.0, 3.0))
    s = Scene()
    A._beside(s, (0.72, 5.073, 1.1755))
    assert s._target_cache["k"].rest_w == (0.72, 5.073, 1.1755)
    assert s._target({"instrument": "jasco_ftir4700", "slot": "atr"}).rest_w == (0.72, 5.073, 1.1755)
    assert s._target({"place": "analysis_pad"}).rest_w == (1.0, 2.0, 3.0)
