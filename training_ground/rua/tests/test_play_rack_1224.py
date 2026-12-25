"""HOST2_PLAY_RACK: a place inside a holder's rim has no more play than the rim's opening leaves"""
import numpy as np
import pytest

from rua.isaac import clearance as CL
from rua.isaac import observe as OB
from rua.skills import _facts as F
from rua.skills import _place_play as PP
from rua.skills import _play_rack as PR

D = {"n": "Tube", "h": 0.11, "spec": {}}


@pytest.fixture
def rack(monkeypatch):
    monkeypatch.setenv("HOST2_PLAY_RACK", "1")
    say = {"rim": {"name": "holder_quant_r15", "z": 0.983}, "side": [(i, (g, "holder_quant_r15/plate")) for i, g in enumerate((2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0))]}
    monkeypatch.setattr(CL, "outer_radius", lambda sp: 0.0085)
    monkeypatch.setattr(CL, "measure", lambda *a, **k: {"side": say["side"]})
    monkeypatch.setattr(OB, "T_world_base", lambda inner: None)
    monkeypatch.setattr(F, "holder_top", lambda *a: say["rim"])
    monkeypatch.setattr(F, "at", lambda sess, p: [float(x) for x in p])
    return say


SESS, REST = type("S", (), {"inner": None})(), [0.597, 0.062, 0.903]


def test_in_the_rack_there_is_no_play_to_look_in(rack):
    g = PR.play(SESS, D, REST, 0.02)
    assert g == pytest.approx(0.002) and g < PP.LEAST_M          # _place_play.beside() then looks nowhere


def test_the_balance_keeps_its_play(rack):
    rack["rim"] = None
    assert PR.play(SESS, D, REST, 0.022) == 0.022
    rack.update(rim={"name": "mt_xpr204e", "z": 1.1}, side=[(i, (60.0, "mt_xpr204e/glass")) for i in range(8)])       # walls far off are no opening it stands in
    assert PR.play(SESS, D, REST, 0.022) == 0.022


def test_the_balances_top_frame_is_no_opening(rack):
    """the 1 l waste jar on the pan: the frame ends 217 mm over the pan, rays from the jar's wall meet it at once; the jar goes in by the side door"""
    jar = {"n": "Jar", "h": 0.188, "spec": {}}
    rack.update(rim={"name": "mt_xpr204e", "z": REST[2] + 0.217}, side=[(i, (0.0, "mt_xpr204e/frame")) for i in range(8)])
    assert PR.play(SESS, jar, REST, 0.022) == 0.022
    rack["rim"]["z"] = REST[2] + 0.080
    assert PR.play(SESS, jar, REST, 0.022) == 0.0


def test_a_wide_opening_leaves_what_it_leaves(rack):
    rack["side"] = [(i, (12.0, "holder_quant_r15/plate")) for i in range(8)]
    assert PR.play(SESS, D, REST, 0.02) == pytest.approx(0.012) and PR.play(SESS, D, REST, 0.008) == 0.008


def test_a_furnace_keeps_its_play(rack):
    sess = type("S", (), {"inner": None, "tongs": type("T", (), {"TX": object()})()})()
    assert PR.play(sess, D, REST, 0.025) == 0.025


def test_only_the_range_place_play_looks_at(rack, monkeypatch):
    monkeypatch.setattr(F, "holder_top", lambda *a: 1 / 0)
    monkeypatch.setattr(PR, "room_m", lambda *a: pytest.fail("asked"))
    assert PR.play(SESS, D, REST, 0.0302) == 0.0302 and PR.play(SESS, D, REST, 0.005) == 0.005


def test_off_nothing_is_asked(rack, monkeypatch):
    monkeypatch.setenv("HOST2_PLAY_RACK", "0")
    monkeypatch.setattr(F, "holder_top", lambda *a: 1 / 0)
    assert PR.play(SESS, D, REST, 0.02) == 0.02


def test_a_reading_that_fails_ends_nothing(rack, monkeypatch):
    monkeypatch.setattr(F, "holder_top", lambda *a: 1 / 0)
    assert PR.play(SESS, D, REST, 0.02) == 0.02


def test_open_side_asks_it(rack, monkeypatch):
    from rua.skills.place import facts as PF

    monkeypatch.setattr(PF, "seat_of", lambda *a: None)
    monkeypatch.setattr(F, "hole_line", lambda *a: None)
    monkeypatch.setattr(F, "stands_on_nothing", lambda *a: False)
    assert F.open_side(SESS, "quant_rack:Q2", "tube", D, REST, 0.02) == pytest.approx(0.002)
    monkeypatch.setenv("HOST2_PLAY_RACK", "0")
    assert F.open_side(SESS, "quant_rack:Q2", "tube", D, REST, 0.02) == 0.02
