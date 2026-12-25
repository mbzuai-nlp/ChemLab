"""HOST2_PAIR_HELD=1: for a hand's motion a closed vessel between the thumb on its glass and a finger on its screwed-on cap is a thing in the hand."""
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import around as AW, pair_held as PH, session as SE, spec as S

F = float(S.HOLD_FINGER_N)
LINKS = ["thumb_2", "index_1", "middle_1"]


def ses(thumb=("tube", 3.0), index=("tube_cap", 3.0), middle=None, gripped=None, on_thread=True):
    names = ["vial", "tube", "tube_cap", "vial_cap"]
    m = np.zeros((3, 4, 3))
    for i, d in enumerate((thumb, index, middle)):
        if d:
            m[i, names.index(d[0]), 0] = d[1]
    s = NS(obj_names=names, f_mat=m, si={n: i for i, n in enumerate(LINKS)}, finger_links={"right": {"thumb": ["thumb_2"], "index": ["index_1"], "middle": ["middle_1"]}},
           gripped=lambda side: gripped, cap_on_thread=lambda c: on_thread, _contact_memo=lambda k, side, fn: fn(side))
    return s


def test_off_it_is_the_grip_alone(monkeypatch):
    monkeypatch.delenv("HOST2_PAIR_HELD", raising=False)
    assert PH.of(ses(), "right") is None and PH.of(ses(gripped="vial"), "right") == "vial"


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_PAIR_HELD", "1")


def test_glass_and_its_own_cap_either_way_round(on):
    assert PH.of(ses(), "right") == "tube"
    assert PH.of(ses(("tube_cap", 2.0), None, ("tube", 2.0)), "right") == "tube"
    assert PH.of(ses(gripped="vial"), "right") == "vial"                                       # the grip itself goes first


def test_not_what_is_not_between_them(on):
    assert PH.of(ses(on_thread=False), "right") is None                                        # a free cap on the mouth: the cap is lifted, not the tube
    assert PH.of(ses(index=("tube_cap", 0.5 * F)), "right") is None
    assert PH.of(ses(index=("vial_cap", 3.0)), "right") is None                                # the neighbour's cap
    assert PH.of(ses(index=None), "right") is None
    assert PH.of(ses(thumb=("tube_cap", 3.0)), "right") is None                                # both on the cap: gripped() has said the cap already


def test_only_the_motion_reads_it():
    assert "PH.of(ses, s)" in inspect.getsource(AW.look)
    src = inspect.getsource(SE)
    assert src.count("PH.of(") == 2 and "PH.of(self, s) or self.on_fixed(s)" in src
    for fn in (SE.Session._gripped_now, SE.Session._holding_now, SE.Session._do_turn):
        assert "PH." not in inspect.getsource(fn)
