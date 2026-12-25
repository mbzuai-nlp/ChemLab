"""HOST2_TIP_THICK (rua/skills/_facts.py), words only."""
from types import SimpleNamespace as N

import pytest

from rua.skills import _facts as F


def case(r_mouth=0.0021, name="dispense", tip=0.0009, box=None):
    return N(tool=N(spec={"tip_end_r_m": tip} if tip else {})), N(name=name), N(box=box, mouth_r=lambda: r_mouth)


def test_said_only_at_a_narrow_mouth_and_only_when_on(monkeypatch):
    monkeypatch.delenv("HOST2_TIP_THICK", raising=False)
    assert F._tip_thick(*case()) == ""
    monkeypatch.setenv("HOST2_TIP_THICK", "1")
    assert F._tip_thick(*case()) == ", the tip's end 1.8 mm thick"


@pytest.mark.parametrize("k", [dict(r_mouth=0.0033), dict(name="aspirate"), dict(tip=None), dict(box=(0.005, 0.005))])
def test_elsewhere_nothing_changes(k, monkeypatch):
    monkeypatch.setenv("HOST2_TIP_THICK", "1")
    assert F._tip_thick(*case(**k)) == ""
