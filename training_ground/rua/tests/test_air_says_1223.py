"""HOST2_AIR_SAYS: a thing in no hand with air under it: what keeps it up is named."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _in_hand as IH
from rua.skills import _now as NW

D = {"name": "tube_15ml_2", "tilt": 8.0, "side_mm": 3.7, "gap_mm": 33.0, "how": "standing", "hand": None, "held": False, "up_mm": 34.0}
OLD = "in no hand, 33 mm of air between it and what is under it, 3.7 mm from where it stood, tilt 8 deg"


def test_the_words():
    assert NW._stands(D) == OLD and NW._stands(dict(D, kept_by=[])) == OLD
    assert NW._stands(dict(D, kept_by=["holder_tube_prep_pad_p5"])) == "in no hand, leaning on or hanging in holder_tube_prep_pad_p5, 33 mm of air under its lowest point, 3.7 mm from where it stood, tilt 8 deg"
    assert "lying on or hanging in a and b" in NW._stands(dict(D, tilt=89.0, kept_by=["a", "b"]))
    assert NW._stands(dict(D, hand="left", kept_by=["a"])).startswith("in the left hand")


@pytest.mark.parametrize("push,names,want", [([0.0, 0.0, 0.2], ["holder/x", "holder/y", "pad", "third"], ["holder", "pad"]), ([0.0, 0.0, 0.01], ["holder"], []), (None, ["holder"], [])])
def test_what_keeps_it_up(monkeypatch, push, names, want):
    def pushed(bs, n):
        if push is None:
            raise KeyError(n)
        return push
    monkeypatch.setattr(IH, "beside", lambda s, n, f: list(names))
    monkeypatch.setattr(NW, "_called", lambda k: k.split("/")[0])
    assert NW._kept_by(NS(ad=NS(pushed_by_else=pushed), bs=None), "t") == want


def test_only_with_the_switch(monkeypatch):
    monkeypatch.delenv("HOST2_AIR_SAYS", raising=False)
    assert not NW.air_says()
    monkeypatch.setenv("HOST2_AIR_SAYS", "1")
    assert NW.air_says()
