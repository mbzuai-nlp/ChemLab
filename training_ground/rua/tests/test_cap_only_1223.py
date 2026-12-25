"""HOST2_CAP_ONLY: a closed vessel that hangs by its cap in a pick is told as what it is."""
import pytest

from rua.skills import _now as N

D = {"kind": "pick", "name": "vial_2ml_3", "hand": "right", "held": False, "by_cap": True, "only_gripped": True, "up_mm": 60.0, "side_mm": 2.0, "tilt": 0.0, "at": [0.5, 0.0, 1.0], "gap_mm": 60.0}
OLD = "held by its cap gripped by the right hand, not in it as this step counts it (last 0.5 s), 60 mm above where it stood"


def test_the_words(monkeypatch):
    assert N._stands(D) == OLD                                           # the switch at 0
    monkeypatch.setenv("HOST2_CAP_ONLY", "1")
    s = N._stands(D)
    assert s == "held by its cap by the right hand, 60 mm above where it stood; the fingers are on its cap only: this step counts fingers on vial_2ml_3 itself, so it is not in the hand here"
    assert "0.5 s" not in s


@pytest.mark.parametrize("more", [{"by_cap": False}, {"kind": "place"}, {"only_gripped": False}])
def test_every_other_line_is_as_before(monkeypatch, more):
    d = {k: v for k, v in dict(D, **more).items() if v is not False or k == "held"}
    was = N._stands(d)
    monkeypatch.setenv("HOST2_CAP_ONLY", "1")
    assert N._stands(d) == was


def test_the_judge_counts_fingers_on_the_vessel_only():
    """What the sentence says is the judge's own reading: it carries the thing only by a grip on the thing itself (_in_hand.HoldWatch._read)."""
    import inspect

    from rua.skills import _in_hand as IH
    assert "g == self.n and ad.bears(" in inspect.getsource(IH.HoldWatch._read)


def test_it_hangs_from_the_hand(monkeypatch):
    """HOST2_CAP_HANGS: no "not in the hand"; what holds it, by what, and what is under it."""
    d = dict(D, name="hs_vial_20ml_2", up_mm=76.5, tilt=5.9, gap_mm=75.0, on="on storage_pad:P3")
    monkeypatch.setenv("HOST2_CAP_HANGS", "1")
    was = N._stands(d)
    assert was.startswith("held by its cap gripped by")                  # without CAP_ONLY nothing changes
    monkeypatch.setenv("HOST2_CAP_ONLY", "1")
    s = N._stands(d)
    assert s == ("hangs by its cap from the right hand, 76 mm above where it stood, tilted 6 deg, below it 75 mm of air, then storage_pad:P3; that hand grips the cap, not hs_vial_20ml_2 itself, "
                 "and this step counts a grip on hs_vial_20ml_2 itself")
    assert "not in the hand" not in s
    assert ", below it 60 mm of air; that hand grips" in N._stands(D)     # nothing named under it
    b = {"air_mm": 24, "then": "holder_quant_r50"}                       # the state line's own reading, where the host sends it
    from rua.host2 import below_it as BI
    assert ", tilted 6 deg" + BI.words(b) + "; that hand grips" in N._stands(dict(d, below=b)) and "75 mm of air" not in N._stands(dict(d, below=b))
    assert ", then storage_pad:P3; a fixed part there still pushes on it (0.45 N); that hand grips" in N._stands(dict(d, touches=["a fixed part there"], push_n=0.448))
    monkeypatch.setenv("HOST2_CAP_HANGS", "0")
    assert "so it is not in the hand here" in N._stands(d)


@pytest.mark.parametrize("more", [{"by_cap": False}, {"kind": "place"}, {"only_gripped": False}])
def test_cap_hangs_leaves_every_other_line(monkeypatch, more):
    d = {k: v for k, v in dict(D, **more).items() if v is not False or k == "held"}
    monkeypatch.setenv("HOST2_CAP_ONLY", "1")
    was = N._stands(d)
    monkeypatch.setenv("HOST2_CAP_HANGS", "1")
    assert N._stands(d) == was
