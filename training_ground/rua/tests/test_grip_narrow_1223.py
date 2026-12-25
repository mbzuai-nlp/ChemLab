"""HOST2_GRIP_NARROW: a closing that ends much narrower than the thing is wide has the count of such grips.  No simulator."""
from rua.host2 import grip_narrow as GN, left_behind as LB
from rua.skills import _facts as F
from rua.tests.test_grip_slant_1223 import ACT, Sess, hit


def sess(monkeypatch, wide=0.023, tilt=0.0, thing="nmr_tube_2", high=0.077, spec=None):
    s = Sess()
    s.ctx = {"container": thing}
    monkeypatch.setattr(F, "item", lambda _s, n: {"n": n, "r": 0.5 * wide, "tilt": tilt, "h": high, "spec": spec or {}})
    return s


def out(open_m=0.013):
    return {"stopped_on": {"thumb": "nmr_tube_2", "index": "nmr_tube_2", "middle": "nmr_tube_2"}, "measured_opening_m": open_m,
            "hit": [hit("thumb", [3.0, 0.0, 0.1]), hit("index", [-3.0, 0.0, 0.1]), hit("middle", [-3.0, 0.0, 0.1])]}


def on(monkeypatch, v="1"):
    monkeypatch.setenv("HOST2_LEFT_BEHIND", "1")
    monkeypatch.setenv("HOST2_GRIP_SLANT", "1")
    monkeypatch.setenv(GN.ENV, v)


def test_a_pinch_that_ends_at_13_mm_on_a_23_mm_vial_has_the_count_of_such_grips(monkeypatch):
    """Lab 5, 20 mL vial, run4 slot 60 k 243: 15 mm, "84 of 416 .. left it behind", lifted, the vial stayed."""
    on(monkeypatch, "0")
    was = LB.grip(sess(monkeypatch), ACT, out())
    assert "narrow" not in was and "in earlier runs 11 of 94 straight lifts" in LB.grip_words({"grip": was})                     # 0: word for word as before
    on(monkeypatch)
    g = LB.grip(sess(monkeypatch), ACT, out())
    w = LB.grip_words({"grip": g})
    assert g["narrow"] == {"open_mm": 13, "wide_mm": 23} and w.endswith("; its digits stand 13 mm apart on a thing 23 mm across; in earlier runs 94 of 112 straight lifts from a grip 5 mm or more narrower than "
                                                                       "the thing left it behind") and w.count("in earlier runs") == 1
    assert {k: v for k, v in g.items() if k != "narrow"} == was


def test_every_other_grip_reads_as_before(monkeypatch):
    on(monkeypatch)
    no2 = {"index": "nmr_tube_2", "middle": "nmr_tube_2"}
    for k, o in (({}, out(0.019)), ({}, out(0.026)), (dict(wide=0.030), out()), (dict(wide=0.005), out(0.0)), (dict(tilt=20.0), out()), (dict(thing="another"), out()), ({}, dict(out(), stopped_on=no2)),
                 (dict(wide=0.018, spec={"footprint_m": [0.0125, 0.0125]}), out(0.0124)),            # a cuvette on two of its flats
                 (dict(wide=0.020, high=0.308), out(0.012))):                                        # the adsorption tube by its stem, its bulb 20 mm wide
        assert "narrow" not in LB.grip(sess(monkeypatch, **k), ACT, o)
    assert "narrow" not in LB.grip(sess(monkeypatch), dict(ACT, value=0.2), out())                         # not closed to the end: not among the counted ones
    s = sess(monkeypatch)
    monkeypatch.setattr(F, "item", lambda _s, n: 1 / 0)
    assert "narrow" not in LB.grip(s, ACT, out()) and "slant" in LB.grip(s, ACT, out())                    # not known: as before
