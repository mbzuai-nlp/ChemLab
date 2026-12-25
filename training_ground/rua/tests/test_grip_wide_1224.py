"""HOST2_GRIP_WIDE: a closing that ends much wider than the thing is wide has the count of such grips.  No simulator."""
from rua.host2 import grip_wide as GW, left_behind as LB
from rua.skills import _facts as F
from rua.tests.test_grip_narrow_1223 import on as _on, out, sess
from rua.tests.test_grip_slant_1223 import ACT


def on(monkeypatch, v="1"):
    _on(monkeypatch)
    monkeypatch.setenv("HOST2_GRIP_ORDER", "0")
    monkeypatch.setenv(GW.ENV, v)


def test_a_nip_that_ends_at_39_mm_on_a_lying_tube_17_mm_across(monkeypatch):
    for k in (dict(tilt=90.0), {}):                                                                    # lying, standing
        on(monkeypatch, "0")
        was = LB.grip(sess(monkeypatch, wide=0.017, **k), ACT, out(0.039))
        assert "wide" not in was
        on(monkeypatch)
        g = LB.grip(sess(monkeypatch, wide=0.017, **k), ACT, out(0.039))
        w = LB.grip_words({"grip": g})
        assert g["wide"] == {"open_mm": 39, "wide_mm": 17} and w.count("in earlier runs") == 1
        assert w.endswith("; its digits stand 39 mm apart on a thing 17 mm across; in earlier runs 36 of 42 straight lifts from a grip 10 mm or more wider than the thing left it behind")
        assert {a: b for a, b in g.items() if a != "wide"} == was


def test_it_stands_in_place_of_the_count_of_the_hold(monkeypatch):
    on(monkeypatch)
    monkeypatch.setenv("HOST2_GRIP_ORDER", "1")
    w = LB.grip_words({"grip": LB.grip(sess(monkeypatch, wide=0.017), ACT, out(0.030))})
    assert w.count("in earlier runs") == 1 and "10 mm or more wider" in w


def test_every_other_grip_reads_as_before(monkeypatch):
    on(monkeypatch)
    no2 = {"index": "nmr_tube_2", "middle": "nmr_tube_2"}
    for k, o in (({}, out(0.023)), ({}, out(0.032)), ({}, out(0.013)), (dict(wide=0.056), out(0.080)), (dict(thing="another"), out(0.050)), ({}, dict(out(0.050), stopped_on=no2)), ({}, out(None))):
        assert "wide" not in LB.grip(sess(monkeypatch, **k), ACT, o), (k, o)
    assert "wide" not in LB.grip(sess(monkeypatch), dict(ACT, value=0.2), out(0.050))                      # not closed to the end: not among the counted ones
    s = sess(monkeypatch)
    monkeypatch.setattr(F, "item", lambda _s, n: 1 / 0)
    assert "wide" not in LB.grip(s, ACT, out(0.050))                                                       # not known: as before


def test_a_cuvette_is_as_wide_as_its_flats(monkeypatch):
    on(monkeypatch)
    assert LB.grip(sess(monkeypatch, wide=0.018, spec={"footprint_m": [0.0125, 0.0125]}), ACT, out(0.024))["wide"] == {"open_mm": 24, "wide_mm": 12}
    assert "wide" not in LB.grip(sess(monkeypatch, wide=0.061, spec={"footprint_m": [0.050, 0.035]}), ACT, out(0.075))


def test_a_short_vial_taken_by_its_two_ends_holds(monkeypatch):
    on(monkeypatch)
    for mm, said in ((0.030, False), (0.026, False), (0.036, True), (0.024, True)):
        assert ("wide" in LB.grip(sess(monkeypatch, wide=0.012, tilt=90.0, high=0.030), ACT, out(mm))) is said, mm


def test_no_count_for_a_body_whose_lifts_were_not_counted(monkeypatch):
    on(monkeypatch)
    monkeypatch.setattr(LB, "_counted", lambda _s: False)
    assert "wide" not in LB.grip(sess(monkeypatch), ACT, out(0.050))
