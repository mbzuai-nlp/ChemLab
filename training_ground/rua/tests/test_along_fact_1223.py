"""HOST2_ALONG_FACT: the ways of the hand in which thumb and finger close along the length of a thin standing thing are not among a pick's heights."""
import math

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.bodies.unitree_h2plus import closing as H2
from rua.skills import _closes_along as CA, _facts as F
from rua.tests.test_thin_fact_1223 import rack, tube



def test_which_ways_close_along_a_standing_thing(monkeypatch):
    monkeypatch.setenv("HOST2_ALONG_FACT", "1")
    out = {(k, w) for k in ("tip", "nip", "pinch", "power") for w, p, r in C.WAYS if CA.out(C, k, C.up_in_hand(p, r), 0.005)}
    assert out == {("tip", "pitch 45"), ("tip", "pointing down"), ("nip", "pointing down")}
    assert not any(CA.out(C, k, C.up_in_hand(p, r), 0.012) for k in ("tip", "nip") for _w, p, r in C.WAYS)          # a 2 mL vial: as before
    assert not any(CA.out(H2, k, H2.up_in_hand(p, r) if hasattr(H2, "up_in_hand") else (0, 0, 1), 0.005) for k in ("tip", "nip") for _w, p, r in H2.WAYS)      # it has no pads to ask


def test_the_line_of_a_tube_in_the_clamp(monkeypatch):
    low = lambda h, k, w, part: 1.03      # noqa: E731
    monkeypatch.setenv("HOST2_ALONG_FACT", "0")
    was = rack(monkeypatch, low, part="1")
    assert "fingers down, palm back: " in was and "along its length" not in was
    monkeypatch.setenv("HOST2_ALONG_FACT", "1")
    s = rack(monkeypatch, low, part="1")
    assert "fingers down" not in s and "fingers forward-down, palm down: nip " in s and "palm left or right: nip 1.030, tip 1.030" in s
    assert "along its length" not in s and s.endswith(".")                # 21:06: a sentence that names such a way is taken for advice (9 of 11 first replies)
    s = rack(monkeypatch, low, on="0")                                    # the line without HOST2_RACK_FACT too
    assert "fingers down, palm back: " not in s
    s = rack(monkeypatch, low, r=0.0085)                                  # 17 mm wide, 184 mm tall: a tube, the same (tip and nip; pinch and power have no such way)
    assert "fingers down, palm back: nip" not in s and "fingers down, palm back: tip" not in s and "pinch" in s
    s = rack(monkeypatch, low, r=0.0175)                                  # 35 mm: as before
    assert "fingers down, palm back: " in s


def test_where_no_other_way_remains_the_list_stays(monkeypatch):
    """A rack in which only the fingers from above fit: "in no shape below its top" would be wrong."""
    monkeypatch.setenv("HOST2_ALONG_FACT", "1")
    s = rack(monkeypatch, lambda h, k, w, part: 1.03 if w == "pointing down" else None, part="1")
    assert "fingers down, palm back: nip 1.030, tip 1.030" in s and "in no shape" not in s


@pytest.mark.parametrize("on", ["0", "1"])
def test_a_thin_thing_on_the_bench(monkeypatch, on):
    monkeypatch.setenv("HOST2_ALONG_FACT", on)
    monkeypatch.setenv("HOST2_THIN_FACT", "1")
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "ring_top", lambda sess, d: 0.95)
    monkeypatch.setattr(F, "holder_top", lambda *a: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)
    s = F.low_line(None, "nmr_tube_2", tube(0.0025))
    assert "along its length" not in s and s.endswith(".") and ".." not in s
    assert ("fingers down, palm back: " in s) is (on == "0")


def test_angles():
    v, n = CA.line(C, "tip"), CA.line(C, "nip")
    deg = lambda a, p: math.degrees(math.acos(abs(sum(x * y for x, y in zip(a, C.up_in_hand(p, 0.0))))))      # noqa: E731
    assert [round(deg(v, 90)), round(deg(v, 45)), round(deg(n, 90)), round(deg(n, 45))] == [24, 24, 20, 65]


def test_tall_tubes_too_short_things_not(monkeypatch):
    monkeypatch.setenv("HOST2_ALONG_FACT", "1")
    down = C.up_in_hand(90.0, 0.0)
    for wide, tall, is_out in ((0.017, 0.111, True), (0.030, 0.104, True), (0.020, 0.308, True), (0.012, 0.032, False), (0.018, 0.045, False), (0.023, 0.077, False), (0.045, 0.040, False), (0.056, 0.150, False)):
        assert CA.out(C, "tip", down, wide, tall) is is_out


def test_two_leaves_out_nip_from_the_side(monkeypatch):
    """nip's thumb passes beside a thing up to 10 mm thin: thumb and finger on the tube 1 of 37 times, tip 41 of 45."""
    for v, there in (("1", True), ("2", False)):
        monkeypatch.setenv("HOST2_ALONG_FACT", v)
        s = rack(monkeypatch, lambda h, k, w, part: 1.03, part="1", r=0.0025)               # (the glass where the hand closes, not the wider cap)
        assert ("palm left or right: nip 1.030, tip 1.030" in s) is there and ("palm left or right: tip 1.030" in s) is (not there)
        seg = dict(x.split(": ", 1) for x in s.split("its top: ")[1].rstrip(".").split("; "))
        assert "nip" in seg["fingers forward, palm down"] and "nip" in seg["fingers forward-down, palm down"] and "fingers down, palm back" not in seg
        assert ("nip" in seg["the same with pitch_deg 15"]) is there
        assert "nip" in rack(monkeypatch, lambda h, k, w, part: 1.03, r=0.006).split("palm left or right: ")[1].split(";")[0]                     # 12 mm: as before


@pytest.mark.parametrize("on,r,h,said", [("0", 0.0025, 0.178, True), ("2", 0.0025, 0.178, False), ("2", 0.0085, 0.118, False), ("2", 0.006, 0.032, True), ("2", 0.0115, 0.075, True)])
def test_any_way_round_is_said_where_it_is_true(monkeypatch, on, r, h, said):
    monkeypatch.setenv("HOST2_ALONG_FACT", on)
    fit = ["tip", "nip"]
    t = f"tip and nip close on a thing {2e3 * r:.0f} mm across any way round; power and pinch only with the palm left or right"
    s = CA.said(t, C, fit, 2 * r, h)
    assert (s == t) is said and ("any way round" in s) is said and s.startswith(f"tip and nip close on a thing {2e3 * r:.0f} mm across")

