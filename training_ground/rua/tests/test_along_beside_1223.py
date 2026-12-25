"""HOST2_ALONG_FACT=2: the way in which nip's thumb passes beside a thin standing thing is not among a pick's heights either; 1 stays as an earlier check wrote it."""
from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.bodies.unitree_h2plus import closing as H2
from rua.skills import _closes_along as CA
from rua.tests.test_thin_fact_1223 import rack


def outs(wide, tall=0.178, shapes=("tip", "nip", "pinch", "power")):
    return {(k, w) for k in shapes for w, p, r in C.WAYS if CA.out(C, k, C.up_in_hand(p, r), wide, tall)}


def test_which_ways(monkeypatch):
    monkeypatch.setenv("HOST2_ALONG_FACT", "1")
    one = outs(0.007)
    assert ("nip", "palm sideways") not in one
    monkeypatch.setenv("HOST2_ALONG_FACT", "2")
    assert outs(0.007) - one == {("nip", "palm sideways")}
    assert outs(0.005) - one == {("nip", "palm sideways"), ("nip", "pitch 15")}      # without its cap, 5 mm of glass
    assert not outs(0.012, 0.032)                                                    # a 2 mL vial: as before
    for h in (90.0, -90.0):                                                          # both hands
        assert CA.out(C, "nip", C.up_in_hand(0.0, h), 0.007) and not CA.out(C, "tip", C.up_in_hand(0.0, h), 0.007)
    assert not any(CA.beside(H2, k, H2.up_in_hand(p, r) if hasattr(H2, "up_in_hand") else (0, 0, 1), 0.007) for k in ("tip", "nip") for _w, p, r in H2.WAYS)
    monkeypatch.setenv("HOST2_ALONG_FACT", "0")
    assert not outs(0.007)


def test_the_line_of_a_tube_in_the_clamp(monkeypatch):
    low = lambda h, k, w, part: 1.03      # noqa: E731
    monkeypatch.setenv("HOST2_ALONG_FACT", "1")
    was = rack(monkeypatch, low, part="1")
    monkeypatch.setenv("HOST2_ALONG_FACT", "2")
    s = rack(monkeypatch, low, part="1")
    assert "palm left or right: nip 1.030, tip 1.030" in was and "palm left or right: tip 1.030" in s and "thumb passes" not in s      # nothing is said of it: a way named is a way taken
