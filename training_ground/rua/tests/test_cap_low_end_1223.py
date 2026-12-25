"""HOST2_CAP_LOW_END, default 0: a named pinch band begins 2 mm over its low end; a thinner one is not named."""
from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.skills import _levels as LV
from rua.tests.test_talk_caps_1222 import scene


def named(monkeypatch, on, w=0.042, h=0.022):
    monkeypatch.setenv("HOST2_CAP_APART", "1")
    monkeypatch.setenv("HOST2_CAP_LOW_END", on)
    return {(n, s): (round(1e3 * (a - 1), 1), round(1e3 * (b - 1), 1)) for n, g in LV.ways(CL, dict(scene(w, h, True, lambda d: 0.0, z=1.0)))[0] for s, a, b in g}


def test_two_millimetres_up_for_pinch_only(monkeypatch):
    was, now = named(monkeypatch, "0"), named(monkeypatch, "1")
    assert {k: v for k, v in was.items() if k[1] != "pinch"} == {k: v for k, v in now.items() if k[1] != "pinch"}
    for k, (a, b) in was.items():
        if k[1] == "pinch":
            assert (k in now) == (a + 2.0 <= b) and (k not in now or now[k] == (a + 2.0, b)), k


def test_a_single_height_from_the_side_is_no_longer_named(monkeypatch):
    """"pinch z 1.208" of the uvasol bottle's 42 x 22 mm cap, palm to the side: 0 of 10"""
    k = lambda q: [x for x in q if x[1] == "pinch" and "left or right" in x[0]]      # noqa: E731
    was = named(monkeypatch, "0")
    assert k(was) and all(was[x][1] - was[x][0] <= 2.0 for x in k(was))
    low = named(monkeypatch, "1")
    assert all(low[x][0] == low[x][1] for x in k(low))


def test_a_body_without_the_table_keeps_its_heights(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_LOW_END", "1")
    assert LV.low_end(object(), "pinch") == 0.0 and LV.low_end(CL, "nip") == 0.0 and LV.low_end(CL, "pinch") == 0.002
