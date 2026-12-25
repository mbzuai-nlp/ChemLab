"""an automatic walk to a station whose own door stands open into the middle of its line ends beside that door (HOST2_WALK_ASIDE)."""
import types

import numpy as np
import pytest

from rua.host2.labtask import assist as AS
from rua.host2.labtask import stand_clear as SCL
from rua.host2.room import setdown as SD
from rua.tests.test_setdown_1222 import FP, LINE, Body, leaf_room


def port(monkeypatch, room, free, on="1"):
    monkeypatch.setenv("HOST2_WALK_ASIDE", on)
    ad = Body()
    ad.footprint_m = lambda _bs: FP
    asked = []

    def shapes(_port, x, y, _f, beside=None):
        assert beside == AS.ASIDE_ROUND_M                       # the arms stand out of the body's rectangle
        asked.append((round(float(x), 3), round(float(y), 3)))
        return free(float(x), float(y))
    monkeypatch.setattr(SCL, "_shapes_free", shapes)
    monkeypatch.setattr(SD, "room_of", lambda _bs: room)
    st = dict(LINE, facing_yaw=0.0)
    sc = types.SimpleNamespace(STATE={"adapter": ad}, stations=lambda _i: {"s": st})
    return types.SimpleNamespace(SC=sc, body=[object()], _inner=lambda: None), asked, ad


def y_of(ad, u):
    return ad.frame_from_front(*LINE["origin_xy"], u, ad.v_default, 0.0, LINE["direction_xy"])[1]


def test_off_by_default(monkeypatch):
    p, asked, _ad = port(monkeypatch, leaf_room(45.0), lambda x, y: False, on="0")
    assert AS.walk_aside(p, "s") is None and not asked


def test_no_jointed_part_near_the_middle_of_the_line_as_always(monkeypatch):
    far = leaf_room(0.0)
    monkeypatch.setattr(SD, "meets", lambda *a, **k: [])
    p, asked, _ad = port(monkeypatch, far, lambda x, y: False)
    assert AS.walk_aside(p, "s") is None and not asked       # the shapes are not even asked


def test_the_real_shapes_pass_the_middle_as_always(monkeypatch):
    p, asked, _ad = port(monkeypatch, leaf_room(45.0), lambda x, y: True)
    assert AS.walk_aside(p, "s") is None and len(asked) == 3 * len(AS.ASIDE_IN_M)      # the middle and 20 mm to either side


def test_the_middle_passes_by_a_hair_is_not_clear(monkeypatch):
    """Lab 4's fridge door: free on paper by less than a millimetre, met 6 of 6."""
    y0 = y_of(Body(), 0.0)
    p, _asked, ad = port(monkeypatch, leaf_room(45.0), lambda x, y: y - y0 >= -0.001)
    u, _v = AS.walk_aside(p, "s")
    assert abs(u) == pytest.approx(0.02) and y_of(ad, u) > y0


@pytest.mark.parametrize("half, goes", [(0.0205, 0.10), (0.0105, 0.10), (0.001, 0.10)])
def test_no_place_with_that_much_room_the_best_there_is(monkeypatch, half, goes):
    ad0 = Body()
    at = y_of(ad0, 0.10)
    p, _asked, _ad = port(monkeypatch, leaf_room(45.0), lambda x, y: abs(y - at) <= half)
    assert AS.walk_aside(p, "s")[0] == pytest.approx(goes)


def test_more_room_goes_before_nearer(monkeypatch):
    """The middle has 10 mm, a place 0.20 m along has 20 mm: that one; without it the middle stays."""
    ad0 = Body()
    y0, y2 = y_of(ad0, 0.0), y_of(ad0, 0.20)
    p, _asked, _ad = port(monkeypatch, leaf_room(45.0), lambda x, y: abs(y - y0) <= 0.0105 or abs(y - y2) <= 0.0205)
    assert AS.walk_aside(p, "s")[0] == pytest.approx(0.20)
    p, _asked, _ad = port(monkeypatch, leaf_room(45.0), lambda x, y: abs(y - y0) <= 0.0105)
    assert AS.walk_aside(p, "s") is None


@pytest.mark.parametrize("side", (-1, 1))
def test_the_nearest_clear_place_on_either_side(monkeypatch, side):
    ad0 = Body()
    lim = side * (y_of(ad0, 0.12) - y_of(ad0, 0.0))
    p, _asked, ad = port(monkeypatch, leaf_room(45.0), lambda x, y: (y - y_of(ad0, 0.0)) * np.sign(lim) >= abs(lim))
    u, v = AS.walk_aside(p, "s")
    assert abs(abs(u) - 0.14) < 1e-9 and np.sign(y_of(ad, u) - y_of(ad, 0.0)) == np.sign(lim) and v == ad.v_default


def test_the_whole_last_leg_counts_not_only_its_end(monkeypatch):
    """A place that is free itself but cannot be come into straight is no place."""
    ad0 = Body()
    x_in = ad0.frame_from_front(*LINE["origin_xy"], 0.0, ad0.v_default, 0.0, LINE["direction_xy"])[0]
    p, _asked, ad = port(monkeypatch, leaf_room(45.0), lambda x, y: abs(x - x_in) < 0.02 or abs(y - y_of(ad0, 0.0)) > 0.22)
    assert abs(AS.walk_aside(p, "s")[0]) == pytest.approx(0.25)


def test_no_place_free_the_middle_as_always(monkeypatch):
    p, _asked, _ad = port(monkeypatch, leaf_room(45.0), lambda x, y: False)
    assert AS.walk_aside(p, "s") is None


def test_never_further_than_the_line_allows():
    assert max(abs(u) for u in AS.ASIDE_U_M) <= 0.40 and list(map(abs, AS.ASIDE_U_M)) == sorted(map(abs, AS.ASIDE_U_M))


def test_the_walk_asks_on_the_simulators_thread():
    """06:31: asked from the web server's thread there is no stage; every shape then counted as not free and lab 4's fridge door was not seen."""
    from pathlib import Path

    src = Path(AS.__file__).with_name("host_side.py").read_text()
    assert src.count("AS.walk_aside(") == 1 and ".Q.submit(lambda: AS.walk_aside(" in src


def walked(tmp_path, port):
    """one automatic walk through the host's own route, on the stand-in host -> (the verdict, where along the line the body was put)"""
    from rua.host2.labtask import standin_host as SH

    h = SH.StandInHost(port, str(tmp_path))
    ep = h.post("/rua/labtask/open", {"task": "l6_lab1_gc_monitored_ester", "start_station": "pads_bench"})["ep"]
    e = h.post("/rua/labtask/walk", {"ep": ep, "spec": {"verb_class": "base", "verb": "base", "args": ["pads_storage"], "station": "pads_storage", "instruction": "Move the robot to pads_storage."}})
    acts = [a.get("action", a) for a in h.EP["labtask"]["verbs"][-1]["actions"]]
    return e, [a.get("u_m") for a in acts if a.get("control") == "base"]


@pytest.mark.parametrize("on", ("0", "1"))
def test_without_a_simulator_a_walk_says_nothing(tmp_path, monkeypatch, capsys, on):
    """The run on the stand-in printed an AttributeError at every walk, and nothing was wrong."""
    from rua.host2.labtask import scene_port as SP

    monkeypatch.setenv("HOST2_WALK_ASIDE", on)
    e, _u = walked(tmp_path, SP.StandInPort())
    assert e["verdict"]["success"] is True and "walk aside" not in capsys.readouterr().out


def test_with_a_simulator_the_walk_still_asks_and_still_says_what_went_wrong(tmp_path, monkeypatch, capsys):
    from rua.host2.labtask import scene_port as SP

    p, asked = SP.StandInPort(), []
    p.Q = types.SimpleNamespace(submit=lambda f, *a, timeout=None: f(*a))
    monkeypatch.setattr(AS, "walk_aside", lambda _p, st: asked.append(st) or (0.2, 0.5))
    e, u = walked(tmp_path / "a", p)
    assert asked == ["pads_storage"] and e["verdict"]["success"] is True and u == [0.2]
    monkeypatch.setattr(AS, "walk_aside", lambda _p, st: 1 / 0)
    walked(tmp_path / "b", p)
    assert "walk aside: ZeroDivisionError" in capsys.readouterr().out


def test_the_rooms_own_port_cannot_be_made_without_the_simulators_thread():
    """so the line above is silent only where there is no simulator"""
    import inspect

    from rua.host2.room.port import RoomPort

    assert inspect.signature(RoomPort.__init__).parameters["Q"].default is inspect.Parameter.empty


def test_what_stands_beside_the_rectangle_is_asked_only_when_told(monkeypatch):
    import inspect

    assert inspect.signature(SCL._shapes_free).parameters["beside"].default is None and AS.ASIDE_ROUND_M > 0.1
