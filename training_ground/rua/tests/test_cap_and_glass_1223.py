"""HOST2_CAP_AND_GLASS: the thumb on a standing bottle, the fingers on its cap: not "holding nothing"."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import cap_and_glass as CG
from rua.host2 import step_session as SS


def sess(thumb, index, on=True):
    names = ["b", "b_cap", "x"]
    f = np.zeros((3, 3, 3))                                  # link, thing, xyz
    f[0, thumb[0]], f[1, index[0]] = [0, thumb[1], 0], [0, -index[1], 0]
    b = NS(obj_names=names, f_mat=f, si={"t": 0, "i": 1, "m": 2}, finger_links={"left": {"thumb": ["t"], "index": ["i"], "middle": ["m"]}, "right": {"thumb": [], "index": [], "middle": []}})
    return NS(bs=b, _in_body_frame=lambda g: {"cap": {"on": on}})


@pytest.fixture(autouse=True)
def switch(monkeypatch):
    from rua.skills import _facts as F
    monkeypatch.setenv(CG.ENV, "1")
    monkeypatch.setattr(F, "item", lambda s, n: {"cap": {"on": True}})


def test_thumb_on_the_bottle_fingers_on_its_cap_and_the_other_way_round():
    assert CG.each_on(sess((0, 14.0), (1, 11.0)), "left") == {"each_on": ["b", "b_cap"], "one_piece": "b"}
    assert CG.each_on(sess((1, 14.0), (0, 11.0)), "left") == {"each_on": ["b_cap", "b"], "one_piece": "b"}
    v = CG.each_on(sess((0, 14.0), (1, 11.0)), "left")
    assert SS.in_hand(v) == "its thumb on b, its fingers on b_cap; that cap is screwed on, so b with its cap is between them"


def test_not_for_a_loose_cap_a_light_touch_the_other_hand_or_another_thing(monkeypatch):
    assert CG.each_on(sess((0, 14.0), (1, 0.1)), "left") == {} == CG.each_on(sess((0, 14.0), (2, 9.0)), "left") == CG.each_on(sess((0, 14.0), (1, 9.0)), "right")
    s = sess((0, 14.0), (1, 9.0))
    s._in_body_frame = lambda g: {"cap": {"on": False}}
    assert CG.each_on(s, "left") == {}
    monkeypatch.setenv(CG.ENV, "0")
    assert CG.each_on(sess((0, 14.0), (1, 11.0)), "left") == {}


def test_two_pieces_of_a_cylinder_s_head_read_as_before():
    assert SS.in_hand({"each_on": ["the valve", "the regulator"]}) == "its thumb on the valve, its fingers on the regulator"
