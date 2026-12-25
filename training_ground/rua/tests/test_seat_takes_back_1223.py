"""HOST2_SEAT_TAKES_BACK: a thing set again into the seat where it stands has no mark 'must leave this seat first' (SlotAttach._blocked)."""
from types import SimpleNamespace as NS

import torch

from rua.host2.room import holds as HO

KEY = "rbf_50ml_1/SlotAttach"


def scene(att, mark):
    pr = NS(object_names=["vial", "tube"], attached=torch.tensor([[-1, att]]), _blocked=torch.tensor([[0, mark]]))
    return NS(env=NS(semantic_manager=NS(full_semantic_predicates={KEY: pr})), env_index=0), pr


def test_the_mark_goes_from_this_thing_only():
    ex, pr = scene(0, 0)
    old = pr._blocked
    assert HO.mark_off(ex, "tube", KEY) and pr._blocked.tolist() == [[0, -1]] and old.tolist() == [[0, 0]]
    assert not HO.mark_off(ex, "tube", KEY)


def test_it_stays_when_the_seat_does_not_hold_the_thing():
    for att, mark in ((-1, 0), (1, 0), (0, -1)):
        ex, pr = scene(att, mark)
        assert not HO.mark_off(ex, "tube", KEY) and pr._blocked.tolist() == [[0, mark]]
    ex, pr = scene(0, 0)
    assert not HO.mark_off(ex, "nobody", KEY) and not HO.mark_off(ex, "tube", "x/SlotAttach")


def test_made_in_inference_mode():
    with torch.inference_mode():
        ex, pr = scene(0, 0)
    assert HO.mark_off(ex, "tube", KEY) and pr._blocked.tolist() == [[0, -1]]


def test_the_rule_can_write_it_outside_inference_mode():
    """the helper's call runs inside inference mode, the rule's step may run outside: 12-23, every step after the first in the simulator failed"""
    ex, pr = scene(0, 0)
    with torch.inference_mode():
        assert HO.mark_off(ex, "tube", KEY)
        pr._blocked[0, 1] = 5
    pr._blocked[0, 1] = 0
    assert pr._blocked.tolist() == [[0, 0]]


def test_switch(monkeypatch):
    monkeypatch.delenv("HOST2_SEAT_TAKES_BACK", raising=False)
    assert not HO.takes_back()
    monkeypatch.setenv("HOST2_SEAT_TAKES_BACK", "1")
    assert HO.takes_back()
