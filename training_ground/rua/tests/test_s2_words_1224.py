"""words of the first messages of Parr's reactor room (S2), each with the text it was found in."""
import os
import types

import pytest

from rua.host2 import manual as M
from rua.skills import _rare as RA

LN = "Tube end stub_fume_hood_3 (at its rest place on its pad beside parr_4591): body origin = the centre of its nut's front face, now [0.436, -0.069, 0.906]; its axis (nut face -> free tube end) [-0.963, 0.269, -0.019]."


def _plug(held=None):
    return types.SimpleNamespace(homes={"stub_fume_hood_3": {"home": [0.443, -0.082, 0.905]}}, in_hand=held or {})


def test_a_tube_end_that_fell_over_is_not_at_its_rest_place(monkeypatch):
    """New k 66, 12-24 18:22."""
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    p, z = [0.436, -0.069, 0.906], [-0.963, 0.269, -0.019]
    t = RA._lies(LN, "stub_fume_hood_3", p, z, _plug(), {})
    assert t.startswith("Tube end stub_fume_hood_3 (fallen over, it lies on its side, 15 mm from its rest place): body origin") and "at its rest place" not in t
    assert RA._lies(LN, "stub_fume_hood_3", p, [0.05, 0.1, 0.99], _plug(), {}) == LN                      # it stands
    assert RA._lies(LN, "stub_fume_hood_3", p, z, _plug({"left": "stub_fume_hood_3"}), {}) == LN        # in a hand
    assert RA._lies(LN, "stub_fume_hood_3", p, z, _plug(), {"stub_fume_hood_3": {"seated": "parr_4591_vessel:gas_in"}}) == LN
    monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    assert RA._lies(LN, "stub_fume_hood_3", p, z, _plug(), {}) == LN


def test_the_tube_ends_by_what_they_are(monkeypatch):
    """New k 190: "-x 46 mm (stub_fume_hood_2/nut_2)", "lies on stub_pad_fume_hood" in a recap, which tells of no tube end."""
    from rua.skills import _now as N
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    s = "+x 33 mm (waste_pdc_spent), -x 46 mm (stub_fume_hood_2/nut_2), -x 125 mm (stub_fume_hood_3/tube)"
    assert M.agent_facts(s) == "+x 33 mm (waste_pdc_spent), -x 46 mm (the tube end stub_fume_hood_2), -x 125 mm (the tube end stub_fume_hood_3)"
    assert M.agent_facts("the free tube of stub_fume_hood_3, taken") == "the free tube of stub_fume_hood_3, taken"
    assert N._called("stub_pad_fume_hood") == "the pad of the tube ends"
    monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    assert "stub_fume_hood_2/nut_2" in M.agent_facts(s) and N._called("stub_pad_fume_hood") == "stub_pad_fume_hood"


@pytest.mark.parametrize("f", ["skills/_facts.py", "skills/scrape/facts.py"])
def test_a_tool_in_the_hand_stands_nowhere(f, monkeypatch):
    """New k 30, 32, 39, 189: "(the stand takes it when it is let go within 25 mm and 12 deg of where it stands)" of a tool in the hand."""
    import rua
    s = open(rua.__path__[0] + "/" + f).read()
    line = next(x for x in s.split("\n") if "At the end the tool is back in its stand and out of the hand" in x)
    say = lambda h, docked: eval(line[line.index('f"'):].rstrip(", )").rstrip(",") + "", {"os": os, "h": h, "tu": types.SimpleNamespace(docked0=docked)})      # noqa: E731,S307 - the line as it is written
    monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    assert "12 deg of where it stands)" in say("left", True) and "12 deg of where it stands now)" in say(None, True)          # (at 0 as it was)
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    assert "12 deg of its place there)" in say("left", False) and "12 deg of its place there)" in say("left", True)
    assert "12 deg of where it stands now)" in say(None, True) and "12 deg of where it stands)" in say(None, False)
