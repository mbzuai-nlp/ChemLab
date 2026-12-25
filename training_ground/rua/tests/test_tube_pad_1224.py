"""Parr's new k 190 (the room with the reactor on the bench): the pad the hose ends stand on, by what it is, in every line."""
import pytest

from rua.host2 import manual as M

S = "+x 55 mm (tool_rack_fume_hood), -x 57 mm (stub_pad_fume_hood), +x-y 62 mm (tool_rack_fume_hood)"


@pytest.mark.parametrize("on,says", [("1", "-x 57 mm (the pad of the tube ends),"), ("0", "-x 57 mm (stub_pad_fume_hood),")])
def test_the_pad_of_the_tube_ends(monkeypatch, on, says):
    monkeypatch.setenv("HOST2_TRUE_WORDS", on)
    assert says in M.agent_facts(S)
