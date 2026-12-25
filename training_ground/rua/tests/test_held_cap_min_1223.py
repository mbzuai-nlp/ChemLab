"""12-23: a held recap start is refused for a cap under HOST2_HELD_CAP_MIN_MM (the project's rule for the running training); 0 = the rule is off."""
import types

import pytest

from rua.host2.labtask import heldstart as HS


class Went(Exception):
    pass


def _ask(monkeypatch, mm, vc="recap"):
    monkeypatch.setattr(HS.NS, "wanted", lambda *a, **k: {"goals": [1], "of": (), "roots": [], "info": {"cap_mm": [mm, 12.0]}})

    class Boxes(dict):
        def __getitem__(self, k):
            raise Went                                     # past the rule: the search goes on

    inner = types.SimpleNamespace(scene=types.SimpleNamespace(containers=Boxes()))
    return HS._wanted(types.SimpleNamespace(_inner=lambda: inner), {"verb_class": vc, "item": "x"}, None, None)


def test_small_is_refused(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_CAP_MIN_MM", "50")
    assert "none held under 50 mm" in _ask(monkeypatch, 20.5)["why_not"]


@pytest.mark.parametrize("mm,vc,least", [(50.0, "recap", "50"), (62.0, "recap", "50"), (20.5, "uncap", "50"), (20.5, "recap", "0")])
def test_the_others_go_on(monkeypatch, mm, vc, least):
    monkeypatch.setenv("HOST2_HELD_CAP_MIN_MM", least)
    with pytest.raises(Went):
        _ask(monkeypatch, mm, vc)
