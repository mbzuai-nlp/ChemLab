"""HOST2_CAP_PLACES, the place a task names for the open cap of its own vessel."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import cap_spot as C

TASK = "l6_lab1_acetanilide_campaign"


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv(C.PLACES, raising=False)
    assert C.own_place(TASK, "aniline_100ml") is None
    monkeypatch.setenv(C.PLACES, "0")
    assert C.own_place(TASK, "aniline_100ml") is None


def test_only_the_named_task_and_vessel(monkeypatch):
    monkeypatch.setenv(C.PLACES, "1")
    assert C.own_place(TASK, "aniline_100ml")["at"]
    assert C.own_place(TASK, "waste_aq_recryst")["at"]
    assert C.own_place(TASK, "bottle_100ml_1") is None and C.own_place("l6_lab4_plga_np_size", "aniline_100ml") is None and C.own_place(None, "aniline_100ml") is None


def test_rows_are_whole():
    rows = json.loads((Path(C.__file__).parent / "cap_places.json").read_text())
    for task, r in rows.items():
        for item, p in r.items():
            assert p["name"] and all(len(q) == 2 for q in p["at"]) and 0 < p.get("up_m", C.UP_M) <= 0.12, (task, item)


@pytest.mark.parametrize("up,found", [(0.10, True), (0.03, False)])
def test_height_asked(monkeypatch, up, found):
    """The surface 80 mm over the vessel's foot is taken only when the row says so."""
    monkeypatch.setattr(C, "lies", lambda *a, **k: 1.025)
    monkeypatch.setattr(C, "things", lambda *a: [])
    monkeypatch.setattr(C, "round_free", lambda *a: True)
    A = NS(_walled=lambda *a: False, _before_body=lambda *a: True, _hand_room=lambda *a, **k: True)
    of = ("b", 13.32, 0.977, 0.945, 0.028, 0.1, 0.029)
    at, no = C._best(None, A, of, [(0.178, 0.0, 13.4575, 1.09)], [0.0, 0.0, 0.0], {}, 0.0, None, [], None, "", (), up)
    assert bool(at) is found and (found or no["not_flat"] == 1)
