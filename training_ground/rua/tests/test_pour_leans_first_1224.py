"""HOST2_POUR_LEANS_FIRST: a short vessel that has room level and leaning over the receiver begins leaning; only the order of the places changes."""
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rua.host2.labtask import heldpour as HP  # noqa: E402

VIAL = dict(long=0.030, fat=0.006, z=0.030, r=0.004)              # a 2 mL vial
FRONT = dict(wide=0.0175, body=0.045)                             # the waste bottle's neck and body
CUVETTE, BOTTLE = dict(long=0.045, fat=0.007, z=0.045, r=0.005), dict(long=0.176, fat=0.043, z=0.176, r=0.02)


def ways(monkeypatch, on, runs=87.0, **k):
    monkeypatch.setenv("HOST2_POUR_LEANS_FIRST", on)
    h = HP.Held.__new__(HP.Held)
    for a, v in {**FRONT, **k}.items():
        setattr(h, a, v)
    return h.ways(runs)


@pytest.mark.parametrize("vessel", [VIAL, CUVETTE])
@pytest.mark.parametrize("held", ["0", "1"])
def test_a_short_vessel_begins_leaning_and_nothing_is_lost(monkeypatch, vessel, held):
    monkeypatch.setenv("HOST2_START_HELD", held)
    was, now = ways(monkeypatch, "0", **vessel), ways(monkeypatch, "1", **vessel)
    assert was[0][0] == 0.0 and was[0][2] is True
    assert now[0][0] == 30.0 and now[-1] == was[0] and now[:-1] == was[1:]


def test_a_long_vessel_and_a_vessel_without_a_leaning_place_stay_as_they_are(monkeypatch):
    assert ways(monkeypatch, "0", **BOTTLE) == ways(monkeypatch, "1", **BOTTLE)
    was = ways(monkeypatch, "0", runs=20.0, **VIAL)               # its liquid runs before 30 deg: only level is allowed
    assert was == ways(monkeypatch, "1", runs=20.0, **VIAL) and [w[0] for w in was] == [0.0]


def test_the_default_is_0_and_the_start_of_the_room_hands_it_on(monkeypatch):
    monkeypatch.delenv("HOST2_POUR_LEANS_FIRST", raising=False)
    assert HP.leans_first() is False
    s = (REPO / "rua/rl_lab/host_up.sh").read_text()
    assert "HOST2_POUR_LEANS_FIRST=${HOST2_POUR_LEANS_FIRST:-0}" in s
    assert subprocess.run(["bash", "-n", str(REPO / "rua/rl_lab/host_up.sh")]).returncode == 0
