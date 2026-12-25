"""HOST2_CAP_SLIM=1: the helper lays no open cap on a thing too slim for the rays of its search (a cuvette, an NMR tube)."""
import math

import pytest

from rua.host2.labtask import cap_spot as CS
from rua.tests import test_cap_spot_1223 as T

lab = T.lab
CELL = {"base_offset_m": 0.0, "radius_m": 0.00625, "height_m": 0.045}


def _with_cells(lab, monkeypatch, at):
    monkeypatch.setitem(T.SPEC, "cell", CELL)
    for i, xy in enumerate(at):
        lab.assets[f"cell_{i}"] = "cell"
        lab.poses[f"cell_{i}"] = ((*xy, 0.90), (0, 0, 0, 1))


def test_a_cuvette_between_the_rays(lab, monkeypatch):
    """The place chosen without it, then a cuvette put there between two rays: without the switch the cap is laid on it."""
    monkeypatch.delenv(CS.SLIM_ENV, raising=False)
    (x, y, _z), _why = CS.find(lab.port, "b1", "bottle")[0]
    rc = T.SPEC["c"]["radius_m"]
    hidden = next(((x + d * math.cos(a), y + d * math.sin(a)) for d in (0.024, 0.025, 0.026) for a in [k * math.pi / 32 for k in range(64)]
                   if all(max(abs(px - x - d * math.cos(a)), abs(py - y - d * math.sin(a))) > 0.0063
                          for px, py in [(x, y)] + CS._disc(x, y, 0.6 * rc) + CS._disc(x, y, rc + 0.004) + [q for r in (rc + 0.012, rc + 0.028, rc + 0.045) for q in CS._disc(x, y, r, 16)])), None)
    assert hidden is not None and math.dist(hidden, (x, y)) < rc
    _with_cells(lab, monkeypatch, [hidden])
    assert CS.find(lab.port, "b1", "bottle")[0][0][:2] == pytest.approx((x, y))              # as it was in run4: on the cuvette
    monkeypatch.setenv(CS.SLIM_ENV, "1")
    got = CS.find(lab.port, "b1", "bottle")[0]
    assert math.dist(got[0][:2], hidden) >= rc + CELL["radius_m"] + CS.SLIM_GAP_M - 1e-9
    assert "on every side" not in got[1] or math.dist(got[0][:2], hidden) >= rc + CELL["radius_m"] + CS.ALL_ROUND_M - 1e-9


def test_nothing_slim_nothing_changed(lab, monkeypatch):
    monkeypatch.delenv(CS.SLIM_ENV, raising=False)
    was = CS.find(lab.port, "b1", "bottle")
    monkeypatch.setenv(CS.SLIM_ENV, "1")
    assert CS.find(lab.port, "b1", "bottle") == was
    monkeypatch.setenv(CS.SLIM_ENV, "0")
    assert CS.things(lab.port, "b1") == []


def test_heights_and_lying_things():
    up, lies = ((0.5, 0.0), (0.5, 0.0), 0.90, 0.945, 0.006), ((0.5, 0.0), (0.5, 0.18), 0.897, 0.903, 0.0025)
    assert CS.gap(0.5, 0.05, 0.90, [up]) == pytest.approx(0.044)
    assert CS.gap(0.53, 0.10, 0.88, [lies]) == pytest.approx(0.0275)                        # beside the middle of a tube on its side
    assert CS.gap(0.5, 0.0, 0.70, [up]) == math.inf and CS.gap(0.5, 0.0, 0.94, [up]) == math.inf      # the bench under it, a shelf at its top
