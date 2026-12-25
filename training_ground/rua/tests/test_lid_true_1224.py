"""HOST2_LID_TRUE: a cell's lid is told as the plate a hand can touch, and no height is named at which a digit stands on the glass"""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import cell_lid as LD
from rua.skills import _facts as F
from rua.skills import _levels as L


def _d(on=True):
    ax = np.array([0.0, 0.0, 1.0])
    return {"n": "cuvette_qs_1", "r": 0.0088, "spec": {"footprint_m": (0.0125, 0.0125)}, "tilt": 0.0,
            "cap": {"on": on, "axis": ax, "r": 0.0088, "h": 0.008, "p": np.array([0.5, -0.1, 0.939]), "c": np.array([0.5, -0.1, 0.943]), "lo": np.array([0.5, -0.1, 0.939]), "hi": np.array([0.5, -0.1, 0.947])}}


@pytest.fixture
def sess(monkeypatch):
    monkeypatch.setattr(LD, "of_item", lambda s, d: {"lid": 1})
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(v), 4) for v in p])
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(L, "levels", lambda s, c, skip: lambda r: 0.900)
    for n in ("HOST2_CAP_APART", "HOST2_CAP_LOW_END"):
        monkeypatch.setenv(n, "1")
    return types.SimpleNamespace(reward_mem={})


def test_off_as_before(sess, monkeypatch):
    monkeypatch.delenv("HOST2_LID_TRUE", raising=False)
    assert LD.plate(sess, _d()) is None
    assert F.cap_line(sess, "cuvette_qs_1", _d()).startswith("Its cap: 18 mm across, 8 mm tall")
    k = L._scene(sess, _d())
    assert (k["lo"], k["hi"], k["wide"]) == (0.939, 0.947, 0.0176) and "lid" not in k
    s = L.line(sess, _d(), "the cap")
    assert "tip z 0.952" in s and "plate" not in s


def test_on_the_plate(sess, monkeypatch):
    monkeypatch.setenv("HOST2_LID_TRUE", "1")
    assert LD.plate(sess, _d()) == pytest.approx((0.0125, 0.002))
    s = F.cap_line(sess, "cuvette_qs_1", _d())
    assert "12.5 x 12.5 mm and 2 mm thick, centred at [0.5, -0.1, 0.946] (z 0.945 to 0.947)" in s and "6 mm more of it are inside the cell" in s
    k = L._scene(sess, _d())
    assert (k["lo"], k["hi"], k["wide"], k["rim"]) == pytest.approx((0.945, 0.947, 0.0125, 0.945))
    s = L.line(sess, _d(), "the cap")
    assert "at no height in any of these ways" in s or "is at no height" in s
    assert "on the plate and on the glass under it together" in s and "tip z 0.938 to 0.949" in s


def test_off_its_cell_or_no_lid(sess, monkeypatch):
    monkeypatch.setenv("HOST2_LID_TRUE", "1")
    assert LD.plate(sess, _d(on=False)) is None                       # loose on the bench: as before
    monkeypatch.setattr(LD, "of_item", lambda s, d: None)
    assert LD.plate(sess, _d()) is None                               # every other cap
