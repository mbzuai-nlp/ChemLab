"""HOST2_LOW_ALL: how low a hand gets at a thing on a flat surface: of a way that does not get below its top every shape is named (run4's text of a 2 mL vial on its pad left out tip and nip)."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F


@pytest.fixture
def line(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "ring_top", lambda s, d: None)
    monkeypatch.setattr(F, "holder_top", lambda *a, **k: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)
    d = {"n": "v", "base": np.array([0.5, 0.2, 0.905]), "top": np.array([0.5, 0.2, 0.937]), "r": 0.006, "cap": None, "held": None, "tilt": 0.0}

    def f(on):
        monkeypatch.setenv("HOST2_LOW_ALL", on)
        monkeypatch.setenv("HOST2_LOW_OVER", "0")            # says the same in another form
        return F._low_line(NS(ad=None, bs=None, ctx={}), "vial", d)
    return f


def test_the_words(line):
    a, b = line("0"), line("1")
    print(b)
    assert "Not down into it" in a and "higher still" not in a
    out = re.search(r"fingers forward, palm left or right: ([^;.]*\d\.\d{3}[^;]*?)(;|\.$)", b.split("Not down into it")[1])[1]
    assert {"power", "pinch", "tip", "nip"} == set(re.findall(r"power|pinch|tip|nip", out)) and out.endswith("higher still)")
    assert re.sub(r" \((?:\w+)(?: and \w+)? higher still\)", "", b) == a                       # nothing else is changed


def test_it_is_true(line):
    """Each shape named so has its lowest height above the two that are given as numbers."""
    T, z = C.low_table(), lambda k: 0.905 + 1e-3 * T[k]["palm sideways" if "palm sideways" in T[k] else C.WAYS[0][0]]
    way = next(w for w, *_ in C.WAYS if F.LOW_WORDS.get(w, w) == "fingers forward, palm left or right")
    z = {k: T[k][way] for k in ("power", "pinch", "tip", "nip")}
    assert min(z["tip"], z["nip"]) >= max(z["power"], z["pinch"])
