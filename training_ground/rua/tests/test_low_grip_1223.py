"""HOST2_LOW_GRIP (rua/skills/_low_grip.py): the heights at which a closed hand stands beside a low knob on a level leaf."""
import inspect
import types

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F
from rua.skills import _low_grip as LG

KNOB = dict(grip={"c": np.array([0.629, 0.02, 1.234]), "ax": np.eye(3), "h": np.array([0.007, 0.011, 0.005])}, out=np.array([0.0, 0.0, 1.0]), proud=0.010, gap=0.0)


def told(monkeypatch, on="1", body=C, **over):
    monkeypatch.setenv(LG.SWITCH, on)
    monkeypatch.setattr(F, "at", lambda s, p: [float(x) for x in p]); monkeypatch.setattr(F, "way", lambda s, v, k=2: [round(float(x), k) for x in v]); monkeypatch.setattr(F, "closing", lambda s: body)
    return LG.line(None, dict(KNOB, **over))


def test_the_balances_top_door(monkeypatch):
    s = told(monkeypatch)
    assert "pinch 17 mm" in s and "beside this grip (z 1.229 to 1.239)" in s and "pinch 1.246 to 1.253" in s and "power" not in s
    assert 1.234 - 1e-3 * C.ends_shut()["pinch"] < 1.229 - 0.010                                             # with the grip point at the knob's middle the end would be 12 mm inside the leaf


def test_the_end_of_the_closing_is_where_value_minus_1_goes():
    """The simulator reads 27 mm after a pinch closed on nothing (88 of 88 in run4's lab 2): the pads at the joints' end, not at the table's smallest opening (0 mm)."""
    pads = lambda t: 1e3 * float(np.linalg.norm(C._pad("pinch", t, "thumb") - 0.5 * (C._pad("pinch", t, "index") + C._pad("pinch", t, "middle"))))      # noqa: E731
    assert abs(pads(1.0) - 27) < 1.5 and pads(0.8) < 2


def test_the_band_holds_what_it_says():
    for k, low, a, b in LG.bands(C, 1.229, 1.239):
        assert a < b and abs((a - 1e-3 * low) - 1.229) < 1e-9 and abs((b - 1e-3 * low) - 1.236) < 1e-9, k


def test_silent_where_it_does_not_apply(monkeypatch):
    assert told(monkeypatch, on="0") is None
    assert told(monkeypatch, out=np.array([-1.0, 0.0, 0.0])) is None                                          # a front door's handle
    assert told(monkeypatch, proud=0.040) is None and told(monkeypatch, proud=0.0) is None and told(monkeypatch, proud=None) is None
    assert told(monkeypatch, gap=0.02) is None and told(monkeypatch, grip=None) is None
    assert told(monkeypatch, body=types.SimpleNamespace(low_table=lambda: {})) is None                       # a body that does not know its digits' ends


def test_it_stands_behind_the_grips_own_line():
    s = inspect.getsource(F.door_lines)
    assert s.index("L.append(grip_line(sess, g))") < s.index("LG.line, sess, g") < s.index("At the asked opening the grip is at")
