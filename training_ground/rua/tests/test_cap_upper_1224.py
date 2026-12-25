"""HOST2_CAP_UPPER_END: the higher end of a loose cap, however it lies."""
import inspect

import numpy as np

from rua.skills import _cap_upper as CU
from rua.skills import _facts as F

DOWN = {"lo": np.array([0.4, 0.1, 0.900]), "hi": np.array([0.4, 0.1, 0.927]), "axis": np.array([0.0, 0.0, 1.0])}          # open side down, as on a bottle
UP = {"lo": np.array([0.4, 0.1, 0.927]), "hi": np.array([0.4, 0.1, 0.900]), "axis": np.array([0.0, 0.0, -1.0])}


def test_the_higher_end(monkeypatch):
    monkeypatch.setenv(CU.ENV, "1")
    for c in (DOWN, UP):
        end, up = CU.ends(c)
        assert end[2] == 0.927 and up[2] == 1.0


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv(CU.ENV, raising=False)
    end, up = CU.ends(UP)
    assert end is UP["hi"] and up is UP["axis"]


def test_both_lines_ask_it():
    s = inspect.getsource(F)
    assert "safe(L, front_line, sess, c[\"c\"], float(at(sess, end)[2]), \"the loose cap\", own, False)" in s and "safe(L, space, sess, \"the loose cap\", end, up_, c[\"r\"], c[\"c\"], own, None)" in s
