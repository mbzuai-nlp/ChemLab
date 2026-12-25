"""HOST2_FLAT_ENDS: where the ends of thumb and finger are when a hand closes on a plate 2 mm thick; the setting off: the line as it was."""
import re

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F, _flat as FL, _flat_ends as FE
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there

ZS, Z0, Z1 = 0.905, 0.925, 0.927


def test_heights_against_the_hand_tries():
    """slot 68, 12-24 18:27 to 18:43: tip and pinch, palm down; the plate's middle at z 0.926."""
    def ok(shape, pitch, over_mid):
        q = FE.span(C, shape, pitch, 0.035, ZS, Z1)
        return q is not None and q[0] - 0.005 <= 0.926 + over_mid <= q[1]                     # the lowest height is told on the safe side (2 mm and the hand's own face)
    for shape, pitch, mm in (("tip", 15.0, 5), ("tip", 15.0, 2), ("tip", 20.0, 5), ("tip", 20.0, 2), ("pinch", 15.0, 16), ("pinch", 20.0, 10)):
        assert ok(shape, pitch, 1e-3 * mm), (shape, pitch, mm)                               # came up
    for shape, pitch, mm in (("tip", 0.0, 4), ("tip", 0.0, 0), ("tip", 0.0, 7), ("tip", 15.0, 8), ("tip", 30.0, 8), ("pinch", 0.0, 4), ("pinch", 15.0, 21), ("nip", 0.0, 4), ("nip", 15.0, 2),
                             ("nip", 15.0, -6), ("nip", 20.0, 5)):
        assert not ok(shape, pitch, 1e-3 * mm), (shape, pitch, mm)                           # stayed where it was


def test_words_say_the_side_the_hand_closes_on():
    s = FE.words(C, "xrd_holder_1", (0.050, 0.035), 0.0, ZS, Z0, Z1)
    a, b = s.split(" With the fingers left or right, on its 50 mm: ")
    assert "with the fingers forward, on its 35 mm: " in a and "tip 0.928 to 0.932, pinch 0.940 to 0.946" in a and "(nip and power at no height)" in a
    assert "tip 0.928 to 0.930" in b and "tip opens 51 mm" in b and "nip not so wide" in b and "pinch 0.9" not in b
    t = FE.words(C, "xrd_holder_1", (0.050, 0.035), 1.0, ZS, Z0, Z1)                            # as it lies in its tray
    a, b = t.split(" With the fingers left or right, on its 35 mm: ")
    assert "with the fingers forward, on its 50 mm: " in a and "tip 0.928 to 0.930" in a and "stand 31 mm apart, the edge there is 35 mm long" in a and "pinch 0.940 to 0.946" in b
    assert "53 deg off the fingers" in FE.words(C, "xrd_holder_1", (0.050, 0.035), 0.6, ZS, Z0, Z1)
    assert not re.search(r"should|better|use |try |cannot", s + t)


def test_along_its_long_side_as_by_hand():
    """12-24 18:46 to 18:49, the plate as the task lays it in the tray: tip 5 and 2 mm over its middle came up (4 of 4), pinch at 17, 19 and 24 mm did not (its two fingers pass beside the 35 mm edge)."""
    lo, hi = FE.span(C, "tip", 15.0, 0.050, ZS, Z1)
    assert lo <= 0.926 + 0.002 + 1e-9 <= hi and hi < FE.span(C, "tip", 15.0, 0.035, ZS, Z1)[1]
    assert FE.span(C, "nip", 15.0, 0.050, ZS, Z1) is None


@pytest.mark.parametrize("v", [None, "0", "1"])
def test_only_with_the_setting_and_only_a_thin_plate(monkeypatch, v):
    monkeypatch.delenv("HOST2_FLAT_ENDS", raising=False) if v is None else monkeypatch.setenv("HOST2_FLAT_ENDS", v)
    monkeypatch.setattr(F, "way", lambda sess, d_w, k=2: [round(float(c), k) for c in d_w])
    for thick, thin in ((0.002, True), (0.009, False)):
        monkeypatch.setattr(FL, "sides", lambda sess, d, h=thick: (0.050, 0.035, h, np.array([0.0, 1.0, 0.0])))
        assert (FE.line(None, "plate", {}, C, ZS, Z0, Z1) is not None) is (v == "1" and thin)
    monkeypatch.setattr(FL, "sides", lambda sess, d: None)
    assert FE.line(None, "vial", {}, C, ZS, Z0, Z1) is None


def test_a_body_without_the_tables_keeps_the_old_line(monkeypatch):
    monkeypatch.setenv("HOST2_FLAT_ENDS", "1")
    assert FE.line(None, "plate", {}, type("NoTables", (), {}), ZS, Z0, Z1) is None


def test_the_start_script_has_it_off():
    assert stands("HOST2_FLAT_ENDS")
