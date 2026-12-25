"""(lab 2 k 170; HOST2_PRESS_ROOM): told "0.6 mm above its rim; that is in the release place", the thumb pressed, the tip rose 1.7 mm, the lab read 2.3 mm (2 at most): spilled."""
import types

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _tool_words as TW
from rua.tests import needs

NS = types.SimpleNamespace
STL = needs.build("matterix_tasks.chemlab_embodied.skills_tools")
IN = NS(top=0.150, floor=0.004, box=None, mouth_r=lambda: 0.007, r_in=lambda z: 0.007)


def tool(over_mm, name="dispense", ok=True, tilted=False):
    c = {"ok": ok, "work_local_mm": [0.0, 1.0, 150.0 + over_mm], "tilt_deg": 43.0}
    if tilted:
        c["container_tilted"] = {"inside": ok, "frame_local_mm": [0.0, 1.0, 150.0 + over_mm]}
    tu = NS(_in_act=False, name="pip", tool=None, full={}, verb="pipette", T=NS(interior=lambda t: IN), inner=NS(_work_check=lambda *a: c))
    return tu, NS(name=name, holder=NS(type_id="x", cid="boat", base_w=(0.5, 0.1, 0.9)), level_z=None)


@pytest.mark.parametrize("on, over, name, ok", [("0", 0.6, "dispense", True), ("1", 0.6, "dispense", False), ("1", -0.1, "dispense", True), ("1", -12.0, "dispense", True), ("1", 0.6, "tip", True)])
def test_the_place_is_called_right_as_it_must_be_before_the_press(monkeypatch, on, over, name, ok):
    monkeypatch.setenv("HOST2_PRESS_ROOM", on)
    for tilted in (False, True):
        o = TW.off_now(*tool(over, name, tilted=tilted), "release", "the tip's end")
        assert o["ok"] is ok
        assert ok or o["why"] == ["0.6 mm above the rim before the press (the lab reads it after the thumb's press, which can raise the tip by 2 mm, and takes it up to 2 mm above the rim then)"]


def test_a_release_that_was_made_is_told_in_the_labs_own_numbers(monkeypatch):
    monkeypatch.setenv("HOST2_PRESS_ROOM", "1")
    tu, ph = tool(2.3, ok=False)
    assert TW.off_now(tu, ph, "release", "", chk=tu.inner._work_check())["why"] == ["2.3 mm above the rim (2 at most)"]
    tu, ph = tool(1.5)
    assert TW.off_now(tu, ph, "release", "", chk=tu.inner._work_check())["ok"] is True


def test_the_line_of_the_place(monkeypatch):
    monkeypatch.setattr(F, "at", lambda _s, p: [round(float(c), 4) for c in p])
    sess = NS(inner=NS(scene=NS(containers={}, assets={})))
    tu, ph = tool(0.0)

    def said(on):
        monkeypatch.setenv("HOST2_PRESS_ROOM", on)
        return F._tool_place(sess, tu, ph, "the tip's end", 0.0, 0, 1)
    (a, ca), (b, cb) = said("0"), said("1")
    assert "between 20 mm below the rim and 2 mm above it, that is z 1.030 to 1.052" in a and np.allclose(ca, cb)
    assert "between 20 mm below the rim and the rim itself before the press (the lab reads it after the thumb's press, which can raise the tip by 2 mm, and takes it up to 2 mm above the rim then), that is z 1.030 to 1.050" in b
    assert a.split(", within ")[1] == b.split(", within ")[1]
