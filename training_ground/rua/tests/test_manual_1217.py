"""12-17 (manual an earlier check): what the model is told = what the code does.

Every number the general facts / the session text state is kept equal to the code's own constant, or to the literal in the code's
source (the build's Matterix is read as text: its modules need Isaac to import).  No simulator, no model call."""
from __future__ import annotations

from rua import where as WH
import inspect
import re
import sys
import tempfile
import types
from pathlib import Path

import pytest

from rua import api
from rua.xh import facts as F

REPO = Path(__file__).resolve().parents[2]
BUILD = Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/"
             "chemlab_embodied")
CR = {"on": True, "hand_stop_n": 20.0, "joint_stop_nm": [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0], "operate_n": 100.0,
      "held_slip_m": 0.005, "contact_flag_n": 5.0, "end_drift_m": 0.01}
INFO = {"body": "franka_panda_2f", "gripper": {"width_max_m": 0.08}, "cameras": {}}
ON = dict(INFO, contact_rule=CR, collateral_rule={"sync": True, "touch_margin_m": 0.02})


def text(cls=None, info=INFO, **kw):
    kw.setdefault("backend", "isaac")
    return F.describe(info, frame_mode="placeholder", perception_mode="truth", verb_class=cls, **kw)


# ------------------------------------------------------------------------------------------------ numbers = the code's


def test_numbers_of_the_checks():
    CH = pytest.importorskip("rua.isaac.checks")
    assert (F.TIP_KNOCK_DEG, F.KNOCK_MOVE_MM, F.KNOCK_TILT_DEG, F.TOUCH_MARGIN_M, F.CAP_FLOOR_Z_M, F.PRESS_HOLD_FRAC) == \
        (CH.TIP_KNOCK_DEG, CH.KNOCK_MOVE_MM, CH.KNOCK_TILT_DEG, CH.TOUCH_MARGIN_M, CH.CAP_FLOOR_Z_M, CH.PressWatch.HOLD_FRAC)
    src = inspect.getsource(CH.check_uncap)
    assert "math.dist(cs[\"cap_xyz\"], tcp) < 0.05" in src and "< 0.035" in src                 # CAP_IN_HAND as the text says


@pytest.mark.skipif(not BUILD.is_dir(), reason="the default build's Matterix source is not on this machine")
def test_numbers_of_the_build():
    g = (BUILD / "gestures.py").read_text()
    post = g[g.index("    def _press_post(self, gp: GesturePlan, end) -> dict:"):]
    post = post[:post.index("\n    def ", 10)]
    assert f'lat_ok = out["lateral_mm"] <= {F.PRESS_KEY_LATERAL_MM}' in post
    assert post.count(f"frac >= {F.PRESS_KEY_FRAC}") == 2 and "lat_ok = cov >= 0.5" in post     # the key's travel; the rocker
    assert 'contact = -2.5 <= out["end_past_face_mm"] <= 3.0' in post                          # a touch zone: stopped on the face
    assert 'out["pressed"] = bool(lat_ok and down)' in post                                    # travel AND the lateral rule
    pc = (BUILD / "pour_check.py").read_text()
    assert re.search(rf"^DROP_ML = {F.POUR_DROP_ML}$", pc, re.M)
    ex = (BUILD / "executor.py").read_text()
    assert f"elif tilt >= {F.PLACE_RULE_TILT_DEG}:" in ex and f"(tilt < {F.PLACE_RULE_TILT_DEG} or rel_tilt is not None)" in ex
    st = (BUILD / "skills_tools.py").read_text()
    assert "DOCK_CAPTURE_M, DOCK_CAPTURE_DEG = 0.025, 12.0" in st


# ------------------------------------------------------------------------------------------------ the general facts


def test_press_rule_is_the_panels_rule_not_60_percent():
    t = text("press")
    assert "60 %" not in t and "inside its footprint" not in t
    assert "its own travel reached 50 % AND" in t and "within 4 mm of the key's centre line" in t
    assert "KEY_MISSED" in t and "SHORT_PRESS" in t and "at least 90 % of that time" in t and "their order is not checked" in t
    assert "rocker" in t and "touch zone" in t.lower()


def test_collateral_text_says_what_the_code_judges():
    off, on = text("pick"), text("pick", ON)
    for t in (off, on):
        assert "tips over (> 30 deg)" not in t and "moves a few mm or more" not in t
        assert "tilted more than 15 deg no longer counts as standing at its place" in t and "within 5 mm and 5 deg of where it was" in t
        assert "still nearest its own place is not counted" in t and "ABSTAINED" in t and "NOT_HOSTED" in t
    assert "came within 20 mm of it" in on and "(DROPPED)" in on
    assert "came within 20 mm" not in off and "(DROPPED)" not in off            # the 'sync' part's rules only on a build that has it
    live = text("pick", ON, whole_task=True)
    assert "judged by the goal above alone" in live and "says the same: this step's own goal" in live      # 12-17: one field


def test_other_success_rules_name_their_codes():
    assert "NO_LIQUID_MODEL" in text("pour") and "up to 0.1 mL beside it is ignored" in text("pour")
    assert "POURED_FROM_TOO_HIGH" in text("pour")
    u = text("uncap")
    assert "not lower than 0.30 m" in u and "CAP_IN_HAND" in u and "CONTAINER_MOVED" in u and "NO_CAP" in u
    assert "STILL_HELD" in text("recap") and "CAP_OFF" in text("recap")
    c = text("connect")
    assert "none is left lying away" not in c and "STUB_LOOSE" in c and "WRONG_PORT" in c


# ------------------------------------------------------------------------------------------------ the session's own text


# ------------------------------------------------------------------------------------------------ a press step's facts
def fake_gestures(monkeypatch):
    G = types.ModuleType("matterix_tasks.chemlab_embodied.gestures")
    keys = {"tare": {"lo": [0.0, 0.0, 0.0], "hi": [0.016, 0.0115, 0.002], "travel": 0.0012},
            "power": {"lo": [0.030, 0.0, 0.0], "hi": [0.046, 0.0115, 0.002], "travel": 0.0012},
            "_meta": {"lo": None}}
    G._press_targets = lambda iid: keys if iid == "bal_1" else {}
    G._footprint_rect = lambda t: ([0, 1], ((t["lo"][0], t["hi"][0]), (t["lo"][1], t["hi"][1])))
    G.TIP_BLOCK_M = (0.018, 0.022)
    for name in ("matterix_tasks", "matterix_tasks.chemlab_embodied"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.gestures", G)
    monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "gestures", G, raising=False)
    return G


def test_tongs_facts_give_the_dock_numbers():
    src = (REPO / "rua/isaac/tongs_rua.py").read_text()
    assert "the scene's dock capture of their rack pose.\")" not in src and "dock_capture()[0] * 1e3" in src
