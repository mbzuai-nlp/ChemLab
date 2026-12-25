"""HOST2_UNCAP_TOUCH (a shut hand beside a cap has it only when it has touched it within the last 0.5 s, or holds another thing) and HOST2_CAP_ROUND_NECK (a cap that hangs round the
neck of its container is on the mouth).  The cases are run3's: k 98 (a tube's cap on the rack, 48 mm from a shut hand that touches nothing), k 43 (a cap that hangs on two finger tips with 0.13 N),
k 223 (an NMR tube's cap upside down round the tube)."""
import json
import os
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

from rua.skills import _in_hand as IH
from rua.skills import _reward as RW
from rua.skills.uncap import judge as J

ROOT = pathlib.Path(__file__).resolve().parents[2]


class Hands:
    """Two hands; n: {hand: N on the cap}, other: {hand: what it grips}."""

    def __init__(self):
        self.n, self.other, self.feels = {}, {}, True

    def hands(self, bs):
        return ("left", "right")

    def part_forces_w(self, bs, h, name):
        return {"thumb": np.array([0.0, 0.0, self.n.get(h, 0.0)]), "index": np.zeros(3), "palm": np.zeros(3)} if self.feels else None

    def gripped(self, bs, h):
        return self.other.get(h)


def sess():
    return types.SimpleNamespace(ad=Hands(), bs=None, sim_s=0.0)


def later(s, w, secs):
    for _ in range(round(secs / 0.02)):
        s.sim_s += 0.02
        w.sample()


def test_what_a_hand_has_is_what_it_touched_a_moment_ago(monkeypatch):
    monkeypatch.setattr(IH, "TOUCH", True)
    s = sess()
    w = IH.touch(s, "t_cap")
    assert not w.has("left") and not w.has("right")                 # nothing of it on the cap: no hand has it, however near
    s.ad.n = {"left": 0.0015}                                       # as light as an NMR tube's cap
    later(s, w, 0.1)
    assert w.has("left") and not w.has("right")
    s.ad.n = {}
    later(s, w, 0.4)
    assert w.has("left")                                            # let go less than half a second ago
    later(s, w, 0.2)
    assert not w.has("left")
    s.ad.other = {"left": "t"}                                      # it holds the bottle, and the cap may lie on that
    assert w.has("left")
    s.ad.other = {"left": "t_cap"}
    s.ad.n = {"left": 3.0}
    assert w.has("left")


def test_no_watch_without_the_setting_or_without_the_sense(monkeypatch):
    s = sess()
    monkeypatch.setattr(IH, "TOUCH", False)
    assert IH.touch(s, "t_cap") is None
    monkeypatch.setattr(IH, "TOUCH", True)
    s.ad.feels = False
    assert IH.touch(s, "t_cap") is None


def verdict(monkeypatch, touch_n, held=False, watch=True, near=True, grips=None, shut=True):
    from rua.isaac import observe as OB
    monkeypatch.setattr(IH, "TOUCH", True)
    s = sess()
    s.ad.n, s.ad.other = {"left": touch_n}, {"left": grips}
    monkeypatch.setattr(OB, "finger_width", lambda inner: 0.01 if shut else 0.12)
    monkeypatch.setattr(J, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(J, "turned_here", lambda *a: True)
    monkeypatch.setattr(J, "cap_on_mouth", lambda inner, n: False)
    monkeypatch.setattr(J, "_cap_state", lambda inner, n: {"cap_on": False, "cap_body": "t_cap", "cap_xyz": [0.0, 0.0, 1.0], "cap_gripped": False, "cap_twist_deg": 0.0})
    inner = types.SimpleNamespace(held=lambda n: held and n == "t_cap", where=lambda n: ({"place": "bench"}, "", {}), pose=lambda n: ([0, 0, 1.0], [0, 0, 0, 1.0]), tilt_deg=lambda q: 0.0)
    c = {"container": "t", "where0": {"place": "bench"}, "tcp_world": [0.0, 0.0, 1.048 if near else 1.2], "tcp_hand": "left"}
    if watch:
        c["cap_touch"] = IH.touch(s, "t_cap")
        later(s, c["cap_touch"], 0.6)
    return J.check(inner, c)["code"]


@pytest.mark.parametrize("kw, old, new", [
    (dict(touch_n=0.0), "CAP_IN_HAND", "OK"),                                  # k 98
    (dict(touch_n=0.1342), "CAP_IN_HAND", "CAP_IN_HAND"),                      # k 43
    (dict(touch_n=0.0, grips="b"), "CAP_IN_HAND", "CAP_IN_HAND"),
    (dict(touch_n=0.0, held=True), "CAP_IN_HAND", "CAP_IN_HAND"),              # a hand holds it: not asked
    (dict(touch_n=5.0, near=False), "OK", "OK"),                               # it only takes verdicts away
    (dict(touch_n=5.0, shut=False), "OK", "OK"),
])
def test_the_verdicts(kw, old, new, monkeypatch):
    assert verdict(monkeypatch, watch=False, **kw) == old and verdict(monkeypatch, watch=True, **kw) == new


def on_mouth(monkeypatch, z, x=0.0, tilt=180.0, r=0.0034, h=0.013, own_r=0.0025, own_h=0.178):
    """An NMR tube (0.178 m, 5 mm) with its foot at 0 and its cap, 13 mm high, with its open end at (x, z)."""
    a = np.radians(tilt)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    box = {"t": (np.array([0, 0, 0.5 * own_h]), np.eye(3), np.array([own_r, own_r, 0.5 * own_h])),
           "t_cap": (np.array([x, 0, z]) + R @ np.array([0, 0, 0.5 * h]), R, np.array([r, r, 0.5 * h]))}
    monkeypatch.setattr(RW, "item_box", lambda inner, n: box[n])
    return J.cap_on_mouth(None, "t")


@pytest.mark.parametrize("kw, off, on", [
    (dict(z=0.1755, tilt=177.0), False, True),                      # k 223: upside down round the tube, its top 2.5 mm under the rim
    (dict(z=0.1755, tilt=0.0), True, True),                         # loose on the mouth
    (dict(z=0.190, tilt=180.0), True, True),
    (dict(z=0.170, x=0.0095, tilt=90.0), False, False),             # beside the neck
    (dict(z=0.020, tilt=180.0), False, False),                      # far down the tube's side: another place
    (dict(z=0.0, x=0.05, tilt=0.0), False, False),                  # on the bench
])
def test_a_cap_round_the_neck_is_on_the_mouth(kw, off, on, monkeypatch):
    for value, says in ((0, off), (1, on), (2, on)):
        monkeypatch.setattr(J, "ROUND_NECK", value)
        assert on_mouth(monkeypatch, **kw) is says


def lies(monkeypatch, at, tilt, az, r=0.0035, h=0.013, own_r=0.0025, own_h=0.178):
    """The same tube, its cap's middle at (x, y, z over the rim), leaning by tilt toward az."""
    t, z = np.radians(tilt), np.radians(az)
    a = np.array([np.sin(t) * np.cos(z), np.sin(t) * np.sin(z), np.cos(t)])
    x = np.cross([0.0, 0.0, 1.0], a)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-9 else np.array([1.0, 0.0, 0.0])
    box = {"t": (np.array([0, 0, 0.5 * own_h]), np.eye(3), np.array([own_r, own_r, 0.5 * own_h])),
           "t_cap": (np.array([at[0], at[1], own_h + at[2]]), np.stack([x, np.cross(a, x), a], 1), np.array([r, r, 0.5 * h]))}
    monkeypatch.setattr(RW, "item_box", lambda inner, n: box[n])
    return J.cap_on_mouth(None, "t")


@pytest.mark.parametrize("at, tilt, az", [
    ((-0.0061, 0.0028, -0.0050), 103.9, -25),                       # an earlier version's trip, slot 85 k 183 after turn 2: judged OK, two turns later still there
    ((0.0050, 0.0, -0.009), 164, 180),                              # run2 slot26 k 164, the end of a done uncap
    ((0.0042, 0.0, -0.009), 155, 180),                              # run2 slot29 k 177, the same
])
def test_a_cap_with_its_middle_beside_the_neck_is_on_the_mouth_with_2(at, tilt, az, monkeypatch):
    monkeypatch.setattr(J, "ROUND_NECK", 1)
    assert lies(monkeypatch, at, tilt, az) is False
    monkeypatch.setattr(J, "ROUND_NECK", 2)
    assert lies(monkeypatch, at, tilt, az) is True


@pytest.mark.parametrize("kw", [
    dict(at=(0.060, 0.0, -0.200), tilt=0),                          # on the bench
    dict(at=(0.012, 0.0, -0.004), tilt=90, az=90),                  # level beside the tube at the rim's height, its side to it
    dict(at=(0.0065, 0.0, -0.030), tilt=0),                         # against the tube's side, well under the rim
    dict(at=(0.0, 0.0, 0.040), tilt=0),                             # held over the mouth
    dict(at=(0.027, 0.0, -0.006), tilt=0, r=0.012, h=0.010, own_r=0.014, own_h=0.060),            # a vial's cap laid down touching its vial, as high as the rim
    dict(at=(0.027, 0.0, -0.006), tilt=0, az=45, r=0.012, h=0.010, own_r=0.014, own_h=0.060),
    dict(at=(0.028, 0.0, -0.008), tilt=80, az=45, r=0.012, h=0.010, own_r=0.014, own_h=0.060),    # leaning at it
])
def test_a_cap_beside_stays_beside_with_2(kw, monkeypatch):
    for value in (0, 1, 2):
        monkeypatch.setattr(J, "ROUND_NECK", value)
        assert lies(monkeypatch, **dict(dict(az=0), **kw)) is False


def test_the_text_says_the_rule_that_is_on():
    code = ("import json; from rua.host2 import manual as M; from rua.xh import facts as XF; "
            "print(json.dumps({c: [XF.check_text(c), M.success_short(c, 'unitree_g1d_dex3')] for c in ('uncap', 'recap', 'pick', 'place')}))")
    def told(**kw):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HOST2_", "RUA_"))}
        return json.loads(subprocess.run([sys.executable, "-B", "-c", code], env=dict(env, PYTHONPATH=str(ROOT), **kw), capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    off, on = told(), told(HOST2_UNCAP_TOUCH="1")
    assert {c for c in off if off[c] != on[c]} == {"uncap"}
    assert "is open less than 35 mm and has touched it within the last 0.5 s" in on["uncap"][1] and "has touched" not in off["uncap"][1]
    assert on["uncap"][0].endswith("only when that hand has touched the cap within the last 0.5 s or holds something else.")
    both = told(HOST2_UNCAP_TOUCH="1", HOST2_HELD_STEADY="1", HOST2_HELD_STEADY_ALL="1")
    assert both["uncap"] == told(HOST2_HELD_STEADY="1", HOST2_HELD_STEADY_ALL="1")["uncap"]            # the one reading of every verb goes before it
