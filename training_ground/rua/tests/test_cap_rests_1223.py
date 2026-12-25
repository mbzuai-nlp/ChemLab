"""HOST2_CAP_RESTS (an uncap's cap is put down only when it lies still on something that is no hand) and HOST2_UNCAP_SPILL (what ran out of the container
since the uncap opened it stays out).  The cases of the first are run4's: slot24 k 229 (2.4 N, 12 mm of air), slot21 k 212 (13 N, 45 mm).  No simulator."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rua.skills import _in_hand as IH
from rua.skills import _now as NW
from rua.skills.uncap import judge as J
from rua.skills.uncap import reward as RWD
from rua.tests.test_pick_spill_1222 import Inner as Vessel
from rua.tests.test_pick_spill_1222 import pc, rec  # noqa: F401 - pc: the build's own liquid model with a made-up tube
from rua.tests.test_rl_reward_1222 import boxes  # noqa: F401 - its scene of boxes
from rua.tests.test_uncap_touch_1223 import later, sess

ROOT = Path(__file__).resolve().parents[2]


def verdict(monkeypatch, rests=True, touch_n=0.0, air=0.0, v=0.0, quiet=0.0, **cs):
    """The judge's reading of a cap that no hand grips: a hand's force on it, the air under it, its speed; quiet: seconds since that force stopped."""
    from rua.isaac import observe as OB
    monkeypatch.setattr(IH, "TOUCH", False)
    monkeypatch.setattr(IH, "RESTS", rests)
    monkeypatch.setattr(IH, "speed", lambda inner, n: v)
    monkeypatch.setattr(OB, "finger_width", lambda inner: 0.12)
    monkeypatch.setattr(J, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(J, "turned_here", lambda *a: True)
    monkeypatch.setattr(J, "cap_on_mouth", lambda inner, n: cs.get("mouth", False))
    monkeypatch.setattr(RWD, "height_over_support", lambda inner, cap: air)
    monkeypatch.setattr(J, "_cap_state", lambda inner, n: {"cap_on": False, "cap_body": "t_cap", "cap_xyz": [0.0, 0.0, cs.get("z", 1.0)], "cap_gripped": False, "cap_twist_deg": 0.0})
    s = sess()
    s.ad.n = {"left": touch_n}
    inner = types.SimpleNamespace(held=lambda n: cs.get("held", False) and n == "t_cap", where=lambda n: ({"place": "bench"}, "", {}), pose=lambda n: ([0, 0, 1.0], [0, 0, 0, 1.0]), tilt_deg=lambda q: 0.0)
    c = {"container": "t", "where0": {"place": "bench"}, "tcp_world": [0.0, 0.0, 1.0], "tcp_hand": "left"}
    w = IH.touch(s, "t_cap")
    assert (w is not None) is rests
    if w is not None:
        later(s, w, 0.6)
        if quiet:
            s.ad.n = {}
            later(s, w, quiet)
        c["cap_rest"] = w
    return J.check(inner, c)


@pytest.mark.parametrize("kw, off, on", [
    (dict(touch_n=13.2, air=0.045), "OK", "CAP_IN_HAND"),              # slot21 k 212
    (dict(touch_n=2.35, air=0.012), "OK", "CAP_IN_HAND"),              # slot24 k 229
    (dict(touch_n=2.35, air=0.012, quiet=0.06), "OK", "CAP_IN_HAND"),  # one flicker of the contacts
    (dict(touch_n=2.35, air=0.012, quiet=0.3), "OK", "OK"),            # the hand has gone and it stays: it leans on something
    (dict(touch_n=2.35, air=0.0), "OK", "OK"),                         # it lies on the bench, a finger beside it
    (dict(touch_n=2.35, air=None), "OK", "OK"),                        # the scene cannot say what is under it
    (dict(air=0.1), "OK", "OK"),                                       # on a rack's top, no hand near (28 of 361)
    (dict(air=0.1, v=1.2), "OK", "CAP_MOVING"),                        # falling
    (dict(air=0.0, v=0.02), "OK", "OK"),
    (dict(touch_n=2.0, air=0.1, held=True), "CAP_IN_HAND", "CAP_IN_HAND"),
    (dict(touch_n=2.0, air=0.1, z=0.1), "CAP_DROPPED", "CAP_DROPPED"),
    (dict(v=1.0, mouth=True), "CAP_ON_MOUTH", "CAP_ON_MOUTH"),
])
def test_it_only_takes_verdicts_away(kw, off, on, monkeypatch):
    a = verdict(monkeypatch, rests=False, **kw)
    assert a["code"] == off and "cap_rest" not in a and "message" not in a
    r = verdict(monkeypatch, rests=True, **kw)
    assert r["code"] == on and r["success"] is (on == "OK")
    if off == "OK" and on == "CAP_IN_HAND" and not kw.get("quiet"):
        assert r["cap_in_hand"] is True and r["message"] == f"the left hand still touches the cap ({kw['touch_n']:g} N) and there are {1e3 * kw['air']:.0f} mm of air under it: it does not lie on anything yet"


def test_the_line_after_the_turn_says_the_same():
    d = {"air_mm": 45.0, "kept_by": ["quant_rack"], "kept_hand": "right"}
    assert NW._air(d) == "let go but not set down: the right hand still touches it, with 45 mm of air under it"
    assert NW._air(dict(d, kept_hand=None)).startswith("in no hand, lying on or hanging in quant_rack")


# ------------------------------------------------------------------------------------------------ HOST2_UNCAP_SPILL
def opened(monkeypatch, way, on=True, ml=10.0, **kw):
    """way: [(tilt, cap on?)] -> the spill reading after it, of a tube the uncap found closed."""
    from rua.skills import _spill as SP
    monkeypatch.setattr(SP, "UNCAP", on)
    inner = Vessel(tilt=way[0][0], held=False, cap=way[0][1])
    ctx = {"plan": rec(ml=ml, capped=True, **kw)}
    w = ctx["spill_watch"] = SP.watch_opened(inner, "t", ctx)
    for t, c in way[1:]:
        inner.tilt, inner.cap = t, c
        if w is not None:
            w.sample()
    return SP.spill(inner, "t", ctx) if on else None


def test_what_ran_out_since_it_is_open_stays_out(pc, monkeypatch):  # noqa: F811
    up, lies = (0.0, False), (90.0, False)
    assert opened(monkeypatch, [(0.0, True), up])["spills"] is False                       # opened standing
    assert opened(monkeypatch, [(90.0, True), (0.0, True), up])["spills"] is False         # lay closed, set up, then opened: nothing is lost
    a = opened(monkeypatch, [(90.0, True), lies, up])                                      # opened lying, then set up
    assert a["spills"] and a["before"] and a["tilt_max_deg"] == 90.0 and a["runs_out_ml"] > 5.0
    assert opened(monkeypatch, [(0.0, True), up, lies, up])["spills"]                      # opened standing, thrown over, set up
    assert opened(monkeypatch, [(90.0, True), lies]) and opened(monkeypatch, [(90.0, True), lies, up], ml=0.0) is None      # an empty one loses nothing


def test_an_uncap_that_spilled_is_not_done(pc, monkeypatch):  # noqa: F811
    for on, code in ((True, "SPILLS"), (False, "OK")):
        monkeypatch.setattr(J, "UNCAP_SPILL", on)
        sp = opened(monkeypatch, [(90.0, True), (90.0, False), (0.0, False)])
        monkeypatch.setattr(J, "spill", lambda *a, sp=sp: sp)
        r = verdict(monkeypatch)
        assert r["code"] == code and ("spill" in r) is on
        if on:
            assert r["message"].startswith("tilted 90 deg since its cap is off, ") and r["message"].endswith(" of its 10 mL ran out")


@pytest.mark.parametrize("righted", [False, True])
def test_the_pay_reads_what_the_judge_reads(righted, monkeypatch):
    """Opened while it lies and set up again: never worth more than the closed one that lies; opened standing and thrown over: less than before."""
    from rua.tests.test_reward6_1223 import _lying
    gone = {"spills": True, "holds_ml": 10.0, "runs_out_ml": 10.0}
    f = _lying(monkeypatch, on=righted, begins=90.0)
    lay = f(90.0)
    v = [f(90.0, tw=451.0, on=False, spill=gone), f(0.0, tw=451.0, on=False, spill=gone, cap_in_hand=False)]
    assert v == ([0.0, 0.0] if righted else [0.2, 0.2]) and (not righted or max(v) <= lay)
    assert f(0.0, tw=451.0, on=False, cap_in_hand=False) == pytest.approx(0.925 if righted else 0.9)
    f = _lying(monkeypatch, on=righted, begins=0.0)
    f(0.0)
    done = f(0.0, tw=451.0, on=False, cap_in_hand=False)
    fell = f(90.0, tw=451.0, on=False, spill=gone)
    assert done == 0.9 and fell == 0.2 == f(0.0, tw=451.0, on=False, spill=gone, cap_in_hand=False)      # standing it up again earns nothing
    assert f(90.0, tw=451.0, on=False, spill=dict(gone, runs_out_ml=2.5)) == pytest.approx(0.35)


def said(**env):
    code = ("import json; from rua.skills.uncap import PACK; from rua.xh import facts as XF; from rua.host2 import manual as M\n"
            "print(json.dumps([PACK.codes, XF.check_text('uncap'), M.success_short('uncap', 'unitree_g1d_dex3')]))")
    e = {k: v for k, v in os.environ.items() if not k.startswith("HOST2_")}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(e, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", **env), timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_rule_says_it_only_with_the_switch():
    c0, a0, b0 = said()
    assert "CAP_MOVING" not in c0 and "SPILLS" not in c0 and "lies still" not in a0 + b0 and "runs out" not in a0 + b0
    c1, a1, b1 = said(HOST2_CAP_RESTS="1", HOST2_PICK_SPILL="1", HOST2_UNCAP_SPILL="1")
    for t in (a1, b1):
        assert "put down only when it lies still on something that is no hand" in t and "From the moment its cap is off" in t and "{" not in t and "SPILLS" in t
    assert {"CAP_MOVING", "SPILLS"} <= set(c1)
    assert said(HOST2_UNCAP_SPILL="1")[0] == c0                        # it needs the switch of the picks' and places' spill


def test_the_switches_reach_the_simulators_and_the_lists():
    from rua.rl_lab import fleet

    s = fleet.start_script()                                   # (in a frozen version: the live repo's, tests/conftest.py)
    assert "HOST2_CAP_RESTS=${HOST2_CAP_RESTS:-0}" in s and "HOST2_UNCAP_SPILL=${HOST2_UNCAP_SPILL:-0}" in s
    assert 'if cls == "uncap" and os.environ.get("HOST2_UNCAP_SPILL", "0") == "1":' in (ROOT / "rua/host2/labtask/expand.py").read_text()
