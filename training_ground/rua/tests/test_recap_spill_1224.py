"""HOST2_RECAP_SPILL: a recap whose open container was tilted in the step so far that some ran out is not done, by the reading a pick, a place and an uncap have
(skills/_spill.py); what ran out before it was closed is still known once it is; what an earlier step spilled does not count.  No simulator."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rua.skills import _fallen as FL
from rua.skills import _held_upright as HU
from rua.skills import _now as NOW
from rua.skills import _recap_spill as RS
from rua.skills import _spill as SP
from rua.skills.recap import judge as J
from rua.skills.recap import reward as RWD
from rua.tests.test_pick_spill_1222 import Inner as Vessel
from rua.tests.test_pick_spill_1222 import pc, rec  # noqa: F401 - pc: the build's own liquid model with a made-up tube

ROOT = Path(__file__).resolve().parents[2]
UP, LIES, SHUT, SHUT_LIES = (0.0, False), (90.0, False), (0.0, True), (90.0, True)


def step(monkeypatch, way, on=True, **kw):
    """way: [(tilt, cap on?)], the first as the step begins -> (vessel, ctx) after it."""
    monkeypatch.setattr(RS, "ON", on)
    inner = Vessel(tilt=way[0][0], held=False, cap=way[0][1])
    ctx = {"plan": rec(**kw), "container": "t"}
    w = ctx["spill_watch"] = RS.watch(inner, "t", ctx)
    for t, c in way[1:]:
        inner.tilt, inner.cap = t, c
        if w is not None:
            w.sample()
    return inner, ctx


def ran(monkeypatch, way, **kw):
    s = RS.spill(*[(i, "t", c) for i, c in [step(monkeypatch, way, **kw)]][0])
    return bool(s and s["spills"])


@pytest.mark.parametrize("way, lost", [
    ([UP, SHUT], False),
    ([UP, LIES, UP, SHUT], True),                      # tipped, stood up, closed: the case that passed
    ([UP, LIES, SHUT_LIES, SHUT], True),               # closed as it lay
    ([LIES, UP, SHUT], False),                         # it lay when the step began: an earlier step's loss
    ([LIES, UP, LIES, UP, SHUT], True),
    ([UP, SHUT, SHUT_LIES, SHUT], False),              # a closed one that falls loses nothing
    ([UP, SHUT, SHUT_LIES], False),
    ([UP, SHUT, UP, LIES, UP, SHUT], True),            # opened again in the step
    ([SHUT, UP, LIES, UP, SHUT], True),                # closed when the step began
])
def test_what_ran_out_while_it_was_open_in_this_step(pc, monkeypatch, way, lost):  # noqa: F811
    assert ran(monkeypatch, way) is lost
    assert not ran(monkeypatch, way, on=False) and not ran(monkeypatch, way, ml=0.0) and not ran(monkeypatch, way, ml=None)


def test_the_limit_is_the_one_of_a_pick_and_a_place(pc, monkeypatch):  # noqa: F811
    lim = SP.spill(Vessel(tilt=0.0), "t", {"plan": rec()})["from_deg"]
    assert not ran(monkeypatch, [UP, (lim - 1.0, False), UP, SHUT]) and ran(monkeypatch, [UP, (lim + 1.0, False), UP, SHUT])
    inner, ctx = step(monkeypatch, [UP, LIES, UP, (4.0, True)])
    a, b = RS.spill(inner, "t", ctx), SP.spill(Vessel(tilt=90.0), "t", {"plan": rec()})
    assert (a["runs_out_ml"], a["holds_ml"], a["from_deg"], a["tilt_max_deg"]) == (b["runs_out_ml"], b["holds_ml"], b["from_deg"], 90.0) and a["tilt_deg"] == 4.0 and a["before"]


def verdict(monkeypatch, inner, ctx, on=True, kept=None, turned=True):
    monkeypatch.setattr(J, "_cap_state", lambda i, n: {"cap_on": inner.cap, "cap_body": "t_cap"})
    monkeypatch.setattr(J, "_container_kept", lambda i, n, c: dict({"held": False, "tilt_deg": 0.0, "moved": False}, **(kept or {})))
    monkeypatch.setattr(J, "turned_here", lambda *a: turned)
    monkeypatch.setattr(J, "still_in_hand", lambda *a, **k: False)
    monkeypatch.setattr(J, "scene_name", lambda i, c: "t")
    monkeypatch.setattr(J.OO, "held_up", lambda i, n: None)
    return J.check_recap(inner, ctx)


def test_the_judge(pc, monkeypatch):  # noqa: F811
    i, c = step(monkeypatch, [UP, LIES, UP, SHUT])
    r = verdict(monkeypatch, i, c)
    assert (r["code"], r["success"], r["progress"]) == ("SPILLS", False, 0.5) and r["spill"]["spills"]
    assert r["message"].startswith("tilted 90 deg while its cap was off, ") and r["message"].endswith(" of its 10 mL ran out")
    assert verdict(monkeypatch, i, c, kept={"moved": True})["code"] == "CONTAINER_MOVED" and verdict(monkeypatch, i, c, turned=False)["code"] == "WAS_ON"      # the others first, as before
    i, c = step(monkeypatch, [UP, SHUT])
    r = verdict(monkeypatch, i, c)
    assert r["code"] == "OK" and "spill" not in r and "message" not in r
    i, c = step(monkeypatch, [UP, LIES, UP, SHUT], on=False)
    assert verdict(monkeypatch, i, c) == r                             # off: word for word as before


def test_the_reward_takes_an_uncaps_share_of_it(monkeypatch):
    import math

    class P:
        cfg = types.SimpleNamespace(screw_rad=math.pi)

    monkeypatch.setattr(RWD, "seat", lambda i, n: ([0.0, 0.0, 1.0], P()))
    monkeypatch.setattr(RWD, "cap_hand", lambda *a: (0.0, False, {}))
    monkeypatch.setattr(RWD.RW.CH, "scene_name", lambda i, c: "t")
    r = {"cap_on": True, "cap_xyz": [0.0, 0.0, 1.0], "cap_body": "t_cap", "container_tilt_deg": 0.0, "success": False, "code": "SPILLS"}
    val = lambda sp: RWD.phi(None, {"container": "t", "readout": dict(r, **({"spill": sp} if sp else {}))})["phi"]                       # noqa: E731
    all_, some = val({"spills": True, "holds_ml": 10.0, "runs_out_ml": 10.0}), val({"spills": True, "holds_ml": 10.0, "runs_out_ml": 2.5})
    assert val(None) == pytest.approx(0.9) == val({"spills": False}) and all_ == pytest.approx(0.18) and some == pytest.approx(0.9 * 0.35)


def reading(monkeypatch, inner, ctx, on=False, **of):
    from rua.skills import _facts as F
    monkeypatch.setenv(HU.ENV, "1")
    monkeypatch.setattr(F, "item", lambda s, n: {"n": "t"})
    s = types.SimpleNamespace(inner=inner, ctx=ctx, reward_mem={}, ad=object())
    d = {"kind": "recap", "on": on, "of": dict({"name": "t", "at": [0, 0, 1], "tilt": inner.tilt}, **of)}
    HU.add(s, d)
    return s, d


def test_the_line_says_what_ran_out_in_a_places_words(pc, monkeypatch):  # noqa: F811
    i, c = step(monkeypatch, [UP, LIES])
    s, d = reading(monkeypatch, i, c, hand="left")
    assert "; it is open: at this tilt " in HU.text(d, str) and "not measured" not in HU.text(d, str) and FL.lost(s, d, "t") and "held_up" not in d["of"]
    i.tilt = 0.0
    assert "; it is open: tilted 90 deg earlier in this step, " in HU.text(reading(monkeypatch, i, c)[1], str)
    i.cap = True
    t = HU.text(reading(monkeypatch, i, c, on=True)[1], str)
    assert t.startswith("; tilted 90 deg while it was open in this step, ") and "mL ran out (from " in t and "it is open" not in t
    s, d = reading(monkeypatch, *step(monkeypatch, [UP, UP]))
    assert HU.text(d, str) == "" and not FL.lost(s, d, "t")
    s, d = reading(monkeypatch, *step(monkeypatch, [UP, LIES], on=False))
    assert not FL.lost(s, d, "t")


def said(**env):
    code = ("import json; from rua.skills.recap import PACK; from rua.xh import facts as XF; from rua.host2 import manual as M\n"
            "print(json.dumps([PACK.codes, XF.check_text('recap'), M.success_short('recap', 'unitree_g1d_dex3')]))")
    e = {k: v for k, v in os.environ.items() if not k.startswith("HOST2_")}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(e, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", **env), timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_rule_says_it_only_with_the_switch():
    c0, a0, b0 = said()
    assert "SPILLS" not in c0 and "runs out" not in a0 + b0 and said(HOST2_PICK_SPILL="1") == [c0, a0, b0] and said(HOST2_RECAP_SPILL="1") == [c0, a0, b0]      # it needs the picks' and places' one
    c1, a1, b1 = said(HOST2_PICK_SPILL="1", HOST2_RECAP_SPILL="1")
    assert "SPILLS" in c1 and all("SPILLS" in t and "0.1 mL" in t and "{" not in t for t in (a1, b1))


def test_the_switch_reaches_the_simulators_and_the_lists():
    from rua.rl_lab import fleet

    assert "HOST2_RECAP_SPILL=${HOST2_RECAP_SPILL:-0}" in fleet.start_script() and "HOST2_RECAP_SPILL" in fleet.LISTS_OWN
    assert 'if cls == "recap" and os.environ.get("HOST2_RECAP_SPILL", "0") == "1":' in (ROOT / "rua/host2/labtask/expand.py").read_text()
    assert "_recap_spill.watch(inner, n, ctx)" in (ROOT / "rua/skills/uncap/scene.py").read_text() and callable(NOW.text)
