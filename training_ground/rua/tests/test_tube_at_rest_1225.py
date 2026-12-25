"""HOST2_TUBE_AT_REST: a gas tube asleep in a pose it cannot keep comes to rest before a verb's facts are measured."""
import math
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import tube_at_rest as TR

SPEC = {"verb": "transfer_solid", "args": ["bet_ref_alumina", "autosorb_tube_1"], "item": "tool_longspatula_characterization", "target": "autosorb_tube_1", "plan": {}}


def quat(deg):
    h = math.radians(deg) / 2
    return (math.sin(h), 0.0, 0.0, math.cos(h))


class Inner:
    """Tubes that lean over to `to` degrees in `takes` seconds once they are awake."""
    def __init__(self, to, takes=1.0, held=()):
        self.scene = NS(containers={c: c for c in to})
        self.to, self.takes, self.t, self.awake, self._held, self.holds = to, takes, 0.0, {}, set(held), 0
        self.a0 = {c: 0.15 for c in to}

    def pose(self, n):
        f = min(1.0, (self.t - self.awake[n]) / self.takes) if n in self.awake else 0.0
        return (0.0, 0.0, 0.9), quat(self.a0[n] + (self.to[n] - self.a0[n]) * f)

    def held(self, n):
        return n in self._held

    def hold(self, s):
        self.t += s
        self.holds += 1


def port(inner):
    return NS(_inner=lambda: inner, Q=None, body=None)


def sim(inner):
    return (lambda i, n: n not in inner.awake), (lambda i, n: inner.awake.setdefault(n, inner.t))


def test_named():
    assert TR.named(SPEC) == ["autosorb_tube_1"]
    assert TR.named({"args": ["autosorb_tube_2", "antonpaar_autosorb6100:tube_2"]}) == ["autosorb_tube_2"]
    assert TR.named({"args": ["bet_ref_alumina"]}) == [] == TR.named(None)


def test_lean():
    for d in (0.0, 0.15, 3.7, 90.0):
        assert TR.lean_deg(quat(d)) == pytest.approx(d, abs=1e-4)
    assert TR.lean_deg((0, 0, math.sin(0.4), math.cos(0.4))) == pytest.approx(0.0, abs=1e-6)      # turned about its own axis


def test_goes_over_and_is_told():
    i, seen = Inner({"autosorb_tube_1": 3.7, "autosorb_tube_2": 5.0}), {}
    out = TR._rest(port(i), SPEC, seen, sim(i))
    assert out["autosorb_tube_1"][:2] == [0.1, 3.7] or out["autosorb_tube_1"][:2] == [0.2, 3.7]
    assert "autosorb_tube_2" not in out and "autosorb_tube_2" not in i.awake
    assert out["waited_s"] >= 1.5 and i.t <= TR.WAIT_S
    n = i.holds
    i.awake.clear(); i.a0["autosorb_tube_1"] = 3.7                      # asleep again, where it was seen at rest
    assert TR._rest(port(i), SPEC, seen, sim(i)) == {} and i.holds == n      # once per place


def test_slow_start_is_waited_for():
    i = Inner({"autosorb_tube_1": 3.7}, takes=3.0)
    assert TR._rest(port(i), SPEC, {}, sim(i))["autosorb_tube_1"][1] == 3.7 and i.t <= TR.WAIT_S


def test_never_longer_than_wait():
    i = Inner({"autosorb_tube_1": 50.0}, takes=20.0)
    TR._rest(port(i), SPEC, {}, sim(i))
    assert i.t == pytest.approx(TR.WAIT_S)


def test_left_alone():
    for i, awake in ((Inner({"autosorb_tube_1": 3.7}, held=["autosorb_tube_1"]), False), (Inner({"autosorb_tube_1": 3.7}), True), (Inner({"bet_ref_alumina": 3.0}), False)):
        if awake:
            i.awake["autosorb_tube_1"] = -9.0
        assert TR._rest(port(i), SPEC, {}, sim(i)) == {} and i.holds == 0
    i = Inner({"autosorb_tube_1": 90.0}); i.a0["autosorb_tube_1"] = 90.0      # it lies: waiting does not stand it up
    assert TR._rest(port(i), SPEC, {}, sim(i)) == {} and i.holds == 0


def test_one_that_stays_says_nothing():
    i = Inner({"autosorb_tube_1": 0.2})
    assert TR._rest(port(i), SPEC, {}, sim(i)) == {} and i.holds > 0


def test_off_does_nothing(monkeypatch):
    p = NS(Q=NS(submit=lambda *a, **k: 1 / 0), body=(1,))
    monkeypatch.delenv(TR.SETTING, raising=False)
    assert TR.before_verb(p, SPEC, {}) == {}
    monkeypatch.setenv(TR.SETTING, "0")
    assert TR.before_verb(p, SPEC, {}) == {}
    monkeypatch.setenv(TR.SETTING, "1")
    assert TR.before_verb(p, {"args": ["bet_ref_alumina"]}, {}) == {}
    assert "ZeroDivisionError" in TR.before_verb(p, SPEC, {})["error"]      # a fault here never stops the verb


def test_before_the_snapshot_and_in_host_up():
    root = Path(TR.__file__).parents[3]
    s = (root / "rua/host2/labtask/host_side.py").read_text()
    s = s[s.index("def r_verb("):s.index("def _opening(")]
    assert s.index("TR.before_verb(") < s.index("self._snapshot(lt)") < s.index("sess.facts()")
    assert re.search(r"HOST2_TUBE_AT_REST=\$\{HOST2_TUBE_AT_REST:-[01]\}", (root / "rua/rl_lab/host_up.sh").read_text())
