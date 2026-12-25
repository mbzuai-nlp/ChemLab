"""HOST2_TONGS_TIE: a crucible taken out of the furnace comes out in the jaws (rua/host2/tongs_out.py).  No simulator."""
import itertools
import random
import types

import pytest

from rua.host2 import furnace_place as FP
from rua.host2 import tongs_out as TO
from rua.isaac import tongs_rua as TG

FRONT = FP.CHAMBER["y"][0]


class _Inner:
    def __init__(self, v):
        self.v, self.hand, self.tongs_hold = v, None, {}

    def pose(self, n):
        return ((0.0, self.v, 0.3), (0.0, 0.0, 0.0, 1.0))

    def holding(self):
        return self.hand


class _Tongs:
    """tongs_rua.TongsUse with its own rule of the end (tongs_code) and none of its simulator."""

    def __init__(self, inner, verb="pick", instrument=FP.IID):
        self.inner, self.verb, self.obj, self.cid = inner, verb, "crucible_1", "crucible_1"
        self.kit = types.SimpleNamespace(instrument=instrument)
        self.ever_held, self.held, self.docked = False, False, True

    def sample(self):
        if self.held:
            self.ever_held = True
        elif self.obj in self.inner.tongs_hold:
            self.inner.tongs_hold.pop(self.obj)

    def readout(self, r):
        r = dict(r)
        jaws = self.obj in self.inner.tongs_hold
        ok, code = TG.tongs_code("pick", base_code=r.get("code"), base_success=bool(r.get("success")), ever_held=self.ever_held, tongs_held=self.held, tongs_docked=self.docked,
                                 tongs_off_dock_mm=0.0 if self.docked else 100.0, in_jaws=jaws, hand_holds=self.inner.hand == self.obj and not jaws, at_slot=False)
        b = r.get("code")
        r["own_success"], r["own_code"] = ok, code
        if r.get("success") and not ok:
            r["success"], r["code"] = False, code
        elif not r.get("success") and code != b:
            r["code"] = code
        return r


@pytest.fixture(autouse=True)
def frame(monkeypatch):
    monkeypatch.setattr(FP, "in_furnace", lambda inner, p: (0.0, float(p[1]), 0.0))


def _base(inner):
    ok = inner.hand == "crucible_1"
    return {"success": ok, "code": "OK" if ok else "PICK_FAILED"}


def _play(acts, v=0.0, **kw):
    """The same acts under the old check and the new: (old read-out, new read-out)."""
    out = []
    for new in (False, True):
        inner = _Inner(v)
        t = _Tongs(inner, **kw)
        if new:
            t = TO.watch(t)
        for a in acts:
            if a == "take tongs":
                t.held, t.docked = True, False
            elif a == "tongs back":
                t.held, t.docked = False, True
            elif a == "tongs dropped":
                t.held, t.docked = False, False
            elif a == "close":
                if t.held and inner.hand is None:
                    inner.tongs_hold["crucible_1"] = {}
            elif a == "open":
                inner.tongs_hold.pop("crucible_1", None)
            elif a == "hand on":
                if not inner.tongs_hold:
                    inner.hand = "crucible_1"
            elif a == "hand off":
                inner.hand = None
            elif a == "out":
                inner.v = FRONT - 0.10
            elif a == "in":
                inner.v = 0.0
            t.sample()
        out.append(t.readout(_base(inner)))
    return out


HONEST = ["take tongs", "close", "out", "open", "tongs back", "hand on"]


def test_the_step_as_it_is_meant():
    old, new = _play(HONEST)
    assert old == new and new["success"] and new["code"] == "OK"


@pytest.mark.parametrize("acts", [
    ["take tongs", "tongs back", "hand on", "out"],                                 # the tongs touched once, then the bare hand
    ["take tongs", "tongs back", "hand on"],                                        # the bare hand holds it, still inside
    ["take tongs", "close", "open", "tongs back", "hand on", "out"],                # the jaws closed round it once, and opened again inside
    ["take tongs", "tongs back", "out", "hand on"],                                 # pushed out onto the door, then picked up
    HONEST + ["in", "out"],                                                         # carried back in and out by hand
])
def test_paid_before_and_no_more(acts):
    old, new = _play(acts)
    assert old["success"] and old["code"] == "OK"
    assert not new["success"] and new["code"] == TO.CODE and new["own_code"] == TO.CODE and new["by_tongs"] is False and "jaws" in new["message"]


def test_put_back_and_taken_out_again_with_the_tongs_counts():
    old, new = _play(["take tongs", "tongs back", "hand on", "out", "in", "hand off"] + HONEST)
    assert old["success"] and new["success"]


def test_a_step_that_begins_outside_is_not_asked():
    old, new = _play(["take tongs", "tongs back", "hand on"], v=FRONT - 0.10)
    assert old == new and new["success"]


def test_another_furnace_and_a_place_are_left_alone():
    for kw in ({"instrument": "malvern_leneo"}, {"verb": "place"}):
        t = _Tongs(_Inner(0.0), **kw)
        s = t.sample
        assert TO.watch(t) is t and t.sample == s and not hasattr(t, "out")


def test_other_codes_keep_their_own():
    inner = _Inner(0.0)
    t = TO.watch(_Tongs(inner))
    inner.hand, t.ever_held = "crucible_1", True
    r = t.readout({"success": False, "code": "SPILLS"})
    assert not r["success"] and r["own_success"] is False and r["by_tongs"] is False


def test_only_stricter_in_20000_random_steps():
    rnd, acts, lost, both = random.Random(1224), ["take tongs", "tongs back", "tongs dropped", "close", "open", "hand on", "hand off", "out", "in"], 0, 0
    for i in range(20000):
        a = [rnd.choice(acts) for _ in range(rnd.randint(1, 14))]
        if i % 4 == 0:
            a = list(itertools.chain.from_iterable((x, rnd.choice(acts)) if rnd.random() < 0.15 else (x,) for x in HONEST))
        old, new = _play(a, v=rnd.choice([0.0, 0.0, FRONT - 0.1]))
        assert old["success"] or not new["success"], a
        lost, both = lost + bool(old["success"] and not new["success"]), both + bool(old["success"] and new["success"])
    assert lost > 100 and both > 500


def test_the_bare_hands_lift_is_not_paid():
    import inspect

    from rua.skills.pick import reward as R

    src = inspect.getsource(R.phi)
    assert 'r.get("by_tongs") is False' in src and src.index('by_tongs') < src.index('0.5 + 0.45 * lift')
