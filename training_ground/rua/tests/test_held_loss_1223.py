"""HOST2_HELD_LOSS=1: what slips out of a hand is charged to the verb in which it slips (exam 12-23, icp k 161 judged OK, k 162 KNOCKED for its tube)."""
import types

import pytest

from rua.host2 import held_loss as HL, session as S2, step_session as SS

TUBE = "qtube50_2"


class Lab:
    """A tube that slides out of the right hand at 20 mm/s, falls after `falls_at` s and lies on the floor; None: it stands on something and stays."""

    def __init__(self, falls_at=1.5, held=False, held0=True):
        self.t, self.falls_at, self.held = 0.0, falls_at, held
        self.ad = types.SimpleNamespace(physics_dt=0.005, hands=lambda bs: ("left", "right"), holding=lambda bs, h: TUBE if self.held and h == "right" else None, hold=self.hold)
        self.bs = None
        self.ctx = {"collateral": {TUBE: {"loc": {"robot": "gripper"} if held0 else {"place": "bench"}}, "vial_1": {"loc": {"place": "bench"}}}}
        self.inner = types.SimpleNamespace(pose=lambda n: (self.at(), [0, 0, 0, 1]), tilt_deg=lambda q: 88.0 if self.falls_at is not None and self.t > self.falls_at else 2.0)

    def hold(self, bs, n):
        self.t += n * 0.005

    def at(self):
        if self.falls_at is None or self.held:
            return [0.0, 0.0, 0.94]
        return [0.0, 0.0, 1.1 - 0.02 * self.t if self.t <= self.falls_at else 0.02]


def test_the_scene_stands_until_the_tube_lies():
    lab = Lab()
    lab.hold(None, 100)                             # the 0.5 s every verdict waits: the tube still slides, upright, 1.09 m up ("set down" by the rule: the exam's OK)
    assert lab.at()[2] > 1.0 and lab.inner.tilt_deg(None) < 30
    r = HL.settle(lab)
    assert r["items"] == [TUBE] and r["still"] and lab.at()[2] == 0.02 and lab.inner.tilt_deg(None) > 30 and 1.0 <= r["waited_s"] <= 3.0


def test_nothing_waits_when_nothing_slipped():
    for lab in (Lab(held=True), Lab(held0=False)):
        assert HL.settle(lab) is None and lab.t == 0.0
    lab = Lab(falls_at=None)                         # set down on the bench: at rest, half a second, judged as before
    assert HL.settle(lab) == {"items": [TUBE], "waited_s": 0.5, "still": True}
    lab = Lab(falls_at=99.0)                         # it never comes to rest: the wait has an end
    assert HL.settle(lab) == {"items": [TUBE], "waited_s": HL.WAIT_S, "still": False}


def test_the_call_names_it():
    b = {"right": TUBE}
    assert HL.left(b, {}, {"control": "press", "hand": "left"}) == b
    assert HL.left(b, {}, {"control": "hand", "hand": "left"}) == b
    assert HL.left(b, {}, {"control": "hand", "hand": "right"}) == {} == HL.left(b, b, {"control": "press"}) == HL.left(b, {"left": TUBE}, {"control": "move", "hand": "right"})
    o = {"control": "press", "status": "contact", "left_hand": b}
    a = {"control": "press", "hand": "left", "xyz": [0.4, 0.0, 0.9]}
    t = SS.say(dict(a), o)
    assert f"the right hand no longer holds {TUBE}, which it held when this call began" in t
    assert "no longer holds" not in SS.say(dict(a), {k: v for k, v in o.items() if k != "left_hand"})


@pytest.mark.parametrize("v,waited", [("0", False), ("1", True)])
def test_the_verdict_reads_after_it(monkeypatch, v, waited):
    monkeypatch.setenv(HL.ENV, v)
    lab = Lab()
    seen = {}

    def readout():
        seen["tilt"] = lab.inner.tilt_deg(None)
        return {"success": seen["tilt"] < 30}
    s = types.SimpleNamespace(over="done", final_hold_s=0.5, ad=lab.ad, bs=None, ctx=lab.ctx, inner=lab.inner, _main=lambda f: f(), _readout=readout, _reward_at=lambda *a: None)
    cls = S2.TwoHandSession
    r = cls._final(s)
    assert r["success"] is not waited and ("held_loss" in r) is waited and r["final"] is True


def test_a_verb_begins_when_what_falls_beside_the_hand_lies(monkeypatch):
    import numpy as np
    lab = Lab(held0=False)
    lab.inner.scene = types.SimpleNamespace(containers={TUBE: TUBE, "far": "far"})
    lab.ad.grasp_w, lab._o0 = (lambda bs, h: np.array([0.1, 0.0, 1.1])), (lambda: np.zeros(3))
    speed = {"v": lambda k: 0.1 if k == TUBE and lab.t < 1.4 else 0.0}
    monkeypatch.setattr(HL, "_speed", lambda inner, k: speed["v"](k))
    r = HL.before(lab)
    assert r == {"items": [TUBE], "waited_s": 1.5} and lab.t >= 1.4
    t = lab.t
    assert HL.before(lab) is None and lab.t == t                                     # nothing moves: no step more
    speed["v"] = lambda k: 9.0
    assert HL.before(lab)["waited_s"] == HL.START_S                                  # it has an end (a shaker)
    lab.held = True
    assert "far" in HL.before(lab)["items"] and TUBE not in HL.before(lab)["items"]  # what a hand holds is not looked at
    lab.ad.grasp_w = lambda bs, h: np.array([5.0, 0.0, 1.1])
    assert HL.before(lab) is None                                                    # nor what moves elsewhere


# ---- 12-23: HOST2_HELD_LOSS_BY: what pressed on a thing just before it left the hand
class Pressed:
    """A hand with a tube, the scene's clock, and what presses on the tube now."""
    def __init__(self):
        self.sim_s, self.holds, self.f, self.on = 0.0, True, [0.0, 0.0, 0.0], []
        self.ad, self.bs = self, None
    def gripped(self, _bs, h): return "tube_1" if self.holds and h == "right" else None      # noqa: E704
    def pushed_by_else(self, _bs, _n): return self.f      # noqa: E704


def _run(monkeypatch, *parts):
    """parts: (seconds, force N, what presses, does the hand still grip)."""
    from rua.host2 import held_loss as HL
    from rua.skills import _in_hand as IH
    s = Pressed()
    monkeypatch.setattr(IH, "beside", lambda sess, n, f, **_k: list(sess.on))
    w = HL.Felt(s, {"right": "tube_1"})
    for secs, n, on, holds in parts:
        s.f, s.on, s.holds = [0.0, n, 0.0], on, holds
        for _ in range(int(round(secs / 0.02))):
            s.sim_s += 0.02
            w.sample()
    return w.before("tube_1")


def test_what_pressed_on_it_before_it_left_the_hand(monkeypatch):
    from rua.host2 import held_loss as HL
    b = _run(monkeypatch, (1.0, 0.0, [], True), (0.2, 2.14, ["waste_org_1"], True), (0.5, 0.0, [], False), (0.5, 9.0, ["bench"], False))
    assert b == {"by": ["waste_org_1"], "n": 2.14}                       # not the bench it fell on
    assert HL.by_words(b) == " (in the last 0.5 s in which the hand still gripped it, waste_org_1 pressed on it with up to 2.1 N)"
    assert _run(monkeypatch, (1.0, 0.0, [], True), (0.5, 0.0, [], False), (0.5, 9.0, ["bench"], False)) is None      # it slid out by itself: nothing said
    assert _run(monkeypatch, (0.2, 3.0, ["waste_org_1"], True), (1.0, 0.0, [], True), (0.5, 0.0, [], False)) is None      # long before
    assert _run(monkeypatch, (1.0, 0.1, ["waste_org_1"], True), (0.5, 0.0, [], False)) is None      # hardly a touch
    assert _run(monkeypatch, (0.3, 3.0, [], True), (0.5, 0.0, [], False)) is None      # something pressed, nobody knows what: nothing said
    assert HL.by_words(None) == ""


def test_the_answer_says_it_only_with_the_switch(monkeypatch):
    from rua.host2 import held_loss as HL
    from rua.host2 import step_session as SS
    out = {"status": "reached", "left_hand": {"right": "tube_1"}}
    a = {"control": "move", "hand": "right", "xyz": [0.1, 0.2, 1.0]}
    old, new = SS.say(dict(a), dict(out)), SS.say(dict(a), dict(out, left_by={"tube_1": {"by": ["waste_org_1"], "n": 2.14}}))
    assert "no longer holds tube_1, which it held when this call began" in old and "pressed" not in old
    assert "began (in the last 0.5 s in which the hand still gripped it, waste_org_1 pressed on it with up to 2.1 N)" in new and new.replace(" (in the last 0.5 s in which the hand still gripped it, waste_org_1 pressed on it with up to 2.1 N)", "") == old
    monkeypatch.setenv("HOST2_HELD_LOSS", "1"); monkeypatch.setenv("HOST2_HELD_LOSS_BY", "0")      # noqa: E702
    assert HL.on() and not HL.by_on()
    monkeypatch.setenv("HOST2_HELD_LOSS_BY", "1")
    assert HL.by_on()
    monkeypatch.setenv("HOST2_HELD_LOSS", "0")
    assert not HL.by_on()
