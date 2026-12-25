"""HOST2_STAND_TAKES (strict): one more look of the stand's own rule at the step at which the last finger leaves a tool that was inside the limits; everything else is the old slow look."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import stand_takes as ST
from rua.host2.session import TwoHandSession

DT, DEC = 1 / 120, 10
# what the room's module has under these names (stand_takes reads them there); a "quaternion" here is (lean in degrees)
DOCK_CAPTURE_M, DOCK_CAPTURE_DEG = 0.025, 12.0
T = NS(TOOLS={"pipette": NS(axis_local=(0.0, 0.0, 1.0))}, dot=lambda a, b: sum(x * y for x, y in zip(a, b)), quat_mat=lambda q: math.radians(q[0]),
       mat_vec=lambda m, v: (math.sin(m), 0.0, math.cos(m)))


class Ad:
    def __init__(self):
        self.grip, self.open, self.touch = {"left": "pip", "right": None}, {"left": 0.030, "right": 0.177}, {"left": 1.0, "right": 0.0}

    def hands(self, bs): return ("left", "right")
    def gripped(self, bs, s): return self.grip[s]
    def holding(self, bs, s): return None
    def opening(self, bs, s): return self.open[s]
    def part_forces_w(self, bs, s, n): return {"thumb": np.zeros(3), "index": np.array([0.0, self.touch[s] if n == "pip" else 0.0, 0.0]), "palm": np.zeros(3)}


class Inner:
    """The room's rule: undocked while held; docked when let go within 25 mm and 12 deg of its place."""

    def __init__(self, ad):
        self.tool_list = ["pip", "other"]
        self.scene = NS(tool_objs={"pip": (None, "pipette"), "other": (None, "pipette")})
        self.docked, self.at, self.looks = {"pip": False, "other": False}, {"pip": (0.005, 0.0), "other": (0.5, 0.0)}, []
        self.n = 0
        self.held = lambda n: n in ad.grip.values()

    def pose(self, n): return (self.at[n][0], 0.0, 0.0), (self.at[n][1],)
    def _dock_pose(self, n): return (0.0, 0.0, 0.0), (0.0,)

    def _dock_hook(self):
        for n in self.tool_list:
            self.looks.append((self.n, n))
            if self.held(n):
                self.docked[n] = False
            elif not self.docked[n] and self.at[n][0] < DOCK_CAPTURE_M and self.at[n][1] < DOCK_CAPTURE_DEG:
                self.docked[n] = True


OPEN = {"control": "hand", "hand": "left", "shape": "open"}
PINCH, CLOSE = {"control": "hand", "hand": "left", "shape": "pinch", "value": 1.0}, {"control": "hand", "hand": "left", "shape": "pinch", "value": -1.0}


def fall(left, off=0.005, lean=0.0):
    """Where the pipette is at step k when it is let go at step `left` at `off`: it falls."""
    return lambda k: (off + 0.5 * 9.81 * (max(0, k - left) * DT) ** 2, lean)


def play(monkeypatch, sw, way, grip_to, touch_to, a=OPEN, start=0, n=45, rate=0.0008, other=None, after=0):
    """One hand() call by a script: thumb and finger press on it until step grip_to, some finger touches it until touch_to, it is where way(k) says.  -> (docked at each step, the looks, the session)"""
    monkeypatch.setenv(ST.ENV, sw)
    ad = Ad(); inner = Inner(ad); proxy = NS(n=start, dec=DEC)
    s = NS(ad=ad, bs=None, inner=inner, proxy=proxy, bridges={}, TOOL_OFF_S=0.2, TOOL_STILL_M=0.003); seen = []

    def plain(render=False):
        k = plain.k; plain.k += 1
        ad.grip["left"], ad.touch["left"] = "pip" if k < grip_to else None, 1.0 if k < touch_to else 0.0
        inner.at["pip"] = (0.0, 0.0) if inner.docked["pip"] else way(k)
        if other:
            inner.at["other"] = other(k)
        proxy.n += 1; inner.n = proxy.n
        if proxy.n % DEC == 0:
            inner._dock_hook()
    plain.k = 0; proxy.step = plain
    inner.at["pip"] = way(0)
    TwoHandSession._bridge_stand(s)
    ST.begin(s, a)
    try:
        for _ in range(n):
            ad.open["left"] += rate; proxy.step(render=False); seen.append(dict(inner.docked))
    finally:
        ST.end(s)
    assert proxy.step is plain and s._lets_go is None
    for _ in range(after):
        proxy.step(render=False); seen.append(dict(inner.docked))
    return seen, inner.looks, s


def both(monkeypatch, *a, **k):
    return play(monkeypatch, "0", *a, **k), play(monkeypatch, "1", *a, **k)


@pytest.mark.parametrize("left", range(4, 24))
@pytest.mark.parametrize("a", [OPEN, PINCH])
def test_let_go_inside_is_taken_at_once_whenever(monkeypatch, left, a):
    seen, _, _ = play(monkeypatch, "1", fall(left), left, left, a)
    assert seen[left]["pip"] and seen[-1]["pip"]


def test_the_fault_with_0(monkeypatch):
    got = [play(monkeypatch, "0", fall(k), k, k)[0][-1]["pip"] for k in range(10, 20)]
    assert not all(got) and any(got)                               # as in run4: now and then, by the moment between two looks


# ---- everything else is the old slow look, step by step
SWING = lambda k: (0.030 if k < 11 else 0.015 if k < 18 else 0.040, 0.0)                    # noqa: E731  outside when let go, through the 25 mm, out again
LEANS = lambda k: (0.005 if k < 18 else 0.040, 20.0 if k < 11 else 3.0)                      # noqa: E731  too crooked when let go
LATE_IN = lambda k: (0.030 if k < 9 else 0.015 if k < 18 else 0.040, 0.0)                   # noqa: E731  comes inside in the very moment


@pytest.mark.parametrize("way", [SWING, LEANS, LATE_IN], ids=["outside", "crooked", "comes in as the finger leaves"])
@pytest.mark.parametrize("start", range(10))
def test_outside_the_limits_when_let_go_nothing_changes(monkeypatch, way, start):
    (s0, l0, _), (s1, l1, _) = both(monkeypatch, way, 10, 10, start=start)
    assert s0 == s1 and l0 == l1


@pytest.mark.parametrize("start", range(10))
def test_while_a_finger_touches_it_nothing_changes(monkeypatch, start):
    for grip_to, touch_to in ((99, 99), (10, 99)):                   # thumb and finger press on it to the end; one finger carries it off
        (s0, l0, _), (s1, l1, _) = both(monkeypatch, lambda k: (0.005 + 0.001 * k, 0.0), grip_to, touch_to, start=start)
        assert s0 == s1 and l0 == l1


@pytest.mark.parametrize("start", range(10))
def test_carried_out_by_the_last_finger_nothing_changes(monkeypatch, start):
    (s0, l0, _), (s1, l1, _) = both(monkeypatch, lambda k: (0.005 if k < 10 else 0.030, 0.0), 8, 14, start=start)
    assert s0 == s1 and l0 == l1


@pytest.mark.parametrize("start", range(10))
def test_another_tool_gets_no_look_of_its_own(monkeypatch, start):
    other = lambda k: (0.015 if 10 <= k < 17 else 0.040, 0.0)        # noqa: E731  it swings through its own place
    (s0, l0, _), (s1, l1, _) = both(monkeypatch, fall(12), 12, 12, start=start, other=other)
    assert [x["other"] for x in s0] == [x["other"] for x in s1] and [x for x in l0 if x[1] == "other"] == [x for x in l1 if x[1] == "other"]


def test_one_look_more_and_no_other(monkeypatch):
    (s0, l0, _), (s1, l1, _) = both(monkeypatch, fall(12), 12, 12)
    assert [x for x in l1 if x not in l0] == [(13, "pip")] and len(l1) == len(l0) + 1


def test_the_memory_of_the_closed_fingers_does_not_undo_it(monkeypatch):
    seen, _, _ = play(monkeypatch, "1", fall(11), 11, 11, rate=0.00001)      # the fingers hardly open: the old rule would call it held for 0.2 s more
    assert all(x["pip"] for x in seen[11:])


def test_gripped_again_after_the_call_it_goes_with_the_hand(monkeypatch):
    seen, _, s = play(monkeypatch, "1", fall(12), 12, 12)
    s.ad.grip["left"] = "pip"; s.inner._dock_hook()
    assert not s.inner.docked["pip"]


def test_no_other_call(monkeypatch):
    for a in (CLOSE, {"control": "move", "hand": "left"}, dict(OPEN, hand="right"), {"control": "base", "station": "x"}):
        (s0, l0, _), (s1, l1, _) = both(monkeypatch, fall(12), 12, 12, a)
        assert s0 == s1 and l0 == l1


def test_a_body_that_does_not_feel_and_two_hands_on_it(monkeypatch):
    monkeypatch.setattr(Ad, "part_forces_w", lambda self, bs, s, n: None)
    (s0, l0, _), (s1, l1, _) = both(monkeypatch, fall(12), 12, 12)
    assert s0 == s1 and l0 == l1
    monkeypatch.undo(); monkeypatch.setenv(ST.ENV, "1")
    ad = Ad(); ad.grip["right"] = "pip"; s = NS(ad=ad, bs=None, inner=Inner(ad), proxy=NS(n=0, dec=DEC, step=None)); ST.begin(s, OPEN)
    assert s._lets_go is None


def test_watch_writes_down_and_looks_not(monkeypatch):
    plain = play(monkeypatch, "0", fall(12), 12, 12)
    monkeypatch.setattr(ST, "WATCH", []); seen, looks, _ = play(monkeypatch, "0", fall(12), 12, 12)
    assert (seen, looks) == plain[:2] and [(r["tool"], r["inside"], r["taken"]) for r in ST.WATCH] == [("pip", True, False)]
    ST.WATCH.clear(); play(monkeypatch, "1", fall(12), 12, 12)
    assert [(r["inside"], r["taken"]) for r in ST.WATCH] == [(True, True)]
    ST.WATCH.clear(); play(monkeypatch, "1", SWING, 10, 10)
    assert [(r["inside"], r["taken"]) for r in ST.WATCH] == [(False, False)]
