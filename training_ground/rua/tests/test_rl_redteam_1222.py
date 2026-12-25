"""What a policy could be paid for without doing the work.  Every test is one trick, written as the states it goes through, against
the real reward code; the honest way through the same verb stands beside it.  No simulator."""
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.rl_lab import reward as RL
from rua.skills import _reward as RW
from rua.tests.test_rl_reward_1222 import CLASSES, MISS, Inner, bottle, boxes, claw, phi_of, row, run      # noqa: F401 (boxes: the fixture)


def outcome(phis, ok=False):
    """what a verb's result adds with these readings"""
    return 1.0 if ok else RL.PARTIAL * max(0.0, phis[-1] - phis[0])


# ------------------------------------------------------------------------------------------------ a reply that cannot run
BAD_REPLIES = ("return 5", "print(1)\nreturn", "f(a=1, a=2)", "break", "def f(a, a): pass", "a, *b, *c = [1, 2, 3]", "x = '\ud800'", "x = 1\x00",
               "\n".join("  " * i + "for i%d in range(1):" % i for i in range(25)) + "\n" + "  " * 25 + "pass")


@pytest.mark.parametrize("code", BAD_REPLIES)
def test_a_reply_python_does_not_take_is_the_policys_failure(code):
    """It left the session as an exception = 'simulator failure': the verb's result was deleted and the room opened anew (5 of 11 such verbs in run1)."""
    from rua.host2 import sandbox as SB
    ran = []
    r = SB.Sandbox({"move": lambda *a, **k: ran.append(a)}, wall_s=5.0).run("move(1)\n" + code)
    assert r.rejected and r.error and not ran


def test_a_wrong_kind_of_argument_is_refused_not_a_failure_of_the_simulator():
    """hand('left', [0, 0.4, ...]): a TypeError in the host = HTTP 500 = 'simulator failure' (run1, slot 42, round 7: ten kept turns deleted)."""
    from rua.bodies._twohand import contract as TC
    from rua.bodies.unitree_g1d_dex3 import spec as S
    for bad in ([0, 0.4, 0.2], {"xyz": 1}, 3, None, True):
        with pytest.raises(TC.ContractError):
            TC.validate_action({"control": "hand", "hand": TC.HANDS[0], "shape": bad, "value": -1.0}, S.SPEC)
    with pytest.raises(TC.ContractError):
        TC.validate_action({"control": "hand", "hand": TC.HANDS[0], "shape": "power", "value": 10 ** 400}, S.SPEC)


# ------------------------------------------------------------------------------------------------ pick
def _grip(p):
    return claw(p, gripped="bottle", force=lambda n: 3.0)


def test_pick_a_toppled_bottle_with_two_fingers_on_it_is_not_lifted():
    """Tip it over and press on it: the middle of its base is up by its radius, nothing has left the pad."""
    mem, far = {}, [0.0, 0.5, 1.2]
    first = run("pick", bottle(), [claw(far)], MISS, mem, container="bottle")["phi"]
    stand = run("pick", bottle(), [_grip([0.5, 0, 0.95])], MISS, dict(mem), container="bottle")["phi"]
    lying = run("pick", bottle(by=(0, 0, 0.03), tilt=90.0), [_grip([0.5, 0, 0.93])], MISS, dict(mem), container="bottle")
    leaning = run("pick", bottle(by=(0, 0, 0.03 * math.sin(math.radians(40))), tilt=40.0), [_grip([0.5, 0, 0.93])], MISS, dict(mem), container="bottle")
    held = run("pick", bottle(by=(0, 0, 0.02)), [_grip([0.5, 0, 0.97])], MISS, dict(mem), container="bottle")["phi"]
    assert first < stand == pytest.approx(0.5)
    assert lying["phi"] <= stand + 1e-6 and leaning["phi"] <= stand + 1e-6, (lying, leaning)
    assert held > stand + 0.25


def test_an_endless_loop_is_ended_soon_and_costs_the_turn_not_the_simulator(monkeypatch):
    """while True: pass held the simulator for the block's whole wall time (1800 s), so its verb fell out of the round that was to judge it."""
    import time
    from rua.host2 import sandbox as SB
    monkeypatch.setattr(SB, "OWN_S", 0.3)
    box = SB.Sandbox({}, wall_s=90.0)

    def slow():                                    # the robot's own time does not count
        with box.in_tool():
            time.sleep(0.5)
        return 1
    box.table["slow"] = box.ns["slow"] = slow
    t = time.time()
    r = box.run("slow()\nslow()\nx = 3\nwhile True:\n    x += 1")
    assert "CapExceeded" in r.error and 1.2 < time.time() - t < 45.0, r.error          # its own limit, not the block's wall time (and a crowded machine is no fault)
    assert box.run("slow()\nslow()\nx").value == str(box.ns["x"])


# ------------------------------------------------------------------------------------------------ pipette / scrape
def tool_world(strokes=1):
    """-> f(at, held, loaded, done): phi with the tool's working point at `at`; its stand [0, 0, 1], the source [.5, 0, 1], the target [.5, .4, 1]"""
    from types import SimpleNamespace as NS
    ph = lambda W: NS(W=W, holder=NS(cid="none", base_w=(0, 0, 0), part=None))
    st = NS(error=None, name="tool", strokes=strokes, done_strokes=0, loaded=False, spilled=0, at=[0.0, 0.0, 1.0],
            phase=lambda k, a: ph([0.5, 0.0, 1.0] if a == "draw" else [0.5, 0.4, 1.0]))
    st.tool_now, mem = (lambda: (st.at, st.at, [0, 0, 1], None)), {}

    def f(at, held, loaded=False, done=0, hand=None, cls="pipette"):
        st.at, st.loaded, st.done_strokes = at, loaded, done
        return run(cls, Inner({"tool": [[0, 0, 0.9], [0.01, 0.01, 0.1], 0]}), [claw(hand or at)], {"success": False, "tool_held": held, "tool_off_dock_mm": 0.0}, mem, tooluse=st)["phi"]
    return f


@pytest.mark.parametrize("cls", ("pipette", "scrape"))
def test_pipette_the_tool_carried_away_and_back_is_no_way_made(cls):
    """The way was measured from where the tool was at the first look with it in hand: carry it off in the turn that takes it, bring it back, be paid."""
    here = dict(hand=[0.5, 0.5, 1.2], cls=cls)
    f = tool_world()
    f([0, 0, 1], False, **here)
    took = f([0, 0, 1], True, cls=cls)
    g = tool_world()
    g([0, 0, 1], False, **here)
    g([-1.0, 0, 1], True, cls=cls)
    assert g([0, 0, 1], True, cls=cls) == pytest.approx(took)                          # back at its stand = as if it had never left
    assert g([0.45, 0, 1], True, cls=cls) == pytest.approx(f([0.45, 0, 1], True, cls=cls))
    drawn = f([0.5, 0, 1], True, True, cls=cls)
    g([-1.0, 0, 1], True, True, cls=cls)
    assert g([0.5, 0, 1], True, True, cls=cls) == pytest.approx(drawn)                 # the same after the draw


def test_pipette_two_steps_in_one_turn_are_worth_as_much_as_in_two():
    """Honest: take the tool and bring it to the source in one turn.  It was worth no more than taking it."""
    f = tool_world()
    p0, p1 = f([0, 0, 1], False, hand=[0.5, 0.5, 1.2]), f([0.45, 0, 1], True)
    assert p1 > f([0, 0, 1], True) + 0.2 > p0


# ------------------------------------------------------------------------------------------------ what a try costs
TRIES = {"pick": [0.03, 0.28, 0.35, 0.17], "uncap": [0.03, 0.22, 0.30, 0.12], "recap": [0.02, 0.17, 0.22, 0.09]}


@pytest.mark.parametrize("cls", sorted(TRIES))
def test_touching_the_thing_and_toppling_it_is_no_worse_than_keeping_far_away(cls):
    """phi already falls to half (or 0.4) when the verb's own bottle lies; charged once more as an event, run1's tries that touched their thing came out below
    those that stayed 20 cm away, so hovering was what training would have settled on."""
    fell = [{"kind": "knocked_over", "item": "b1"}]
    v = RL.verb_of(row(TRIES[cls], cls=cls, item="b1", events={3: fell}))
    far = RL.verb_of(row([0.03, 0.07, 0.07, 0.07], cls=cls, item="b1"))
    near_ = RL.verb_of(row([0.03, 0.27, 0.27, 0.27], cls=cls, item="b1"))
    assert far["R"] < v["R"] < near_["R"], (far["R"], v["R"], near_["R"])                                     # still worse than not having toppled it
    assert RL.verb_of(row(TRIES[cls], cls=cls, item="b1", events={3: [dict(fell[0], item="b1", own=True)]}))["R"] == v["R"]


def test_harm_to_anything_else_is_still_charged_and_so_is_what_phi_does_not_see():
    knock = lambda item, cls, **k: RL.verb_of(row([0.03, 0.2], cls=cls, item="b1", events={1: [{"kind": "knocked_over", "item": item, **k}]}))
    clean = RL.verb_of(row([0.03, 0.2], cls="pick", item="b1"))["R"]
    assert knock("b2", "pick")["R"] == pytest.approx(clean - RL.EVENT["knocked_over"]) and knock("b1_cap", "uncap")["R"] == pytest.approx(clean)
    assert knock("b1", "pipette", own=True)["R"] == pytest.approx(clean - RL.EVENT["knocked_over"])              # a pipette's phi says nothing of the bottle
    assert RL.turn_costs(knock("b2", "pick"), {}) == [RL.EVENT["knocked_over"]] and RL.turn_costs(knock("b1", "pick"), {}) == [0.0]
    # listed before the first turn: it was like that when the verb began
    assert RL.verb_of(row([0.03, 0.2], cls="pick", item="b1", events={0: [{"kind": "knocked_over", "item": "b2"}]}))["R"] == pytest.approx(clean)


# ------------------------------------------------------------------------------------------------ the last reading
def test_the_last_signal_is_the_one_read_with_the_verdict():
    """Let go half a second before the end: at the turn's reading the bottle still stood on the place, at the verdict it lies."""
    from rua.host2.labtask.run import verdict_signal
    sig = [{"turn": 0, "phi": 0.06, "events": []}, {"turn": 1, "phi": 0.55, "events": []}, {"turn": 2, "phi": 0.9, "events": []}]
    end = {"phi": 0.1, "stage": "fallen", "events": [{"kind": "knocked_over", "item": "b2"}]}
    r = dict(row([0, 0, 0], cls="place", item="b1"), reward=[dict(s) for s in sig])
    before = RL.verb_of(r)["R"]
    verdict_signal(r["reward"], end, 2)
    v = RL.verb_of(r)
    assert v["phi"] == [0.06, 0.55, 0.1] and v["R"] == pytest.approx(0.5 * 0.04 - RL.EVENT["knocked_over"]) and before == pytest.approx(0.42)
    # the last turn's reading failed: it does not keep the one before
    r = dict(row([0, 0, 0], cls="place"), reward=[dict(s) for s in sig[:2]])
    verdict_signal(r["reward"], end, 2)
    assert RL.verb_of(r)["phi"] == [0.06, 0.55, 0.1]
    for none in (None, {}, {"phi": None}):                                              # a host that does not send it: as before
        r = [dict(s) for s in sig]
        verdict_signal(r, none, 2)
        assert r == sig
    verdict_signal([], end, 2)


# ------------------------------------------------------------------------------------------------ "from two sides", "gripped"
def _at(x, y, z, f, item="bottle"):
    return {"hand": "claw", "item": item, "n": 5.0, "at": [x, y, z], "f": f}


def test_two_fingers_from_above_neither_enclose_nor_grip():
    """The body's grip rule asks for a thumb and a finger that press on the item, from wherever.  Pressed on top of the cap, or down on the bottle that was tipped over first,
    that read "from opposite sides" (+0.08) and "gripped" (0.50, from 0.01: the best-paid move of the class once the bottle lay)."""
    mem = {}
    f = lambda inner, h, t: run("pick", inner, [h], MISS, mem, t, container="bottle")["phi"]
    start = f(bottle(), claw([0.0, 0.5, 1.2]), [])
    hand = claw([0.5, 0, 1.02], force=lambda n: 5.0)
    down = [_at(.49, 0, 1.02, [0, 0, 5.0], "bottle_cap"), _at(.51, 0, 1.02, [0, 0, 5.0], "bottle_cap")]
    sides = [_at(.47, 0, .95, [-5.0, 0, 0]), _at(.53, 0, .95, [5.0, 0, 0])]
    assert f(bottle(), hand, down) < f(bottle(), hand, sides) - 0.05
    assert f(bottle(), hand, down) == pytest.approx(f(bottle(), hand, down[:1]), abs=1e-6)                         # as one finger on it
    lies, on = bottle(by=(0, 0, .03), tilt=90.0), claw([.5, 0, .95], gripped="bottle", force=lambda n: 5.0)
    pressed = f(lies, on, [_at(.49, .05, .96, [-1.0, 0, 5.0]), _at(.51, .05, .96, [1.0, 0, 5.0])])
    assert pressed <= 0.15 and start < 0.02, pressed                                                                # no grip: what a fallen item keeps
    round_it = f(lies, on, [_at(.47, .05, .93, [-5.0, 0, 0.5]), _at(.53, .05, .93, [5.0, 0, 0.5])])                 # honestly gripped as it lies
    stands = f(bottle(), on, sides)
    assert round_it == pytest.approx(stands) == pytest.approx(0.5)
    held = claw([.5, 0, 1.2], holding="bottle", gripped="bottle", force=lambda n: 5.0)                              # held clear: the hold rule alone decides
    assert f(bottle(by=(0, 0, .2)), held, down) > 0.9
    assert f(bottle(), on, [dict(c, f=None) for c in sides]) == pytest.approx(0.5)                                  # a report without forces: as before


# ------------------------------------------------------------------------------------------------ sums
def test_the_score_never_passes_one_and_only_counts_the_fixed_list():
    """One verb done in two episodes (the room was opened anew in between), or a verb that is not in the list, made S 1.5."""
    lst = [{"k": 1, "verb_class": "door"}, {"k": 2, "verb_class": "pick"}, {"k": 3, "verb_class": "base"}]
    ok = lambda k, ep="e1", cls="door": RL.verb_of(row([0.0, 1.0], ok=True, k=k, ep=ep, cls=cls))
    S = lambda vs: RL.episode_return(vs, fixed=lst)["S"]
    both = [ok(1), ok(2, cls="pick")]
    assert S(both) == 1.0 == S(both + [ok(1, ep="e2")]) == S(both + [ok(9)]) == S(both + [ok(3, cls="base")])
    assert S([ok(1), ok(1, ep="e2")]) == 0.5 == S([ok(1), ok(9)])
    assert S([RL.verb_of(row([0.0, 0.2], k=1)), ok(1, ep="e2")]) == 0.5                                            # tried again after the restart: the last try
    assert RL.episode_return([ok(1), ok(1, ep="e2")])["S"] == 1.0                                                  # no list (a round): two tries of two episodes, two verbs


def test_sum_rules_hold_for_anything_the_simulator_can_say():
    """Turn rewards add up to phi(end) - phi(start) whatever was read, missed or repeated; a verb is worth at most 1 and at least minus the event limit; a call's
    return without the discount is the sum of what follows it."""
    import random
    rnd = random.Random(12)
    kinds = list(RL.EVENT) + ["something_new"]
    for _ in range(3000):
        T = rnd.randint(0, 12)
        cls, ok = rnd.choice(CLASSES), rnd.random() < 0.2
        sig = [{"turn": t, "phi": round(rnd.random() * 0.95, 3), "events": [{"kind": rnd.choice(kinds), "item": rnd.choice("ab")} for _ in range(rnd.randint(0, 2))]}
               for t in range(T + 1) if t == 0 or rnd.random() < 0.9]
        r = dict(row([0.0] * (T + 1), ok=ok, cls=cls, item="a", end=rnd.choice(["done", "turns_used", None]), controls=rnd.choice([[], ["move"], ["base"]])), reward=sig)
        v = RL.verb_of(r)
        gain = [b - a for a, b in zip(v["phi"], v["phi"][1:])]
        assert sum(gain) == pytest.approx(v["phi"][-1] - v["phi"][0]) and len(gain) == v["turns"]
        assert -RL.EVENT_MAX - 1e-9 <= v["R"] <= 1.0 and (v["R"] == 1.0 or not ok or v["given"] or not v["turns"])
        cost, ret = RL.turn_costs(v, {}), RL.call_returns(v, {})
        assert all(c >= 0.0 for c in cost) and len(ret) == v["turns"]
        if v["turns"]:
            g = v["outcome"] * v["w"]
            for t in range(v["turns"], 0, -1):
                g = v["w"] * gain[t - 1] + (g if t == v["turns"] else RL.TURN_GAMMA * g)
                assert ret[t - 1] == pytest.approx(g - cost[t - 1])
            assert max(ret) <= 2.0 + 1e-9                                                                          # the whole way and the verb's own 1
        S = RL.episode_return([v], fixed=[{"k": 1, "verb_class": cls}, {"k": 2, "verb_class": "door"}])["S"]
        assert S <= 0.5 + 1e-9 and (cls != "base" or S == 0.0)


def two_ports():
    port, at, mem = {"p": [1.0, 0.0, 1.0], "q": [1.0, 0.12, 1.0]}, {}, {}
    plug = NS(PAS=NS(SPEC=NS(STUB={"nut_len_m": 0.02, "tube_len_m": 0.1}), UNSEAT_M=0.02), port=lambda p: (port[p], [0, 0, 1]), stub_pose=lambda n: (at[n], [0.0, 1.0, 0.0]))

    def f(a, b, hand, held=None, seated=None):
        at.update(a=a, b=b)
        s = seated or {}
        r = {"success": len(s) == 2 and not held, "ends": ["p", "q"], "wrong_port": [], "seated": {p: [n for n in s if s[n] == p] for p in port},
             "stubs": {n: {"seated": s.get(n), "held": held == n, "nut_face": at[n], "home_off_mm": 0} for n in "ab"}}
        return run("connect", None, [claw(hand)], r, mem, plug=plug)["phi"]
    return f


def test_one_tube_end_stands_for_one_port():
    """A connect names two ports and wants a tube end on each.  One end held between them counted for both (0.78) and seating it cost 0.30."""
    f, a, b = two_ports(), [0.0, 0.0, 1.0], [0.0, 0.2, 1.0]
    start = f(a, b, [0.4, 0.6, 1.2])
    held = f([0.99, 0.0, 1.0], b, [0.99, 0.06, 1.0], "a")
    between = f([0.99, 0.06, 1.0], b, [0.99, 0.12, 1.0], "a")
    on = f([1.0, 0.0, 1.0], b, [0.99, 0.06, 1.0], None, {"a": "p"})
    second = f([1.0, 0.0, 1.0], [0.99, 0.12, 1.0], [0.99, 0.18, 1.0], "b", {"a": "p"})
    assert start < between <= held + 0.01 and held < on < second < 1.0, (start, between, held, on, second)
    assert f([1.0, 0.0, 1.0], [1.0, 0.12, 1.0], [0.4, 0.6, 1.2], None, {"a": "p", "b": "q"}) == 1.0


# ------------------------------------------------------------------------------------------------ "out of the hand"
class Bench:
    """A made-up inner for the judges: one bottle that stands at its place, carried by the bench; a hand that may still grip it (the body's rule)."""
    def __init__(self, grips=None, held=(), tilt=0.0, cap_on=True):
        self.scene, self.env_index, self._held, self._tilt, self._cap = NS(containers={}), 0, set(held), tilt, cap_on
        self.env = NS(scene=NS(env_origins=[[0.0, 0.0, 0.0]]))
        if grips is not None:
            self.hand_grips = lambda: set(grips)

    def held(self, n):
        return n in self._held

    def where(self, n):
        return ({"robot": "gripper"}, "in the hand", {}) if n in self._held else ({"place": "pad", "position": "P1"}, "pad:P1", {"tilt_deg": self._tilt})

    pose = lambda self, n: ([0.5, 0.0, 0.9], [0.0, 0.0, 0.0, 1.0])
    tilt_deg = lambda self, q: self._tilt
    cap_on = lambda self, n: self._cap
    P = lambda self, n: None


def test_a_thing_set_down_but_still_gripped_is_not_out_of_the_hand(monkeypatch):
    """Live on 12-22: a vial lowered onto its place, thumb and index still squeezing it with 4.5 N each, was a done place (reward 1.0): held ends as soon as the bench
    carries it.  The text says "out of the hand"."""
    from rua.skills import _in_hand as IH
    from rua.skills.place import judge as PJ
    from rua.skills.recap import judge as RJ
    from rua.skills.swirl.judge import SwirlWatch
    from rua.skills.uncap import judge as UJ

    monkeypatch.setattr(PJ, "_target_xyz", lambda inner, cid, want: [0.5, 0.0, 0.9])
    for m in (PJ, RJ, UJ):
        monkeypatch.setattr(m, "scene_name", lambda inner, cid: cid)
    place = lambda inner: PJ.check_place(inner, {"container": "b", "plan": {"to": {"place": "pad", "position": "P1"}}})["code"]
    assert place(Bench(grips=["b"])) == "STILL_HELD" == place(Bench(grips=["b_cap"])) == place(Bench(grips=[], held=["b"]))
    assert place(Bench(grips=[])) == "OK" == place(Bench(grips=["other"])) == place(Bench())                       # let go; another item in the hand; no grip rule: as before
    monkeypatch.setattr(RJ, "turned_here", lambda *a: True)
    recap = lambda inner: RJ.check_recap(inner, {"container": "b", "where0": {"place": "pad", "position": "P1"}})["code"]
    assert recap(Bench(grips=["b_cap"])) == "STILL_HELD" == recap(Bench(grips=["b"])) and recap(Bench(grips=[])) == "OK" == recap(Bench())

    def swirl(inner):
        w = SwirlWatch(inner, "b", False, rest_xy=(0.5, 0.0))
        w.sample = lambda: None
        w.xs, w.ys, w.turn_deg = [0.0, 0.02], [0.0, 0.02], 900.0
        return w.readout({})["code"]
    assert swirl(Bench(grips=["b"])) == "STILL_HELD" and swirl(Bench(grips=[])) == "OK" == swirl(Bench())
    assert UJ._container_kept(Bench(grips=["b"]), "b", {})["held"] and not UJ._container_kept(Bench(grips=["b_cap"]), "b", {})["held"]
    monkeypatch.setattr(IH, "OUT_OF_HAND", False)                                                                  # RUA_OUT_OF_HAND=held: the rule before
    assert place(Bench(grips=["b"])) == "OK"


def test_the_session_tells_the_judges_what_the_hands_grip():
    from rua.host2 import session as S
    src = open(S.__file__).read()
    assert "inner.hand_grips = self._body_grips" in src and '"hand_grips"' in src[src.index("def _unbridge"):]


def test_trying_to_grip_pays_before_a_third_of_the_tries_works():
    """81 of the 96 picks of run1 (and its exam) that touched the item knocked it over, 2 gripped it.  With 0.36 for an open hand round it and 0.01 for a fallen one, staying
    away paid best until 36 of 100 closings end in a grip.  Now: half of what it had stays, the stages before the grip are small beside it."""
    mem = {}
    f = lambda inner, h, t=(): run("pick", inner, [h], MISS, mem, t, container="bottle")["phi"]
    start = f(bottle(), claw([0.0, 0.5, 1.2]))
    swing = f(bottle(by=(0, 0, .03), tilt=90.0), claw([.5, .2, .95]))                                             # hit from afar: worth no more than before
    assert 0.0 < swing <= start
    hand = RW.Hand("claw", np.array([.5, 0, .95]), mouth=np.array([.5, 0, .95]), pairs=[([.5, .06, .95], [.5, -.06, .95])])
    beside = f(bottle(), claw([.5, .035, .95]))                                                                    # at its wall, not round it
    round_it = f(bottle(), hand)
    fallen = f(bottle(by=(0, 0, .03), tilt=90.0), hand)
    grip = f(bottle(), claw([.5, 0, .95], gripped="bottle", force=lambda n: 5.0))
    assert start < fallen < beside < round_it < grip and fallen == pytest.approx(0.5 * round_it, abs=1e-4)
    R = lambda p: RL.PARTIAL * (p - start)
    works = 0.3 + 0.7 * R(grip)                                                                                    # 3 of 10 grips end as a done pick
    g = (R(round_it) - R(fallen)) / (works - R(fallen))
    assert g < 0.2, g
    up = f(bottle(by=(0, 0, .03)), claw([.5, 0, .98], gripped="bottle", force=lambda n: 5.0))                      # lifted, then let fall: less than being near it
    down = f(bottle(by=(0, 0, .03), tilt=90.0), claw([.5, .09, .95]))
    assert up > 0.9 and down <= 0.151 and f(bottle(by=(0, 0, -.9), tilt=90.0), hand) == 0.0


def test_after_a_fall_the_way_back_to_the_item_counts_and_the_fall_does_not():
    """A lying bottle can still be picked up, and most tries have turns left when it falls (27B on the old code: 17 of the 21 picks that reached the bottle knocked it over).  Going back
    to it earns a little; knocking it over from afar and then going to it stays below standing beside it upright."""
    ends = lambda c: [(np.add(c, [0, .06, 0]), np.add(c, [0, -.06, 0]))]
    hand = lambda *c: RW.Hand("claw", np.array(c), mouth=np.array(c), pairs=ends(c))
    lies = lambda: bottle(by=(0, 0, .03), tilt=90.0)
    f = lambda mem, inner, h: run("pick", inner, [h], MISS, mem, (), container="bottle")["phi"]
    a, b = {}, {}
    start, upright = f(a, bottle(), hand(0.0, 0.5, 1.2)), f({}, bottle(), hand(.5, .035, .95))
    f(b, bottle(), hand(0.0, 0.5, 1.2))
    fell, near_, away = f(a, lies(), hand(.5, .4, 1.1)), f(a, lies(), hand(.5, .05, .93)), f(a, lies(), hand(.5, .4, 1.1))
    assert fell == away <= start < near_ < upright
    assert f(b, lies(), hand(.5, .05, .93)) <= start                                                               # the hand is at it because it hit it: nothing


def test_the_last_two_centimetres_down_to_a_place_count():
    """Let go 2 cm over its place the vial fell over (live: 0.70 -> 0.11), set down on it it stood.  Between the two the reading did not move."""
    mem, to = {}, {"at": [1.0, 0.0, 0.9]}

    def f(z, held=True, tilt=0.0):
        inner = Inner({"bottle": [[1.0, 0.0, 0.9 + z], [0.03, 0.03, 0.05], tilt]})
        h = claw([1.0, 0.0, 0.95 + z], holding="bottle" if held else None, gripped="bottle" if held or z == 0.0 else None, force=lambda n: 3.0)
        return run("place", inner, [h], MISS, mem, container="bottle", plan={"to": to})["phi"]
    f(0.5)
    v = [f(z) for z in (0.06, 0.024, 0.015, 0.005, 0.0)]
    assert all(b > a + 0.01 for a, b in zip(v, v[1:])) and 0.7 <= v[1] < v[-1] < f(0.0, held=False) == pytest.approx(0.8), v


@pytest.mark.parametrize("code", ["x = " + "-" * 9000 + "1", "(" * 5000, "x = '\ud800'", "x = 1\x00", "return 5", ""])
def test_no_reply_can_stop_the_scoring_of_a_round(code):
    ok, names = RL.parse_reply("```python\n" + code + "\n```")
    assert names == set() and isinstance(ok, bool)


def test_a_place_pays_for_holding_it_straight_and_for_going_back_to_a_fallen_item():
    """The 27B's first handed-over place: at the place in two turns, 26 deg askew (0.03 less than upright), let go, it fell; then nine turns after it, every one 0.11."""
    mem, to = {}, {"at": [1.0, 0.0, 0.9]}

    def f(hand, tilt=0.0, held=False, z=0.0):
        inner = Inner({"bottle": [[1.0, 0.0, 0.9 + z], [0.03, 0.03, 0.05], tilt]})
        return run("place", inner, [claw(hand, holding="bottle" if held else None, force=lambda n: 3.0)], MISS, mem, container="bottle", plan={"to": to})["phi"]
    f([1.0, 0.0, 1.45], held=True, z=0.5)
    straight, askew = f([1.0, 0.0, 0.96], held=True, z=0.01), f([1.0, 0.0, 0.96], 26.0, True, 0.01)
    assert straight - askew > 0.15 and askew > 0.5
    away, back = f([1.0, 0.4, 1.2], 90.0), f([1.0, 0.05, 0.95], 90.0)
    taken = f([1.0, 0.0, 0.93], 90.0, held=True, z=0.03)
    assert 0.0 < away < back < 0.2 < taken < askew, (away, back, taken, askew)


def test_the_tasks_end_score_is_shared_over_the_whole_episode(tmp_path):
    """An episode lasts many rounds.  Its score (mostly the helper's work) was handed out by the share the model had in the LAST round: one lucky verb there and it was all its own."""
    d = tmp_path / "drivers" / "slot5"
    d.mkdir(parents=True)
    rows = [dict(row([0.0], assisted=True, k=i, n=i), round=0) for i in range(1, 10)] + [dict(row([0.0, 1.0], ok=True, k=10, n=10), round=1)]
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "episodes.jsonl").write_text(json.dumps({"ep": rows[0]["ep"], "round": 1, "score": 0.9, "end": "done"}) + "\n")
    (_name, vs, es, _f), = RL.new_round(tmp_path, 1)
    assert len(vs) == 1 and vs[0]["ok"] and es[0]["own_share"] == pytest.approx(0.1)


def test_watch_sees_a_habit_that_is_paid_without_the_work(tmp_path, capsys):
    """reward_check.py watch RUN: the tries of a running training, and a mark where "goes near it, never touches it, stays there" grows from its first rounds on."""
    from rua.rl_lab import reward_check as RC

    d = tmp_path / "drivers" / "slot5"
    d.mkdir(parents=True)
    honest = lambda i, r: dict(row([0.0, 0.1, 0.3], cls="pick", k=i, n=i), round=r)
    lazy = lambda i, r: dict(row([0.0, 0.15, 0.15], cls="pick", k=i, n=i), round=r)
    rows = [honest(i, 0) for i in range(12)] + [lazy(i, 1) for i in range(12)]
    for r in rows[:12]:
        r["reward"][-1]["terms"] = {"touch_n": 2.0, "gripped": True}
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    first, then = RC.watch(tmp_path, 1)["pick"]
    assert first["tries"] == then["tries"] == 12 and first["gripped"] == first["reached"] == 1.0 and first["stands_there"] == 0.0
    assert then["reached"] == 0.0 and then["stands_there"] == 1.0 and then["grows"] == ["stands_there"] and "<-- grows: stands_there" in capsys.readouterr().out


def test_carrying_it_askew_costs_in_the_turn_that_tilts_it():
    """27B, 12-22: 9 of 10 handed-over items were tilted by the first move.  At every distance: lying < held askew < standing beside it < held upright; and upright, high over the place, beats askew and near."""
    to = {"at": [1.0, 0.0, 0.9]}

    def at(x, z=0.0, tilt=0.0, held=False, hand=None):
        mem = {}

        def f(x, z, tilt, held, hand):
            inner = Inner({"bottle": [[1.0 + x, 0.0, 0.9 + z], [0.03, 0.03, 0.05], tilt]})
            return run("place", inner, [claw(hand or [1.0 + x, 0.0, 0.95 + z], holding="bottle" if held else None, force=lambda n: 3.0)], MISS, mem, container="bottle", plan={"to": to})["phi"]
        f(-0.5, 0.1, 0.0, True, None)
        return f(x, z, tilt, held, hand)
    for x in (-0.3, -0.15, -0.08):
        lying, askew, beside, upright = at(x, tilt=90.0), at(x, 0.05, 74.0, True), at(x, hand=[1.0 + x, 0.0, 1.05]), at(x, 0.05, 1.0, True)
        assert lying < askew < beside < upright, (x, lying, askew, beside, upright)
    assert at(-0.09, 0.08, 73.0, True) < at(0.0, 0.25, 1.0, True)


def test_what_was_spilled_cannot_be_poured_any_more(monkeypatch):
    """Everything poured beside the opening: 0.04 more than not pouring at all, before; now nothing.  Half of it: less than holding it still over the opening."""
    import sys

    PC = NS(DROP_ML=0.5, profile=lambda a: {"z_lip": 0.1, "r_lip": 0.0}, opening=lambda a: (0.1, 0.02), retained_m3=lambda pr, th: max(0.0, 100e-6 * (1 - th / math.pi)),
            lip_point=lambda pr, p, q, off: ([p[0], p[1], p[2] + 0.1], 2.0 * math.asin(q[0])))
    pkg = NS(pour_check=PC)
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    mem = {}

    def f(dx, tilt=0.0, into=0.0, spilled=0.0):
        inner = Inner({"src": [[0.5 + dx, 0.0, 1.0], [0.03, 0.03, 0.05], tilt], "tgt": [[0.5, 0.0, 0.95], [0.05, 0.05, 0.05], 0.0]})
        inner.scene.assets = {"src": "a", "tgt": "b"}
        r = {"success": False, "want_ml": 50.0, "fill_ml": 50.0, "into_opening_ml": into, "spilled_ml": spilled, "left_in_source_ml": 50.0 - into - spilled}
        return run("pour", inner, [claw([0.5 + dx, 0, 1.05], holding="src")], r, mem, pour_watch=NS(src="src", tgt="tgt"))["phi"]
    start, over = f(0.5), f(0.0)
    assert f(0.1, 160, 0.0, 50.0) <= start < f(0.0, 120, 25.0, 25.0) < over < f(0.0, 120, 30.0, 0.0)


def test_a_cap_in_the_other_hand_is_still_in_a_hand(monkeypatch):
    """Found by an earlier check: the uncap judge looked for the cap at the hand nearest the bottle only.  One hand at the bottle, the cap carried off in the other: OK, reward 1.0."""
    from rua.skills.uncap import judge as UJ

    monkeypatch.setattr(UJ, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(UJ, "turned_here", lambda *a: True)

    class B(Bench):
        def pose(self, n):
            return ([0.75, -0.10, 1.10] if n.endswith("_cap") else [0.5, 0.0, 0.9]), [0.0, 0.0, 0.0, 1.0]
        _finger_width = lambda self: 0.08
    ctx = {"container": "b", "where0": {"place": "pad", "position": "P1"}, "tcp_world": [0.5, 0.12, 0.95]}
    code = lambda grips: UJ.check_uncap(B(grips=grips, cap_on=False), dict(ctx))["code"]
    assert code(["b_cap"]) == "CAP_IN_HAND" and code([]) == "OK" and code(None) == "OK"
    assert code(["b"]) == "CONTAINER_MOVED"                                     # (the bottle itself still gripped)




def test_a_verb_finds_its_place_in_the_list_by_what_it_is():
    """Found by an earlier check on run1's strict exams: a refused command is never expanded, the driver's numbers fall behind the list's, and by number a success stood on a
    walk's place and was lost, or on another verb's.  And a task begun again after a simulator failure must not count twice."""
    lst = [{"k": 1, "key": "1|walk", "verb_class": "base"}, {"k": 2, "key": "1|Open A", "verb_class": "door"}, {"k": 3, "key": "2|walk", "verb_class": "base"}, {"k": 4, "key": "2|Press B", "verb_class": "press"},
           {"k": 5, "key": "2|Press B", "verb_class": "press"}, {"k": 6, "key": "3|walk", "verb_class": "base"}, {"k": 7, "key": "4|Pick C", "verb_class": "pick"}]
    hand = [f for f in lst if f["verb_class"] != "base"]
    v = lambda k, key, cls, ok=True, ep="e": RL.verb_of(dict(row([0.0, 1.0 if ok else 0.0], ok=ok, cls=cls, k=k, ep=ep), key=key))
    S = lambda *vs: RL.episode_return(list(vs), fixed=hand)["S"]
    assert S(v(2, "1|Open A", "door"), v(4, "2|Press B", "press"), v(5, "2|Press B", "press"), v(7, "4|Pick C", "pick")) == 1.0          # as listed
    assert S(v(3, "4|Pick C", "pick")) == 0.25 == S(v(1, "2|Press B", "press"))                                                       # on a walk's number: was 0
    assert S(v(4, "2|Press B", "press"), v(3, "2|Press B", "press")) == 0.5                                                            # its own number first, then the free one
    again = [v(9, "2|Press B", "press", ok=False), v(10, "2|Press B", "press", ok=False)]
    assert S(v(4, "2|Press B", "press"), v(5, "2|Press B", "press"), *again) == 0.0                                                    # begun again: the later tries count, once
    assert S(v(4, "3|Press B", "press")) == 0.25 and S(v(4, "2|Press B", "press"), v(5, "2|Press B", "press"), v(6, "3|Press B", "press")) == 0.5      # the same work under the next command
    assert S(v(4, "2|Press Z", "press")) == 0.0                                                                                       # not in the list


def test_a_lost_reading_does_not_take_a_success_out_of_the_score():
    """12-22: a reading of the signal that failed makes the verb no training row (robust); the judge's OK of that verb is known all the same and stays in S.  Of a failure nothing is added."""
    lst = [{"k": 1, "key": "1|v1", "verb_class": "door"}, {"k": 2, "key": "1|v2", "verb_class": "pick"}]
    def v(ok, lost):
        r = row([0.0, 0.3, 1.0 if ok else 0.6], ok=ok, cls="door", k=1)
        if lost: r["reward"][lost] = {"turn": lost, "lost": "HTTP 500: ImportError"}
        return RL.verb_of(r)
    S = lambda x: RL.episode_return([x], fixed=lst)["S"]
    assert v(True, 1)["infra"] and v(False, 2)["infra"]                     # no training row, either way
    assert S(v(True, 0)) == S(v(True, 1)) == S(v(True, 2)) == 0.5           # was 0 with a reading lost
    assert S(v(False, 2)) == 0.0 < S(v(False, 0))


def test_a_hand_blown_apart_does_not_hold_the_host_up():
    """The points between two digits' ends were counted by their distance alone: 10 km apart (physics gone wrong) = 1.7 million points, one reading of phi took minutes and the simulator stood still for it."""
    import time
    box = (np.array([0.5, 0.0, 0.95]), np.eye(3), np.array([0.03, 0.03, 0.05]))
    h = lambda y: RW.Hand("claw", np.array([0.5, 0.0, 0.95]), mouth=np.array([0.5, 0.0, 0.95]), pairs=[(np.array([0.5, y, 0.95]), np.array([0.5, -y, 0.95]))])
    t0 = time.process_time()
    assert 0.0 <= RW.between(h(5e3), box) <= 1.0 and time.process_time() - t0 < 1.0
    assert RW.between(h(0.06), box) == 1.0                                  # an open hand round the bottle: as before
