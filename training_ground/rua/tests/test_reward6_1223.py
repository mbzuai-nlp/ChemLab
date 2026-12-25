"""CREDIT=gae2 and --next-gamma (rl_lab/advantage.py, reward.py), HOST2_LOST_TURNS (host2/step_session.py), HOST2_PHI_HARM (skills/_reward.py, pour, place).
Each switch off = as before."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.rl_lab import advantage as AD
from rua.rl_lab import reward as RL
from rua.skills import _reward as RW
from rua.tests import test_rl_reward_1222 as T
from rua.tests.test_rl_reward_1222 import boxes  # noqa: F401 - the made-up scene's fixture (autouse)


# ------------------------------------------------------------------------------------------------ gae2
def tries(cls, n, seed, ok=0.9, turns=6, base=0):
    """Tries that rise to .9 and end OK (ok of them), then stay OK for two turns before they end; some lose it again."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        up = list(np.clip(np.linspace(0.05, 0.9, turns) + rng.normal(0, 0.03, turns), 0, 0.95))
        good = rng.random() < ok
        phi = up + ([1.0, 1.0, 1.0] if good else [0.5, 0.5, 0.5])
        r = [b - a for a, b in zip(phi, phi[1:])]
        r[-1] += 1.0 if good else 0.5 * max(0.0, phi[-1] - phi[0])
        out.append({"id": base + i, "cls": cls, "verb": f"T|{cls}{i % 5}", "phi": phi, "r": r, "cost": [0.0] * len(r), "done": good})
    return out


def test_a_done_verb_is_worth_what_done_verbs_are_worth_whatever_its_class():
    many, few = tries("pick", 60, 1), tries("recap", 6, 2, ok=1.0, base=100)                 # a class with six tries: alone it knows nothing
    V = AD.values(many + few, gae2=True)
    after = [V[v["id"]][t] for v in few for t in range(len(v["r"])) if v["phi"][t] >= 1.0]
    assert after and all(0.85 < x < 1.0 for x in after), after
    A, _ = AD.estimate(many + few, lam=0.85, gae2=True)
    old, _ = AD.estimate(many + few, lam=0.85)
    on = lambda A: np.mean([abs(A[(v["id"], t)]) for v in few for t in range(1, len(v["r"]) + 1) if v["phi"][t - 1] >= 1.0])
    assert on(A) <= on(old) + 0.02, (on(A), on(old))


def test_gae2_is_never_fitted_on_the_try_it_is_used_for_and_gae_is_what_it_was():
    turns = tries("pick", 48, 3)
    a, b0 = AD.values(turns, gae2=True), AD.values(turns)
    turns[5] = dict(turns[5], r=[9.0] * len(turns[5]["r"]))
    b = AD.values(turns, gae2=True)
    assert np.allclose(a[turns[5]["id"]], b[turns[5]["id"]]) and not np.allclose(a[turns[6]["id"]], b[turns[6]["id"]])
    assert b0 == AD.values(tries("pick", 48, 3), gae2=False)


def test_a_verbs_own_first_turn_is_learned_from_earlier_rounds():
    """One verb of a class always fails, the others are done: its first turn has the same features as theirs; only the verb's name tells."""
    def rnd(seed):
        vs = tries("place", 40, seed, ok=1.0)
        for v in vs:
            if v["verb"].endswith("0"):
                v["phi"] = [0.05] * len(v["phi"]); v["r"] = [0.0] * len(v["r"]); v["done"] = False
        return vs
    now, past = rnd(9), [(a, rnd(10 + a)) for a in range(1, 9)]
    first = lambda V: (np.mean([V[v["id"]][0] for v in now if v["verb"].endswith("0")]), np.mean([V[v["id"]][0] for v in now if not v["verb"].endswith("0")]))
    bad, good = first(AD.values(now, past, gae2=True))
    bad0, good0 = first(AD.values(now, past))
    assert good - bad > good0 - bad0 and abs(bad) < abs(bad0), (bad, good, bad0, good0)


def test_next_gamma():
    row = T.row
    vs = [RL.verb_of(r) for r in (row([0.0, 1.0], ok=True, cls="pick", k=1), row([0.0, 1.0], ok=True, cls="pour", k=3))]
    assert RL.next_share(vs)[id(vs[0])] == RL.NEXT_GAMMA and RL.next_share(vs, 0)[id(vs[0])] == 0.0 and RL.next_share(vs, 0.2)[id(vs[0])] == 0.2


def picked(tilt_end, tilt_start=0.0):
    sig = [{"turn": t, "phi": p, "terms": {"tilt_deg": d}, "events": []} for t, p, d in ((0, 0.05, tilt_start), (1, 0.5, tilt_end), (2, 1.0, tilt_end))]
    return RL.verb_of(T.row([0.05, 0.5, 1.0], ok=True, cls="pick", k=1) | {"reward": sig})


def test_a_pick_that_ends_lying_in_the_hand_pays_less_only_when_asked():
    up, lying, was = picked(5.0), picked(88.0), picked(90.0, tilt_start=90.0)                                      # (the last one lay there from the start)
    assert [v["lying"] for v in (up, lying, was)] == [False, True, False]

    def first_return(v, **kw):
        v = dict(v)
        st = RL.score([("d", [v], [], "/nonexistent")], None, write=False, **kw)
        return v["outcome"], st["S"]
    assert first_return(lying) == first_return(up) == (1.0, 1.0)
    assert first_return(lying, lying_pick=0.6) == (0.6, 1.0) and first_return(up, lying_pick=0.6) == (1.0, 1.0)    # S is what it was


def test_a_done_that_is_not_earns_no_share_for_getting_nearer_only_when_asked():
    def outcome(phis, **kw):
        v = RL.verb_of(T.row(phis, cls="uncap", k=1, end=kw.pop("end", "done")))
        RL.score([("d", [v], [], "/nonexistent")], None, write=False, **kw)
        return round(v["outcome"], 3)
    assert outcome([0.0, 0.8, 0.8]) == outcome([0.0, 0.8, 0.8], wrong_done=1.0) == 0.4 and outcome([0.0, 0.8, 0.8], wrong_done=0.0) == 0.0
    assert outcome([0.0, 0.8, 0.8], wrong_done=0.0, end="turns_used") == 0.4                                       # out of turns is not a wrong word
    assert outcome([0.0, 1.0, 0.5], wrong_done=0.0) == 0.25                                                        # it was done when the model said so


# ------------------------------------------------------------------------------------------------ the last turn after a loss
FELL = [{"kind": "knocked_over", "item": "vial_1", "own": True}]


def session(monkeypatch, on, cls, rows, turns=12, replies=20):
    from rua.tests import test_target_line_1222 as TL

    class Link(TL.Link):
        def reward(self):
            r = rows[min(self.k, len(rows) - 1)]
            return {"phi": 0.2, "terms": {}, "success": False, "code": "TOPPLED", "stage": "fallen", "events": [], **r}
    monkeypatch.setenv("HOST2_LOST_TURNS", on)
    link = Link()
    m = TL.Model(["Go.\n```python\nmove(left, [0.4, 0.2, 1.0])\n```"] * replies)
    s = SS.StepSession(link, {"verb_class": cls, "instruction": "Do it.", "facts": "F", "state": link.state()}, m, turns=turns, manual="MANUAL")
    return s, s.run()


def said(s):
    return [it["text"] for it in s.items if it["kind"] == "result"]


def test_after_a_loss_the_step_has_n_more_turns_and_says_so(monkeypatch):
    s, rec = session(monkeypatch, "4", "place", [{}, {"stage": "carry"}, {"events": FELL}])
    assert rec["turns"] == 6 and rec["end"] == "turns_used" and rec["turn_cap"] == 12                              # fell in turn 2
    assert "[turns] vial_1 fell over: turn 6 is now the last one of this step" in said(s)[1] and sum("[turns]" in x for x in said(s)) == 1
    assert "4 turns after the thing this step is about has fallen over, been dropped or spilled, or another container has fallen over, the step ends" in s.system()
    s, rec = session(monkeypatch, "0", "place", [{}, {"stage": "carry"}, {"events": FELL}])
    assert rec["turns"] == 12 and not any("[turns]" in x for x in said(s)) and "the step ends" not in s.system().split("# Turns")[1].split("Each reply")[0]


def test_which_losses_end_a_step(monkeypatch):
    s, rec = session(monkeypatch, "3", "pick", [{}, {"events": FELL}])
    assert rec["turns"] == 12 and "fallen to the floor or spilled" in s.system()                                   # a pick takes it up as it lies
    assert session(monkeypatch, "3", "pick", [{}, {"events": [dict(FELL[0], kind="dropped")]}])[1]["turns"] == 4
    s, rec = session(monkeypatch, "3", "pick", [{}, {"events": [{"kind": "knocked_over", "item": "vial_2"}]}])
    assert rec["turns"] == 4 and "vial_2 fell over" in said(s)[0]
    assert session(monkeypatch, "3", "door", [{}, {"events": [{"kind": "pushed_away", "item": "vial_2"}, {"kind": "wrong_key", "item": "k"}]}])[1]["turns"] == 12
    s, rec = session(monkeypatch, "3", "pick", [{}, {"stage": "spills"}])
    assert rec["turns"] == 4 and "some ran out" in said(s)[0]
    assert session(monkeypatch, "3", "place", [{}] * 10 + [{"events": FELL}])[1]["turns"] == 12                    # never more turns than there were


def test_a_thing_that_only_fell_over_has_more_turns_with_two_numbers(monkeypatch):
    s, rec = session(monkeypatch, "3,6", "place", [{}, {"events": FELL}])
    assert rec["turns"] == 7 and "turn 7 is now the last one" in said(s)[0] and sum("[turns]" in x for x in said(s)) == 1
    assert "3 turns after the thing this step is about has fallen to the floor or spilled, or another container has fallen over, the step ends, and 6 turns after that thing has fallen over" in s.system()
    s, rec = session(monkeypatch, "3,6", "place", [{}, {"events": FELL}, {"events": FELL + [dict(FELL[0], kind="dropped")]}])                      # then it fell to the floor
    assert rec["turns"] == 5 and "was dropped: turn 5" in said(s)[1]
    assert session(monkeypatch, "3,6", "place", [{}, {"events": [{"kind": "knocked_over", "item": "vial_2"}]}])[1]["turns"] == 4
    assert session(monkeypatch, "3,6", "place", [{}, {"events": FELL}, {"events": FELL, "stage": "carry"}])[1]["turns"] == 12
    s, rec = session(monkeypatch, "3,6", "pick", [{}, {"events": FELL}])
    assert rec["turns"] == 12 and "6 turns" not in s.system().split("# Turns")[1].split("Each reply")[0]


def test_what_lay_there_before_the_first_turn_ends_nothing(monkeypatch):
    spilled = [{"kind": "spilled", "item": "vial_1", "ml": 0.2, "own": True}]
    assert session(monkeypatch, "3", "pour", [{"events": spilled}] * 3)[1]["turns"] == 12
    s, rec = session(monkeypatch, "3", "pour", [{"events": spilled}, {"events": spilled + [{"kind": "knocked_over", "item": "vial_2"}]}])
    assert rec["turns"] == 4 and "vial_2 fell over" in said(s)[0]
    assert session(monkeypatch, "3", "pick", [{"stage": "spills"}, {"stage": "spills"}])[1]["turns"] == 12


def test_done_is_still_left_out_with_a_robot_call_by_the_turns_that_are_left(monkeypatch):
    s, _ = session(monkeypatch, "3", "place", [{}, {"events": FELL}])
    assert s.cap() == 4 and s.turns == 12


def test_leaning_in_the_hand_is_no_loss_and_back_in_the_hand_the_old_number_holds(monkeypatch):
    s, rec = session(monkeypatch, "4", "pour", [{}, {"stage": "tilt", "events": FELL}])
    assert rec["turns"] == 12
    s, rec = session(monkeypatch, "4", "place", [{}, {"events": FELL}, {"events": FELL}, {"stage": "carry", "events": FELL}])
    assert rec["turns"] == 12 and "[turns] a hand has it again: turn 12 is the last one of this step" in said(s)[2]
    spilled = [{"kind": "spilled", "item": "vial_1", "own": True}]
    s, rec = session(monkeypatch, "2", "place", [{}, {"stage": "spills", "events": spilled}, {"stage": "carry", "events": spilled}])
    assert rec["turns"] == 3 and "some of vial_1 was spilled" in said(s)[0]                                        # what ran out is not in the hand again


# ------------------------------------------------------------------------------------------------ phi knows what the judge knows
def test_a_neighbour_lying_there_halves_phi_until_it_stands_again(monkeypatch):
    bottle = lambda: T.Inner({"bottle": [[0.5, 0.0, 0.9], [0.03, 0.03, 0.08], 0.0]})
    f = lambda r: T.run("pick", bottle(), [T.claw([0.5, 0, 0.98], holding="bottle")], {"success": False, **r}, {}, container="bottle")["phi"]
    monkeypatch.setattr(RW, "HARM", False)
    a, b = f({}), f({"collateral": [{"container": "vial"}]})
    assert a == b > 0.0
    monkeypatch.setattr(RW, "HARM", True)
    assert f({}) == a and f({"collateral": []}) == a and f({"collateral": [{"container": "vial"}]}) == pytest.approx(0.5 * a, abs=1e-4)


def test_a_pour_keeps_part_of_what_is_in_when_its_vessel_is_lost(monkeypatch):
    PC = NS(DROP_ML=0.1, LIP_MAX_MM=200.0, profile=lambda a: {"z_lip": 0.1, "r_lip": 0.0}, opening=lambda a: (0.1, 0.02), retained_m3=lambda pr, th: max(0.0, 100e-6 * (1 - th / math.pi)),
            lip_point=lambda pr, p, q, off: ([p[0], p[1], p[2] + 0.1], 2.0 * math.asin(q[0])))
    pkg = NS(pour_check=PC)
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)

    def f(into=0.0, spilled=0.0, held=True, z=1.0, first=None, what="phi"):
        inner = T.Inner({"src": [[0.5, 0.0, z], [0.03, 0.03, 0.05], 0.0], "tgt": [[0.5, 0.0, 0.95], [0.05, 0.05, 0.05], 0.0]})
        inner.scene.assets = {"src": "a", "tgt": "b"}
        return T.run("pour", inner, [T.claw([0.5, 0, z + 0.05], holding="src" if held else None)], {"success": False, "want_ml": 2.0, "fill_ml": 2.0, "into_opening_ml": into, "spilled_ml": spilled,
                                                                                                    "left_in_source_ml": 2.0 - into - spilled, **({"first_flow": {"lip_above_rim_mm": first}} if first else {})},
                     {}, pour_watch=NS(src="src", tgt="tgt"))[what]
    monkeypatch.setattr(RW, "HARM", False)
    none, lost0, all0 = f(), f(held=False), f(into=2.0, held=False)
    assert all0 < none                                                      # what was found: all in and the vial dropped was worth less than nothing in
    monkeypatch.setattr(RW, "HARM", True)
    assert f() == none and f(held=False) == lost0
    assert f(into=2.0) > f(into=2.0, held=False) > none and f(into=0.2, spilled=1.8, held=False) < lost0
    assert f(into=2.0, held=False, z=0.0) > none                                                                   # emptied into the waste, then lost: never worth less than not having poured
    assert 0.0 < f(into=2.0, held=False, z=0.0) < f(into=2.0, held=False)                                          # on the floor: less than on the bench
    # HOST2_PHI_HARM=2: the judge fails a pour whose stream began more than 200 mm over the rim for good (POURED_FROM_TOO_HIGH)
    assert f(into=2.0, first=279.0) == f(into=2.0)                                                                  # at 1 as it was: .95
    monkeypatch.setattr(RW, "HIGH", True)
    assert f(into=2.0, first=199.0) == f(into=2.0) and f(into=2.0, first=279.0) == pytest.approx(0.5 * f(into=2.0), abs=1e-4)
    assert f(into=2.0, first=279.0, what="stage") == "too_high" and f(into=2.0, first=199.0, what="stage") == "flow"
    assert SS.lost_what("pour", {"stage": "too_high"}) == "its stream began too high above the rim" and SS.lost_what("pour", {"stage": "flow"}) == ""


def test_beside_the_clip_is_not_in_its_place(monkeypatch):
    MISS = {"success": False, "code": "MISPLACED"}
    inner = T.Inner({"holder": [[0.5, 0.0, 0.9], [0.02, 0.02, 0.01], 0.0]})
    f = lambda r: T.run("place", inner, [T.claw([0.5, 0, 1.2])], dict(MISS, **r), {}, container="holder", plan={"to": {"at": (0.52, 0.0, 0.9)}})["phi"]
    out, unknown = {"clip": {"in_clip": False, "short_mm": 20.0}}, {}
    monkeypatch.setattr(RW, "HARM", False)
    assert f(out) == f(unknown) == pytest.approx(0.9)
    monkeypatch.setattr(RW, "HARM", True)
    assert f(unknown) == pytest.approx(0.9) and f(out) < 0.6


def test_the_neighbouring_place_is_not_its_place(monkeypatch):
    want = {"place": "ws_weigh", "position": "P1"}
    inner = T.Inner({"bottle": [[0.5, 0.0, 0.9], [0.02, 0.02, 0.06], 0.0]})
    f = lambda at, hand=None: T.run("place", inner, [T.claw([0.5, 0, 1.2])], {"success": False, "code": "MISPLACED", "where": at, "want": want}, {}, container="bottle", plan={"to": {"at": (0.52, 0.0, 0.9)}})["phi"]
    monkeypatch.setattr(RW, "HARM", False)
    assert f({"place": "bench_shelf", "position": "T1-02"}) == pytest.approx(0.9)
    monkeypatch.setattr(RW, "HARM", True)
    assert f({"place": "bench_shelf", "position": "T1-02"}) < 0.6 and f({"instrument": "rack", "slot": "A2"}) < 0.6
    assert f(None) == f({"place": "ws_weigh", "position": "P1"}) == f({"robot": "gripper"}) == pytest.approx(0.9)


def test_a_door_opened_wider_loses_nothing_when_the_judge_counts_it():
    import importlib

    D = importlib.import_module(T.__name__.replace("test_rl_reward_1222", "test_why_door_1222"))
    R = importlib.import_module("rua.skills.door.reward")

    def f(v, goal=1.5, **more):
        r = dict({"success": False, "code": "DOOR_OVER", "instrument": "i", "joint": "j", "value": v, "start": 0.0, "goal": goal}, **more)
        mem = {"swing": D.opened(D.cabinet()), "part_links": ("Art", ("leaf",))}
        return R.phi(None, dict(hands=[D.claw([0.0, 0.0, 1.0])], mem=mem, readout=r, touches=list, body_hits=None))["phi"]

    assert f(1.9) < f(1.6) < f(1.5) and f(1.5) >= 0.9                                            # as it was: every degree too far costs
    assert f(1.9, at_least=True) == pytest.approx(f(1.5), abs=0.03) and f(1.9, at_least=True) >= 0.9
    assert f(1.0, at_least=True) == f(1.0) < 0.9 and f(1.9, at_least=True, success=True) == 1.0
    assert f(-1.9, -1.5, at_least=True) >= 0.9 > f(-1.9, -1.5)


def test_an_open_bottle_that_ran_out_and_lies_is_lost_for_a_pick_too():
    fell, out = [{"kind": "knocked_over", "item": "b", "own": True}], {"spill": {"holds_ml": 22.6, "runs_out_ml": 6.5}}
    assert SS.lost_what("pick", {"stage": "reach", "events": fell}) == ""                                             # it lies: a hand takes it up as it lies
    assert "ran out" in SS.lost_what("pick", {"stage": "reach", "events": fell, "now": out})
    assert SS.lost_what("pick", {"stage": "reach", "events": fell, "now": out}, {"stage": "reach", "now": out}) == ""   # it had run out before the first turn
    assert SS.lost_what("place", {"stage": "carry", "events": [], "now": {"spill": None}}) == ""


def test_a_place_or_a_pour_that_begins_without_its_thing_is_not_asked(monkeypatch):
    hand, none = {"kind": "place", "held": True, "hand": "left"}, {"kind": "place", "held": False, "hand": None}
    pour, ran = {"kind": "pour", "hand": "right"}, [{"kind": "spilled", "item": "b", "own": True}]
    monkeypatch.setenv("HOST2_LOST_TURNS", "3,6")
    assert SS.begins_lost("place", {"now": none}) and not SS.begins_lost("place", {"now": hand}) and not SS.begins_lost("place", {"now": dict(none, hand="left")})
    assert SS.begins_lost("pour", {"now": {"kind": "pour", "hand": None}}) and SS.begins_lost("pour", {"now": pour, "events": ran}) and not SS.begins_lost("pour", {"now": pour, "events": []})
    assert not SS.begins_lost("pick", {"now": {"kind": "pick", "held": False, "hand": None}}) and not SS.begins_lost("place", {"stage": "carry"})          # (an older host says nothing)
    monkeypatch.setenv("HOST2_LOST_TURNS", "0")
    assert not SS.begins_lost("place", {"now": none})
    r = RL.verb_of({"verb_class": "place", "turns": 0, "verdict": {"success": False, "code": "TOPPLED"}, "reward": [{"turn": 0, "phi": 0.03, "stage": "not_available", "was": "let_go"}]})
    assert r["gone"] and r["infra"]


def test_such_a_step_takes_no_turn(monkeypatch):
    from rua.tests.test_why_pipette_1222 import session

    lay = lambda: {"phi": 0.03, "stage": "let_go", "terms": {}, "success": False, "events": [], "now": {"kind": "place", "held": False, "hand": None}}
    for v, asked in (("3,6", False), ("0", True)):
        monkeypatch.setenv("HOST2_LOST_TURNS", v)
        s, _h = session(["no code"] * 9)
        s.start = dict(s.start or {}, verb_class="place")
        s.link.reward = lay
        rec = s.run()
        assert (rec["turns"] > 0) == asked and (rec["end"] == "not_available") == (not asked)
        assert rec["reward"][0].get("was") == (None if asked else "let_go")


# the reading of turn 0 as run4 wrote it (round 19, slot38, lab 4, k 213 "Uncap nmr_tube_3."): the cap hangs in the other holder, 8.6 m away; 20 turns were asked, each charged as "no try"
K213 = {"turn": 0, "phi": 0.9, "stage": "put_down", "success": False, "code": "WAS_OFF", "events": [], "terms": {"hand_m": 8.2523, "cap_on": 0},
        "now": {"name": "nmr_tube_3", "on": False, "turned": 0.0, "asked": 90.0, "closing": False, "at": [8.352, -1.892, 1.063], "hand": None, "how": "lying", "lies_on": "on holder_hood_nmr_clean", "kind": "uncap",
                "of": {"name": "nmr_tube_3", "at": [0.47, -0.22, 1.117], "tilt": 0.0, "hand": None, "held": False, "how": "up", "on": "at bench_clamp:C1"}, "hands": []}}


def test_a_step_that_cannot_be_done_when_it_begins_is_not_asked(monkeypatch):
    now = K213["now"]
    on, near = dict(now, on=True, at=[0.47, -0.22, 1.29]), dict(now, at=[0.5, 0.2, 1.0])
    monkeypatch.setenv("HOST2_LOST_TURNS", "3,6")
    assert not SS.begins_lost("uncap", K213)                                                              # the switch off: as before
    monkeypatch.setenv("HOST2_BEGINS_LOST", "1")
    assert SS.begins_lost("uncap", K213) and SS.begins_lost("uncap", {"now": near}) and not SS.begins_lost("uncap", {"now": on})      # off already, near or far; on: asked
    assert SS.begins_lost("uncap", {"now": dict(on, of=dict(now["of"], at=[3.4, 0.0, 0.9]))})             # the container left behind
    pip = lambda x: {"now": {"kind": "tool", "at": [x, 0.3, 1.0], "hand": None}}
    assert SS.begins_lost("pipette", pip(17.1)) and SS.begins_lost("recap", {"now": {"kind": "recap", "on": False, "at": [3.4, 0.1, 1.0]}})
    assert not SS.begins_lost("pipette", pip(1.1)) and not SS.begins_lost("recap", {"now": {"kind": "recap", "on": False, "at": [0.5, 0.1, 1.0]}})      # a recap begins with its cap off
    for r in ({}, {"now": None}, {"now": {"kind": "door", "at": None}}, {"now": {"kind": "pick", "at": [0.9, 0.4, 0.8]}}):
        assert not SS.begins_lost("pick", r) and not SS.begins_lost("door", r)                            # an older host says nothing; a thing in the robot's room is asked
    monkeypatch.setenv("HOST2_LOST_TURNS", "0")
    assert SS.begins_lost("uncap", K213) and not SS.begins_lost("place", {"now": {"kind": "place", "held": False, "hand": None}})      # by itself; the older rule keeps its own switch


def test_that_very_uncap_takes_no_turn_and_no_charge(monkeypatch, tmp_path):
    from rua.tests.test_why_pipette_1222 import session

    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_BEGINS_LOST", v)
        s, _h = session(["no code"] * 9)
        s.start = dict(s.start or {}, verb_class="uncap")
        s.link.reward = lambda: json.loads(json.dumps(K213))
        rec = s.run()
        assert (rec["turns"] > 0) == (v == "0") and (rec["end"] == "not_available") == (v == "1")
    assert rec["reward"][0]["was"] == "put_down"
    d = tmp_path / "drivers" / "slot38"
    d.mkdir(parents=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"driver": {"task": "t"}, "slots": {"38": {}}}))
    (d / "verbs.jsonl").write_text(json.dumps({"round": 0, "ep": "e", "n": 213, "k": 213, "key": "174|Uncap nmr_tube_3.", "verb_class": "uncap", "turns": 0, "end": rec["end"],
                                               "verdict": {"success": False, "code": "WAS_OFF"}, "reward": rec["reward"]}) + "\n")
    (d / "samples_r0000.jsonl").write_text("")
    st = RL.score_round(tmp_path, 0, credit="gae2")
    assert [(x["driver"], x["k"], x["was"], x["now"]) for x in st["begins_lost"]] == [("slot38", 213, "put_down", "WAS_OFF")]
    assert st["asked"] == 0 and st["samples"] == 0 and not st["costly"]                                   # said aloud, no row, no charge


def test_the_round_counts_the_steps_that_were_not_asked(tmp_path):
    d = tmp_path / "drivers" / "slot1"
    d.mkdir(parents=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"driver": {"task": "t"}, "slots": {"1": {}}}))
    row = lambda k, stage, **s0: {"round": 0, "ep": "e", "n": k, "k": k, "key": f"0|Pour {k}.", "verb_class": "pour", "turns": 0, "end": "not_available", "verdict": {"success": False, "code": "DROPPED"},
                                  "reward": [dict({"turn": 0, "phi": 0.0, "stage": stage}, **s0)]}
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (row(3, "not_available", was="over"), row(4, "not_available"))))
    (d / "samples_r0000.jsonl").write_text("")
    st = RL.score_round(tmp_path, 0, credit="gae2")
    assert [(x["driver"], x["k"], x["was"], x["now"]) for x in st["begins_lost"]] == [("slot1", 3, "over", "DROPPED")] and sum(st["not_available"].values()) == 2 and st["asked"] == 0


def test_scoring_a_round_takes_the_new_settings(tmp_path):
    d = tmp_path / "round_0001"
    d.mkdir()
    AD.keep(d / "turns.json", tries("pick", 30, 1))
    assert [a for a, _ in AD.past(tmp_path, 9, AD.ROUNDS2)] == [8] and AD.past(tmp_path, 9) == []                  # gae2 reads 16 rounds back
    assert json.loads((d / "turns.json").read_text())[0]["cls"] == "pick"


# ---------------------------------------------------------------- --blocked-grip: a pick whose grip does not fit where the thing goes next (for an earlier version, default 0)
FITS = "- With the right hand turned as now it is there when that hand's xyz is [0.493, -0.21, 0.964]."
BESIDE_IT = "- It stands upright with the left hand at yaw_deg 70, pitch_deg 21, roll_deg 0; turned so, its base centre is 25 mm nearer to the robot than that point, at [0.666, 0.229, 1.398], when that hand's xyz is [0.667, 0.234, 1.456]."
NOWHERE = ("- Its base centre at exactly that point, upright in the left hand as it is held now: the left hand index 1 would be 15 mm inside agilent_gc8890b. That hand turned about the upright axis "
           "(from where the robot stands, that exact point only) by 30, -30, 60, -60, 90, -90 deg: not clear either.")
ABOVE = NOWHERE + " With its base centre 10 mm above that point the hand stands clear at yaw_deg -21, pitch_deg 15, roll_deg -2: that hand's xyz is then [0.4, 0.1, 1.3]."


def test_what_a_places_text_says_of_the_grip():
    head = "== THE STEP (place) ==\nInstruction: Place a at b.\n"
    assert [RL.grip_blocked(head + x) for x in (FITS, BESIDE_IT, NOWHERE, ABOVE, "- nothing known")] == [False, False, True, False, None] and RL.grip_blocked(None) is None


def test_the_same_in_the_words_of_the_first_message_of_run4():
    """RUA_FIRST_TEXT=2 says the same facts in other words (run4: 50 of 50 places were "unread" by the old words alone); made here by the code that makes them, not by hand."""
    from rua.host2 import first_text as FT

    place = "- The place b:P2: a's base centre belongs at [0.496, -0.21, 0.945], within 69 mm sideways and 25 mm in height, tilted less than 15 deg."
    held = "- a is held in the right hand and turns with it. That hand is turned now: fingers forward, palm down; at this turn a stands upright. Its base centre is [+0.003, -0.000, -0.019] from that hand's xyz [0.188, -0.232, 1.019] now."
    hands = {"right": {"holding": "a", "xyz": [0.188, -0.232, 1.019], "ypr": [20, 0, 0], "quat": [0.0, 0.0, 0.17365, 0.98481]}}
    for line, want in ((FITS, False), (NOWHERE.replace("left", "right"), True), (ABOVE.replace("left", "right"), False)):
        ls = FT._place([place, held, line], {"tilt": 0.0}, hands)
        said = "\n".join(FT._short(x) for x in ls)
        assert ("takes the right hand to xyz" in said or "Held as now the right hand does not get there" in said) and line not in said, said
        assert RL.grip_blocked(said) is want, said


ELSEWHERE = {"None|None"}          # (these rows name no place: a grip was once read to fit there)


def grips(tmp_path, text, between=(), place_k=4, item="a", lying=False, grip=0.3, fitted=ELSEWHERE, **pick):
    """A done pick of a (k 1), what comes between, the first message of a place at place_k: what the pick's end pays, the counts."""
    p = RL.verb_of(T.row([0.05, 0.5, 1.0], cls="pick", k=1, **{"ok": True, **pick}) | {"item": "a"})
    p["lying"] = lying
    vs = [p] + [RL.verb_of(T.row([0.0, 1.0], ok=True, cls=c, k=k) | {"item": i, "assisted": helper}) for k, c, i, helper in between]
    f = tmp_path / "samples.jsonl"
    rows = [{"messages": [{"role": "system", "content": NOWHERE}, {"role": "user", "content": c}], "reply": "x", "meta": {"ep": p["ep"], "k": place_k, "turn": t, "verb_class": "place", "item": item}}
            for t, c in ((1, [{"type": "text", "text": text}, {"type": "image"}]), (2, NOWHERE))]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = RL.score([("d", vs, [], f)], None, write=False, lying_pick=0.6, **({} if grip is None else {"blocked_grip": grip, "fitted": fitted}))
    return round(p["outcome"], 3), st.get("blocked_grips"), st["S"]


def test_a_pick_pays_less_when_the_hand_does_not_fit_at_the_next_place_only_when_asked(tmp_path):
    n = {"picks": 1, "then placed": 1}
    assert grips(tmp_path, NOWHERE, grip=None)[:2] == (1.0, None)                                                 # default: nothing is read, nothing changes
    for zero in (0, 0.0):
        assert grips(tmp_path, NOWHERE, grip=zero)[:2] == (1.0, {**n, "blocked": 1}) and grips(tmp_path, NOWHERE, grip=zero, lying=True)[0] == 0.6      # 0: counted for the log, paid as before
    assert grips(tmp_path, NOWHERE) == (0.7, {**n, "blocked": 1}, 1.0) and grips(tmp_path, FITS)[:2] == (1.0, {**n, "fits": 1})      # S is what it was
    assert grips(tmp_path, ABOVE)[:2] == grips(tmp_path, BESIDE_IT)[:2] == (1.0, {**n, "fits": 1}) and grips(tmp_path, "other words")[:2] == (1.0, {**n, "unread": 1})
    assert grips(tmp_path, NOWHERE, grip=0.8)[0] == RL.PARTIAL and grips(tmp_path, NOWHERE, lying=True)[0] == RL.PARTIAL      # never below a try that stopped just short of done


def test_only_the_models_own_pick_of_that_thing_with_nothing_between(tmp_path):
    assert grips(tmp_path, NOWHERE, item="b")[1] == {"picks": 1} and grips(tmp_path, NOWHERE, place_k=0)[1] == {"picks": 1}      # another thing; a place before the pick
    assert grips(tmp_path, NOWHERE, between=((2, "uncap", "a", True),))[:2] == (1.0, {"picks": 1})                 # the helper had it in between: no longer the model's grip
    assert grips(tmp_path, NOWHERE, between=((2, "door", "x", False), (3, "press", None, True)))[0] == 0.7          # other things do not matter
    assert grips(tmp_path, NOWHERE, ok=False)[1] in (None, {}) and grips(tmp_path, NOWHERE, by="auto")[1] in (None, {})      # a pick that is not done, or not the model's


def test_a_place_that_was_begun_aside_because_nothing_is_clear_counts_as_blocked(tmp_path):
    """a aside start (labtask/asidestart.py) sets the thing down for the model there: the sentence is gone from the text, the pick's grip was the same."""
    p = RL.verb_of(T.row([0.05, 1.0], ok=True, cls="pick", k=1) | {"item": "a"})
    f = tmp_path / "samples.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "it stands beside its place"}], "reply": "x", "meta": {"ep": p["ep"], "k": 4, "turn": 1, "verb_class": "place", "item": "a"}}) + "\n")
    for start, pays in (("aside", 0.7), ("far", 1.0)):
        q = RL.verb_of(T.row([0.05, 1.0], ok=True, cls="place", k=4) | {"item": "a", "start": start})
        p["outcome"] = 1.0
        RL.score([("d", [p, q], [], f)], None, write=False, blocked_grip=0.3, fitted=ELSEWHERE)
        assert round(p["outcome"], 3) == pays


def test_a_place_where_no_grip_ever_fitted_says_nothing_about_the_grip(tmp_path):
    """at 30 of 79 blocked places of run3 and run4 no recorded grip ever fitted (out of the arm's reach from where the robot stands, or the room): the pick cannot help it."""
    n = {"picks": 1, "then placed": 1}
    assert grips(tmp_path, NOWHERE, fitted=())[:2] == (1.0, {**n, "blocked, as every grip there so far": 1})
    run = tmp_path / "run"
    for j, st in ((1, {"grip_fits_at": ["lab|3|Place a at b."]}), (2, {"S": 0.1})):      # round 2 was scored without the key: the list before it holds
        (run / f"round_{j:04d}").mkdir(parents=True)
        (run / f"round_{j:04d}" / "stats.json").write_text(json.dumps(st))
    pick = T.row([0.05, 1.0], ok=True, cls="pick", k=1) | {"item": "a"}
    got = {}
    for key in ("3|Place a at b.", "5|Place a at c."):
        p = RL.verb_of(pick)
        f = tmp_path / "samples.jsonl"
        f.write_text(json.dumps({"messages": [{"role": "user", "content": NOWHERE}], "reply": "x", "meta": {"ep": p["ep"], "k": 4, "turn": 1, "verb_class": "place", "item": "a", "key": key, "step_task": "lab/v3/place"}}) + "\n")
        old = RL.new_round
        RL.new_round = lambda *_a: [("d", [p], [], f)]
        try:
            st = RL.score_round(run, 3, blocked_grip=0.3)
        finally:
            RL.new_round = old
        got[key] = round(p["outcome"], 3)
        assert st["grip_fits_at"] == ["lab|3|Place a at b."]
    assert got == {"3|Place a at b.": 0.7, "5|Place a at c.": 1.0}


def test_the_loop_hands_the_key_on_and_says_the_counts():
    src = (Path(RL.__file__).parent / "loop.py").read_text()
    assert '"blocked_grip"' in src.split("CONTROL = ")[1].split("\n")[0] and 'for key in ("lying_pick", "wrong_done", "turn_clock", "blocked_grip", "held_end"):' in src and 'st.get("blocked_grips")' in src


def test_the_rule_says_only_what_the_step_does(monkeypatch):
    """A place, a pour and a swirl go on when a hand has the thing again; an uncap whose bottle was taken up again keeps its 6 turns, and its rule does not promise otherwise."""
    monkeypatch.setenv("HOST2_LOST_TURNS", "3,6")
    for cls in ("place", "pour", "swirl"):
        assert SS.lost_rule(cls).endswith("6 turns after that thing has fallen over where no hand has it again")
    for cls in ("uncap", "recap", "pipette"):
        assert SS.lost_rule(cls).endswith("6 turns after that thing has fallen over")
    assert "6 turns" not in SS.lost_rule("pick")


# ------------------------------------------------------------------------------------------------ HOST2_PHI_RIGHTED: an uncap whose container lies
def _lying(monkeypatch, on=True, begins=None, tw=0.0):
    """-> f(hand on it?, tilt, ...): uncap's phi of a bottle at that tilt; begins = the tilt at the first reading."""
    from rua.skills import _reward as RW
    from rua.tests import test_why_cap_1222 as C

    monkeypatch.setattr(RW, "RIGHTED", on)
    mem, far = {}, C.hand([0.1, 0.4, 1.1], 0.177)
    BOT = [float(x) for x in RW.item_box(C.world(), "bottle")[0]]

    def f(tilt, at=None, held=False, cap=False, tw=tw, **k):
        h = far if at is None and not (held or cap) else C.hand(C.MID if cap else at or BOT, 0.058, holding="bottle" if held else None, gripped="bottle_cap" if cap else None)
        return C.uncap(h, mem, tw=tw, container_tilt_deg=tilt, **k)["phi"]
    if begins is not None:
        f(begins)
    return f


def test_off_the_way_back_up_is_what_it_was(monkeypatch):
    f = _lying(monkeypatch, on=False, begins=90.0)
    assert f(90.0, held=True) == f(60.0, held=True) == f(35.0, held=True) < 0.05                                    # turning it up: +.00 in 14 of 14; only the way to the cap counts


def test_a_container_that_lay_at_the_start_pays_every_step_back_up_and_all_the_rest_on_top(monkeypatch):
    f = _lying(monkeypatch, begins=90.0)
    v = [f(90.0), f(90.0, held=True), f(60.0, held=True), f(35.0, held=True), f(5.0, held=True), f(0.0, cap=True), f(0.0, tw=225.0), f(0.0, tw=451.0, on=False, cap_in_hand=False)]
    assert all(a < b for a, b in zip(v, v[1:])) and v[0] < 0.03 and v[1] == 0.125 and v[3] < 0.25 <= v[4] and v[-1] == pytest.approx(0.925)
    assert f(0.0, tw=451.0, on=False, cap_in_hand=False, success=True) == 1.0


def test_throwing_it_over_and_setting_it_up_again_earns_nothing(monkeypatch):
    f = _lying(monkeypatch, begins=0.0)
    stood, turned = f(0.0), f(0.0, tw=225.0)
    fell, up = f(90.0, tw=225.0), f(40.0, held=True, tw=225.0)
    assert fell == pytest.approx(0.4 * turned, abs=0.05) and fell < up < turned and f(0.0, tw=225.0) == turned and f(0.0) == stood      # a state's worth, whatever came before
    off = _lying(monkeypatch, on=False, begins=0.0)
    off(0.0, tw=225.0)
    assert off(90.0, tw=225.0) == pytest.approx(0.4 * turned, abs=1e-6)                                            # the fall costs what it cost


def test_a_try_whose_container_never_lies_is_paid_as_before(monkeypatch):
    way = ((0.0, {}), (5.0, dict(cap=True)), (12.0, dict(cap=True, tw=225.0)), (20.0, dict(cap=True, tw=451.0, on=False, cap_in_hand=True)), (3.0, dict(tw=451.0, on=False, cap_in_hand=False)), (0.0, dict(tw=451.0, on=False, cap_on_floor=True)))
    a, b = [], []
    for x, to in ((False, a), (True, b)):
        f = _lying(monkeypatch, on=x)
        to.extend(f(t, **k) for t, k in way)
    assert a == b and len(set(a)) == len(a)


def test_turning_or_opening_a_container_that_lies_earns_nothing(monkeypatch):
    for begins in (0.0, 90.0):
        f = _lying(monkeypatch, begins=begins)
        lies = f(90.0, cap=True)
        assert f(90.0, cap=True, tw=300.0) == lies and f(90.0, cap=True, tw=451.0, on=False) <= lies
        f(0.0, tw=451.0, on=False)
        assert f(90.0, tw=451.0, on=False) >= 0.4                                                                  # opened standing, knocked over then: lost, as it was
    f = _lying(monkeypatch, on=False, begins=90.0)
    assert f(90.0, cap=True, tw=451.0, on=False) == 0.4 > f(90.0, cap=True)                                        # as it was: .4 for the open one


def test_the_switch_reaches_the_simulators():
    from rua.rl_lab import fleet

    s = fleet.start_script()                                   # (in a frozen version: the live repo's, tests/conftest.py)
    assert "HOST2_PHI_RIGHTED=${HOST2_PHI_RIGHTED:-0}" in s


def capped(tilt, ok=True, **now):
    """An uncap in three answers: grips, lets the open cap go (the state then reads done), says done()."""
    said = dict(kind="uncap", on=False, hand=None, tilt=tilt) | now
    sig = [{"turn": t, "phi": p, "terms": {}, "events": [], "now": n} for t, p, n in ((0, 0.0, dict(said, on=True, tilt=0.0)), (1, 0.35, dict(said, on=True, tilt=0.0)), (2, 1.0 if ok else 0.9, said), (3, 1.0 if ok else 0.9, said))]
    return T.row([0.0, 0.35, 1.0 if ok else 0.9, 1.0 if ok else 0.9], ok=ok, cls="uncap", k=1, end="done") | {"reward": sig}


def test_a_cap_that_lies_open_side_up_is_read_from_the_last_state():
    up = lambda row: RL.verb_of(row)["cap_up"]
    assert up(capped(180.0)) and up(capped(140.0)) and not up(capped(0.0)) and not up(capped(90.0))              # on its side: it stands again when the next step begins
    assert not up(capped(180.0, hand="right")) and not up(capped(180.0, on=True)) and not up(capped(180.0, ok=False)) and not up(capped(None))
    assert not up(capped(180.0) | {"verb_class": "recap"}) and not up(T.row([0.0, 1.0], ok=True, cls="uncap", k=1))      # (an old round without the state)


def test_cap_up_takes_from_the_answer_that_let_the_cap_go_only_when_asked():
    def rec(row, **kw):
        v, seen = RL.verb_of(row), {}
        old = RL.turn_record
        RL.turn_record = lambda *a, **k: seen.setdefault("r", old(*a, **k))
        try:
            st = RL.score([("d", [v], [], "/nonexistent")], None, write=False, **kw)
        finally:
            RL.turn_record = old
        return [round(x, 4) for x in seen["r"]["r"]], st
    was, st = rec(capped(180.0))
    assert rec(capped(180.0), cap_up=1.0)[0] == was == rec(capped(0.0))[0] and "caps_open_side_up" not in st
    got, st7 = rec(capped(180.0), cap_up=0.7)
    assert [round(a - b, 4) for a, b in zip(got, was)] == [0.0, -0.3, 0.0] and st7["caps_open_side_up"] == [1, 1]        # not from the grip, not from the done() after it
    assert st7["S"] == st["S"] and st7["ok"] == st["ok"] == 1                                                     # the counts are what they were
    assert rec(capped(0.0), cap_up=0.7)[0] == was and rec(capped(180.0, ok=False), cap_up=0.7)[0] == rec(capped(180.0, ok=False))[0]


def test_the_loop_hands_cap_up_on():
    src = (Path(RL.__file__).parent / "loop.py").read_text()
    assert '"cap_up"' in src.split("CONTROL = ")[1].split("\n")[0] and 'how += ["--cap-up", self.a.cap_up] if self.a.cap_up is not None else []' in src


def lost_row(cls, phis, ok=False, k=1, item="bottle", start=None, **last):
    """A try whose loss is read from its last but one answer on: `last` = that reading (events, stage, now); start = the reading before the first answer, if it was so already."""
    n = len(phis) - 1
    sig = [{"turn": t, "phi": p, "terms": {}, "events": [], "now": {}, "stage": "reach"} | (dict(start or {}) if t == 0 else dict(last) if t >= n - 1 else {}) for t, p in enumerate(phis)]
    return T.row(phis, ok=ok, cls=cls, k=k, end="turns_used") | {"reward": sig, "item": item}


OWN = lambda kind, item="bottle": [{"kind": kind, "item": item, "own": True}]


def test_what_is_lost_for_good_is_read_from_the_simulators_own_state():
    L = RL.lost_for_good
    up, lying, floor = ({"name": "bottle", "how": h} for h in ("up", "lying", "floor"))
    assert L(lost_row("uncap", [0.0, 0.35, 0.4, 0.4], now={"on": False, "how": "floor", "of": up})) == (2, "floor")          # the cap
    assert L(lost_row("recap", [0.0, 0.3, 0.1, 0.1], now={"on": False, "how": "up", "of": lying}, stage="reach")) == (2, "open")
    assert L(lost_row("uncap", [0.0, 0.3, 0.1, 0.1], now={"on": False, "of": lying}, stage="lying")) is None                  # the signal knows that nothing ran out
    assert L(lost_row("uncap", [0.0, 0.3, 0.1, 0.1], now={"on": True, "of": lying})) is None                                  # closed: a hand sets it up again
    assert L(lost_row("pick", [0.0, 0.3, 0.1, 0.1], now=lying, events=OWN("knocked_over"))) is None                           # closed, on the bench
    assert L(lost_row("pick", [0.0, 0.3, 0.1, 0.1], now=lying | {"spill": {"runs_out_ml": 3.0}})) == (2, "spilled")
    assert L(lost_row("place", [0.0, 0.3, 0.1, 0.1], stage="spills")) == (2, "spilled") and L(lost_row("pick", [0.0, 0.3, 0.0, 0.0], now=floor)) == (2, "floor")
    assert L(lost_row("pour", [0.0, 0.3, 0.0, 0.0], stage="let_go", events=OWN("dropped"))) == (2, "floor") and L(lost_row("pour", [0.0, 0.3, 0.2, 0.2], events=OWN("spilled"))) == (2, "spilled")
    assert L(lost_row("door", [0.0, 0.3, 0.2, 0.2], events=[{"kind": "knocked_over", "item": "other", "moved_mm": 50.0}])) is None      # a neighbour
    spilt = dict(now=lying | {"spill": {"runs_out_ml": 3.0}})
    assert L(lost_row("pick", [0.0, 0.3, 0.1, 0.1], start=spilt, **spilt)) is None                                            # it lay spilt before the first answer: not the policy's
    assert L(lost_row("pick", [0.0, 0.3, 1.0, 1.0], ok=True, now=floor)) is None and L(T.row([0.0, 0.3], cls="pick", k=1)) is None      # done; an old row without a state


def lost_score(rows, **kw):
    vs, seen, old = [RL.verb_of(r) for r in rows], {}, RL.turn_record
    RL.turn_record = lambda v, *a, **k: seen.setdefault(v["k"], old(v, *a, **k))
    try:
        st = RL.score([("d", vs, [], "/nonexistent")], None, write=False, **kw)
    finally:
        RL.turn_record = old
    return {k: [round(x, 4) for x in r["r"]] for k, r in seen.items()}, st


def test_lost_pay_takes_the_whole_try_back_on_the_answer_that_lost_it():
    row = lost_row("uncap", [0.0, 0.35, 0.8, 0.4, 0.4], now={"on": False, "how": "floor", "of": {"how": "up"}})
    was, st = lost_score([row])
    assert was[1] == [0.35, 0.45, -0.4, 0.2] and "lost_for_good" not in st                                                    # the way .4 and the end .2: .6 as before
    got, st0 = lost_score([row], lost_pay=0.0)
    assert got[1] == [0.35, 0.45, -1.0, 0.2] and abs(sum(got[1])) < 1e-9 and st0["lost_for_good"] == {"uncap, floor": [1, 0.6]}      # once, on the answer whose cap fell
    assert (st0["S"], st0["ok"]) == (st["S"], st["ok"])
    assert lost_score([row], lost_pay=0.6)[0] == was and lost_score([row], lost_pay=0.25)[0][1][2] == -0.75
    gone = lost_row("pick", [0.0, 0.5, 0.0, 0.0], now={"how": "floor"})
    assert lost_score([gone], lost_pay=0.0)[0] == lost_score([gone])[0]                                                       # the signal took it all already: not twice
    fine = lost_row("uncap", [0.0, 0.35, 0.35, 0.35], now={"on": True, "of": {"how": "up"}})
    assert lost_score([fine], lost_pay=0.0)[0] == lost_score([fine])[0]


def test_lost_pay_reads_the_walk_after_a_done_pick():
    pick = lambda: T.row([0.0, 0.5, 1.0, 1.0], ok=True, cls="pick", k=1, end="done") | {"item": "vial"}
    walk = lambda code: T.row([], ok=code == "OK", cls="base", k=2, by="auto") | {"verdict": {"success": code == "OK", "code": code}, "turns": 0, "reward": []}
    was, st = lost_score([pick(), walk("OK")], lost_pay=0.0)
    assert was[1] == [0.5, 0.5, 1.0] and st["lost_for_good"] == {}
    got, st0 = lost_score([pick(), walk("CARRY_LOST")], lost_pay=0.0)
    assert got[1] == [0.5, -1.5, 1.0] and st0["lost_for_good"] == {"pick, on the walk": [1, 2.0]} and st0["ok"] == st["ok"] == 1      # the answer that made the pick, not the done() after it
    assert lost_score([pick(), walk("NOT_AT_STATION")], lost_pay=0.0)[0][1] == was[1] == lost_score([pick(), walk("CARRY_LOST")])[0][1]      # it never got there but holds it; and the knob off
    assert lost_score([pick(), walk("CARRY_LOST")], lost_pay=0.0, lying_pick=0.6)[0][1] == got[1]                             # no second price


def test_the_loop_hands_lost_pay_on():
    src = (Path(RL.__file__).parent / "loop.py").read_text()
    assert '"lost_pay"' in src.split("CONTROL = ")[1].split("\n")[0] and 'how += ["--lost-pay", self.a.lost_pay] if self.a.lost_pay is not None else []' in src
