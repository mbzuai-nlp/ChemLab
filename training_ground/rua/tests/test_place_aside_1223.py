"""12-23: a place that begins with its thing set down on a free spot (training only: the stage "aside" of the class place; rua/host2/labtask/asidestart.py)."""
import contextlib
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NSP

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
from rua.host2 import step_session as SS  # noqa: E402
from rua.host2.labtask import asidestart as AS, assist as A, gate as GT, heldstart as HS, nearstart as HN  # noqa: E402
from rua.rl_lab import curriculum as CU, nearstart as NR  # noqa: E402
from rua.skills import _clear_turn as CT, _facts as F  # noqa: E402

NONE = ("Its base centre at exactly that point, upright in the right hand as it is held now: the right hand palm would be 100 mm inside nabertherm_l9. That hand turned about the upright axis (from where "
        "the robot stands, that exact point only) by 30, -30, 60, -60, 90, -90 deg: not clear either; nor 25 mm to any side of it.")
ABOVE = NONE + " With its base centre 60 mm above that point the hand stands clear as it is turned now: that hand's xyz is then [0.536, -0.076, 1.100]."
NO_WAY = NONE.replace("the right hand palm would be 100 mm inside nabertherm_l9", "the hand stands clear, but no way to it was found from where it is now")
TURNED = NONE.replace("by 30, -30, 60", "by 30 deg: it stands clear, but no way to it was found from where it is now; by -30, 60")


# ------------------------------------------------------------------------------------------------ which places
def test_only_where_the_facts_name_no_pose_at_all():
    assert AS.no_pose(NONE) and not any(AS.no_pose(t) for t in (ABOVE, NO_WAY, TURNED, None, "", "With the right hand turned as now it is there when that hand's xyz is [0.5, 0.1, 1.0]."))


def test_the_words_are_those_of_the_facts():
    src = inspect.getsource(F.hand_at) + inspect.getsource(F.clear_turn)
    assert f"Its base centre {AS.NOT_CLEAR}" in src and src.count(AS.CLEAR) >= 5 and "the hand stands clear, but no way" in src and "mm above that point the hand stands clear" in src


# ------------------------------------------------------------------------------------------------ where it is set down
def test_the_spot_is_free_near_the_place_and_not_on_it():
    pts = AS.grid((0.0, 0.0), 0.0)
    assert len(pts) == 900 and max(x for x, _ in pts) == pytest.approx(0.48) and max(abs(y) for _, y in pts) == pytest.approx(0.44)
    goal, r, bottle = (0.40, 0.10, 0.90), 0.03, (0.30, -0.10, 0.04)
    out = AS.pick_spots(pts, goal, r, [bottle], lambda x, y, rr: 0.90 if y < 0.30 else 0.60)
    assert out and all(math.dist(p[:2], goal[:2]) >= 2 * r + AS.GAP_M for p in out)
    assert all(math.dist(p[:2], bottle[:2]) >= bottle[2] + r + min(AS.ROOMS_M) for p in out) and all(p[1] < 0.30 for p in out)      # the step down (0.30 m lower) is no bench
    assert all(math.dist(a[:2], b[:2]) >= AS.APART_M for i, a in enumerate(out) for b in out[:i])
    assert AS.pick_spots(pts, goal, r, [], lambda *_: None) == []
    narrow = AS.pick_spots(pts, goal, r, [], lambda x, y, rr: 0.90 if rr < r + 0.05 else None)
    assert narrow and math.dist(narrow[0][:2], goal[:2]) < 0.2                                                                       # no wide room anywhere: the narrower one


# ------------------------------------------------------------------------------------------------ the start itself, on a stand-in
class World:
    """One bottle in the right hand; what is done to it is written down."""

    def __init__(self, mp, text=NONE, free=(False, True), stays=True, moved=(), slips=True):
        self.did, self.held, self.pos = [], {"right": "bottle"}, [0.3, -0.2, 1.1]
        w = self
        inner = NSP(scene=NSP(containers={"b1": "bottle"}), env_index=0, hold=lambda s: None, pose=lambda n: (list(w.pos), [0, 0, 0, 1]), tilt_deg=lambda q: 0.0 if stays else 40.0)
        ad = NSP(name="unitree_g1d_dex3", hands=lambda bs: ("left", "right"), holding=lambda bs, h: w.held.get(h), gripped=lambda bs, h: None)
        self.port = NSP(SC=NSP(STATE={"adapter": ad}), body=[NSP(), None, "bench"], _inner=lambda: inner)
        self.sess = NSP(ctx={"container": "b1", "plan": {"to": {"place": "pad"}}, "pre_pos": {"bottle": [0.3, -0.2, 1.1]}, "place_d0": 0.5, "place_turn": {"hand": "right"}}, inner=inner, _reward_at=lambda what: w.did.append(what))
        mp.setattr(AS, "told", lambda s, c: (text, {"r": 0.03, "h": 0.1, "spec": {"base_offset_m": 0.01}}, [0.4, 0.1, 0.9]))
        mp.setattr(AS, "spots", lambda *a: [(0.2, 0.0, 0.9), (0.2, -0.1, 0.9)])
        said = iter(free)
        mp.setattr(CT, "ask_body", lambda *a, **k: [{"free": next(said)}])

        class Before:
            lost = []

            def __init__(self, port, sess):
                self.snap = {}

            def back(self):
                w.did.append("back"); w.held["right"] = "bottle"; w.pos[:] = [0.3, -0.2, 1.1]
        mp.setattr(HS, "Before", Before)

        class Go:
            def __init__(self, *a):
                pass

            def act(self, control, **kw):
                w.did.append((control, kw["shape"]))
                if slips:
                    w.held.clear()
        mp.setattr(HS, "Go", Go)
        mp.setattr(A, "_Hold", lambda port: contextlib.nullcontext())
        mp.setattr(A, "_walk_pose", lambda port: w.did.append("arms in"))
        mp.setattr(A, "ready_pose", lambda port: w.did.append("arms up") or {"arrival": "ready"})
        mp.setattr(A, "disturbed", lambda port, snap, held=(): list(moved))

        def down(inner_, n, foot, base):
            w.did.append(("set", foot)); w.pos[:] = [foot[0], foot[1], foot[2] + base]
            return list(w.pos), []
        mp.setattr(AS, "set_down", down)
        from rua.isaac import checks as CH
        mp.setattr(CH, "_target_xyz", lambda *a: [0.4, 0.1, 0.9])

    def begin(self, cls="place"):
        return AS.begin(self.port, {"verb_class": cls}, "aside", self.sess)


def test_it_stands_on_the_first_spot_the_hand_gets_to_and_the_step_counts_from_there(monkeypatch):
    w = World(monkeypatch)
    r = w.begin()
    assert r["start"] == "aside" and r["spot"] == [0.2, -0.1, 0.9] and r["arrival"] == "ready"
    assert w.did == ["arms in", ("set", (0.2, -0.1, 0.9)), ("hand", "open"), "arms up", "start"]
    c = w.sess.ctx
    assert c["pre_pos"] == {"bottle": [0.2, -0.1, 0.91]} and c["place_d0"] == pytest.approx(math.dist([0.2, -0.1, 0.91], [0.4, 0.1, 0.9])) and "place_turn" not in c


@pytest.mark.parametrize("kw, why", [(dict(text=ABOVE), "name a pose"), (dict(text=None), "say nothing"), (dict(free=(False, False)), "no free spot")])
def test_far_with_nothing_touched(monkeypatch, kw, why):
    w = World(monkeypatch, **kw)
    r = w.begin()
    assert r["start"] == "far" and r["asked"] == "aside" and why in r["why_not"] and w.did == [] and w.held == {"right": "bottle"} and w.sess.ctx["place_d0"] == 0.5


@pytest.mark.parametrize("kw, why", [(dict(stays=False), "does not stand"), (dict(moved=("vial",)), "moved"), (dict(slips=False), "still in the hand")])
def test_what_does_not_come_out_goes_back(monkeypatch, kw, why):
    w = World(monkeypatch, **kw)
    r = w.begin()
    assert r["start"] == "far" and why in r["why_not"] and w.did[-2:] == ["back", "start"] and w.held == {"right": "bottle"} and w.sess.ctx["pre_pos"] == {"bottle": [0.3, -0.2, 1.1]}


def test_another_verb_or_an_empty_hand_is_left_alone(monkeypatch):
    w = World(monkeypatch)
    assert w.begin("pour")["why_not"] == "not a place"
    w.held.clear()
    assert w.begin()["why_not"] == "in 0 hands"


def test_the_near_start_hands_it_on(monkeypatch):
    monkeypatch.setattr(AS, "begin", lambda port, row, level, sess: {"start": level})
    assert HN.begin(None, {"verb_class": "place"}, "aside", None) == {"start": "aside"}


# ------------------------------------------------------------------------------------------------ driver and learner
def test_such_a_step_is_asked_though_no_hand_has_its_thing():
    src = inspect.getsource(SS.StepSession)
    assert src.count('self.start.get("start") != "aside" and begins_lost(') == 1


def test_the_driver_draws_it_for_places_only(tmp_path):
    (tmp_path / "gate").mkdir()
    G = GT.Gate(tmp_path / "gate", tmp_path / "a")
    G.save(round=3)
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"place": {"aside": 0.5}, "pour": {"held": 1.0}}}}))
    ask = lambda c: [G.near("T")({"k": k, "verb_class": c, "instruction": "x"}) for k in range(200)]  # noqa: E731
    x = ask("place")
    assert set(x) == {"aside", None} and 0.35 < x.count("aside") / 200 < 0.65 and set(ask("pour")) == {"held"} and set(ask("pick")) == {None}


def rows(tmp, rs):
    d = tmp / "drivers" / "slot1"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "verbs.jsonl", "a") as f:
        for i, (rnd, start, ok) in enumerate(rs):
            f.write(json.dumps({"round": rnd, "key": f"{i}|x", "ep": f"E{rnd}", "n": i, "k": i, "command": 0, "verb_class": "place", "instruction": "x", "verdict": {"success": ok, "code": "OK" if ok else "TOPPLED"},
                                "reward": [{"turn": 0, "phi": 0.0}, {"turn": 1, "phi": 1.0 if ok else 0.2}], "turns": 1, "controls": ["move:reached"], "end": "done", **({"start": start} if start else {})}) + "\n")


def test_places_from_far_do_not_take_the_share_back_but_these_do(tmp_path):
    o = NR.plan(tmp_path, 0, "place=0.5", "recap=held,place=aside")
    assert o["rounds"]["0"] == {"place": {"aside": 0.5}} and "place 0.5" in NR.line(o, 0)
    rows(tmp_path, [(0, None, True)] * 40 + [(0, "aside", False)] * 10)
    assert NR.plan(tmp_path, 1, "place=0.5", "recap=held,place=aside")["rounds"]["1"] == {"place": {"aside": 0.5}}
    rows(tmp_path, [(1, "aside", i < 16) for i in range(20)])
    assert NR.plan(tmp_path, 2, "place=0.5", "recap=held,place=aside")["rounds"]["2"] == {"place": {"aside": 0.25}}


def test_never_unless_named():
    assert NR.stage_of("held", "place") == NR.stage_of("near2", "place") == NR.stage_of("recap=held", "place") == "" and NR.stage_of("place=aside", "place") == "aside"
    for bad in ("place=held", "pick=aside", "aside"):
        with pytest.raises(ValueError):
            NR.stage_of(bad, "place")


def test_no_more_places_are_asked_for_it(tmp_path):
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"place": {"aside": 0.5}, "pour": {"held": 1.0}}}}))
    assert CU.near_floors(tmp_path, 3) == {"pour": CU.NEAR_FLOOR}


def test_a_grip_whose_thing_was_set_down_for_it_is_still_a_grip_that_did_not_fit(tmp_path):
    """the start takes the sentence away that --blocked-grip reads: the row's start says it instead."""
    from rua.rl_lab import reward as RL
    from rua.tests import test_reward6_1223 as T6

    def paid(text, start, grip=0.3):
        p = RL.verb_of(T6.T.row([0.05, 0.5, 1.0], cls="pick", k=1, ok=True) | {"item": "a"})
        q = RL.verb_of(T6.T.row([0.0, 0.2], cls="place", k=4, ok=False) | {"item": "a", **({"start": start} if start else {})})
        f = tmp_path / "samples.jsonl"
        f.write_text(json.dumps({"messages": [{"role": "user", "content": text}], "reply": "x", "meta": {"ep": p["ep"], "k": 4, "turn": 1, "verb_class": "place", "item": "a"}}) + "\n")
        st = RL.score([("d", [p, q], [], f)], None, write=False, **({"blocked_grip": grip, "fitted": T6.ELSEWHERE} if grip else {}))
        return round(p["outcome"], 3), (st.get("blocked_grips") or {}).get("blocked", 0)
    stands = "- a stands upright on the bench, in no hand."
    assert paid(stands, "aside") == paid(T6.NOWHERE, None) == (0.7, 1)
    assert paid(stands, None) == (1.0, 0) and paid(T6.FITS, None) == (1.0, 0) and paid(stands, "aside", None) == (1.0, 0)


def test_the_facts_are_asked_in_this_robots_own_frame(monkeypatch):
    """(lab 5, styrene_250ml): asked outside it, the hand was looked at 2.8 m up in empty air, found clear, and no thing was ever set aside."""
    said, frame = [], []

    def inside(ask):
        frame.append(True)
        try:
            return ask()
        finally:
            frame.pop()
    sess = NSP(ctx={"container": "c"}, _in_body_frame=inside)
    assert AS.framed(sess, lambda: said.append(bool(frame)) or 7) == 7 and said == [True] and not frame
    assert AS.framed(NSP(), lambda: 8) == 8                                     # a session without a frame of its own
    assert "framed(sess, lambda: told(sess, cid))" in inspect.getsource(AS.begin)
