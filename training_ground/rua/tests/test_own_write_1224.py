"""--own-write (rl_lab/reward.py our_losses): a done pick whose thing stood still in the hand and is gone at a write of the walk right after it is nobody's try; HOST2_SET_DOWN_LOST: the walk's record says
that it was lost as the robot was set down (host2/room/route.py, labtask/host_side.py).  Each at 0 = as before."""
import json
from pathlib import Path

import pytest

from rua.host2.labtask import host_side as HS
from rua.host2.room import route as RT
from rua.rl_lab import reward as RL
from rua.tests import test_rl_reward_1222 as T
from rua.tests import test_walk_place_1221 as W
from rua.tests.test_host2_room_1220 import occ, room  # noqa: F401 - fixtures
from rua.tests.test_reward6_1223 import lost_score
from rua.tests.test_rl_reward_1222 import boxes  # noqa: F401 - the made-up scene's fixture (autouse)

SET = "vial is not in the hand any more"
WORDS = (SET, "vial came out of the hand when the robot was set down.", "vial came out of the hand when the arms went to their waiting posture.")


def pick(up=0.14, tilt=0.22, hand=0.0, item="vial", ok=True, k=1, **kw):
    """A pick, its last answer a done(): over it the thing's height and tilt change by so much, the hand by `hand` mm"""
    at = lambda u, t, h: {"name": item, "up_mm": 100.0 + u, "tilt": 3.0 + t, "hands": [{"hand": "left", "on": [], "grip": [9.0, 9.0, 9.0]}, {"hand": "right", "on": [["thumb 2", 4.0]], "grip": [0.7 + h / 1000.0, 0.4, 0.9]}]}
    now = [{"name": item}, at(-90.0, 0.0, 60.0), at(0.0, 0.0, 0.0), at(up, tilt, hand)]
    sig = [{"turn": t, "phi": p, "terms": {}, "events": [], "now": n} for t, (p, n) in enumerate(zip([0.0, 0.5, 1.0 if ok else 0.9, 1.0 if ok else 0.9], now))]
    return T.row([0.0, 0.5, 1.0, 1.0], ok=ok, cls="pick", k=k, end="done") | {"item": item, "reward": sig} | kw


def walk(message=SET, code="CARRY_LOST", k=2):
    return T.row([], ok=code == "OK", cls="base", k=k, by="auto") | {"verdict": {"success": code == "OK", "code": code, "message": message}, "turns": 0, "reward": []}


@pytest.mark.parametrize("words", WORDS)
def test_a_thing_that_stood_still_and_is_lost_at_a_write_is_nobodys_try(words):
    other = pick(k=3, item="flask")
    was, st = lost_score([pick(), walk(words), other], lost_pay=0.0)
    assert st["lost_for_good"] == {"pick, on the walk": [1, 2.0]} and st["ok"] == 2 and 1 in was                                 # as before: the pick pays it all
    got, st1 = lost_score([pick(), walk(words), other], lost_pay=0.0, own_write=1)
    assert 1 not in got and got[3] == was[3]                                                                                 # no row at all; the other try as it was
    assert st1["lost_for_good"] == {} and st1["ok"] == 1 and st1["asked"] == st["asked"] - 1 and st1["lost_at_our_write"] == ["d k 1 vial"]      # neither done nor lost


def test_what_slipped_before_or_cannot_be_read_stays_the_picks_own_loss():
    ours = lambda *rows: [v["item"] for v in RL.our_losses([("d", [RL.verb_of(r) for r in rows], [], "")])]
    assert ours(pick(), walk()) == ["vial"] and ours(pick(up=-0.3, tilt=-0.4), walk()) == ["vial"]
    assert ours(pick(tilt=1.16), walk()) == [] and ours(pick(up=-0.35), walk()) == []                                          # bottle_100ml_1, run6: it turned 1.2 deg in the hand
    assert ours(pick(hand=2.0), walk()) == []                                                                                # the hand itself moved: not known
    old = pick()
    old["reward"] = [{k: v for k, v in s.items() if k != "now"} for s in old["reward"]]
    assert ours(old, walk()) == []
    lying = pick()
    lying["reward"][-1]["now"]["hands"][1]["on"] = []                                                                        # no hand on it at the end
    assert ours(lying, walk()) == []


def test_only_our_writes_only_the_next_walk_only_this_thing():
    ours = lambda *rows: len(RL.our_losses([("d", [RL.verb_of(r) for r in rows], [], "")]))
    met = "while the base drove: the right arm met something (largest force on: held vial): the contact force on it is 450.7 N"
    assert ours(pick(), walk(met)) == 0 and ours(pick(), walk(None)) == 0 and ours(pick(), walk(None, code="OK")) == 0 and ours(pick(), walk(SET, code="NOT_AT_STATION")) == 0
    assert ours(pick(), pick(k=2, item="flask"), walk(k=3)) == 0                                                             # the walk is not the next step
    assert ours(pick(item="vial_1"), walk("vial_10 is not in the hand any more")) == 0 and ours(pick(item="vial_1"), walk("vial_10, vial_1 came out of the hand when the robot was set down.")) == 1
    assert ours(pick(ok=False), walk()) == 0                                                                                 # not done: its own row as ever
    assert ours(pick(assisted=True), walk()) == 0


def test_off_nothing_changes_and_an_old_row_counts_as_before():
    rows = [pick(), walk(), pick(k=3, item="flask")]
    a, b = lost_score(rows, lost_pay=0.0), lost_score(rows, lost_pay=0.0, own_write=0)
    assert a == b and "lost_at_our_write" not in a[1]


def test_the_loop_hands_it_on_and_the_program_takes_it(tmp_path):
    src = (Path(RL.__file__).parent / "loop.py").read_text()
    assert '"own_write"' in src.split("CONTROL = ")[1].split("\n")[0] and 'how += ["--own-write", self.a.own_write] if self.a.own_write else []' in src
    d = tmp_path / "drivers" / "slot1"
    d.mkdir(parents=True)
    rows = [r | {"round": 1, "ep": "E", "key": f"{r['k']}|x"} for r in (pick(), walk(), pick(k=3, item="flask"))]
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    call = lambda k, t: {"messages": [{"role": "user", "content": "x"}], "reply": "y", "meta": {"round": 1, "ep": "E", "k": k, "key": f"{k}|x", "turn": t, "verb_class": "pick"}}
    (d / "samples_r0001.jsonl").write_text("".join(json.dumps(call(k, t)) + "\n" for k in (1, 3) for t in (1, 2, 3)))
    n = {}
    for w in (0, 1):
        RL.main(["score", "--run", str(tmp_path), "--round", "1", "--out", str(tmp_path / f"o{w}"), "--lost-pay", "0", "--own-write", str(w)])
        n[w] = [json.loads(x)["meta"]["k"] for x in (tmp_path / f"o{w}" / "samples.jsonl").read_text().splitlines()]
    assert n == {0: [1, 1, 1, 3, 3, 3], 1: [3, 3, 3]} and json.loads((tmp_path / "o1" / "stats.json").read_text())["left_out"] == {"lost at our own write": 3}


def test_the_walks_record_says_that_it_was_lost_at_the_setting_down(room, occ, monkeypatch):  # noqa: F811
    class Drops(W.PlaceBody):
        def place_base(self, *a):
            r = super().place_base(*a)
            self.held = {}
            return r

    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    o = {"bottle": W.Obj([0, 0, 1, 0, 0, 0, 1])}
    W._sems(monkeypatch, [], [])
    for on, body, want in (("0", Drops, None), ("1", Drops, ["bottle"]), ("1", W.PlaceBody, None)):
        monkeypatch.setenv("HOST2_SET_DOWN_LOST", on)
        ad = body(held={"h1": "bottle"})
        tab, ses = W._setup(room, occ, ad)
        out = W._walk(ad, ses, tab, occ, W._env(o))["outcome"]
        assert out["route"].get("lost_at_set_down") == want and out["status"] == "reached"
        said = HS.lost_at_set_down({"success": False, "code": "CARRY_LOST", "message": None}, [{"control": "walk_pose"}, out])
        assert said == ({"message": "bottle came out of the hand when the robot was set down."} if want else {})
    assert HS.lost_at_set_down({"code": "OK"}, [{"route": {"lost_at_set_down": ["bottle"]}}]) == {} == HS.lost_at_set_down({"code": "CARRY_LOST", "message": "x"}, [{"route": {"lost_at_set_down": ["bottle"]}}])


def test_a_whole_walk_says_it_too(monkeypatch):
    monkeypatch.setenv("HOST2_SET_DOWN_LOST", "1")
    ad = W.PlaceBody(held={"h2": "flask"})
    assert RT._lost_there(ad, None, {"h1": "bottle", "h2": "flask"}) == {"lost_at_set_down": ["bottle"]} and RT._lost_there(ad, None, {"h1": None, "h2": "flask"}) == {}
