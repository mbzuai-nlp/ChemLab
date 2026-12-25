"""what a policy does differently since the run began (rua/rl_lab/habits.py; progress.py and loop.py --habits).  Off: progress.py and the loop's call are as before."""
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]
from rua.rl_lab import habits as H  # noqa: E402

T = "l6_lab1_gc_monitored_ester"
FACTS = "== THE STEP (pick) ==\nInstruction: Pick up tube_1.\n== FACTS ==\n- tube_1: 16 mm across, 100 mm tall. It stands at rack:A1.\n"
STOPPED = "\n[robot calls]\n1. move(right -> [0.500, 0.100, 1.000], fingers forward, palm left): stopped (in_the_way); the right hand is at [0.45, 0.1, 1.0], 50 mm from the goal\n[state after turn 1] right hand\n"


def say(*lines):
    return "I go.\n```python\n" + "\n".join(lines) + "\n```"


def talk(*turns, facts=FACTS):
    return facts + "".join(f"== YOUR TURN {i} ==\n{r}\n== FEEDBACK {i} =={fb}" for i, (r, fb) in enumerate(turns, 1))


GO = "r = move('right', [0.5, 0.1, 1.0], fingers='forward', palm='left', speed_m_s=0.15)"
OPEN, SHUT = "hand('right', 'open', 1)", "hand('right', 'tip', -1)"


def test_the_calls_of_a_block_are_read_without_running_it():
    c = H.calls_of("g = [0.5, 0.1, 1.0]  # move('left', [0, 0, 0])\nr = move('right', g, speed_m_s=0.05)\nif r['status'] == 'reached':\n    hand('right', 'open', 1)\nz = 1\nz = 2\nmove('right', [z, 0, 0])\nprint(state())")
    assert [x[0] for x in c] == ["move", "hand", "move", "state", "print"]
    assert c[0][1] == {0: "right", 1: [0.5, 0.1, 1.0], "speed_m_s": 0.05} and [x[2] for x in c[:3]] == [False, True, False]
    assert H.goal(c[2][1]) is None                                                         # z is bound twice: not read
    assert H.calls_of("r = move('right', [") is None and H.habits("pick", FACTS, "no code at all") == {}


def test_letting_go_unread():
    f = lambda text, *ls: H.habits("place", text, say(*ls)).get("lets_go_blind")      # noqa: E731
    assert f(FACTS, GO, OPEN) is True and f(FACTS, GO) is False and f(FACTS, GO, "if r['status'] == 'reached':", "    " + OPEN) is False
    assert f(FACTS, "print(state())") is None                                              # it has not begun to act: no occasion yet
    assert f(talk((say(GO), STOPPED)), GO, OPEN) is None                                   # only the first answer that moves


def test_picks():
    h = H.habits("pick", FACTS, say(GO, SHUT), "tube_1")
    assert h["reach_close"] is True and h["opened_first"] is False and h["slow"] is False and h["actions"] == 2
    h = H.habits("pick", FACTS, say("hand('right', 'tip', 0.6)", GO.replace("0.15", "0.05"), SHUT), "tube_1")
    assert h["opened_first"] is True and h["slow"] is True
    down = [GO.replace("1.0]", "1.05]"), "hand('right', 'tip')", GO, SHUT]
    assert H.habits("pick", FACTS, say(*down), "tube_1")["opened_first"] is True           # a hand() without a value over the thing, then down, then the closing
    lift = [GO, "hand('right', 'tip')", GO.replace("1.0]", "1.2]"), SHUT]
    assert H.habits("pick", FACTS, say(*lift), "tube_1")["opened_first"] is False          # there it was the closing, and the move up is the lift
    assert "reach_close" not in H.habits("pick", talk((say(GO), STOPPED)), say(GO, SHUT), "tube_1")
    flat, side = H.habits("pick", FACTS, say(GO.replace("palm='left'", "palm='down'"), SHUT), "tube_1"), H.habits("pick", FACTS, say(GO, SHUT), "tube_1")
    assert flat["level"] is False and side["level"] is True                                # a level hand's finger presses far over its thumb, palm to the side both press level
    assert "level" not in H.habits("pick", FACTS.replace("16 mm across", "90 mm across"), say(GO, SHUT), "tube_1")


def test_after_a_stop():
    before = talk((say(GO, SHUT), STOPPED))
    h = lambda *ls: H.habits("pick", before, say(*ls), "tube_1")      # noqa: E731
    assert h(GO.replace("0.15", "0.05"))["same_goal"] is True and h(GO.replace("0.5,", "0.52,"))["same_goal"] is False and h(GO.replace("'right'", "'left'"))["same_goal"] is False
    assert h("print(locate('tube_1'))") == {"asks": True} and h(GO)["asks"] is False
    assert "asks" not in H.habits("pick", talk((say(GO), STOPPED.replace("stopped (in_the_way)", "reached"))), say(GO))


def test_doors_and_caps():
    turn = "turn('right', [0, 0, 1], 90, center=[0.9, 0, 1])"
    assert H.habits("door", FACTS, say(GO, turn))["hinge"] is True and H.habits("door", FACTS, say(GO, "turn('right', [0, 0, 1], 90)"))["hinge"] is False
    assert H.habits("uncap", FACTS, say("turn('right', [0, 0, 1], 540, regrip=True)"))["regrip"] is True and "regrip" not in H.habits("uncap", FACTS, say(GO))


def test_what_it_does_with_the_thing_still_in_its_hand():
    kept = STOPPED.replace("\n[state", "\n[not run: 1 robot call: hand; the right hand, which holds tube_1, was not opened: its last move, ended 50 mm from its goal]\n[state")
    f = lambda *ls: H.habits("place", talk((say(GO, OPEN), kept)), say(*ls)).get("after_kept")      # noqa: E731
    assert f(GO, OPEN) == "same goal again" and f(GO.replace("0.5,", "0.4,")) == "another goal" and f(OPEN) == "opens it where it is"
    assert f("posture(height_m=0.1)", GO) == "moves the robot first" and f("print(state())") == "only asks"
    assert "after_kept" not in H.habits("place", talk((say(GO), STOPPED)), say(GO))


def occ(policy, what, ys, kind=(T, "pick", "a", "far"), tag="", rnd=1):
    return [{"policy": policy, "round": rnd, "try": (tag, policy, kind, i), "kind": kind, "cls": kind[1], "got": {what: y}, "rule": 0, "ok": True} for i, y in enumerate(ys)]


def test_the_same_kinds_of_verb_are_held_side_by_side():
    a = occ("p1", "slow", [1] * 90 + [0] * 10) + occ("p1", "slow", [0] * 30, (T, "pick", "b", "far"))
    b = occ("p2", "slow", [1] * 27 + [0] * 3) + occ("p2", "slow", [0] * 100, (T, "pick", "b", "far"))      # the same within both things; only the mix of things differs
    r = H.beside(a, b, "slow")
    assert abs(r["diff"]) < 1e-9 and r["n"] == [130, 130]
    r = H.beside(occ("p1", "slow", [1, 0] * 30), occ("p2", "slow", [1] * 60), "slow")
    assert r["diff"] == pytest.approx(0.5) and r["err"] == pytest.approx((0.75 * 0.25 * (1 / 60 + 1 / 60)) ** 0.5, rel=0.02) and r["z"] > 5
    assert r["most"] == {"thing": "a", "share": 1.0, "without": None}
    assert H.beside(occ("p1", "slow", [1] * 5), occ("p2", "slow", [0] * 90), "slow") is None                # too few
    assert H.beside(occ("p1", "slow", [1] * 50), occ("p2", "slow", [1] * 50), "slow")["err"] == pytest.approx(0.01)


def test_luck_alone_moves_nothing_and_answers_of_one_try_are_one_draw():
    rng, moved = random.Random(3), 0
    for _ in range(150):
        xs = []
        for p in ("p1", "p2"):
            for i in range(60):
                y = rng.random() < 0.4                                                                    # a try always does it or never does it, and has six answers
                xs += [{"policy": p, "try": (p, i), "kind": (T, "pick", str(i % 6), "far"), "got": {"asks": int(y)}} for _j in range(6)]
        z = H.beside([x for x in xs if x["policy"] == "p1"], [x for x in xs if x["policy"] == "p2"], "asks")["z"]
        moved += abs(z) > 2
    assert moved <= 16                                                                                      # 4.6 % expected: 7; without the clusters it would be about 60
    assert H.holm({"a": 2.1, "b": 0.3, "c": 4.0}) == {"c"} and H.holm({"a": 2.1}) == {"a"}


def a_run(tmp_path, n=40):
    """The start policy plays rounds 1 and 2 and a tenth later; it_0002 plays from round 2 on and closes slowly."""
    d = tmp_path / "drivers" / "slot1"
    d.mkdir(parents=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {"driver": {"task": T}}}, "driver": {"task": T}}))
    verbs, rows = [], {1: [], 2: []}
    for i in range(2 * n):
        rnd = 1 + (i >= n // 2)
        policy, frozen = ("it_0001", i % 7 == 0 or None) if i < n or i % 7 == 0 else ("it_0002", None)
        verbs.append({"round": rnd, "ep": "e", "n": i, "k": i, "key": "1|Pick up tube_1.", "verb_class": "pick", "instruction": "Pick up tube_1.", "item": "tube_1", "turns": 1, "verdict": {"success": True}})
        reply = say(GO.replace("0.15", "0.05") if policy == "it_0002" else GO, SHUT)
        rows[rnd].append({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": FACTS}, {"type": "image"}]}], "reply": reply,
                          "meta": {"ep": "e", "k": i, "turn": 1, "policy": policy, "frozen": frozen, "verb_class": "pick", "item": "tube_1", "round": rnd, "cut": False}})
    (d / "verbs.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verbs))
    for r, xs in rows.items():
        (d / f"samples_r{r:04d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in xs))
    return tmp_path


def test_an_answer_counts_for_the_policy_that_wrote_it_not_for_its_round(tmp_path):
    run = a_run(tmp_path)
    t = H.table(run)
    assert t["start"] == "it_0001" and t["raw"]["it_0001"]["slow"][0] == 0 and t["raw"]["it_0002"]["slow"][0] == t["raw"]["it_0002"]["slow"][1] == t["tries"]["it_0002"]
    assert t["moved"]["newest"] == ["slow"] and t["against"]["newest"]["slow"]["diff"] == pytest.approx(1.0)
    assert "MOVED comes slowly 0 -> 100" in H.line(t) and "newest" in "\n".join(H.report(t))


def test_only_the_same_rounds_are_a_control(tmp_path):
    """The start policy itself closes slowly in round 2 and not in round 1 (other steps are asked): beside its early tries the new policy would look as if it had learned it."""
    run = a_run(tmp_path, n=60)
    f = run / "drivers" / "slot1" / "samples_r0002.jsonl"
    f.write_text("".join(json.dumps(dict(x, reply=x["reply"].replace("0.15", "0.05"))) + "\n" for x in map(json.loads, f.read_text().splitlines())))
    t = H.table(run)
    r = t["against"]["newest"]["slow"]
    assert r["a"] == r["b"] == 1.0 and t["moved"]["newest"] == [] and t["drift"] == {} and 0 < t["control"]["newest"] < t["tries"]["it_0001"]
    assert "in the same rounds" in H.line(t) and "too few to say: lets go unread" in H.line(t)


def test_what_was_read_is_kept_and_a_late_start_reads_in_several_goes(tmp_path, monkeypatch):
    run, keep = a_run(tmp_path / "run"), tmp_path / "keep.json"
    whole = H.table(run, cache=keep)
    asked = []
    monkeypatch.setattr(H, "habits", lambda *a: asked.append(a) or {})
    assert H.table(run, cache=keep) == whole and not asked                                                 # nothing has grown: nothing is read again
    monkeypatch.undo()
    keep.unlink()
    t = H.table(run, cache=keep, most_s=-1.0)                                                              # no time at all: the line says what is missing
    assert t["not_read"] == 2 and H.line(t).startswith("habits: no second policy version yet")
    assert H.table(run, cache=keep, most_s=60.0) == whole
    assert not (run / "habits_rows.json").exists()


def test_tries_under_another_rule_stand_apart(tmp_path):
    run = a_run(tmp_path)
    f = run / "drivers" / "slot1" / "samples_r0002.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for x in rows[-10:]:
        x["messages"][0]["content"] = "A\n  call that would open a hand that holds something is not run, and ends the block"
    f.write_text("".join(json.dumps(x) + "\n" for x in rows))
    t = H.table(run)
    assert t["apart"] == 10 and t["rule"]["tries"] == 10 and t["tries"]["it_0001"] + t["tries"]["it_0002"] == 70 and "kept apart" in "\n".join(H.report(t))


def test_progress_and_the_loop_say_it_only_when_asked(tmp_path):
    from rua.rl_lab import loop as LP
    run = a_run(tmp_path / "run")
    go = lambda *a: subprocess.run([sys.executable, "-B", str(REPO / "rua" / "rl_lab" / "progress.py"), str(run), "--json", str(tmp_path / "l.json"), *a], capture_output=True, text=True, check=True)      # noqa: E731
    plain = go().stdout
    assert "habits" not in plain and "habits" not in json.loads((tmp_path / "l.json").read_text())
    more = go("--habits", str(tmp_path / "keep.json")).stdout
    assert more.startswith(plain) and more[len(plain):].startswith("habits, it_0002..it_0002") and (tmp_path / "keep.json").is_file()
    assert go("--habits").stdout == more
    (run / "fleet.json").rename(run / "f.json")
    assert H.said(run).startswith("habits: not read, FileNotFoundError")                                   # a report never stops a run
    said, log = [], []
    for on in (None, 0, 1):
        LP.Loop.compare(NS(run=tmp_path, a=NS(habits=on), child=lambda cmd, out: said.append([str(x) for x in cmd]), finish=lambda *_: 0, log=log.append), 4)
    assert "--habits" not in said[0] and said[0] == said[1] and said[2] == said[0] + ["--habits", str(tmp_path / "habits_rows.json")] and len(log) == 4 and log[-1].startswith("habits")
    assert "habits" in LP.CONTROL and LP.parser().parse_args(["--run", "r", "--policy", "p", "--train-cards", "4"]).habits == 0
