"""rua/docs/read_try.py: a try is told from its first message to its verdict; only what is new in a turn; a folder without model calls says so."""
import json
import subprocess
import sys
import time
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "docs" / "read_try.py"


def folder(tmp, calls=True):
    d = tmp / "drivers" / "slot7"; d.mkdir(parents=True)
    verbs = [{"key": "1|Move", "ep": "L1", "verb_class": "base"},
             {"key": "2|Pick up a.", "ep": "L1", "verb_class": "pick", "round": 3, "turns": 2, "end": "done", "start": "far", "verdict": {"success": False, "code": "PICK_FAILED"}, "reward": [{"phi": 0.1}, {"phi": 0.4}]},
             {"key": "3|Place a.", "ep": "L1", "verb_class": "place", "round": 3, "turns": 1, "end": "done", "start": "far", "verdict": {"success": True, "code": "OK"}}]
    (d / "verbs.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verbs) + '{"key": "4|half a li')
    say = lambda t, x: {"messages": [{"role": "system", "content": "RULES"}, {"role": "user", "content": [{"type": "text", "text": x}, {"type": "image"}]}], "reply": f"reply {t}", "meta": {"ep": "L1", "key": "2|Pick up a.", "turn": t}}      # noqa: E731
    if calls:
        (d / "samples_r0003.jsonl").write_text("".join(json.dumps(c) + "\n" for c in (say(1, "START LINE\n"), say(2, "START LINE\n== FEEDBACK 1 ==\nmissed"))))
    return tmp


def ask(*a):
    return subprocess.run([sys.executable, "-I", str(TOOL), *map(str, a)], capture_output=True, text=True)


def test_list_and_filters(tmp_path):
    f = folder(tmp_path)
    assert [x.split()[0] for x in ask(f, 7).stdout.splitlines()] == ["1", "2"]            # the walk is no try, the half line is left out
    assert [x.split()[0] for x in ask(f, 7, "--lost").stdout.splitlines()] == ["1"]
    assert [x.split()[0] for x in ask(f, 7, "--class", "place").stdout.splitlines()] == ["2"]


def test_one_try(tmp_path):
    out = ask(folder(tmp_path), 7, 1).stdout
    assert out.count("START LINE") == 1 and "== FEEDBACK 1 ==\nmissed" in out and out.index("reply 1") < out.index("FEEDBACK 1") < out.index("reply 2")
    assert "PICK_FAILED" in out and "[0.1, 0.4]" in out and "RULES" not in out
    assert "RULES" in ask(tmp_path, 7, 1, "--system").stdout


def test_the_same_verb_twice_in_one_episode(tmp_path):
    """An exam asks a verb again in the same episode (186 of 1,845 on 12-24): `ep` and `key` are then the same; a try that was lost with its driver has calls and no row."""
    d = tmp_path / "drivers" / "slot7"; d.mkdir(parents=True)
    at = lambda h: time.mktime((2026, 12, 24, h, 0, 0, 0, 0, -1))      # noqa: E731
    call = lambda h, t: {"messages": [{"role": "user", "content": f"hour {h} turn {t}\n"}], "reply": f"reply {h}.{t}", "meta": {"ep": "L1", "key": "2|Pick up a.", "turn": t, "call_id": f"1224_{h:02d}00{t:02d}_ab"}}      # noqa: E731
    (d / "samples_r0000.jsonl").write_text("".join(json.dumps(call(h, t)) + "\n" for h, t in ((8, 1), (8, 2), (9, 1), (10, 1), (10, 2))))
    row = {"key": "2|Pick up a.", "ep": "L1", "verb_class": "pick", "end": "done", "verdict": {"success": True, "code": "OK"}}
    (d / "verbs.jsonl").write_text("".join(json.dumps({**row, "turns": 2, "t0": at(h) - 5}) + "\n" for h in (8, 10)))
    one, two = ask(tmp_path, 7, 0).stdout, ask(tmp_path, 7, 1).stdout
    assert [x in one for x in ("reply 8.1", "reply 8.2", "reply 9.1", "reply 10.1")] == [True, True, False, False]
    assert [x in two for x in ("reply 8.1", "reply 9.1", "reply 10.1", "reply 10.2")] == [False, False, True, True]


def test_who_answered(tmp_path):
    f = folder(tmp_path / "a", calls=False)
    d = f / "drivers" / "slot8"; d.mkdir()
    (d / "samples_r0000.jsonl").write_text("".join(json.dumps({"messages": [], "reply": "", "meta": {"policy": p}}) + "\n" for p in ("it_0002", "it_0000", "it_0002")))
    assert ask(f).stdout.splitlines() == ["      1 calls answered by it_0000", "      2 calls answered by it_0002"]
    assert ask(tmp_path / "nothing").stdout == "no model calls kept\n"


def test_no_calls_and_no_try(tmp_path):
    f = folder(tmp_path, calls=False)
    assert "no model calls kept" in ask(f, 7, 1).stdout
    r = ask(f, 7, 0); assert r.returncode == 2 and "is no try" in r.stderr
