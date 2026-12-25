"""12-23: a verb the host calls DIVERGED (the robot's body left the room for a moment) marks the whole run: no later verb of it can count.  The run ends at this driver's next round break and
the next run begins at the verb that was to come (rua/host2/labtask/gate.py).  And: a new round's number is never on disk with the state of the round before."""
import json
import types

from rua.host2.labtask import gate as GT

TASK = "l6_lab1_gc_monitored_ester"


def _run(codes, seen):
    """run_labtask's stand-in: codes = what each run's verbs end with; the gate is asked before each verb, as by the executor."""
    def run(client, task, model_for, *, out_dir, gate, on_verb, on_start, start_verb=0, start_command=0, **kw):
        me = codes[len(seen)]
        seen.append([start_verb, 0])
        ex = types.SimpleNamespace(n_verb=max(0, start_verb - 1), stopping=None, paused_s=0.0, paused_since=None)
        on_start(types.SimpleNamespace(executor=types.SimpleNamespace(runner=types.SimpleNamespace(ep=f"E{len(seen)}"))))
        for code in me:
            spec = {"instruction": f"v{ex.n_verb + 1}", "verb_class": "door"}
            if gate(ex, spec, types.SimpleNamespace(step=1)) is False:
                return {"end": ex.stopping, "verbs": []}
            ex.n_verb += 1
            seen[-1][1] += 1
            on_verb(dict(spec, step=1, n=ex.n_verb, k=ex.n_verb, verdict={"success": code == "OK", "code": code}, turns=1))
        return {"end": "task_finished", "verbs": []}
    return run


def _drive(tmp, codes, **gate):
    (tmp / "g").mkdir(parents=True)
    GT.write_json(tmp / "g" / "gate.json", dict({"round": 1, "quota_verbs": 4, "state": "run"}, **gate))
    seen = []
    p = GT.drive(object(), TASK, None, out_dir=tmp / "o", gate_dir=str(tmp / "g"), run=_run(codes, seen), log=lambda m: None, episodes=1)
    return seen, p, [json.loads(l) for l in open(tmp / "o" / "verbs.jsonl")]


def test_the_run_ends_at_the_round_break_and_the_next_begins_at_the_verb_to_come(tmp_path):
    seen, p, rows = _drive(tmp_path, [["OK", "DIVERGED", "OK", "OK", "OK", "OK"], ["OK", "OK"]], ahead=4)
    assert seen == [[0, 4], [5, 2]]                      # the round's four verbs are played out, the fifth begins in a new room
    assert [r["end"] for r in rows if r.get("kind") == "episode"] == ["diverged", "task_finished"]
    asked = [r for r in rows if r.get("kind") != "episode"]
    assert [r["n"] for r in asked] == [1, 2, 3, 4, 5, 6] and [r["round"] for r in asked] == [1, 1, 1, 1, 2, 2]
    assert asked[1]["verdict"]["code"] == "DIVERGED"     # the mark stays as the host gave it
    assert p["state"] == "done" and p["episode"] == 2


def test_without_it_nothing_changes(tmp_path):
    seen, _p, rows = _drive(tmp_path, [["OK", "PICK_FAILED", "OK", "OK", "OK", "OK"]], ahead=4)
    assert seen == [[0, 6]] and [r["end"] for r in rows if r.get("kind") == "episode"] == ["task_finished"]


def test_the_mark_ends_with_its_run(tmp_path):
    seen, _p, _rows = _drive(tmp_path, [["OK", "OK", "OK", "DIVERGED", "OK"], ["OK"] * 3], ahead=4)
    assert seen == [[0, 4], [5, 3]]


def test_a_new_round_is_not_saved_as_waiting(tmp_path):
    g = GT.Gate(tmp_path, tmp_path / "o", log=lambda m: None)
    g.save(round=1, state="waiting", verbs_in_round=5)
    g.enter(2)
    p = GT.read_json(tmp_path / "o" / "progress.json")
    assert (p["round"], p["state"], p["verbs_in_round"]) == (2, "running", 0)
