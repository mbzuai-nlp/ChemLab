"""12-22 (speed): a driver that has done its quota goes on with the next round's verbs while the slow ones finish (gate.json "ahead")."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua/rl_lab")]

from rua.host2.labtask.gate import Gate  # noqa: E402


class Stop(Exception):
    pass


def _gate(tmp_path, monkeypatch, **g):
    (tmp_path / "gate").mkdir(exist_ok=True)

    def put(**kw):
        g.update(kw)
        (tmp_path / "gate" / "gate.json").write_text(json.dumps(g))
    put()
    drv = Gate(tmp_path / "gate", tmp_path / "d", port=1, poll_s=0.01)
    from rua.host2.labtask import gate as M
    # a driver that would wait says so instead
    monkeypatch.setattr(M.time, "sleep", lambda s: (_ for _ in ()).throw(Stop(drv.p["state"])))
    return drv, put


def _verb(drv, i):
    """One verb asked of the model; 'waits' when the gate has no room for it."""
    ex = SimpleNamespace(n_verb=i, paused_since=None, paused_s=0.0, stopping=None)
    try:
        ok = drv(ex, {"instruction": f"verb {i}"}, SimpleNamespace(step=i))
    except Stop:
        return "waits"
    if not ok:
        return "stop"
    drv.verb({"step": i, "instruction": f"verb {i}", "verb_class": "pick", "n": i, "k": i, "turns": 3, "verdict": {"success": False, "code": "NO"}})
    return drv.p["round"]


def _rounds(tmp_path):
    return [json.loads(x)["round"] for x in open(tmp_path / "d" / "verbs.jsonl")]


def test_without_ahead_a_driver_waits_as_before(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=2, state="run")
    assert [_verb(drv, i) for i in range(3)] == [3, 3, "waits"] and drv.p["state"] == "waiting"
    put(round=4)
    assert _verb(drv, 2) == 4 and _rounds(tmp_path) == [3, 3, 4]


def test_a_driver_that_is_done_begins_the_next_round_and_goes_on_when_it_opens(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=4, state="run", ahead=2)
    assert [_verb(drv, i) for i in range(4)] == [3, 3, 3, 3]
    assert drv.p["state"] == "running"                                  # not waiting: there is room ahead
    assert [_verb(drv, i) for i in range(4, 7)] == [4, 4, "waits"] and drv.p["verbs_in_round"] == 2
    put(round=4)                                                        # the gate opens the round it is in: its two verbs count
    assert [_verb(drv, i) for i in range(6, 10)] == [4, 4, 5, 5]
    assert _rounds(tmp_path) == [3] * 4 + [4] * 4 + [5] * 2             # four verbs in every round: replicas stay together
    assert _verb(drv, 10) == "waits"


def test_never_more_than_one_round_ahead_and_a_quota_at_most(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=2, state="run", ahead=9)
    assert [_verb(drv, i) for i in range(5)] == [3, 3, 4, 4, "waits"]
    put(round=5)                                                        # it was away for a round: it enters the open one
    assert _verb(drv, 4) == 5
    put(state="stop")
    assert _verb(drv, 5) == "stop"


def test_the_call_quota_ends_a_round_as_well(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=1, quota_verbs=8, quota_calls=6, state="run", ahead=8)
    assert [_verb(drv, i) for i in range(5)] == [1, 1, 2, 2, "waits"]    # 3 calls a verb


def test_a_restarted_driver_that_was_ahead_goes_on_there(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=2, state="run", ahead=2)
    [_verb(drv, i) for i in range(3)]
    again = Gate(tmp_path / "gate", tmp_path / "d", port=1, poll_s=0.01)
    assert again.p["round"] == 4 and again.p["verbs_in_round"] == 1
    assert _verb(again, 3) == 4 and _verb(again, 4) == "waits"


def test_the_loop_counts_a_driver_ahead_as_done():
    import loop as LP
    p = lambda rnd, state="running", verbs=0, alive=True: ({"round": rnd, "state": state, "verbs_in_round": verbs}, alive)
    over = lambda P, now=100.0, since=None: LP.round_over(P, 5, 4, None, 0.0, now, 0.8, 60.0, 1000.0, since)
    ok, why, _, c = over({**{i: p(6, "running", 1) for i in range(6)}, 6: p(5, "running", 4), 7: p(5, "waiting", 4)})
    assert ok and c == {"planned": 8, "live": 8, "done": 8, "verbs": 32}
    assert not over({**{i: p(6, "running", 1) for i in range(6)}, 6: p(5, "running", 3), 7: p(5, "running", 3)})[0]      # two still work on round 5
    assert over({**{i: p(6, "running", 1, alive=False) for i in range(6)}, 6: p(5, "waiting", 4), 7: p(5, "waiting", 4)})[0]    # died after they had done it


def test_the_loop_writes_the_room_ahead_into_the_gate(tmp_path):
    import loop as LP
    for more, want in (([], 3), (["--ahead", "1"], 1), (["--ahead", "0"], 0), (["--no-overlap"], 0)):
        a = LP.parser().parse_args(["--run", str(tmp_path / f"r{len(more)}{want}"), "--policy", "http://127.0.0.1:1/v1", "--train-cards", "5", "--quota-verbs", "3", *more])
        a.ensure = ""
        lp = LP.Loop(a)
        lp.open(0)
        g = json.loads((Path(a.run) / "gate" / "gate.json").read_text())
        assert g["ahead"] == want and g["round"] == 0
