"""(labtask/hopeless.py, rl_lab/stopplan.py; "stop_hopeless" in RUN/control.json): a training try that is as good as lost ends early."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua/rl_lab")]

from rua.host2.labtask import hopeless as H  # noqa: E402
from rua.rl_lab import stopplan as SP  # noqa: E402
from rua.tests.test_round_overlap_1222 import _gate  # noqa: E402

SPEC = {"verb_class": "pick", "verb": "pick", "args": ["c"], "station": "s2", "item": "c", "instruction": "pick c", "k": 2}


def _try(phi, done=False, verb="T|1|pick c", cls="pick", **kw):
    return {"cls": cls, "verb": verb, "phi": phi, "r": [b - a for a, b in zip(phi, phi[1:])], "cost": [0.0] * (len(phi) - 1), "done": done, **kw}


def _past(n=60):
    """Tries that got nowhere in their first turns were never done; those that did always."""
    return [[_try([0.0] * 9) for _ in range(n)] + [_try([0.0, 0.3, 0.6, 0.8, 1.0], True) for _ in range(n)] for _ in range(2)]


def _table(mode="on", **kw):
    return dict(SP.fit(_past(), under=0.12, first=4, go_on=0.2), mode=mode, **kw)


def _phis(phi):
    return [{"turn": t, "phi": p} for t, p in enumerate(phi)]


def test_the_table_tells_the_lost_from_the_others():
    t = _table()
    assert H.stand([0.0, 0.3, 0.3, 0.2]) == (0.3, 2) and H.stand([0.0]) == (0.0, 0) and H.stand([0.2, 0.2]) == (0.2, 1)
    assert H.chance(t, "pick", "T|1|pick c", [0.0] * 4) < 0.05 < 0.8 < H.chance(t, "pick", "T|1|pick c", [0.0, 0.3, 0.6, 0.8])
    assert H.hit(t, "pick", "T|1|pick c", [0.0] * 9)[0] == 4                 # never before turn 4
    assert H.hit(t, "pick", "T|1|pick c", [0.0, 0.3, 0.6, 0.8, 1.0]) == (None, None)
    assert H.hit(t, "door", "T|2|open", [0.0] * 9) == (None, None)           # a class the table does not know
    assert H.hit(dict(t, tried={"pick": 20.0}), "pick", "T|1|pick c", [0.0] * 9) == (None, None)      # or hardly


def test_ended_tries_say_nothing_and_those_that_went_on_stand_for_them():
    on = {"turn": 4, "p": 0.02, "mode": "on"}
    assert [SP.weight(_try([0.0], stop=s)) for s in (None, on, dict(on, goes_on=True), dict(on, goes_on=True, mode="shadow"))] == [1.0, 0.0, 5.0, 1.0]
    assert SP.weight(_try([0.0], verb="T|1|pick c|mishap")) == 0.0
    a = SP.fit([[_try([0.0] * 9, done=i == 0) for i in range(5)]])
    b = SP.fit([[_try([0.0] * 9, True, stop=dict(on, goes_on=True))] + [_try([0.0] * 4, stop=on) for _ in range(4)]])
    assert a["verbs"] == {"T|1|pick c": [1.0, 5.0]} and b["verbs"] == {"T|1|pick c": [5.0, 5.0]} and b["tried"] == {"pick": 5.0}


def test_the_measured_ratio_of_done_to_foretold():
    s = [_try([0.0] * 9, i < 3, stop={"turn": 4, "p": 0.05, "mode": "shadow", "goes_on": True}) for i in range(100)]
    assert SP.true([]) == SP.TRUE and SP.true([s]) == round((SP.TRUE * SP.TRUE0 + 3) / (SP.TRUE0 + 5.0), 3)
    assert SP.true([[_try([0.0] * 4, stop={"turn": 4, "p": 0.05, "mode": "on"})]]) == SP.TRUE       # an ended one: nobody knows


def test_the_watch_in_the_shadow_only_notes_and_on_it_ends_all_but_the_lot():
    said = []
    for mode, u, ends in (("shadow", 0.9, False), ("on", 0.9, True), ("on", 0.1, False)):
        w = H.Watch(_table(mode), "pick", "T|1|pick c", u, said.append)
        assert [w(_phis([0.0] * t), t) for t in (1, 2, 3)] == [False] * 3 and w.row is None
        assert w(_phis([0.0] * 4), 4) is ends
        assert w.row["turn"] == 4 and w.row["mode"] == mode and w.row["p"] < 0.12 and w.row["worth"] == pytest.approx(2 * w.row["p"], abs=2e-4) and w.row.get("goes_on", False) is not ends
        first = dict(w.row)
        assert w(_phis([0.0] * 5), 5) is False and w.row == first               # once is enough
        assert w.rows() == {"stop": first, "stop_at": {"0.08": 4, "0.12": 4}}
    assert len(said) == 1
    w = H.Watch(_table(), "pick", "T|1|pick c", 0.9, said.append)
    assert w(_phis([0.0] * 3) + [{"turn": 3, "lost": "x"}], 4) is False and w.row is None         # a reading that was lost says nothing
    assert w(_phis([0.0] * 3) + [{"turn": 3, "lost": "x"}, {"turn": 4, "phi": 0.0}], 5) is True    # and stands as the one before
    w = H.Watch(dict(_table(), under=0.0), "pick", "T|1|pick c", 0.9, said.append)      # other limits are written beside, in a word of their own: nobody takes it for an ended one
    assert not any(w(_phis([0.0] * t), t) for t in range(1, 9)) and w.rows() == {"stop_at": {"0.08": 4, "0.12": 4}}
    assert H.Watch(_table(), "pick", "T|1|pick c", 0.9, said.append).rows() == {}
    assert H.Watch(dict(_table(), under=1.1), "pick", "T|1|pick c", 0.9, said.append)(_phis([0.0, 0.0, 0.0, 1.0]), 4) is False      # done as it stands


def _stopper(tmp_path, monkeypatch, table, **g):
    drv, put = _gate(tmp_path, monkeypatch, **dict({"round": 3, "quota_verbs": 2, "state": "run", "pool": 99}, **g))
    drv.p.update(round=3, ep="L1")
    if table is not None:
        (tmp_path / "gate" / "stop.json").write_text(json.dumps(table))
    return H.Stopper(drv, "T"), drv, put


def test_whom_it_never_ends(tmp_path, monkeypatch):
    s, drv, put = _stopper(tmp_path, monkeypatch, None)
    assert s.watch(SPEC, {}, 1) is None                                       # no file: an exam's gate folder, a training without it
    f = tmp_path / "gate" / "stop.json"
    for bad in ("{half", json.dumps(dict(_table(), mode="off")), "[]"):
        f.write_text(bad)
        assert s.watch(SPEC, {}, 1) is None
    f.write_text(json.dumps(_table()))
    s.kept["t"] = None
    w = s.watch(SPEC, {"start": "far"}, 1)
    assert w.verb == "T|1|pick c" and s.watch(SPEC, {"start": "near2"}, 1).verb == "T|1|pick c|near2" and s.watch(SPEC, {}, 1, "again").verb == "T|1|pick c|again"
    assert s.watch(SPEC, {"start": "mishap"}, 1) is None
    assert s.watch(dict(SPEC, verb_class="door"), {}, 1) is None               # a class the table does not know
    drv.drawn = ("L1", 2, "it_0001")
    w = s.watch(SPEC, {}, 1)                                                  # the frozen policy's: noted, not ended
    w.u = 0.9
    assert w(_phis([0.0] * 4), 4) is False and w.row["goes_on"] is True and w.row["mode"] == "shadow"
    keep, s.kept["table"] = s.kept["table"], _table(frozen=True)
    w = s.watch(SPEC, {}, 1)                                                  # unless the table says so: the same rule for both
    w.u = 0.9
    assert w(_phis([0.0] * 4), 4) is True
    s.kept["table"], drv.drawn = keep, ("L1", 2, None)
    assert s.watch(SPEC, {}, 1).table["mode"] == "on"
    drv.chain = {"ep": "L1", "ns": [2, 4], "end": True, "broke": False}
    assert s.watch(SPEC, {}, 1) is None and s.watch(dict(SPEC, k=3), {}, 1) is not None
    drv.chain = None
    recap = dict(SPEC, verb_class="recap", k=5)
    s.kept["table"] = dict(_table(), tried={"recap": 500.0, "pick": 500.0})
    assert s.watch(recap, {}, 1) is not None
    e = {"step": 1, "instruction": "uncap c", "verb_class": "uncap", "item": "c", "n": 1, "k": 1, "turns": 3, "verdict": {"success": True, "code": "OK"}}
    drv.verb(e)
    assert drv.uncapped == {("L1", "c")} and s.watch(recap, {}, 1) is None and s.watch(dict(recap, item="d"), {}, 1) is not None
    drv.verb(dict(e, item="d", assisted=True))
    assert drv.uncapped == {("L1", "c")}                                      # the helper's uncap ties nothing


def test_the_name_of_a_step_is_the_one_of_turns_json(tmp_path, monkeypatch):
    from rua.rl_lab import reward as RW
    from rua.tests.test_rl_nearstart_1222 import row
    s, drv, _ = _stopper(tmp_path, monkeypatch, _table())
    for start in (None, "near2"):
        r = row(1, 1, [0.0, 0.5], start=start)
        v = dict(RW.verb_of(r), task="T")
        assert s.watch(dict(SPEC, instruction=r["instruction"]), {"start": start} if start else {}, 0).verb == RW.turn_record(v, {})["verb"]


def _play(tmp_path, stop, monkeypatch, turns=7):
    from rua.host2 import step_session as SS
    cls = next(c for c in vars(SS).values() if isinstance(c, type) and "reward_mark" in vars(c))
    monkeypatch.setattr(cls, "reward_mark", lambda self: self.phis.append({"turn": self.calls, "phi": 0.0}) or "")      # the stand-in host has no signal: one that never moves
    from rua.host2.labtask import run as LR, scene_port as PORT, standin_host as SH
    tmp_path.mkdir()
    h = SH.StandInHost(PORT.StandInPort(), str(tmp_path), manual="(m)")
    m = SS.StandIn(["```python\nprint(1)\n```"] * 20)
    r = LR.HostRunner(h, lambda st: m, out_dir=str(tmp_path / "s"), log=lambda m: None, turns=turns, stop=stop)
    r.start("l6_lab1_gc_monitored_ester", None, "pads_bench")
    return r.run(dict(SPEC, item="vial_2", instruction="pick 2"), SimpleNamespace(step=1)), m


def test_the_session_ends_before_the_turn_and_the_row_says_so(tmp_path, monkeypatch):
    def stop(mode, u):
        return SimpleNamespace(watch=lambda spec, start, step, begun: H.Watch(dict(_table(mode), first=3), "pick", f"T|{step}|x", u, lambda m: None))
    v0, m0 = _play(tmp_path / "none", None, monkeypatch)
    v1, m1 = _play(tmp_path / "shadow", stop("shadow", 0.9), monkeypatch)
    v2, m2 = _play(tmp_path / "on", stop("on", 0.9), monkeypatch)
    v3, m3 = _play(tmp_path / "lot", stop("on", 0.1), monkeypatch)
    v4, _ = _play(tmp_path / "spared", SimpleNamespace(watch=lambda *a: None), monkeypatch)
    assert "stop" not in v0 and "stop" not in v4 and v0["turns"] == v1["turns"] == v3["turns"] == len(m0.seen) == len(m1.seen)
    assert [str(a[0]) for a in m0.seen] == [str(a[0]) for a in m1.seen]            # nothing the model reads changes
    assert v1["stop"]["goes_on"] is True and v1["stop"]["mode"] == "shadow" and v1["end"] == v0["end"]
    assert v2["end"] == H.END and v2["turns"] == 2 == len(m2.seen) and v2["stop"]["turn"] == 3 and "goes_on" not in v2["stop"]
    assert v3["stop"]["goes_on"] is True and v3["stop"]["mode"] == "on" and v3["end"] == v0["end"]


def test_the_drivers_row_holds_it(tmp_path, monkeypatch):
    drv, _ = _gate(tmp_path, monkeypatch, round=3, quota_verbs=9, state="run")
    drv.enter(3)
    drv.verb({"step": 1, "instruction": "x", "verb_class": "pick", "n": 1, "k": 1, "turns": 3, "verdict": {"success": False, "code": "NO", "end": H.END}, "stop": {"turn": 4, "p": 0.03, "mode": "on"}, "stop_at": {"0.08": 4}})
    r = json.loads((tmp_path / "d" / "verbs.jsonl").read_text())
    assert r["stop"] == {"turn": 4, "p": 0.03, "mode": "on"} and r["end"] == H.END and r["stop_at"] == {"0.08": 4}
    from rua.host2.labtask import executor as EX
    assert '"stop", "stop_at"' in Path(EX.__file__).read_text()                          # the executor hands it on


def test_the_loop_writes_the_table_scores_and_says_what_it_did(tmp_path):
    import loop as LP
    from rua.rl_lab import reward as RW
    from rua.tests.test_rl_nearstart_1222 import row, run_of
    run = run_of(tmp_path / "r", {1: [row(1, 1, [0.0, 0.1, 0.2])]})
    a = LP.parser().parse_args(["--run", str(run), "--policy", "http://127.0.0.1:1/v1", "--train-cards", "5"])
    a.ensure = ""
    said, lp = [], LP.Loop(a)
    lp.log = said.append
    lp.open(1)
    f = run / "gate" / "stop.json"
    assert a.stop_hopeless == "off" and not f.exists() and "stop_hopeless" in LP.CONTROL and "stop_under" in LP.CONTROL and "stop_frozen" in LP.CONTROL
    (run / "control.json").write_text(json.dumps({"stop_hopeless": "shadow"}))
    lp.control()
    lp.open(1)
    assert not f.exists()                                                     # nothing scored yet: no table of nothing
    (run / "round_0000").mkdir()
    (run / "round_0000" / "turns.json").write_text(json.dumps(sum(_past(), [])))
    lp.open(1)
    d = json.loads(f.read_text())
    assert d["mode"] == "shadow" and d["under"] == H.UNDER == 0.05 and d["round"] == 1 and d["frozen"] is True and d["tried"] == {"pick": 240.0}
    n = len(said)
    lp.open(1)
    assert not [x for x in said[n:] if "hopeless" in x]                        # made once
    (run / "control.json").write_text(json.dumps({"stop_hopeless": "on", "stop_under": 0.08, "stop_frozen": 0}))
    lp.control()
    lp.open(1)
    assert (d := json.loads(f.read_text()))["mode"] == "on" and d["under"] == 0.08 and d["frozen"] is False
    (run / "control.json").write_text(json.dumps({"stop_hopeless": "sometimes"}))
    lp.control()
    lp.open(1)
    assert not f.exists() and any("sometimes" in x for x in said)             # a word it does not know ends nobody
    (run / "control.json").write_text(json.dumps({"stop_hopeless": "off"}))
    lp.control()
    lp.open(1)
    assert not f.exists()
    # one round's rows, scored by the real tool
    s = lambda **k: {"stop": dict({"turn": 3, "p": 0.04, "worth": 0.08, "mode": "on"}, **k)}  # noqa: E731
    ended, went = dict(row(1, 1, [0.0, 0.2, 0.2]), end=H.END, **s()), dict(row(2, 1, [0.0, 0.2, 0.2, 0.2, 0.6]), **s(goes_on=True))
    v, w, o = RW.verb_of(ended), RW.verb_of(went), RW.verb_of(row(3, 1, [0.0, 0.2, 0.2]))
    assert v["counts"] == 0.08 and v["ok"] is False and w["counts"] == o["counts"] == 0.0 and "stop" not in o
    assert v["outcome"] == pytest.approx(H.worth(0.08, 0.0, 0.2)) and (o["outcome"], w["outcome"]) == pytest.approx((0.1, 0.3))
    rec = RW.turn_record(dict(v, task="T"), {})
    assert rec["stop"] == ended["stop"] and len(rec["r"]) == 2
    assert "1 ended, 1 went on" in SP.line([rec, RW.turn_record(dict(w, task="T"), {})], "on")
    b = RW.turn_record(dict(RW.verb_of(dict(row(4, 1, [0.0, 0.2, 0.2, 0.2, 0.6]), stop_at={"0.08": 3})), task="T"), {})
    assert b["stop_at"] == {"0.08": 3} and "stop" not in b and SP.beside([b, rec]) == "under 0.08: 1 tries, 0 done, 2 calls"
    assert "would have ended, 0 of them" in SP.line([RW.turn_record(dict(w, task="T"), {})], "shadow") and SP.line([], "on") == ""


def test_the_lead_counts_an_ended_try_with_its_chance(tmp_path):
    from rua.rl_lab import lead as L
    from rua.tests.test_rl_nearstart_1222 import row, run_of
    run = run_of(tmp_path / "r", {1: [dict(row(1, 1, [0.0, 0.2]), stop={"turn": 2, "p": 0.04, "worth": 0.08, "mode": "on"}, end=H.END), row(2, 1, [0.0, 0.2]), row(3, 1, [0.0, 1.0], ok=True)]})
    assert [t["ok"] for t in L.tries(run, 0)] == [0.08, 0.0, 1.0]


def test_an_older_run_of_which_only_the_rows_were_copied(tmp_path):
    from rua.rl_lab import reward as RW
    from rua.tests.test_rl_nearstart_1222 import row, run_of
    rows = {1: [row(1, 1, [0.0, 0.1, 0.2]), row(2, 1, [0.0, 1.0], ok=True, start="near2")], 2: [row(3, 2, [0.0, 0.0]), dict(row(4, 2, [0.0, 0.4]), frozen="it_0001")]}
    run = run_of(tmp_path / "old", rows)
    a = SP.from_rows(run)
    RW.score_round(run, 0, run / "round_0000", credit="gae3")
    b = json.loads((run / "round_0000" / "turns.json").read_text())
    k = lambda v: (v["cls"], v["verb"], v["phi"], v["done"], len(v["r"]))  # noqa: E731
    assert len(a) == 1 and sorted(map(k, a[0])) == sorted(map(k, b)) and len(b) == 3
    (run / "round_0000" / "turns.json").unlink()
    new = tmp_path / "new"
    (new / "gate").mkdir(parents=True)
    d = SP.plan(new, 1, "shadow", [str(run)])                                 # the first round of a new run
    assert d["tries"] == 3 and json.loads((new / "gate" / "stop.json").read_text())["round"] == 1
    assert SP.plan(tmp_path / "none", 1, "shadow", []) == {}


def test_a_fault_of_the_watch_ends_no_try_and_no_driver(tmp_path, monkeypatch):
    said = []
    w = H.Watch(dict(_table(), classes={f"pick|{i}": "x" for i in range(4)}), "pick", "T|1|pick c", 0.9, said.append)
    assert [w(_phis([0.0] * t), t) for t in (4, 5, 6)] == [False] * 3 and len(said) == 1 and w.rows() == {}
    s, drv, _ = _stopper(tmp_path, monkeypatch, dict(_table(), tried=7))
    assert s.watch(SPEC, {}, 1) is None
    for bad in (0.5, 0.0, -1):
        with pytest.raises(ValueError):
            SP.plan(tmp_path, 1, "on", [], under=bad)
