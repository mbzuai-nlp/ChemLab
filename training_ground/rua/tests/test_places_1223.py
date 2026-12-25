"""A verb's number is its place in the task's list, also behind a command the text world refused (rua/host2/labtask/places.py; run2, rounds 26 to 29: 14 of 100 rows had the number of another verb)."""
import types

from rua.host2.labtask import executor as EX
from rua.host2.labtask import places as PL
from rua.rl_lab import fleet

TASK = "l6_lab5_parr_hydrogenation"


def _all(p, step):
    return [(i + 1, t) for i, (c, t) in enumerate(p.verbs) if c == str(step)]


def _ex(places, **kw):
    rows, tried = [], []
    r = types.SimpleNamespace(run=lambda spec, ctx: tried.append(spec["k"]) or {"success": True, "code": "OK"}, assist=lambda *a, **k: {"done": True}, near=None)
    ex = EX.LabTaskExecutor(runner=r, on_fail="assist", on_verb=rows.append, **kw)
    ex.ex, ex.ahead, ex.places = types.SimpleNamespace(station="x"), {"specs": [], "mirror": []}, places
    return ex, rows, tried


def _go(ex, step, texts, k0=0):
    return ex._run(types.SimpleNamespace(step=step, t_lab_s=0.0), {"verb": "robot", "args": []}, [{"k": k0 + i, "verb_class": "place", "verb": "place", "instruction": t} for i, t in enumerate(texts, 1)])


def test_the_whole_list_played_in_order_is_numbered_as_before():
    p = PL.of_task(TASK)
    ex, rows, _ = _ex(p)
    seen = 0
    for c in dict.fromkeys(c for c, _t in p.verbs):
        _go(ex, int(c), [t for _n, t in _all(p, c)], seen)
        seen = len(rows)
    assert [r["n"] for r in rows] == [r["k"] for r in rows] == list(range(1, len(p.verbs) + 1)) and ex.n_verb == len(p.verbs)


def test_a_refused_command_does_not_move_the_numbers():
    p = PL.of_task(TASK)
    steps = list(dict.fromkeys(int(c) for c, _t in p.verbs))
    door = next(i for i, c in enumerate(steps) if any("Open the door of fridge_4c" in t for _n, t in _all(p, c)))
    gone, after = steps[door + 1:door + 4], steps[door + 4]
    want = _all(p, after)
    for places, right in ((p, True), (None, False)):
        ex, rows, _ = _ex(places)
        for c in [c for c in steps[:door + 5] if c not in gone]:                     # three commands were refused: their verbs never came
            _go(ex, c, [t for _n, t in _all(p, c)], len(rows))
        assert ([r["n"] for r in rows[-len(want):]] == [n for n, _t in want]) is right


def test_a_verb_that_is_not_in_the_list_is_asked_and_takes_no_place():
    p = PL.Places([(1, "a"), (1, "b"), (4, "a"), (4, "c")])
    ex, rows, tried = _ex(p)
    _go(ex, 1, ["a", "b"])
    _go(ex, 3, ["a way back", "b"])
    _go(ex, 4, ["a", "c"])
    assert [(r["n"], r["k"]) for r in rows] == [(1, 1), (2, 2), (2, 1001), (2, 1002), (3, 3), (4, 4)] and tried == [1, 2, 1001, 1002, 3, 4]
    assert [PL.number(r["k"], r["n"]) for r in rows] == [1, 2, 0, 0, 3, 4]                  # two of them never share a k: rows and samples are joined by it


def test_start_and_stop_go_by_place():
    p = PL.Places([(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e")])
    ex, rows, tried = _ex(p, start_verb=3, stop_verb=5)
    ex.flush_ahead = lambda: None
    for c, t in ((1, "a"), (3, "c"), (4, "d"), (5, "e")):                            # command 2 was refused
        _go(ex, c, [t])
    assert tried == [3, 4] and ex.stopping == "stop_verb"


def test_every_task_of_the_training_has_its_list():
    assert all(len(PL.of_task(t).verbs) > 100 for t in fleet.VERBS) and PL.of_task("no_such_task", log=lambda m: None) is None


def test_the_driver_counts_by_the_list_of_the_plans_room(monkeypatch):
    """plan (curriculum, stretches, exam) and driver must read the same list, whatever room and settings the plan names."""
    room = "l6_lab1_gc_monitored_ester=tools,l6_lab4_sensitiser_qc_photoox=reactor,l6_lab1_acetanilide_campaign=hood,l6_lab2_water_panel=icbench11"
    for env in ({}, {"HOST2_ROOM_INVENTORY": room}, {"HOST2_ROOM_INVENTORY": room, "HOST2_RIGHT_LEAF": "1"}, {"HOST2_HAND_PARTS": "1"}):
        with monkeypatch.context() as m:
            for k in ("HOST2_ROOM_INVENTORY", "HOST2_RIGHT_LEAF", "HOST2_HAND_PARTS"):
                m.delenv(k, raising=False)
            for k, v in env.items():
                m.setenv(k, v)                                                                    # as fleet.driver_up hands the plan's host_env to the driver
            for t in fleet.VERBS:
                assert PL.of_task(t).verbs == PL.Places.of(fleet.verbs_file(t, env)).verbs, (t, env)
    assert fleet.verbs_file("l6_lab4_sensitiser_qc_photoox", {"HOST2_ROOM_INVENTORY": room}) != fleet.verbs_file("l6_lab4_sensitiser_qc_photoox", {})
