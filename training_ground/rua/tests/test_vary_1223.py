"""HOST2_VARY: a training's things, robot and room a little elsewhere; the draws, the rule about neighbours, the packer's shift, what is named as written, and which tries get it."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2.labtask import varystart as VS
from rua.host2.room import vary as V
from rua.tests import needs


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in (V.ENV, V.EXAM):
        monkeypatch.delenv(k, raising=False)
    V.begin(None)
    yield
    V.begin(None)


@pytest.mark.parametrize("v,n", [(None, 0), ("", 0), ("0", 0), ("1", 1), ("2", 2), ("x", 0), ("-1", 0)])
def test_level(monkeypatch, v, n):
    if v is not None:
        monkeypatch.setenv(V.ENV, v)
    assert V.level() == n and not V.in_exams()


def test_one_key_one_draw():
    a = [V.rng(3, "t", k).random() for k in range(50)]
    assert a == [V.rng(3, "t", k).random() for k in range(50)] and len(set(a)) == 50
    s = {V.episode_seed("/r/gate", f"slot{i}", e) for i in range(60) for e in range(4)}
    assert len(s) == 240 and V.episode_seed("/r/gate", "slot1", 2) == V.episode_seed("/r/gate", "slot1", 2) and all(0 <= x < 2 ** 28 for x in s)


def test_disc():
    p = [V.disc(V.rng(i), 0.02) for i in range(500)]
    d = [math.hypot(*q) for q in p]
    assert 0.006 - 1e-9 <= min(d) and max(d) <= 0.02 + 1e-9 and abs(sum(q[0] for q in p) / 500) < 0.002


def test_no_neighbour_nearer_than_today_but_where_there_is_plenty():
    assert V.allowed({"a": 0.02}, {"a": 0.02}) and not V.allowed({"a": 0.015}, {"a": 0.02}) and V.allowed({"a": 0.03}, {"a": 0.02})
    assert V.allowed({"a": 0.11}, {"a": 0.30}) and not V.allowed({"a": 0.09}, {"a": 0.30})
    assert not V.allowed({"new": 0.05}, {}) and V.allowed({"new": 0.12}, {}) and V.allowed({}, {"a": 0.01})


def test_off_middle_keeps_to_the_rule():
    wall = lambda x, y: {"wall": 0.05 + x}                               # noqa: E731 - a wall 50 mm to the left: only away from it
    got = [V.off_middle(V.rng(i), 0.025, wall) for i in range(60)]
    assert all(x >= -V.EPS_M - 1e-9 for x, _y in got) and sum(g != (0.0, 0.0) for g in got) > 55
    shut = lambda x, y: {i: 0.02 - abs(a) for i, a in enumerate((x, y))}  # noqa: E731 - a tight box: it stays
    assert all(max(map(abs, V.off_middle(V.rng(i), 0.025, shut))) <= V.EPS_M + 1e-9 for i in range(20))
    assert V.off_middle(V.rng(1), 0.025, lambda x, y: None) == (0.0, 0.0) and V.off_middle(V.rng(1), 0.0, wall) == (0.0, 0.0)
    edge = lambda x, y: None if x > 0 else {}                            # noqa: E731 - no flat ground to the right
    assert all(V.off_middle(V.rng(i), 0.02, edge)[0] <= 0 for i in range(30))


def packer(lo=0.0, hi=1.0):
    """Three things 0.15 m wide on a bench from lo to hi, a wall behind the middle one."""
    base = {"pad a": 0.2, "pad b": 0.4, "tools": 0.75}
    rect = lambda n, at: ((base[n] + at[n][0] - 0.075, at[n][1] - 0.075), (base[n] + at[n][0] + 0.075, at[n][1] + 0.075))      # noqa: E731
    wall = ((0.3, 0.12), (0.5, 0.2))

    def ok(n, d, at):
        r = rect(n, dict(at, **{n: d}))
        return r[0][0] >= lo and r[1][0] <= hi and V.gap(r, wall) >= 0.02 and all(V.gap(r, rect(m, at)) >= 0.02 for m in base if m != n)

    def room(n, d, at):
        r = rect(n, dict(at, **{n: d}))
        return {"wall": V.gap(r, wall), **{m: V.gap(r, rect(m, at)) for m in base if m != n}}
    return list(base), ok, room


def test_the_things_of_a_bench_stand_elsewhere_and_no_two_nearer():
    names, ok, room = packer()
    zero = {n: (0.0, 0.0) for n in names}
    seen = set()
    for s in range(40):
        at = V.shift(V.rng(s, "bench"), names, ok, room, (1.0, 0.0), (0.0, 1.0))
        assert at == V.shift(V.rng(s, "bench"), names, ok, room, (1.0, 0.0), (0.0, 1.0))
        for n in names:
            assert ok(n, at[n], at) and V.allowed(room(n, at[n], at), room(n, zero[n], zero)) and abs(at[n][0]) <= V.BENCH_M + V.THING_M + 1e-9
        seen.add(tuple(at.values()))
    assert len(seen) > 35 and any(max(abs(c) for d in at for c in d) > 0.02 for at in seen)


def test_a_bench_that_does_not_pass_its_own_rule_today_is_left():
    names, ok, room = packer(lo=0.15)
    assert set(V.shift(V.rng(1), names, ok, room, (1, 0), (0, 1)).values()) == {(0.0, 0.0)}
    assert V.shift(V.rng(1), [], ok, room, (1, 0), (0, 1)) == {}


def test_named_as_written_only_while_the_room_is_varied(monkeypatch):
    body = ["/World/envs/env_0/RigidObjects_Prop_pad_bench_pad_P1", "/World/envs/env_0/RigidObjects_Prop_pad_bench_pad_P11", "/World/x"]
    p0 = np.arange(21, dtype=np.float32).reshape(3, 7)
    monkeypatch.setenv(V.ENV, "2")
    V.begin(7)
    V.STATE["entries"]["pad_bench_pad_P1"] = (0.03, -0.01)
    p = V.poses_as_written(body, p0)
    assert np.allclose(p[0, :3], [-0.03, 1.01, 2.0], atol=1e-6) and np.array_equal(p[1:], p0[1:]) and np.allclose(p[0, 3:], p0[0, 3:])
    assert V.as_written("pad_bench_pad_P1", (1.0, 1.0, 5.0)) == (0.97, 1.01, 5.0) and V.as_written("other", (1.0, 1.0, 5.0)) == (1.0, 1.0, 5.0)
    monkeypatch.setenv(V.ENV, "1")
    assert np.array_equal(V.poses_as_written(body, p0), p0) and not V.packs()
    monkeypatch.setenv(V.ENV, "2")
    V.begin(None)
    assert not V.packs() and V.STATE["entries"] == {}


# ------------------------------------------------------------------------------------------------ who gets it
def port_that_counts(calls):
    return NS(Q=NS(submit=lambda f, timeout=0: calls.append(f) or {"set": {}}), body=[None, None, "bench"])


def test_the_switch_and_an_error_costs_no_verb(monkeypatch):
    calls = []
    assert VS.begin_things(port_that_counts(calls), "k") is None and not calls
    monkeypatch.setenv(V.ENV, "1")
    assert VS.begin_things(port_that_counts(calls), "k") == {"set": {}} and len(calls) == 1
    assert VS.begin_stand(port_that_counts(calls), {"verb_class": "base"}, None, "k") is None

    def bad(f, timeout=0):
        raise RuntimeError("no")
    assert "no" in VS.begin_things(NS(Q=NS(submit=bad), body=[None]), "k")["error"]
    assert VS.begin_things(NS(Q=NS(submit=bad), body=None), "k") is None


def test_the_key_is_the_episodes_seed_or_its_name():
    lt = {"ep": "L1", "task": "t", "k": 4, "open_info": {}}
    assert VS.key_of(lt, {"k": 7}) == "L1|t|7|4" and VS.key_of(dict(lt, open_info={"start_seed": 9}), {"k": 7}) == "9|t|7|4"
    assert VS.key_of(lt, {"k": 7}, None) == VS.key_of(dict(lt, ep="L2", k=9), {"k": 7}, None) == "exam|t|7"          # an exam: the same starts for every policy


def test_the_hands_place_only_for_the_time_of_the_posture():
    class Ad:
        READY_XY_M, READY_Z_M = ((0.22, 0.25), (0.15, 0.25)), (1.15, 1.10, 1.05, 1.00, 0.95)

        def __init__(self):
            self._ready = {"k": 1}
    ad = Ad()
    with VS.hands_at(ad, 0.17, 0.28, 1.04):
        assert ad.READY_XY_M[0] == (0.17, 0.28) and ad.READY_XY_M[1:] == Ad.READY_XY_M and ad.READY_Z_M == (1.04, 1.00, 0.95) and ad._ready == {}
    assert ad.READY_XY_M is Ad.READY_XY_M and ad.READY_Z_M is Ad.READY_Z_M and ad._ready == {"k": 1} and "READY_XY_M" not in ad.__dict__


def test_a_cap_that_lies_beside_its_bottle_is_not_the_bottles():
    """only a cap that is on goes with the bottle."""
    on = {"b1": True, "b2": False}
    inner = NS(env_index=0, P=lambda n: NS(on=[on[n.split("/")[0]]]) if n.split("/")[0] in on else None,
               env=NS(scene=NS(rigid_objects={"b1": 0, "b1_cap": 0, "b2": 0, "b2_cap": 0, "b3": 0})))
    assert VS._capped(inner, "b1") and not VS._capped(inner, "b2") and not VS._capped(inner, "b3")


# ------------------------------------------------------------------------------------------------ the driver
def drive(tmp_path, monkeypatch, trains, **kw):
    from rua.host2.labtask import gate as GT

    seeds = []

    def run(client, task, model_for, *, start_seed=None, **k):
        seeds.append(start_seed)
        return {"end": "done", "verbs": [], "ep": "L"}
    d = tmp_path / "gate"
    d.mkdir(exist_ok=True)
    if trains:
        (d / "near.json").write_text("{}")
    (d / "gate.json").write_text('{"state": "open", "round": 1}')
    GT.drive(NS(), "l6_lab1_gc_monitored_ester", None, out_dir=str(tmp_path / f"slot3{len(kw)}{trains}"), gate_dir=str(d), run=run, episodes=3, on_fail="stop", log=lambda *a: None, **kw)
    return seeds


def test_a_training_has_another_room_each_episode_an_exam_the_written_one(tmp_path, monkeypatch):
    assert drive(tmp_path, monkeypatch, True) == [None] * 3
    monkeypatch.setenv(V.ENV, "1")
    assert drive(tmp_path, monkeypatch, True) == [None] * 3
    monkeypatch.setenv(V.ENV, "2")
    s = drive(tmp_path, monkeypatch, True)
    assert len(set(s)) == 3 and None not in s
    assert drive(tmp_path, monkeypatch, True, start_seed=5) == [5] * 3
    (tmp_path / "gate" / "near.json").unlink()
    assert drive(tmp_path, monkeypatch, False) == [None] * 3
    monkeypatch.setenv(V.EXAM, "1")
    s = drive(tmp_path, monkeypatch, False)
    assert None not in s and len(set(s)) == 1 and s == drive(tmp_path / "gate" / "..", monkeypatch, False)          # one varied room for every exam


# ------------------------------------------------------------------------------------------------ equal pieces among their wells
def test_equal_pieces_change_wells_only_in_a_varied_room(monkeypatch):
    import json
    from pathlib import Path

    from rua.host2.room import starts as ST

    d = Path(ST.__file__).parent / "inventories"
    n = 0
    for f in sorted(d.glob("*.json")):
        inv = json.loads(f.read_text())
        if not inv.get("start_swaps"):
            continue
        n += 1
        at = lambda v: {c: ST._key(e["location"]) for c, e in v["items"].items() if e and e.get("location")}      # noqa: E731
        was = at(inv)
        for g in inv["start_swaps"]:
            who = [c for c, k in was.items() if k in g]
            e = [inv["items"][c] for c in who]
            assert len(who) == len(g) > 1 and all((x["type"], x.get("cap"), x.get("masses")) == (e[0]["type"], e[0].get("cap"), e[0].get("masses")) for x in e) and all(c in inv["add"] for c in who), f.name
        monkeypatch.delenv(V.ENV, raising=False)
        assert {c for c, k in at(ST.vary(inv, 1)).items() if k != was[c]}.isdisjoint({c for g in inv["start_swaps"] for c, k in was.items() if k in g})
        monkeypatch.setenv(V.ENV, "2")
        seen = set()
        for s in range(12):
            v = ST.vary(inv, s)
            now = at(v)
            for g in inv["start_swaps"]:
                who = [c for c, k in was.items() if k in g]
                assert sorted(now[c] for c in who) == sorted(g)
                assert all(ST._key(v["text_world_start"][c]) == now[c] == ST._key(v["add"][c]["l6_location"]) and [c, now[c]] in [u[:2] for u in v["uses"]] for c in who)
                seen.add(tuple(now[c] for c in who))
            assert sorted(set(v.get("pads") or [])) == sorted(set(ST.vary(dict(inv, start_swaps=[]), s).get("pads") or []))
        assert len(seen) > 1
    assert n >= 3


def test_two_pieces_that_change_places_in_the_text_world(monkeypatch):
    from rua.host2.labtask import run as RUN
    from rua.host2.room import port as PT

    C = {c: NS(id=c, location={"place": "tray", "position": p}) for c, p in (("a", "V1"), ("b", "V2"), ("x", "V3"))}
    w = NS(container=C.__getitem__, occupant=lambda loc: next((c for c in C.values() if c.location == loc), None))
    inv = {"text_world_start": {"a": {"place": "tray", "position": "V2"}, "b": {"place": "tray", "position": "V1"}}}
    monkeypatch.setattr(PT, "inventory", lambda t: inv)
    monkeypatch.setattr(RUN, "text_world_places", lambda i, w: {}, raising=False)
    assert set(RUN.text_world_start("t", w)) == {"a", "b"} and C["a"].location["position"] == "V2" and C["b"].location["position"] == "V1"
    inv["text_world_start"] = {"a": {"place": "tray", "position": "V3"}}
    with pytest.raises(RuntimeError):
        RUN.text_world_start("t", w)


@pytest.mark.parametrize("level, trains, marked", [("1", True, True), ("1", False, False), ("0", True, False)])
def test_the_trainings_row_says_that_its_start_was_varied(tmp_path, monkeypatch, level, trains, marked):
    """The mark by which the two halves of a lab are told apart afterwards, through the real runner, executor and gate loop into the driver's verbs.jsonl; only the simulator is a stand-in."""
    needs.lab()
    import json

    from rua.host2.labtask import standin_run as SR, varystart as VS

    monkeypatch.setenv("HOST2_VARY", level)
    monkeypatch.setenv("HOST2_VARY_EXAM", "0")
    said = {"things": {"set": {"x": [10.0, 0.0, 5.0]}, "left": 0}, "stand": {"beside_mm": 12.0, "back_mm": 8.0}}
    monkeypatch.setattr(VS, "begin_things", lambda port, key, row=None: said["things"])
    monkeypatch.setattr(VS, "begin_stand", lambda port, row, stood, key: said["stand"])
    gate = tmp_path / "gate"
    gate.mkdir()
    if trains:
        (gate / "near.json").write_text("{}")
    SR.main(["--task", "l6_lab1_gc_monitored_ester", "--out", str(tmp_path), "--on-fail", "assist", "--fail", "pick", "--gate", str(gate), "--rounds", "8"])
    rows = [r for r in map(json.loads, (tmp_path / "verbs.jsonl").read_text().splitlines()) if r.get("verb_class")]
    own = [r for r in rows if r["verb_class"] != "base" and not r.get("assisted")]
    rest = [r for r in rows if r not in own]
    assert len(own) >= 8 and any(r.get("assisted") for r in rest) and not any(r.get("varied") for r in rest)
    assert [r.get("varied") for r in own] == [said if marked else None] * len(own)


def test_only_what_stands_on_a_pad_of_the_task_is_moved():
    """12-24: the task's own things vary on their pads; a cupboard, a fridge, the lab's tables are everybody's."""
    from rua.host2.labtask import varystart as VS

    assert all(VS.own_place(p) for p in ("hood_pad", "bench_pad", "storage_pad", "analysis_pad", "characterization_pad", "prep_pad", "workup_pad"))
    assert not any(VS.own_place(p) for p in ("acids_cabinet", "flammables_cabinet", "fridge_4c", "ws_icpe", "ws_gc", "quant_rack", "analysis_drawer", "", None))


def _scene(monkeypatch, held=()):
    """A stand-in room: two bottles 60 mm wide; the place P2 of the step is empty, 0.10 m beside bottle b."""
    import sys
    import types

    from rua.host2.labtask import varystart as VS

    X = types.ModuleType("matterix_tasks.chemlab_embodied.crosswalk")
    X.asset_spec = lambda a: {"radius_m": 0.03, "height_m": 0.1, "base_offset_m": 0.0}
    pk = types.ModuleType("matterix_tasks.chemlab_embodied")
    pk.crosswalk = X
    monkeypatch.setitem(sys.modules, "matterix_tasks", types.ModuleType("matterix_tasks"))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pk)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", X)
    scene = NS(containers={"a": "Labware_a", "b": "Labware_b"}, assets={"Labware_a": 0, "Labware_b": 0}, target=lambda loc, item: NS(rest_w=(0.10, 0.0, 0.9)) if loc.get("position") == "P2" else None)
    return VS, NS(_inner=lambda: NS(scene=scene), _location=lambda inner, t: {"place": "hood_pad", "position": t.split(":")[1]} if ":" in t else None)


def test_the_empty_place_of_the_step_keeps_its_room(monkeypatch):
    """A neighbour is not drawn nearer to the place the step puts its thing on, though nothing stands there yet."""
    VS, port = _scene(monkeypatch)
    to = VS._asked_place(port, {"verb_class": "place", "item": "a", "target": "hood_pad:P2"})
    assert (to["x"], to["y"], to["z"], to["r"]) == (0.10, 0.0, 0.9, 0.03) and to["cap"] is False
    assert VS._asked_place(port, {"verb_class": "pick", "item": "a", "target": None}) is None
    assert VS._asked_place(port, {"verb_class": "place", "item": "a", "target": "hood_pad:P9"}) is None and VS._asked_place(port, None) is None
    room = lambda dx, dy: {to["n"]: math.hypot(to["x"] - dx, to["y"] - dy) - 0.06}  # noqa: E731 - bottle b at (0, 0)
    for s in range(200):
        dx, dy = V.off_middle(V.rng(s, "b"), 0.025, room)
        assert room(dx, dy)[to["n"]] >= 0.04 - V.EPS_M - 1e-9


def test_what_the_hand_carries_is_no_obstacle_for_the_shifted_stand(monkeypatch):
    from rua.host2.labtask import stand_clear as SC_, varystart as VS

    met = []

    def free(port, x, y, f):
        free.met = list(met)
        return not met
    free.met, free.again = [], None
    monkeypatch.setattr(SC_, "_shapes_free", free)
    mine, own, cap, other = ("/W/acid/", "/W/acid_cap/"), ["/W/acid/c0", "hand"], ["/W/acid_cap/c0", "hand"], ["/W/acid_2/c0", "hand"]
    for want, m, hold in ((True, [], ()), (True, [own], mine), (True, [own, cap], mine), (False, [other], mine), (False, [own, other], mine), (False, [own], ()), (False, ["RuntimeError('x')"], mine)):
        met[:] = m
        assert VS._free(None, 0, 0, 0, hold) is want, m


def test_two_things_never_creep_together():
    """12-24, seen in Parr's hood: the room was measured from where the last try had left the neighbours, and who found no place went back to its middle unasked: 84 mm where 93 are."""
    from rua.host2.room import vary as V

    mid = {"a": (0.0, 0.0), "b": (0.15, 0.0), "c": (0.0, 0.15), "d": (0.15, 0.15)}
    r = {"a": 0.006, "b": 0.035, "c": 0.043, "d": 0.006}
    gap = lambda at, i, j: math.hypot(at[i][0] - at[j][0], at[i][1] - at[j][1]) - r[i] - r[j]  # noqa: E731
    today = {i: {j: gap(mid, i, j) for j in mid if j != i} for i in mid}
    for s in range(300):
        at = dict(mid)
        for i in mid:
            room = lambda dx, dy, i=i: {j: gap(dict(at, **{i: (mid[i][0] + dx, mid[i][1] + dy)}), i, j) for j in mid if j != i}  # noqa: E731
            d = V.off_middle(V.rng(s, i), 0.025, room, today=today[i])
            at[i] = (mid[i][0] + d[0], mid[i][1] + d[1])
        for i in mid:
            assert V.allowed({j: gap(at, i, j) for j in mid if j != i}, today[i]), (s, i)


def test_a_thing_does_not_hide_what_stands_behind_it(monkeypatch):
    """12-24, seen at two balances and in Parr's hood: a bottle left off its middle by the last try stood between the line and its own cap behind it; the next draw came to 63 mm of the cap where 100 are asked."""
    import sys
    import types

    from rua.host2.labtask import varystart as VS

    hit = lambda name, d: NS(rigid_body="", collision=f"/W/{name}", distance=d, position=(0.0, 0.0, 0.9))  # noqa: E731

    class Q:
        def raycast_all(self, at, way, far, rep):
            if way[2] < 0:
                rep(hit("bench", 0.02))
            elif way[0] > 0.99:                                          # along +x: first the bottle itself, then its cap on the bench
                rep(hit("Labware_a", 0.0)), rep(hit("Labware_a_cap", 0.061)), rep(hit("robot/hand", 0.01))
    monkeypatch.setitem(sys.modules, "carb", types.SimpleNamespace(Float3=lambda *a: a))
    monkeypatch.setattr(VS, "_phys", lambda: (types.SimpleNamespace(Float3=lambda *a: a), Q()))
    port = NS(_inner=lambda: None, body=[None], SC=NS(env_origin=lambda i: (0.0, 0.0, 0.0), STATE={"adapter": NS(body_path=lambda b: "/W/robot")}))
    j = {"n": "Labware_a", "cid": "a", "x": 0.0, "y": 0.0, "z": 0.9, "r": 0.03, "h": 0.1, "cap": False, "at": (0.0, 0.0)}
    assert VS._room_of(port, j, [j])(0.0, 0.0) == {"/W/Labware_a_cap": pytest.approx(0.063)}
    assert VS._room_of(port, dict(j, cap=True), [j])(0.0, 0.0) == {}          # a cap that is on goes along


def test_what_the_hand_carries_and_what_rides_on_it_is_not_pushed(monkeypatch):
    """12-24, acetanilide step 111: a full litre in the hand settled 2 mm while the things on the bench were set, and the whole start was undone in 5 of 10."""
    from rua.host2.labtask import assist as AS, stand_clear as SC_, varystart as VS

    monkeypatch.setattr(SC_, "carried", lambda inner, held: set(held))
    monkeypatch.setattr(AS, "_riding", lambda inner, h: {"tube"} if "flask" in h else set())
    port = NS(_inner=lambda: None)
    for held, want in (((), set()), (("litre",), {"litre", "litre_cap"}), (("flask",), {"flask", "flask_cap", "tube"})):
        monkeypatch.setattr(AS, "hands_hold", lambda p, h=held: h)
        assert VS._carried_names(port) == want


def test_a_start_that_went_wrong_becomes_todays_start(monkeypatch):
    """12-24: sensitiser step 304: the NMR tube lay on the floor when the step began; PLGA step 181: the body touched the loose cuvette and stood 100 mm further back."""
    import contextlib

    from rua.host2.labtask import assist as AS, varystart as VS

    hands, done = {"Labware_flask"}, []
    ad = NS(place=lambda bs, x, y, z, yaw, station: done.append(("place", x, y, yaw, station)))
    port = NS(_inner=lambda: NS(dt=0.01, hold=lambda t: None, scene=NS(containers={"tube": "Labware_tube", "flask": "Labware_flask"})), body=[object()], SC=NS(STATE={"adapter": ad}, env_origin=lambda i: (0.0, 0.0, 0.0)))
    monkeypatch.setattr(AS, "_Hold", lambda p: contextlib.nullcontext())
    monkeypatch.setattr(AS, "hands_hold", lambda p: set(hands))
    monkeypatch.setattr(AS, "put_back", lambda p, snap: done.append(("put back", snap)))
    monkeypatch.setattr(AS, "ready_pose", lambda p: done.append(("ready",)))
    monkeypatch.setattr(AS, "give", lambda p, c: done.append(("give", c)) or hands.add(f"Labware_{c}"))
    go = lambda had, r: VS._as_today(port, had, r, "snap", (1.0, 2.0, 0.5), "hood")  # noqa: E731
    assert go(["Labware_flask"], {"arrival": "carry"}) == {} and go([], {}) == {} and not done       # nothing went wrong: nothing is touched
    assert go(["Labware_tube", "Labware_flask"], {}) == {"as_today": "lost", "lost": ["tube"], "back_in_hand": True}
    assert done == [("place", 1.0, 2.0, 0.5, "hood"), ("put back", "snap"), ("ready",), ("give", "tube")]      # first the place, then the hand-over there; the flask stays in the hand
    done.clear()
    assert go([], {"touched": {"0.00": ["cuvette"]}}) == {"as_today": "touched", "lost": [], "back_in_hand": True} and [d[0] for d in done] == ["place", "put back", "ready"]
    hands.discard("Labware_tube")
    monkeypatch.setattr(AS, "give", lambda p, c: None)
    assert go(["Labware_tube"], {})["back_in_hand"] is False              # said in the row, not hidden
