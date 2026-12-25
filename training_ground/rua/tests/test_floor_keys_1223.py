"""floors for some verbs of a class only (curriculum.floor_keys).  Run with the patched curriculum.py in rua/rl_lab, or: CURRICULUM=<file> (this folder's)."""
import importlib.util, os
from pathlib import Path
from rua.rl_lab import curriculum as LIVE
F = os.environ.get("CURRICULUM")
if F:
    sp = importlib.util.spec_from_file_location("cur_patched", F); CU = importlib.util.module_from_spec(sp); sp.loader.exec_module(CU)
else:
    CU = LIVE
V = [{"n": i, "k": i, "command": i, "verb_class": c, "item": it, "key": f"{i}|x"} for i, (c, it) in enumerate([("scrape", "caco3_1kg"), ("scrape", "crucible_1"), ("scrape", "crucible_2"), ("scrape", "bet_ref_alumina")] + [("pick", f"vial_{j}") for j in range(16)], 1)]
RAW = [{"verb_class": v["verb_class"], "item": v["item"], "target": "bottle_100ml_1"} for v in V]
U = {v["n"]: 0.3 if v["verb_class"] == "pick" else 0.05 for v in V}
T3, T5 = "l6_lab3_calcination", "l6_lab5_parr_hydrogenation"
asked = lambda task, fl, seed="s": {v["n"] for v in V} - CU.choose(CU.floor_keys(V, RAW, task, fl), U, 0.3, 0.0, seed, fl)
scr = lambda s: sorted(n for n in s if n <= 4)


def test_without_such_a_key_nothing_changes():
    for fl in (None, {}, {"scrape": 0.5}, {"scrape": -1}, {"scrape": 0, "pick": 0.4}):
        assert CU.floor_keys(V, RAW, T3, fl) is V
        for seed in ("a", "b", "c"):
            assert CU.choose(V, U, 0.3, 0.05, seed, fl) == LIVE.choose(V, U, 0.3, 0.05, seed, fl)


def test_one_task_is_left_to_the_helper_the_other_is_asked():
    fl = {"scrape": 1.0, "scrape|*|*|l6_lab5_*": -1.0}
    assert scr(asked(T3, fl)) == [1, 2, 3, 4] and scr(asked(T5, fl)) == []


def test_some_things_of_a_class_only():
    fl = {"scrape": -1.0, "scrape|crucible_*|*|l6_lab3_*": 1.0}
    assert scr(asked(T3, fl)) == [2, 3] and scr(asked(T5, fl)) == []


def test_the_first_key_that_fits_counts():
    fl = {"scrape": 0.0, "scrape|crucible_2|*": -1.0, "scrape|crucible_*|*": 1.0}
    assert scr(asked(T3, fl)) == [2]


def test_the_loop_hands_such_keys_on():
    from rua.rl_lab import loop
    said = loop.floors_of({"scrape": 0.5, "scrape|*|*|l6_lab5_*": -1})
    line = ",".join(f"{c}={x}" for c, x in said.items())
    assert {c: float(x) for c, x in (w.split("=", 1) for w in line.split(",") if "=" in w)} == said


def test_a_whole_plan_with_such_a_key(tmp_path):
    """through plan(), as the loop calls it: the lists of two labs, no round yet."""
    import json
    (tmp_path / "fleet.json").write_text(json.dumps({"driver": {"task": T3}, "slots": {"1": {}, "2": {"driver": {"task": T5}}}}))
    n = lambda fl: {t: a.get("scrape") for t, a in CU.plan(tmp_path, 1, 0.3, 0.0, said=fl)["asked"]["1"].items()}
    a = n({"scrape": -1.0, "scrape|*|*|l6_lab5_*": 1.0})
    from rua.host2.labtask import doable
    from rua.rl_lab import fleet
    from rua.tests.test_rooms_labs2to5_1222 import verbs
    given = doable.impossible("unitree_g1d_dex3", T5)
    left = [v for v in verbs(T5) if v["verb_class"] == "scrape" and not given(v)]
    assert left or fleet.start_script() != (Path(fleet.__file__).parent / "host_up.sh").read_text()      # 12-24: only a cut may give both scrapes of lab 5 to the helper; the plan then has none there
    assert a[T3][0] == 0 and (a[T5][0] == a[T5][1] > 0 if left else a[T5] is None)
    assert {t: x and x[0] for t, x in n({"scrape": -1.0}).items()} == {T3: 0, T5: 0 if left else None}
