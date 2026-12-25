"""how long a prompt may be to be learned from is a setting of the loop, and every update says which rows its length kept out."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[1] / "rl_lab"
sys.path[:0] = [str(LAB), str(LAB.parents[1])]
from rua.tests import needs  # noqa: E402
needs.model()                                                               # train_ppo reads the model's sizes when it is loaded
import loop as LP  # noqa: E402
import train_ppo as TP  # noqa: E402

SCRAPE = {"step_task": "l6_lab3_calcination/v80/scrape", "k": 161, "verb_class": "scrape", "policy": "it_0003"}
DOOR = {"step_task": "l6_lab3_calcination/v80/door", "k": 235, "verb_class": "door", "policy": "it_0003"}


def test_what_the_length_took_is_told_by_step():
    rows = [(dict(SCRAPE, turn=t), 20000 + 1000 * t, 20000 + 1000 * t > 32000) for t in range(1, 15)]          # turns 13 and 14 are over
    rows += [(dict(DOOR, turn=t), 30000 + 1000 * t, t == 3) for t in (1, 2, 3)] + [(dict(DOOR, turn=5), 9000, False)]          # another try reached turn 5 and stayed short
    t = TP.too_long(rows, 32000)
    assert (t["limit"], t["rows"], t["of"], t["longest"]) == (32000, 3, 18, 34000) and list(t["steps"]) == ["l6_lab3_calcination 161 scrape", "l6_lab3_calcination 235 door"]
    assert t["steps"]["l6_lab3_calcination 161 scrape"] == {"rows": 2, "of": 14, "turns": [13, 14], "longest": 34000, "all_late": True}
    assert t["steps"]["l6_lab3_calcination 235 door"]["all_late"] is False
    assert TP.too_long([], 32000) == {"limit": 32000, "rows": 0, "of": 0, "longest": 0, "steps": {}}
    assert list(TP.too_long([({}, 5, True)], 4)["steps"]) == ["? ? ?"]          # a row that does not say what it is


def _prepare(tmp_path, monkeypatch, *extra):
    import multiprocessing as mp

    import rows as R

    def enc(line):
        d = json.loads(line)
        ids = np.arange(200) + d["i"]
        return {"ids": ids, "cid": ids.astype(np.int64), "pos": np.tile(np.arange(200), (3, 1)), "n_prompt": d["n"], "reply_ids": np.arange(10), "old_lp": np.zeros(10, np.float32),
                "adv": d["adv"], "cls": "scrape", "cut": False, "temperature": 1.0, "images": [], "meta": dict(SCRAPE, turn=d["i"])}

    class Pool:                                                             # in this process: the stand-in encoder is not importable elsewhere
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def map(self, fn, xs, chunksize=1): return [fn(x) for x in xs]
    monkeypatch.setattr(R, "encode_line", enc)
    monkeypatch.setattr(mp, "get_context", lambda *_: type("C", (), {"Pool": Pool}))
    f = tmp_path / "s.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in ({"i": 1, "n": 9000, "adv": 1.0}, {"i": 2, "n": 32000, "adv": -1.0}, {"i": 3, "n": 32001, "adv": 1.0}, {"i": 4, "n": 41000, "adv": 1.0}, {"i": 5, "n": 50000, "adv": 0.0})))
    return TP.prepare(TP.parser().parse_args(["--samples", str(f), "--out", str(tmp_path / "o"), "--cards", "0", *extra]), 1, str(tmp_path))


@pytest.mark.parametrize("extra, used, gone, longest", [((), 2, 2, 41000), (("--max-tokens", "40000"), 3, 1, 41000), (("--max-tokens", "42000"), 4, 0, 41000), (("--max-tokens", "0"), 4, 0, 41000)])
def test_the_limit_and_what_it_leaves_out(tmp_path, monkeypatch, extra, used, gone, longest):
    info = _prepare(tmp_path, monkeypatch, *extra)
    assert info["rows_used"] == used and info["left_out"].get("prompt too long", 0) == gone == info["too_long"]["rows"] and info["left_out"]["advantage 0"] == 1
    assert info["too_long"]["of"] == 4 and info["too_long"]["longest"] == longest          # the row with advantage 0 is left out for that, however long it is


def test_the_words_in_the_log():
    step = lambda n, of, late: {"rows": n, "of": of, "turns": [27, 36], "longest": 43785, "all_late": late}          # noqa: E731
    said = lambda rows, of, steps, limit=32000: LP.said_too_long("it_0007", {"limit": limit, "rows": rows, "of": of, "longest": 43785, "steps": steps})          # noqa: E731
    assert LP.said_too_long("it_0007", None) == []                          # the log of an older trainer
    assert said(0, 1700, {}) == ["it_0007: no row left out for its length, longest prompt 43785 tokens, max_tokens 32000"] and said(0, 1700, {}, 0)[0].endswith("no limit")
    few = said(2, 1700, {"calcination 161 scrape": step(2, 40, False)})
    assert few == ["it_0007: 2 of 1700 rows (0.1 %) left out, prompt over max_tokens 32000 (longest 43785): calcination 161 scrape 2 of 40 (turns 27 to 36)"]
    late = said(2, 1700, {"calcination 161 scrape": step(2, 40, True)})
    assert late[:1] == few and late[1].startswith("WARNING it_0007: nothing was learned from the last turns of calcination 161 scrape (from turn 27 on): max_tokens 32000 is too small")
    assert len(said(17, 1700, {"a 1 door": step(17, 40, False)})) == 1 and said(18, 1700, {"a 1 door": step(18, 40, False)})[1].startswith("WARNING it_0007: 1.1 % of the rows")          # over 1 %, not at it
    many = said(20, 90000, {f"a {i} door": step(1, 9, True) for i in range(20)})
    assert "and 8 more steps" in many[0] and "a 11 door" in many[0] and "a 12 door" not in many[0] and "and 8 more steps" in many[1]


def test_the_loop_hands_it_on_and_says_what_it_took(tmp_path, monkeypatch):
    calls = []

    def loop(*extra):
        L = LP.Loop(LP.parser().parse_args(["--run", str(tmp_path / "run"), "--policy", "http://x/v1", "--train-cards", "0", "--ensure", "", *extra]))
        L.s["good"] = LP.BASE

        def child(cmd, out, env=None):
            calls.append([str(c) for c in cmd])
            o = Path(calls[-1][calls[-1].index("--out") + 1])
            o.mkdir(parents=True)
            t = TP.too_long([(dict(SCRAPE, turn=30), 33000, True), (dict(SCRAPE, turn=1), 6000, False)], 32000)
            LP.write_json(o / "train_log.json", {"kl": 0.01, "ref_kl": 0.01, "entropy_first": 0.8, "stopped": None, "too_long": t})
        monkeypatch.setattr(L, "child", child)
        monkeypatch.setattr(L, "finish", lambda *a: 0)
        return L
    L = loop()
    L.rd(0).mkdir(parents=True, exist_ok=True)
    assert L.a.max_tokens is None and L.update(1) == "it_0001" and "--max-tokens" not in calls[0]          # nothing said: the trainer's own, the same command as before
    (tmp_path / "run" / "control.json").write_text(json.dumps({"max_tokens": 41000}))
    L.control()
    L.rd(1).mkdir(parents=True, exist_ok=True)
    assert L.update(2) == "it_0002" and calls[1][calls[1].index("--max-tokens") + 1] == "41000"
    log = (tmp_path / "run" / "loop.log").read_text()
    assert "control: max_tokens None -> 41000" in log and "it_0002: 1 of 2 rows (50.0 %) left out, prompt over max_tokens 32000 (longest 33000): l6_lab3_calcination 161 scrape 1 of 2 (turns 30 to 30)" in log
    assert "WARNING it_0002: 50.0 % of the rows" in log and "nothing was learned from the last turns of l6_lab3_calcination 161 scrape (from turn 30 on)" in log
    assert L.s["rows"]["1"]["update"]["too_long"]["rows"] == 1 and not (tmp_path / "run" / "ALERT").exists()
    L.lock.close()
    M = loop("--max-tokens", "40000")
    assert M.a.max_tokens == 40000
    M.lock.close()
    assert "max_tokens" in LP.TRAIN_KEYS and "max_tokens" in LP.CONTROL and TP.parser().get_default("max_tokens") == 32000
