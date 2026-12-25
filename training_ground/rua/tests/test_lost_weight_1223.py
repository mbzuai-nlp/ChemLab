"""--lost-weight, the answers a try gives after it has lost ground weigh less in the policy gradient (train_ppo.lost_ground, pg_weights); 1 = as before (rows/LOOP_LOST_WEIGHT.md)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rua" / "rl_lab"), str(ROOT / "rua" / "tests")]
from rua.tests import needs  # noqa: E402
needs.model()
import train_ppo as TP  # noqa: E402
import test_rl_trainer_1222 as TR  # noqa: E402
from test_rl_trainer_1222 import lab  # noqa: E402,F401


def row(n=4, lost=False, **kw):
    return {"reply_ids": list(range(n)), "lost": lost, **kw}


def meta(turn, before, after, k=1, **kw):
    return dict({"round": 3, "driver": "slot1", "ep": "a", "k": k, "key": "9|x", "turn": turn, "phi_before": before, "phi_after": after}, **kw)


def test_ground_is_lost_for_the_answers_after_the_fall_and_not_for_the_one_that_let_it_fall():
    got = [meta(1, 0, .3), meta(2, .3, .5), meta(3, .5, .2), meta(4, .2, .5), meta(5, .5, 1.0)]
    assert TP.lost_ground(got) == [False, False, False, True, True]
    assert TP.lost_ground([got[i] for i in (4, 2, 0, 3, 1)]) == [True, False, False, True, False]          # in any order


def test_a_small_step_back_another_try_and_a_row_without_a_reading_lose_nothing():
    assert TP.lost_ground([meta(1, .1, .3), meta(2, .3, .22), meta(3, .22, .3)]) == [False] * 3
    assert TP.lost_ground([meta(1, .1, .6), meta(2, .6, .1), meta(3, .1, .1, k=2), meta(3, .1, .1, driver="slot2"), meta(3, .1, .1, round=4), meta(3, .1, .1)]) == [False] * 5 + [True]
    assert TP.lost_ground([{}, meta(1, None, None), {"turn": 2}]) == [False] * 3


def test_only_the_answers_after_lost_ground_weigh_less():
    w = TP.pg_weights([row(3), row(2, lost=True), {"reply_ids": [1]}], lost=0.25)
    assert w.dtype == np.float32 and w.tolist() == [1, 1, 1, .25, .25, 1]
    assert (TP.pg_weights([row(), row(lost=True)]) == 1).all()


def test_it_goes_together_with_the_weight_of_the_words():
    w = TP.pg_weights([row(code_at=3), row(code_at=1, lost=True)], words=0.5, lost=0.2)
    assert w.tolist() == pytest.approx([.5, .5, .5, 1, .1, .2, .2, .2])


def test_a_good_and_a_bad_answer_after_it_are_pushed_a_quarter_as_far_and_the_others_as_before():
    torch = pytest.importorskip("torch")
    rows, adv = [row(2), row(2, lost=True), row(2, lost=True)], torch.tensor([1., 1., 1., 1., -1., -1.])
    got = {}
    for lost in (1.0, 0.25):
        new = torch.full((6,), -0.5, requires_grad=True)
        pg = TP.weighted_loss(torch.full((6,), -0.5), new, adv, 3.0)[0]
        (torch.from_numpy(TP.pg_weights(rows, lost=lost)) * pg).sum().backward()
        got[lost] = new.grad.tolist()
    assert got[1.0] == pytest.approx([-1, -1, -1, -1, 1, 1]) and got[0.25] == pytest.approx([-1, -1, -.25, -.25, .25, .25])


def test_the_trainer_marks_them_before_it_leaves_rows_out(tmp_path, monkeypatch):
    import multiprocessing as mp
    import pickle

    import rows as R

    def enc(line):
        d = json.loads(line)
        ids = np.arange(200) + 1000 * d["i"]
        return {"ids": ids, "cid": ids.astype(np.int64), "pos": np.tile(np.arange(200), (3, 1)), "n_prompt": 191, "reply_ids": np.arange(10), "old_lp": np.zeros(10, np.float32),
                "adv": d["adv"], "cls": "pick", "cut": False, "temperature": 1.0, "images": [], "meta": d["meta"]}

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def map(self, fn, xs, chunksize=1): return [fn(x) for x in xs]
    monkeypatch.setattr(R, "encode_line", enc)
    monkeypatch.setattr(mp, "get_context", lambda *_: type("C", (), {"Pool": Pool}))
    f = tmp_path / "s.jsonl"                                  # the answer that lost the ground has no advantage and is left out itself
    f.write_text("".join(json.dumps({"i": n, "adv": a, "meta": meta(n + 1, *p)}) + "\n" for n, (a, p) in enumerate(((1., (0, .5)), (0., (.5, .1)), (-1., (.1, .1)), (2., (.1, .6))))))
    for more, marked in (([], [None] * 3), (["--lost-weight", "0.25"], [False, True, True])):
        info = TP.prepare(TP.parser().parse_args(["--samples", str(f), "--out", str(tmp_path / "o"), "--cards", "0", *more]), 1, str(tmp_path))
        S = pickle.load(open(tmp_path / "plan.pkl", "rb"))["samples"]
        assert [s["adv"] for s in S] == [1., -1., 2.] and [s.get("lost") for s in S] == marked
        assert info.get("rows_after_lost_ground") == (2 if more else None)


def test_the_default_is_as_before_and_a_percentage_is_refused():
    a = ["--samples", "x", "--out", "y", "--cards", "0"]
    assert TP.parser().parse_args(a).lost_weight == 1.0 and TP.parser().parse_args(a + ["--lost-weight", "0.25"]).lost_weight == 0.25
    for bad in ("25", "-0.1", "nan"):
        with pytest.raises(SystemExit):
            TP.parser().parse_args(a + ["--lost-weight", bad])


def test_the_loop_hands_it_over_from_control_json(lab):      # noqa: F811
    f = TR.LP.HERE / "train_ppo.py"                          # the stand-in's folder (the fixture moves TR.LP.HERE)
    assert str(ROOT) not in str(f)
    f.write_text(f.read_text() + 'open(os.path.join(os.path.dirname(out), "lost.txt"), "a").write(str(a.get("--lost-weight")) + "\\n")\n')
    assert lab.start("--rounds", "2") == 0
    (lab.run / "control.json").write_text(json.dumps({"lost_weight": 0.25}))
    assert lab.start("--rounds", "3") == 0
    assert (lab.run / "lost.txt").read_text().split() == ["None", "0.25"]
