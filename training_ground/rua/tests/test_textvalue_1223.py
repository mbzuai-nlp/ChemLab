"""--credit gae3 (rl_lab/textvalue.py): the learner's baseline reads the words of the start and of the last outcome.  gae and gae2 stay what they were."""
import json

import numpy as np
import pytest

from rua.rl_lab import advantage as AD
from rua.rl_lab import reward as RL
from rua.rl_lab import textvalue as TV

GOOD, BAD = "the bottle stands on the pad; the place is clear at that point", "the bottle lies on the floor; not clear at that point, 23 mm inside the housing"


def msgs(start, last=None, turn=1):
    t = f"== TASK ==\nPlace X.\n== FACTS (read now) ==\n{start}\n== CAMERAS ==\n[head]"
    if turn > 1:
        t += f"\n== FEEDBACK (call {turn - 1}) ==\n{last}\n== CAMERAS NOW ==\n[head]"
    return [{"role": "system", "content": "rules"}, {"role": "user", "content": [{"type": "text", "text": t}, {"type": "image", "image": "x.png"}]}]


def tries(n, seed, words=True, base=0):
    """The start decides: a try that begins with BAD earns .1, one with GOOD 1.0; phi and turn are the same in both."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        bad = bool(rng.random() < 0.5)
        end = (0.1 if bad else 1.0) + rng.normal(0, 0.05)
        v = {"id": base + i, "cls": "place", "verb": f"T|{i % 7}", "phi": [0.2, 0.3, 0.4], "r": [0.1, end - 0.1], "cost": [0.0, 0.0], "done": not bad}
        if words:
            v["words"] = [TV.words(msgs(BAD if bad else GOOD, "moved, 3 mm from the goal", t), t) for t in (1, 2)]
        out.append(v)
    return out


def left(turns, V):
    return np.mean([(AD.returns(v)[0] - V[v["id"]][0]) ** 2 for v in turns])


def test_the_words_of_the_start_explain_what_phi_does_not():
    T = tries(80, 1)
    assert left(T, AD.values(T, gae2=True, words=True)) < 0.35 * left(T, AD.values(T, gae2=True))


def test_the_value_of_a_try_is_never_fitted_on_that_try():
    T = tries(60, 2)
    a = AD.values(T, gae2=True, words=True)
    U = [dict(v) for v in T]
    U[7] = dict(U[7], r=[5.0, 9.0])
    b = AD.values(U, gae2=True, words=True)
    assert np.allclose(a[T[7]["id"]], b[T[7]["id"]], atol=1e-5) and not np.allclose(a[T[8]["id"]], b[T[8]["id"]], atol=1e-5)


def test_without_words_gae3_is_gae2_to_a_hair_and_gae_does_not_look_at_them():
    T, U = tries(60, 3), tries(60, 3, words=False)
    assert AD.values(T) == AD.values(U) and AD.values(T, gae2=True) == AD.values(U, gae2=True)
    a, b = AD.values(U, gae2=True), AD.values(U, gae2=True, words=True)
    assert max(abs(x - y) for i in a for x, y in zip(a[i], b[i])) < 0.06


def test_a_round_keeps_its_words_and_the_next_one_reads_them(tmp_path):
    T = tries(30, 4)
    d = tmp_path / "round_0003"
    d.mkdir()
    AD.keep(d / "turns.json", T)
    kept = json.loads((d / "turns.json").read_text())
    assert "words" not in kept[0] and (d / "words.npz").is_file()
    (a, back), = AD.past(tmp_path, 4, words=True)
    assert a == 1 and all(list(x) == list(y) for v, u in zip(T, back) for p, q in zip(v["words"][1:], u["words"][1:]) for x, y in ((p[1], q[1]),))
    assert all(list(TV.facts_of(v)) == list(TV.facts_of(u)) for v, u in zip(T, back))
    assert "words" not in AD.past(tmp_path, 4)[0][1][0]
    own = tries(12, 5, base=1000)                                                            # a small round: what it knows of starts it knows from the round before
    assert left(own, AD.values(own, [(1, back)], gae2=True, words=True)) < 0.5 * left(own, AD.values(own, AD.past(tmp_path, 4), gae2=True, words=True))


def test_a_round_whose_words_are_missing_or_broken_still_counts(tmp_path):
    T = tries(30, 6)
    d = tmp_path / "round_0001"
    d.mkdir()
    AD.keep(d / "turns.json", tries(30, 6, words=False))
    assert not (d / "words.npz").exists() and AD.past(tmp_path, 2, words=True)[0][1]
    (d / "words.npz").write_bytes(b"not a file of numpy")
    AD.values(T, AD.past(tmp_path, 2, words=True), gae2=True, words=True)
    AD.keep(d / "turns.json", T[:29])
    TV.keep(d / "words.npz", T)                                                               # of another number of calls: not used
    assert "words" not in AD.past(tmp_path, 2, words=True)[0][1][0]


def test_words_of_a_call():
    f, l = TV.words(msgs(BAD, "refused: 41 mm short", 2), 2, item="bottle")
    g, none = TV.words(msgs(BAD, turn=1), 1, item="bottle")
    assert f == g and l and none == [] and TV.words(msgs(BAD, "refused", 2), 2, facts=False)[0] == [] and TV.words([], 1) == ([], [])
    assert TV.grams("bottle_1 stands", item="bottle_1") == TV.grams("vial_7 stands", item="vial_7")
    assert TV.size("0.4") == TV.size("400") and TV.size("-3") != TV.size("3") and TV.size("0.0") == "0"
    assert TV.size("1" + "0" * 400) == TV.size("1" + "0" * 12) and TV.size("-1" + "0" * 400)[0] == "-" and TV.grams("it says 1" + "0" * 400)      # 12-23: was an OverflowError


def test_the_scorer_and_the_loop_know_it(tmp_path, monkeypatch):
    from rua.rl_lab import loop as LP
    assert LP.parser().parse_args(["--run", str(tmp_path), "--policy", "x", "--train-cards", "4", "--credit", "gae3"]).credit == "gae3"
    seen = {}
    monkeypatch.setattr(RL, "new_round", lambda run, k: [])
    monkeypatch.setattr(RL, "score", lambda *a, **k: seen.update(k))
    for c, n, w in (("gae", AD.ROUNDS, False), ("gae2", AD.ROUNDS2, False), ("gae3", AD.ROUNDS2, True)):
        monkeypatch.setattr(AD, "past", lambda run, k, n=0, words=False: seen.update(n=n, words=words) or [])
        RL.score_round(tmp_path, 1, credit=c)
        assert (seen["credit"], seen["n"], seen["words"]) == (c, n, w)
