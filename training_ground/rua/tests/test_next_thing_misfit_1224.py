"""(level form: an earlier check): --next-thing lets a place say something of its pick only where the hold is known not to fit there: the place's own first text said so, and another hold was read to fit at the same place.  Then a done place pays and a lost one
costs, as before; else neither."""
import json

from rua.rl_lab import reward as RL
from rua.tests.test_next_thing_1224 import HIST, verb
from rua.tests.test_reward6_1223 import FITS, NOWHERE


def pay(ok, misfits):
    vs = [verb("pick", 1), verb("place", 2, ok=ok)]
    out, n = RL.thing_shares(vs, 0.5, HIST, misfits)
    return round(out.get(id(vs[0]), 0.0), 2), n


def where():
    v = verb("place", 2)
    return {(v.get("driver"), v["ep"], 2)}


def test_a_place_begun_with_a_hold_that_fits_pays_and_costs_nothing():
    assert pay(True, set())[0] == 0.0
    got, n = pay(False, set())
    assert got == 0.0 and n == {"pick": 1, "pick, no word against its hold": 1}


def test_a_place_lost_with_a_hold_that_does_not_fit_is_charged_in_full():
    assert pay(False, where())[0] == pay(False, None)[0] < -0.2


def test_a_place_done_all_the_same_with_a_hold_that_does_not_fit_pays_in_full():
    assert pay(True, where())[0] == pay(True, None)[0] > 0.2


def test_a_lost_recap_is_charged_as_before():
    vs = lambda: [verb("uncap", 1), verb("recap", 4, ok=False)]
    a, b = vs(), vs()
    assert RL.thing_shares(a, 0.5, HIST, set())[0].get(id(a[0])) == RL.thing_shares(b, 0.5, HIST)[0].get(id(b[0]))


def scored(tmp_path, text, at=(), rounds=(), **kw):
    """A done pick (k 1) and its lost place (k 2) through score_round, the place's first text as given: the counts, the list of places where a hold was read to fit."""
    vs = [dict(verb("pick", 1), driver="d"), dict(verb("place", 2, ok=False), driver="d")]
    run, f = tmp_path / "run", tmp_path / "samples.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": text}], "reply": "x", "meta": {"ep": vs[1]["ep"], "k": 2, "turn": 1, "verb_class": "place", "item": "vial", "key": vs[1]["key"], "step_task": "lab/v3/place"}}) + "\n")
    for j, st in rounds:
        (run / f"round_{j:04d}").mkdir(parents=True, exist_ok=True)
        (run / f"round_{j:04d}" / "stats.json").write_text(json.dumps(st))
    old = RL.new_round
    RL.new_round = lambda *_a: [("d", vs, [], f)]
    try:
        return RL.score_round(run, 3, **kw)
    finally:
        RL.new_round = old


def test_the_whole_way_from_the_text_to_the_pay(tmp_path):
    here = "lab|" + verb("place", 2)["key"]
    before = [(1, {"grip_fits_at": [here]}), (2, {"S": 0.1})]
    spared, charged = {"pick": 1, "pick, no word against its hold": 1}, {"pick": 1, "pick, next lost": 1}
    st = scored(tmp_path, NOWHERE, rounds=before, next_thing=1.0)
    assert st["next_thing"] == charged and st["grip_fits_at"] == [here] and "blocked_grips" not in st      # it does not fit, another one did in an earlier round
    assert scored(tmp_path, FITS, rounds=before, next_thing=1.0)["next_thing"] == spared               # the hold fits: something else lost it
    assert scored(tmp_path, "other words", rounds=before, next_thing=1.0)["next_thing"] == spared      # nothing is said of the hold
    off = scored(tmp_path, NOWHERE, rounds=before)
    assert "next_thing" not in off and "grip_fits_at" not in off                                          # not asked for: nothing is read


def test_a_place_where_no_hold_was_ever_read_to_fit_is_the_rooms_fault(tmp_path):
    assert scored(tmp_path, NOWHERE, next_thing=1.0)["next_thing"] == {"pick": 1, "pick, no word against its hold": 1}
