"""what is given back to the first body because ITS hand has done it stays with the helper for a body that goes by its table ("_as"), until that body's own hand has done it (host2/labtask/doable.py, "_kept")."""
import json
import os

import pytest

from rua.host2.labtask import doable as DO

NO, YES = {"state": "impossible"}, {"state": "shown"}
cap = lambda item, k, at="pads_analysis", c="recap": {"verb_class": c, "item": item, "station": at, "k": k}      # noqa: E731


class Two:
    """a first body's table and a second one that goes by it, on disk"""
    def __init__(self, tmp, first, own):
        self.one, self.two, self.t = tmp / "one.json", tmp / "two.json", 0
        self.own = {"_as": "one", **own}
        self.put(first)

    def put(self, first, **own):
        self.t += 10
        self.own = DO.kept_on({**self.own, **own}, first)
        for f, d in ((self.one, first), (self.two, self.own)):
            f.write_text(json.dumps(d))
            os.utime(f, (self.t, self.t))                     # read again only when the time of a file changed

    def asked(self, spec, task="ester"):
        return [not DO.impossible(str(f), task)(spec) for f in (self.one, self.two)]


def test_given_back_by_the_first_hand_stays_with_the_helper_for_the_second(tmp_path):
    b = Two(tmp_path, {"recap|hs_vial_20ml|*": NO, "pick|ts_vial|turbiscan": NO, "pour|jar|*": YES}, {})
    vial, ts, jar = cap("hs_vial_20ml_1", 44), {"verb_class": "pick", "item": "ts_vial_1", "from_place": "turbiscan"}, {"verb_class": "pour", "item": "jar"}
    assert [b.asked(x) for x in (vial, ts, jar)] == [[False, False], [False, False], [True, True]]
    b.put({"pick|ts_vial|turbiscan": YES, "pour|jar|*": YES})      # one row taken out, one turned to shown: both ways of giving back
    assert [b.asked(x) for x in (vial, ts, jar)] == [[True, False], [True, False], [True, True]]
    b.put({"pour|jar|*": YES})                                     # and so in every later version
    assert [b.asked(x) for x in (vial, ts, jar)] == [[True, False], [True, False], [True, True]]


def test_its_own_hand_brings_back_what_it_has_shown_and_no_more(tmp_path):
    b = Two(tmp_path, {"recap|hs_vial_20ml|*": NO, "uncap|vial_2ml|*": NO}, {"uncap|vial_2ml|*": YES, "recap|hs_vial_20ml|*": {"state": "not_shown"}})
    b.put({}, **{"recap|hs_vial_20ml_1|pads_analysis#44|ester": YES})
    assert [b.asked(cap("hs_vial_20ml_1", k)) for k in (44, 56)] == [[True, True], [True, False]]
    assert b.asked(cap("vial_2ml_3", 7, c="uncap")) == [True, True]


def test_a_bottle_opened_on_the_bench_is_no_proof_for_the_bottle_on_the_balances_pan(tmp_path):
    b = Two(tmp_path, {"recap|jar_1|balance|ester": NO, "uncap|jar_1|*|parr": NO}, {"recap|jar|*": YES, "uncap|jar|*": YES})
    pan, bench, parr = cap("jar_1", 73, "balance"), cap("jar_1", 90, "bench"), cap("jar_1", 9, "bench", "uncap")
    b.put({})
    assert [b.asked(x) for x in (pan, bench, parr)] == [[True, False], [True, True], [True, True]] and b.asked(parr, "parr") == [True, False]
    b.put({}, **{"recap|jar_1|balance": YES})                      # the row it goes back by names the place; the key asked for the task as well
    assert b.asked(pan) == [True, False]
    b.put({}, **{"recap|jar_1|balance|ester": YES})
    assert b.asked(pan) == [True, True]


def test_a_key_with_a_steps_number_holds_for_the_step_while_it_stands_and_for_the_place_afterwards(tmp_path):
    key = "recap|vial_2ml_1|pads_analysis#117|ester"
    b = Two(tmp_path, {key: NO}, {})
    assert [b.asked(cap("vial_2ml_1", k)) for k in (117, 80)] == [[False, False], [True, True]]
    assert DO.opens("recap|vial_2ml|*", key)                       # its own hand has shown the thing: the number only says that the first hand has not done this one
    b.put({})                                                      # given back, or the list was numbered anew (then 117 is another step): this thing at this place, whatever the number
    assert [b.asked(cap("vial_2ml_1", k)) for k in (117, 119)] == [[True, False]] * 2
    assert b.asked(cap("vial_2ml_1", 5, at="pads_fume_hood")) == b.asked(cap("vial_2ml_2", 117)) == [True, True]


def test_nothing_goes_out_and_doing_it_twice_changes_nothing():
    own = DO.kept_on({"_as": "one", "_kept": ["a|b|c"], "pick|x|*": YES}, {"d|e|*": NO, "f|g|*": YES, "_note": "x"}, before=[{"h|i|*": NO, "j|k|*": YES}])
    assert own == {"_as": "one", "pick|x|*": YES, "_kept": ["a|b|c", "h|i|*", "d|e|*"]} and DO.kept_on(own, {"d|e|*": NO}) == own


def test_a_body_that_goes_by_nobody_reads_no_such_list(tmp_path):
    (tmp_path / "one.json").write_text(json.dumps({"pour|jar|*": NO, "_kept": ["pick|jar|*"]}))
    f = DO.impossible(str(tmp_path / "one.json"))
    assert f({"verb_class": "pour", "item": "jar"}) and not f({"verb_class": "pick", "item": "jar"})


SECOND = [f.stem for f in sorted(DO.FOLDER.glob("*.json")) if DO.LIKE in json.loads(f.read_text())]


@pytest.mark.parametrize("body", SECOND)
def test_the_tables_of_this_tree_every_row_the_first_body_is_not_asked_for_is_remembered(body):
    own = json.loads((DO.FOLDER / f"{body}.json").read_text())
    new = [k for k in DO.barred(json.loads((DO.FOLDER / f"{own[DO.LIKE]}.json").read_text())) if k not in (own.get(DO.KEPT) or [])]
    assert not new, f"the first body's table has changed: python -m rua.host2.labtask.doable {body}"


@pytest.mark.parametrize("task,spec", [("l6_lab1_gc_monitored_ester", cap("hs_vial_20ml_1", 44, "radleys_mya4")), ("l6_lab1_acetanilide_campaign", cap("hs_vial_20ml_3", 380, "pads_bench")),
                                       ("l6_lab4_plga_np_size", {"verb_class": "pick", "item": "ts_vial_1", "from_place": "microtrac_turbiscanlab:cell", "k": 309}),
                                       ("l6_lab1_gc_monitored_ester", cap("vial_2ml_1", 117)), ("l6_lab1_gc_monitored_ester", cap("bottle_100ml_1", 73, "mt_xpr204e")), ("l6_lab4_sensitiser_qc_photoox", cap("nmr_tube_1", 282, "pads_fume_hood"))])
def test_what_h5_gives_back_by_the_g1ds_hand_is_not_asked_of_the_h2_plus(task, spec):
    """no hand of the H2 Plus has done these.  Its hand did one: put the shown row with its evidence into its table and take the step out here."""
    assert DO.impossible("unitree_h2plus", task)(spec)
    assert not DO.impossible("unitree_h2plus", task)(cap("vial_2ml_1", 113, c="uncap")), "its own hand has opened the 2 mL vials (12-23, 5 of 5)"
