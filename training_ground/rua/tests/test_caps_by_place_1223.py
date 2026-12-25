"""A row of the table may name the place of a cap verb: on the balance pan or in a hood no hand has a way to a cap it opens on the bench."""
import json

from rua.host2.labtask import doable as DO

TUBE = {"verb_class": "uncap", "item": "qtube50_1", "instrument": None, "target": None}
ROW = "uncap|qtube50_*|mt_xpr204e|l6_lab2_icp_calibration"


def test_the_row_holds_at_its_station_only():
    ask = lambda spec, task="l6_lab2_icp_calibration": DO.match(ROW, spec, task)
    assert ask({**TUBE, "station": "mt_xpr204e"})
    assert not ask({**TUBE, "station": "pads_bench"}) and not ask(TUBE)
    assert not ask({**TUBE, "station": "mt_xpr204e"}, "l6_lab3_calcination")
    assert not ask({**TUBE, "verb_class": "recap", "station": "mt_xpr204e"})


def test_other_verbs_do_not_answer_to_their_station():
    pick = {"verb_class": "pick", "item": "qtube50_1", "station": "mt_xpr204e", "from_place": "mt_xpr204e:pan"}
    assert not DO.match("place|qtube50_*|mt_xpr204e", {"verb_class": "place", "item": "qtube50_1", "target": "bench_pad:P1", "station": "mt_xpr204e"})
    assert DO.match("pick|qtube50_*|mt_xpr204e", pick)          # by the place it stands at, as before


def test_the_helper_does_it_once_the_row_says_so(tmp_path):
    f = tmp_path / "body.json"
    f.write_text(json.dumps({ROW: {"state": "impossible"}}))
    no = DO.impossible(str(f), "l6_lab2_icp_calibration")
    assert no({**TUBE, "station": "mt_xpr204e"}) == ROW and no({**TUBE, "station": "pads_bench"}) is None
