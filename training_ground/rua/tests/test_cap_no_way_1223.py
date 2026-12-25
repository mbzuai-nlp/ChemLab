"""HOST2_CAP_NO_WAY=1 (default 0): a training's recap whose cap lies where no hand can take it begins with the cap at a free place (assist.cap_no_way, cap_spot.no_way)."""
import inspect
import json
from types import SimpleNamespace as NS

import pytest
from rua.tests.test_cap_spot_1223 import gap, lab, world  # noqa: F401 - the bench of that file

from rua.host2.labtask import assist as A, cap_spot as CS, gate as G, host_side as H, run as R
from rua.skills import _facts as F, _levels as LV

ROW = {"verb_class": "recap", "item": "bottle"}
SILL = (0.65, 0.09, 0.872)


@pytest.fixture
def sill(lab, monkeypatch):  # noqa: F811
    """The policy laid the cap 30 mm lower than the bench's pads, where no height serves; elsewhere the pinch does."""
    monkeypatch.setenv(CS.SWITCH, "0")
    monkeypatch.setenv(CS.NO_WAY, "1")
    world(lab, monkeypatch, False)
    lab.poses["b1_cap"] = (SILL, (0, 0, 0, 1))
    s = NS(lean=1.0, on=False, held=None, ways=lambda p: [] if p[2] < 0.89 else [("palm down", [("pinch", 0.92, 0.93)])])
    monkeypatch.setattr(F, "item", lambda _s, _c: {"n": "b1", "cap": {"on": s.on, "axis": (0.0, 0.0, s.lean), "p": lab.poses["b1_cap"][0]}})
    monkeypatch.setattr(F, "closing", lambda _s: NS(meets=1))
    monkeypatch.setattr(F, "holder", lambda _s, _n: s.held)
    monkeypatch.setattr(LV, "_scene", lambda _s, d: d["cap"])
    monkeypatch.setattr(LV, "ways", lambda _C, k: (s.ways(k["p"]), []))
    return s


def test_a_cap_no_hand_can_take_is_laid_at_a_free_place(lab, sill):  # noqa: F811
    r = A.cap_no_way(lab.port, ROW, NS())
    assert r["no_way"] == "no height" and "still" not in r and "every side" in r["cap_at"]
    assert gap(lab.poses["b1_cap"][0]) >= 0.045 and lab.poses["b1_cap"][0][2] == pytest.approx(0.902)


def test_a_cap_on_its_side_against_the_sill_too(lab, sill):  # noqa: F811
    sill.lean, sill.ways = 0.1, lambda _p: [("palm down", [])]
    assert A.cap_no_way(lab.port, ROW, NS())["no_way"] == "it leans 84 deg"


@pytest.mark.parametrize("pose, got, moved", [("0", {"hand": "left"}, True), ("1", {"hand": "left"}, False), ("1", {"none": 30, "room": 0}, True), ("1", None, True), ("1", 1 / 3, True)])
def test_a_cap_on_its_side_stays_where_the_first_text_names_a_hand_for_it(lab, sill, monkeypatch, pose, got, moved):  # noqa: F811
    """with HOST2_HAND_POSE=1 the text names the hand's pose for it (_cap_over.lying); the exam begins so, so the training does too"""
    from rua.skills import _cap_over as CO
    monkeypatch.setenv("HOST2_HAND_POSE", pose)
    monkeypatch.setattr(CO, "lying", lambda _s, _d: got if not isinstance(got, float) else [][1])
    sill.lean, sill.ways = 0.1, lambda _p: [("palm down", [])]
    assert (A.cap_no_way(lab.port, ROW, NS()).get("no_way") == "it leans 84 deg") is moved


@pytest.mark.parametrize("up", ["0", "1"])
def test_a_cap_open_side_up_only_with_its_own_switch(lab, sill, monkeypatch, up):  # noqa: F811
    monkeypatch.setenv(CS.NO_WAY_UP, up)
    sill.lean, sill.ways = -1.0, lambda _p: [("palm down", [("pinch", 0.9, 0.9)])]
    r = A.cap_no_way(lab.port, ROW, NS())
    assert (r.get("no_way") == "open side up") is (up == "1") and (lab.poses["b1_cap"][0] == SILL) is (up == "0")


@pytest.mark.parametrize("why", ["a way", "held", "on", "off", "uncap"])
def test_else_it_stays_where_the_hand_laid_it(lab, sill, monkeypatch, why):  # noqa: F811
    if why == "a way":
        sill.ways = lambda _p: [("palm down", [("pinch", 0.9, 0.9)])]
    elif why == "held":
        sill.held = "left"
    elif why == "on":
        sill.on = True
    elif why == "off":
        monkeypatch.setenv(CS.NO_WAY, "0")
    assert A.cap_no_way(lab.port, dict(ROW, verb_class="uncap") if why == "uncap" else ROW, NS()) == {} and lab.poses["b1_cap"][0] == SILL


def test_no_free_place_then_beside_it_as_ever_and_the_row_says_what_came_of_it(lab, sill, monkeypatch):  # noqa: F811
    """lab 1's hood, 12-23 17:17: 0 of 221 places free among the pads; the helper's usual place has a way for the hand"""
    monkeypatch.setattr(A, "_beside", lambda *_a: [((0.65, 0.2, 0.90), "beside it, 94 mm")])
    lab.boxes += [(0.30, 0.95, 0.06, 1.2, 1.05, "/env_0/a"), (0.30, 0.95, -1.2, -0.06, 1.05, "/env_0/b"), (0.30, 0.58, -0.06, 0.06, 1.05, "/env_0/c")]
    r = A.cap_no_way(lab.port, ROW, NS())
    assert r["no_way"] == "no height" and "still" not in r and r["cap_room"]["none"]["looked"] > 100 and r["cap_at"] == "beside it, 94 mm" and lab.poses["b1_cap"][0][1] == 0.2
    lab.poses["b1_cap"], sill.ways = (SILL, (0, 0, 0, 1)), lambda _p: []
    assert A.cap_no_way(lab.port, ROW, NS())["still"] == "no height"


def test_what_goes_wrong_costs_no_verb(lab, sill, monkeypatch):  # noqa: F811
    monkeypatch.setattr(LV, "ways", lambda *_a: 1 / 0)
    assert "ZeroDivisionError" in A.cap_no_way(lab.port, ROW, NS())["error"] and lab.poses["b1_cap"][0] == SILL


def test_only_a_training_asks_and_the_verbs_row_says_it(tmp_path):
    g = G.Gate.__new__(G.Gate)
    g.file, g.p = tmp_path / "gate.json", {"round": 3}
    near = g.near("t")
    assert near.trains() is False                                                                           # an exam's folder
    (tmp_path / "near.json").write_text(json.dumps({"rounds": {}}))
    assert near.trains() is True and near({"verb_class": "recap", "k": 1, "instruction": "x"}) is None
    asked = []

    class C:
        def post(self, url, body):
            asked.append(body)
            return {"already": {"x": 1}}
    r = R.HostRunner.__new__(R.HostRunner)
    r.c, r.ep, r.near, r._opening, r._open_error = C(), "e", near, None, None
    r.run(dict(ROW, k=1, instruction="x"), None)
    (tmp_path / "near.json").unlink()
    r.run(dict(ROW, k=1, instruction="x"), None)
    assert asked[0]["trains"] is True and "near" not in asked[0] and "trains" not in asked[1]
    src = inspect.getsource(H)
    assert 'if req.get("trains") and not any(brought.get(w) for w in ("along_m", "crowded", "astray")):' in src and "sess) or brought" in src       # cap_along's answer is never empty for a recap
    assert src.index("AS.cap_no_way(") < src.index('near = self._near(row, req.get("near"), sess)')
    assert '"cap_along"' in inspect.getsource(G) and '"cap_along"' in inspect.getsource(R)
