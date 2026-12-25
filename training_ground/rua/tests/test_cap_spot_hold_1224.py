"""HOST2_CAP_SPOT_HOLD: 0 = the free spots as before; 1 = those where a hand takes the lying cap up again; none of them does: as before."""
import sys
import types

import numpy as np

from rua.host2.labtask import cap_spot
from rua.skills import _cap_room as CR
from rua.skills import _cap_spots as CS
from rua.skills import _facts as F
from rua.skills import _levels as LV

NS = types.SimpleNamespace


def places(n):
    it = iter([((0.1 * i, 0.0, 0.9), f"{i}") for i in range(1, n + 1)])
    return lambda: next(it, None)


def test_the_places_with_a_hold_are_named_in_their_order():
    assert [w for _p, w in CS.with_hold(places(8), lambda at: at[1] in "2457")] == ["2", "4", "5"]
    assert [w for _p, w in CS.with_hold(places(3), lambda at: at[1] == "3")] == ["3"]


def test_with_all_of_them_good_nothing_changes():
    assert [w for _p, w in CS.with_hold(places(8), lambda at: True)] == ["1", "2", "3"]


def test_none_with_a_hold_is_as_before_and_the_looking_ends():
    asked = []
    assert [w for _p, w in CS.with_hold(places(50), lambda at: asked.append(at[1]))] == ["1", "2", "3"]
    assert len(asked) == CS.LOOK
    assert CS.with_hold(places(0), lambda at: True) == []


def room(monkeypatch, found):
    """A finder that names places every 0.1 m; found: the x (m) at which some turn has room."""
    lab = types.ModuleType("matterix_tasks.chemlab_embodied")                       # the lab's build is not loaded for this: elsewhere it starts the simulator kit
    lab.crosswalk = types.ModuleType("matterix_tasks.chemlab_embodied.crosswalk")
    for name, mod in (("matterix_tasks", types.ModuleType("matterix_tasks")), ("matterix_tasks.chemlab_embodied", lab), ("matterix_tasks.chemlab_embodied.crosswalk", lab.crosswalk)):
        monkeypatch.setitem(sys.modules, name, mod)
    seen, C = [], NS(meets=lambda *a: None)
    monkeypatch.setattr(cap_spot, "find", lambda port, n, item, taken=(): (((0.1 * (len(taken) + 1), 0.0, 0.902), "room for the hand on every side"), None) if len(taken) < 6 else (None, {}))
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(v) for v in p])
    monkeypatch.setattr(LV, "_scene", lambda sess, d: seen.append(d) or {"wide": 0.058})
    monkeypatch.setattr(LV, "ways", lambda C_, k: ([("words", [("pinch", 0.92, 0.94)])], []))
    monkeypatch.setattr(CR, "ways", lambda sess, h, k, rows, p, cap, there=True, one=False: {(0, 15, 0): ["pinch"]} if h == "left" and any(abs(p[0] - x) < 1e-6 for x in found) else {})
    monkeypatch.setattr(CS, "beside", lambda *a: "")
    cap = dict(p=np.zeros(3), c=np.zeros(3), lo=np.array([0.0, 0.0, 1.0]), hi=np.array([0.0, 0.0, 1.027]), axis=np.array([0.0, 0.0, 1.0]), r=0.029, on=True)
    sess = NS(step={"item": "b"}, reward_mem={"cap_levels": "the cap as it is"})
    port = NS(_inner=lambda: NS(scene=NS(assets={})))
    return sess, dict(n="b", held=None, cap=cap), port, seen


def xs(line):
    import re
    return [float(v) for v in re.findall(r"\[(\d\.\d+), 0\.000, 0\.902\]", line)]


def test_the_line_names_the_places_a_hand_takes_the_cap_up_from(monkeypatch):
    sess, d, port, seen = room(monkeypatch, (0.2, 0.5))
    monkeypatch.setenv(CS.ENV, "1")
    monkeypatch.delenv(CS.HOLD, raising=False)
    assert xs(CS.line(sess, d, port)) == [0.1, 0.2, 0.3] and not seen
    monkeypatch.setenv(CS.HOLD, "1")
    assert xs(CS.line(sess, d, port)) == [0.2, 0.5]
    lying = seen[0]["cap"]
    assert not lying["on"] and np.allclose(lying["lo"], [0.1, 0.0, 0.900]) and np.allclose(lying["hi"], [0.1, 0.0, 0.927])      # as it would lie there: on its rim, on the surface
    assert d["cap"]["on"] and sess.reward_mem == {"cap_levels": "the cap as it is"}                                            # the cap as it is stays what the step remembers


def test_a_body_that_cannot_be_asked_leaves_the_line_as_it_was(monkeypatch):
    sess, d, port, _ = room(monkeypatch, ())
    monkeypatch.setenv(CS.ENV, "1")
    monkeypatch.setenv(CS.HOLD, "1")
    assert xs(CS.line(sess, d, port)) == [0.1, 0.2, 0.3]                       # no place has a hold
    monkeypatch.setattr(LV, "_scene", lambda sess, d: 1 / 0)
    assert xs(CS.line(sess, d, port)) == [0.1, 0.2, 0.3]


def test_with_the_question_of_the_closing_on_too(monkeypatch):
    """_cap_room.ways itself, both switches at 1: the closing is looked at where the cap IS (on its bottle), 'not on': no turn may be dropped for that at a spot."""
    asked = []
    C = NS(WAYS=(("pitch 15", 15, 0),), of_hand=lambda pt, h: pt, low_table=lambda: {"pinch": {"opens_mm": 126.0}})
    see = NS(hand=lambda X, R: [True] * len(X), whole=lambda x, r: True)
    ad = NS(stand_look=lambda *a: see, stands_so=lambda *a: {"room": True}, shut_way=lambda *a: asked.append(a) or {"on": False, "digit": None, "mm": 0, "thing": None})
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "shape_points", lambda sess: {"pinch": np.zeros(3)})
    monkeypatch.setenv(CR.ENV, "1")
    monkeypatch.setenv(CR.ENDS, "1")
    rows = [(LV._words_of("pitch 15"), [("pinch", 0.92, 0.94)])]
    sess = NS(ad=ad, bs=None)
    assert CR.ways(sess, "left", {"wide": 0.058}, rows, [0.5, 0.0, 0.914], "b_cap") == {} and asked              # a cap that lies there and is missed
    asked.clear()
    assert CR.ways(sess, "left", {"wide": 0.058}, rows, [0.5, 0.0, 0.914], "b_cap", there=False) and not asked      # a spot: the room alone
    many, one = [CR.ways(sess, "left", {"wide": 0.058}, rows, [0.5, 0.0, 0.914], "b_cap", there=False, one=o) for o in (False, True)]
    assert len(one) == 1 < len(many) and next(iter(one)) in many      # one=True: the first turn found, the same question
