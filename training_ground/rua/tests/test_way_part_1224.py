"""HOST2_WAY_PART: with a thing in the way is said what of the robot meets it; without the switch not a letter is another."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
from rua.host2 import step_session as SS  # noqa: E402
from rua.tests import test_around_1222 as T  # noqa: E402


def _raised(F):
    """A move of the left hand whose joint path raises the column: the head comes under the sash, nothing of the hand near it."""
    q = T.with_hand_at(F, "left", T.A)
    torso, J = list(F.b["torso"]), F.b["arms"]["left"]
    q2 = dict(q, **{n: 0.09 for n in S.COLUMN_JOINTS})
    x, g, R = T.solve(F, q2, "left", T.B, J, None)
    return F.way(torso + J, q, T.swing(np.array([q[n] for n in torso + J]), np.concatenate([[q2[n] for n in torso], x])), [("left", g, R)], T.ROOT, limit_s=4.0)


def test_the_part_that_meets_it(monkeypatch):
    F = T.finder([T.box("/r/sash", -1, (0.12, 0.0, 1.43), (0.12, 1.6, 0.10))])
    monkeypatch.delenv("HOST2_WAY_PART", raising=False)
    assert "way_parts" not in _raised(F).info
    monkeypatch.setenv("HOST2_WAY_PART", "1")
    i = _raised(F).info
    assert len(i["way_parts"]) == len(i["in_the_way"]) and i["way_parts"][i["in_the_way"].index("sash")].split("_")[0] in ("head", "torso"), i
    F = T.finder([T.BENCH, T.WALL])
    w, *_ = T.go(F, T.with_hand_at(F, "left", T.A), "left", T.B)
    assert w.info["in_the_way"][0] == "wall" and w.info["way_parts"][0].startswith("left_"), w.info


def _stop(**k):
    return dict({"control": "move", "status": "stopped", "reason": "in_the_way", "goal_inside": None, "one_word": {}}, **k)


def test_the_words():
    o = _stop(in_the_way=["esco_efa5uduvw"])
    assert SS._way(o) == "; in its way: esco_efa5uduvw; no way around was found: it stopped clear of it"
    assert SS._way(dict(o, way_parts=["right_hand_middle_1_link"])) == "; in its way: esco_efa5uduvw (the end of the right middle finger would meet it); no way around was found: it stopped clear of it"
    two = _stop(in_the_way=["bottle_100ml_1", "esco_efa5uduvw"], way_parts=["held tool_pipette10_fume_hood", "right_wrist_yaw_link"])
    assert "in its way: bottle_100ml_1 (the held tool_pipette10_fume_hood would meet it), esco_efa5uduvw (the right wrist would meet it); no way" in SS._way(two)
    room = _stop(in_the_way=["Colliders/W1_1", "Colliders/W2_1"], way_parts=["torso_link", "left_elbow_link"])
    assert SS._way(room).count("the bench or another fixed part of the room") == 1 and "the torso would meet it" in SS._way(room)


def test_the_outcome_carries_it():
    w = AR.Way({"in_the_way": ["cage"], "goal_inside": None, "way": "part of it", "way_parts": ["left_elbow_link"]}, np.zeros((2, 7)), np.zeros(2), [("left", 0, 0)])
    o = AW.tell({"control": "move", "status": "reached", "message": ""}, w)
    assert o["way_parts"] == ["left_elbow_link"] and o["message"] == "in the way: cage; no way around was found; it stopped clear of it"


def test_doubles_take_their_part_along():
    """H2 Plus names its own links by part: two of them under one name leave one thing, and the parts behind it stay with their things."""
    assert AR.once(["the left hand", "the left hand", "hood"], ["right index", "right thumb", "right palm"]) == (["the left hand", "hood"], ["right index", "right palm"])
    assert AR.once(["a", "b"], []) == (["a", "b"], [])
