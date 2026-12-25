"""HOST2_PUSH_ROOM (rua/skills/door/push_room.py): a part's sides are named by the room a hand has there, not by the wall of its own bore."""
import math
import re

import numpy as np

from rua.skills import _facts as AF
from rua.skills.door import far as FAR
from rua.skills.door import push_room as PR
from rua.skills.door.swing import Part
from rua.tests.test_doors5_1223 import room


def _cup():
    """The Parr's vessel in its heater, about: a bore of 25 mm in a wall, and a ring round it whose top lies 20 mm lower."""
    rot = lambda q: np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1.0]])      # noqa: E731
    ring = lambda r, z, h: [((0.55 + r * math.cos(q), r * math.sin(q), z), rot(q), h) for q in np.linspace(0, 2 * math.pi, 33)[:-1]]      # noqa: E731
    return Part("prismatic", (0.55, 0.0, 1.16), (-0.8, 0, -0.6), ring(0.0155, 1.18, (0.003, 0.0016, 0.04)) + ring(0.042, 1.16, (0.019, 0.0045, 0.04)), opens=1.0, friction=0.1)


def _said(monkeypatch, s, v, goal, sw):
    monkeypatch.setattr(AF, "way", lambda _s, n: [round(float(x), 1) + 0.0 for x in n])
    monkeypatch.setenv("HOST2_PUSH_ROOM", sw)
    return FAR.push_lines(s, _cup(), v, goal)


def test_not_the_bore_but_the_free_edge_of_the_top(monkeypatch):
    _P, s = room(monkeypatch)
    old = _said(monkeypatch, s, 0.0, 0.2, "0")
    assert "of room in front of it" in old[0] and "[0.0, 0.0, 1.0]" not in old[0]                     # as it was: into the hole
    asked = []
    monkeypatch.setattr(PR, "ahead", lambda _s, f: asked.append(tuple(np.round(f["c"], 3))) or (0.02 if len(asked) < 3 else math.inf))
    new = _said(monkeypatch, s, 0.0, 0.2, "1")[0]
    first = new.split("; ")[0]
    assert "looks along [0.0, 0.0, 1.0] (made of " in first and "pushed along [0.0, 0.0, -1.0], under which it moves along [-0.8, 0.0, -0.6]" in first, new
    assert "of room in front of it" not in first and len(asked) >= 3                                  # two nearer pieces have something over them: the third is the place
    place = [float(x) for x in re.search(r"nearest to the robot at \[([-\d., ]+)\]", first).group(1).split(", ")]
    assert asked[2][0] < 0.55 and np.allclose(place, asked[2], atol=1e-3)


def test_the_rooms_own_measure_is_used_where_the_scene_cannot_be_asked(monkeypatch):
    _P, s = room(monkeypatch)
    assert PR.ahead(s, {"c": np.zeros(3), "n": np.array([0, 0, 1.0])}) is None                        # offline: no scene
    assert "looks along [0.0, 0.0, 1.0]" in _said(monkeypatch, s, 0.0, 0.2, "1")[0].split("; ")[0]


def test_the_hand_that_has_room_there_is_said(monkeypatch):
    """By hand 12-23 22:44: closed to tip from 20 mm before the edge 0 to 200 mm in one push; the open hand (its fingers 93 mm ahead) met the rim in 4 of 4 of the policy's own pushes."""
    _P, s = room(monkeypatch)
    monkeypatch.setattr(AF, "shape_points", lambda _s: {k: [0.0, 0.0, 0.0] for k in ("pinch", "power", "open", "tip")})
    asked = []

    def stands_so(bs, h, xyz, R, shape="open", open_m=None):
        asked.append((h, shape, open_m, [round(float(x), 3) for x in xyz]))
        return {"room": shape == "tip" and len(asked) == 3, "part": "palm"}
    monkeypatch.setattr(s.ad, "stands_so", stands_so, raising=False)
    line = _said(monkeypatch, s, 0.0, 0.2, "1")[0]
    m = re.search(r"A hand has room with its fingertips over the first place: the (left|right) hand closed to tip, fingers forward, palm down, its grip point at \[([-\d., ]+)\]; an open hand has no room there", line)
    place = [float(x) for x in re.search(r"nearest to the robot at \[([-\d., e]+)\]", line).group(1).split(", ")]
    assert m and np.allclose([float(x) for x in m.group(2).split(", ")], [place[0] - 0.02, place[1], place[2] + PR.OVER_M], atol=2e-3), line
    assert [a[1:3] for a in asked[:4]] == [("tip", PR.CLOSED_M)] * 3 + [("open", None)]
    n = len(asked)
    assert _said(monkeypatch, s, 0.0, 0.2, "1")[0] == line and len(asked) == n                        # nothing moved: nobody is asked again
    s.reward_mem.clear()
    monkeypatch.setattr(s.ad, "stands_so", lambda *a, **k: asked.append(1) or {"room": False, "part": "palm"}, raising=False)
    del asked[:]
    assert "A hand has room" not in _said(monkeypatch, s, 0.0, 0.2, "1")[0] and 0 < len(asked) <= 2 * PR.LOOKS      # none: nothing is said, and the looking ends
    s.reward_mem.clear()
    del asked[:]
    assert "A hand has room" not in _said(monkeypatch, s, 0.0, 0.2, "0")[0] and not asked                          # switch off: nobody is asked
    assert PR.word([0, 0, -1.0]) == "down" and PR.word([0.7, 0.0, 0.7]) == "[0.7, 0.0, 0.7]"


def test_where_no_side_is_a_bore_nothing_changes(monkeypatch):
    _P, s = room(monkeypatch)
    assert _said(monkeypatch, s, 0.2, 0.0, "1") != [] and PR.order([], np.zeros(3)) == []
    leaf, bar = ((0.626, 0.0, 1.282), np.eye(3), (0.018, 0.197, 0.147)), ((0.579, 0.0, 1.395), np.eye(3), (0.016, 0.146, 0.016))
    door = Part("revolute", (0.608, 0.0, 1.135), (0, -1.0, 0), [leaf, bar], opens=1.0, friction=0.98)
    said = []
    for sw in ("0", "1"):
        monkeypatch.setenv("HOST2_PUSH_ROOM", sw)
        said.append(FAR.push_lines(s, door, 0.0, math.radians(90.0)))
    assert said[0] == said[1] and said[0]


def test_the_target_line_calls_the_middle_a_middle(monkeypatch):
    from rua.skills import _now as NW
    from rua.skills.door import facts as DF

    monkeypatch.setattr(NW, "_t_hands", lambda d, what: f"; {what} is there")
    d = {"goes": [-0.8, 0.0, -0.6], "value": 0.0, "asked": 0.2, "tol": 0.006, "slides": True}
    for sw, w in (("0", "its grip"), ("1", "its middle")):
        monkeypatch.setenv("HOST2_PUSH_ROOM", sw)
        assert f"; {w} is there" in DF.now_text(dict(d)) and "; its edge is there" in DF.now_text(dict(d, what="its edge"))
