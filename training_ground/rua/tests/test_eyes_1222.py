"""12-22: what the model is told and shown - the honest turn count, the short system text of every kind of step, facts in the action
frame only, forgiving call forms, short feedback, locate() / seen(), painted keys, a camera's measurement of a named thing."""
import json
import math
import os
import re

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # the ray program runs on the CPU here: no card is touched

import numpy as np
import pytest

from rua.bodies._twohand import contract as TC
from rua.host2 import manual as MAN
from rua.host2 import step_session as SS

G1D = "unitree_g1d_dex3"
CLASSES = ("door", "pick", "place", "uncap", "recap", "pipette", "press", "pour", "valve")


class Model:
    provider, model = "local", "test"

    def __init__(self, replies=(), **kw):
        self.replies, self.seen = list(replies), []
        self.__dict__.update(kw)

    def generate(self, contents, system=None, purpose=None):
        self.seen.append({"contents": contents, "system": system})
        return type("R", (), {"text": self.replies[min(len(self.seen), len(self.replies)) - 1]})()


class Link:
    """A host that answers every action with a canned outcome."""

    def __init__(self, cls="pick", man=None, out=None):
        self.cls, self.man, self.out, self.acts = cls, man, out or {}, []

    def info(self):
        return {"controls": list(TC.CONTROLS)}

    def manual(self, cls):
        return self.man if self.man is not None else MAN.serve(G1D, cls, "short")

    def state(self):
        return {"hands": {"left": {"xyz": [0.2, 0.2, 0.7], "quat_xyzw": [0, 0, 0, 1], "opening_m": 0.05, "holding": None},
                          "right": {"xyz": [0.2, -0.2, 0.7], "quat_xyzw": [0, 0, 0, 1], "opening_m": 0.05, "holding": None}},
                "base": {"station": "bench", "u_m": 0.0, "v_m": 0.06, "yaw_deg": 0.0, "pose_world": {"xyz": [9, 9, 0]}}, "remaining_steps": 60}

    def act(self, action):
        self.acts.append(action)
        o = {"control": action["control"], "status": "reached", "hands": self.state()["hands"], **self.out}
        return {"outcome": o, "state": self.state()}

    def observe(self):
        return {"state": self.state()}


def session(cls="pick", replies=("```python\ndone()\n```",), link=None, eyes=None, turns=None, facts="- a fact", **model):
    link = link or Link(cls)
    m = Model(replies, **model)
    s = SS.StepSession(link, {"verb_class": cls, "instruction": f"Do the {cls}.", "facts": facts, "state": link.state()}, m, eyes=eyes,
                       **({"turns": turns} if turns else {}))
    return s, m, link


def test_the_model_is_told_the_turns_it_really_gets():
    assert SS.TURNS == 12
    for own, asked, want in ((None, None, 12), (6, None, 6), (20, None, 20), (6, 12, 6), (12, 3, 3), (None, 4, 4), (6, 20, 6), (None, 20, 20)):
        m = type("M", (), {"verb_calls": own})() if own else object()
        assert SS.turn_budget(asked, m) == want, (own, asked, want)
    s, m, _ = session(replies=("```python\nstate()\n```",), verb_calls=5)
    s.run()
    assert len(m.seen) == 5 and "You have 5 turns" in m.seen[0]["system"]
    last = "\n".join(p for p in m.seen[0]["contents"] if isinstance(p, str))
    assert "YOUR TURN 1 of 5" in last


@pytest.mark.parametrize("cls", CLASSES)
def test_system_text_is_short_complete_and_names_only_what_exists(cls):
    s, _m, _ = session(cls)
    t = s.system()
    assert len(t) < 15000, (cls, len(t))
    assert "scene_graph" not in t and not re.search(r"\{[a-z_0-9.:]+\}", t), re.findall(r"\{[a-z_0-9.:]+\}", t)
    for c in TC.CONTROLS:
        assert f"- {c}(" in t, c
    for name in re.findall(r"^- (\w+)\(", t, re.M):
        assert name in s.box.table, name
    assert "Success" in t and "action frame" in t.lower()


def test_full_manual_stays_available(monkeypatch):
    f, sh = MAN.serve(G1D, "pick", "full"), MAN.serve(G1D, "pick", "short")
    assert f["form"] == "full" and "controls" not in f and len(f["text"]) > 3 * len(sh["text"])
    posted = []
    link = SS.HostLink(type("C", (), {"post": lambda self, p, b: posted.append((p, b)) or {"text": "T"}})(), "E")
    assert link.manual("pick") == "T" and posted[0][1]["form"] == "short"
    monkeypatch.setenv("RUA_MANUAL", "full")
    link.manual("pick")
    assert posted[1][1]["form"] == "full"


def test_facts_speak_of_the_action_frame_only():
    t = MAN.agent_facts("- vial: origin now world [1.0, 2.0, 3.0], action frame [0.1, 0.2, 0.3]; tilt 0.0 deg.\n- The place (scene_graph(['place:x']) gives the same point, "
                        "measured again). Rest.\n- scene_graph(['x']) gives the part.\n- free: +x 92 mm (Prop_pad_hood_pad_P3/target_plat), door flam_cabinet/door_left, "
                        "gas_cabinet/base_link, ValveHead_valvehead_cyl_ch4_1/handwheel")
    assert "[0.1, 0.2, 0.3]" in t and "[1.0" not in t and "world" not in t and "scene_graph" not in t
    assert "hood_pad:P3" in t and "door_left of flam_cabinet" in t and "base_link" not in t and "the handwheel of cyl_ch4_1" in t


def test_angles_shown_are_the_angles_move_takes():
    def R(y, p, r):
        y, p, r = map(math.radians, (y, p, r))
        cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
        return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    rng = np.random.default_rng(0)
    for a in [(0, 0, 0), (30, 0, 90), (0, 90, 0), (45, -90, 0), (170, 20, -90)] + [tuple(rng.uniform((-180, -85, -180), (180, 85, 180))) for _ in range(200)]:
        M = R(*a)
        w = math.sqrt(max(0.0, 1 + np.trace(M))) / 2
        if w < 0.05:
            continue
        q = [(M[2, 1] - M[1, 2]) / (4 * w), (M[0, 2] - M[2, 0]) / (4 * w), (M[1, 0] - M[0, 1]) / (4 * w), w]
        e = np.trace(M.T @ R(*SS.ypr_deg(q)))
        assert math.degrees(math.acos(max(-1, min(1, (e - 1) / 2)))) < 3.0, a


def test_a_pose_written_as_a_dict_is_the_same_call():
    s, _m, link = session(replies=("```python\nmove(left, {'xyz': [0.4, 0.1, 1.0], 'yaw_deg': 0, 'pitch_deg': 0, 'roll_deg': 0}, speed_m_s=0.2)\n"
                                   "move_both({'xyz': [0.4, 0.1, 1.0]}, {'xyz': [0.4, -0.1, 1.0]})\ndone()\n```",))
    s.run()
    a, b = link.acts[0], link.acts[1]
    assert a == {"control": "move", "hand": "left", "xyz": [0.4, 0.1, 1.0], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "speed_m_s": 0.2}
    assert b["left"] == {"xyz": [0.4, 0.1, 1.0]} and b["right"] == {"xyz": [0.4, -0.1, 1.0]}


def test_feedback_says_what_stopped_a_motion_and_where():
    a = {"control": "move", "hand": "left", "xyz": [0.8, 0.3, 1.0]}
    hands = {"left": {"xyz": [0.29, 0.24, 0.79]}}
    t = SS.say(a, {"status": "stopped", "reason": "contact", "contact_on": "hand_index_1", "contact_by": "left", "contact_with": "Colliders/cav_drawn_W1",
                   "contact_at": [0.35, 0.258, 0.74], "contact_force_n": 19.5, "pos_err_mm": 561.7, "hands": hands})
    assert "left arm's hand index 1 met the bench or another fixed part of the room at [0.350, 0.258, 0.740] (seen from the hand: 60 mm ahead, 18 mm left, 50 mm lower) with 20 N" in t
    assert "the left hand is at [0.290, 0.240, 0.790], 555 mm from the goal" in t                   # by the hand's place now, not by the body's count
    t = SS.say(a, {"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 169.2, "ik_best_deg": 3.0, "ik_best_xyz": [0.7, 0.3, 0.9], "message": "x" * 900})
    assert "nothing moved" in t and "[0.700, 0.300, 0.900], 169 mm / 3 deg away" in t and len(t) < 320
    t = SS.say({"control": "move_both", "left": {"xyz": [1, 0, 1]}, "right": {"xyz": [1, 0, 1]}},
               {"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 5, "ik_best_xyz": {"left": [0.7, 0.3, 0.9], "right": [0.7, -0.3, 0.9]}})
    assert "left [0.700, 0.300, 0.900], right [0.700, -0.300, 0.900]" in t
    o = SS.Outcome({"control": "move", "status": "stopped", "reason": "contact", "contact_with": "L6Room_l6_room/x", "message": "m" * 2000, "hands": hands, "steps": 5})
    assert len(repr(o)) < 260 and o["message"] == "m" * 2000 and "bench" in repr(o)


class Eyes:
    calls = 0

    def frames(self, link):
        return [("head camera", b"\xff\xd8x")]

    def locate(self, link, names):
        self.calls += 1
        return [{"name": n, "seen": n == "vial_1", "xyz": [0.5, 0.2, 0.7], "size_m": [0.02, 0.02, 0.05], "by": {"head": 0.8}} for n in names]

    def seen(self, link):
        return {"things": [{"name": "vial_1", "xyz": [0.5, 0.2, 0.7], "by": ["head"]}], "more": 0}


def test_locate_and_seen_exist_only_with_pictures():
    s, _m, _ = session()
    assert "locate" not in s.box.table and "locate(" not in s.system() and "seen(" not in s.system()
    s, m, _ = session(eyes=Eyes(), replies=("```python\nr = locate('vial_1')\nprint(r['seen'], r['xyz'], r['dist_m'])\nprint(locate('x'), seen())\n```", "```python\ndone()\n```"))
    assert "- locate(name)" in s.system() and "- seen()" in s.system()
    s.run()
    fb = "\n".join(p for p in m.seen[1]["contents"] if isinstance(p, str))
    assert "True [0.5, 0.2, 0.7] {'left': 0.3, 'right': 0.5}" in fb and "'seen': False" in fb and "[{'name': 'vial_1', 'xyz': [0.5, 0.2, 0.7]}]" in fb


def test_a_measurement_the_program_cannot_make_ends_the_step_as_infrastructure():
    class Bad(Eyes):
        def locate(self, link, names):
            raise OSError("no picture program")
    s, _m, _ = session(eyes=Bad(), replies=("```python\nlocate('vial_1')\n```",))
    r = s.run()
    assert (r["error"] or "").startswith("infra") and r["end"] is None           # not the model's failure: no training row


def test_reach_table_is_read_as_it_stands():
    from pathlib import Path

    from rua.skills import _facts as AF
    tab = json.loads((Path(SS.__file__).resolve().parents[1] / "bodies" / G1D / "reach_table.json").read_text())
    z, y = tab["z_m"], tab["y_own_side_m"]
    for k, M in tab["max_x_m"].items():
        assert AF.reach_x(tab, k, y[4], z[4]) == round(M[4][4], 2)
        mid = AF.reach_x(tab, k, 0.5 * (y[4] + y[5]), z[4])
        assert abs(mid - 0.5 * (M[4][4] + M[4][5])) < 0.0051
    assert AF.reach_x(tab, "side", 2.0, 0.9) is None and AF.reach_x(tab, "side", 0.0, 2.5) is None and AF.reach_x(tab, "fingers_down", 0.0, 1.8) is None


# ------------------------------------------------------------------------------------------------------- the ray program, on the CPU
def _box(c, h, body, rgb, pts, vb, tris, col):
    n = len(pts)
    pts += [[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    vb += [body] * 8
    for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        tris += [[n + f[0], n + f[1], n + f[2]], [n + f[0], n + f[2], n + f[3]]]
        col += [rgb, rgb]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    wp = pytest.importorskip("warp")
    wp.init()
    from rua.host2.vision import raycast as RC
    pts, vb, tris, col = [], [], [], []
    _box((0, 0, -0.05), (1, 1, 0.05), -1, (90, 200, 90), pts, vb, tris, col)                   # a bench top at z 0
    _box((0, 0, 0), (0.02, 0.02, 0.04), 0, (200, 60, 60), pts, vb, tris, col)                  # an item (its own frame at its centre)
    _box((0, 0, 0), (0.02, 0.02, 0.04), 1, (60, 60, 200), pts, vb, tris, col)                  # another one, behind the first
    p = tmp_path_factory.mktemp("g") / "g.npz"
    q = [0.0, 0.0, 0.0, 1.0]
    np.savez(p, pts=np.array(pts, np.float32), vbody=np.array(vb, np.int32), tris=np.array(tris, np.int32), fcol=np.array(col, np.uint8), bodies=np.array(["item", "hidden"]),
             pose0=np.array([[0.0, 0.0, 0.04] + q, [0.3, 0.0, 0.04] + q], np.float32))
    return RC.Scene(str(p), device="cpu")


LEVEL = {"name": "head", "pos": [-0.6, 0.0, 0.05], "quat": [0.0, 0.0, 0.0, 1.0], "w": 160, "h": 120, "hfov_deg": 60.0}      # looks along +x
DOWN = dict(LEVEL, name="top", pos=[-0.5, 0.0, 0.35], quat=[0.0, math.sin(math.radians(17.5)), 0.0, math.cos(math.radians(17.5))])      # 35 deg down
EYE = {"R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [1.0, 0.0, 0.5]}


def _ask(scene, cam, targets):
    from rua.host2.vision import locate as LO
    return LO.answer(scene, scene.pose0, {"cams": [cam], "frame": EYE, "targets": targets})["targets"]


def test_a_named_thing_is_measured_where_it_is_and_only_when_a_camera_sees_it(scene):
    near, far = _ask(scene, LEVEL, [{"name": "near", "kind": "item", "bodies": [0]}, {"name": "far", "kind": "item", "bodies": [1]}])
    assert near["seen"] and near["by"]["head"] > 0.3 and np.allclose(near["xyz"], [1.0, 0.0, 0.54], atol=0.012), near       # in the asked frame (moved by t)
    assert not far["seen"] and "xyz" not in far                                  # hidden behind the first one: no position is told
    a, b = _ask(scene, DOWN, [{"name": "far", "kind": "item", "bodies": [1]}, {"name": "behind", "kind": "item", "box": {"c": [-2.0, 0, 0], "ax": np.eye(3).tolist(), "h": [0.02] * 3}}])
    assert a["seen"] and np.allclose(a["xyz"], [1.3, 0.0, 0.54], atol=0.015) and not b["seen"], (a, b)                       # seen from above; nothing behind the camera


def test_the_measurement_is_the_same_when_nothing_moved(scene):
    q = [{"name": "near", "kind": "item", "bodies": [0]}]
    assert _ask(scene, DOWN, q) == _ask(scene, DOWN, q)


def test_painted_keys_are_seen_where_they_are_and_not_through_things(scene):
    def mark(c):
        return {"c": c, "u": [0.0, 0.03, 0.0], "v": [0.03, 0.0, 0.0], "n": [0.0, 0.0, 1.0], "rgb": [1.0, 0.42, 0.0]}
    plain = scene.render(scene.pose0, [DOWN], marks=[])["top"].astype(int)
    lit = scene.render(scene.pose0, [DOWN], marks=[mark([-0.15, 0.1, 0.001])])["top"].astype(int)
    d = np.abs(lit - plain).sum(2) > 60
    assert d.sum() > 20
    ys, xs = np.nonzero(d)
    r = lit[int(np.median(ys)), int(np.median(xs))]
    assert r[0] > r[1] > r[2]                                                    # orange
    assert xs.mean() < 80 and ys.mean() > 50                                     # left of the middle (y > 0), nearer than the item
    hid = scene.render(scene.pose0, [LEVEL], marks=[mark([0.1, 0.0, 0.001])])["head"].astype(int)
    assert (np.abs(hid - scene.render(scene.pose0, [LEVEL], marks=[])["head"].astype(int)).sum(2) > 60).sum() < 12          # behind the item


# --------------------------------------------------------------------------------------------------------- replies and the conversation
def test_of_several_blocks_the_last_one_that_is_not_empty_runs():
    from rua.host2.sandbox import extract_code
    assert extract_code("a\n```python\nx = 1\n```\nb\n```python\nx = 2\n```\nc\n```python\n```") == "x = 2"
    for bad in ("no block", "```python\n```", "```python\nx = 1\n```\n```python\nx = 2"):
        with pytest.raises(ValueError):
            extract_code(bad)


def test_older_turns_are_shown_by_their_code_and_a_cut_reply_is_called_cut(monkeypatch):
    monkeypatch.setenv("RUA_OLD_TURNS", "cut")
    long = "I think a lot. " * 60 + "\n```python\nx = {}\n```"
    s, m, _ = session(replies=[long.format(1), long.format(2), "words without end", long.format(4), "```python\ndone()\n```"], turns=6)
    s.run()
    c = "\n".join(p for p in m.seen[4]["contents"] if isinstance(p, str))
    assert c.count("I think a lot.") == 60 and "== YOUR TURN 1 (its code) ==\n```python\nx = 1\n```" in c and "== YOUR TURN 4 ==\nI think" in c      # turns 3, 4 whole
    assert "no ```python block in the reply; nothing ran" in c

    class Cut(Model):
        max_tokens = 100

        def generate(self, *a, **k):
            r = super().generate(*a, **k)
            r.output_tokens = 100 if len(self.seen) == 1 else 20
            return r
    link = Link("pick")
    m = Cut(["thinking ... ```python\nx = 1", "```python\ndone()\n```"])
    SS.StepSession(link, {"verb_class": "pick", "instruction": "i", "facts": "f", "state": link.state()}, m).run()
    assert "cut off at its limit of 100 tokens" in "\n".join(p for p in m.seen[1]["contents"] if isinstance(p, str))
    assert "(a long text, cut off before its block)" in "\n".join(p for p in m.seen[1]["contents"] if isinstance(p, str))      # not the whole text again
    assert "a reply is cut off after 100 tokens" in m.seen[0]["system"]


def test_a_calls_outcome_is_not_told_twice():
    s, m, _ = session(replies=("```python\nmove('left', [0.4, 0.1, 1.0])\n```", "```python\n1 + 1\n```", "```python\ndone()\n```"))
    s.run()
    a, b = ("\n".join(p for p in m.seen[k]["contents"] if isinstance(p, str)) for k in (1, 2))
    assert "[value]" not in a and "1. move(left -> [0.400, 0.100, 1.000])" in a and "[value] 2" in b


def test_calls_are_taken_the_way_a_model_writes_them():
    s, _m, link = session(replies=("""```python
state = state()
move('left', [0.4, 0.1, 1.0], 10, 20, -90, speed_m_s=0.1)
turn('left', [0, 0, 1], 30, [0.4, 0.1, 1.0])
hand('left', 'power', 0.5)
base(u_m=-0.3)
base(-0.2, 0.3)
base('bench', 0.1)
base('other_bench')
```""", "```python\nprint(state()['base']['u_m'])\n```", "```python\nmove('left', [0.4, 0.1, 1.0], 10, yaw_deg=5)\n```", "```python\ndone()\n```"))
    s.run()
    a = link.acts
    assert a[0] == {"control": "move", "hand": "left", "xyz": [0.4, 0.1, 1.0], "yaw_deg": 10, "pitch_deg": 20, "roll_deg": -90, "speed_m_s": 0.1}
    assert a[1] == {"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 30, "center": [0.4, 0.1, 1.0]} and a[2]["value"] == 0.5
    here = {"control": "base", "station": "bench"}
    assert a[3] == {**here, "u_m": -0.3, "v_m": 0.06} and a[4] == {**here, "u_m": -0.2, "v_m": 0.3} and a[5] == {**here, "u_m": 0.1, "v_m": 0.06}
    assert a[6] == {"control": "base", "station": "other_bench", "u_m": 0.0}
    assert s.errors == 1 and "[output]\n0.0" in s.items[3]["text"] and "twice" in s.items[5]["text"]        # state is the function again in the next block


def test_reach_line_says_whether_it_is_far_enough(monkeypatch):
    from pathlib import Path

    from rua.skills import _facts as AF
    tab = json.loads((Path(SS.__file__).resolve().parents[1] / "bodies" / G1D / "reach_table.json").read_text())
    monkeypatch.setattr(AF, "reach_table", lambda s: tab)
    monkeypatch.setattr(AF, "at", lambda s, p: list(p))
    monkeypatch.setattr(AF, "front_x", lambda s: 0.28)
    monkeypatch.setattr(AF, "grip_point", lambda s: None)                     # the table itself (the grasp point); the grip point: test_why_pick_1222.py
    far, near = AF.reach_line(None, [0.80, 0.55, 0.94], "the vial"), AF.reach_line(None, [0.60, 0.10, 0.94], "the vial")
    assert "0.52 m ahead of the chassis front, 0.55 m to the left (x 0.80, y 0.55)" in far and "further than either hand's grasp point gets in these three ways from here; at that height it gets furthest at y " in far
    assert near.endswith("within reach of the left hand and of the right hand.") and "further than" not in near
    assert "out of reach of both hands" in AF.reach_line(None, [0.85, 2.88, 1.2], "the tool")


def test_a_bare_except_catches_the_programs_errors_but_not_the_end_of_the_step():
    s, _m, link = session(replies=("```python\nmove('left', [0.3, 0.1, 1.0])\n```", """```python
try:
    1 / 0
except:
    print('caught')
try:
    done()
except:
    print('not this')
move('left', [0.4, 0.1, 1.0])
```""",))
    s.run()
    r = [i for i in s.items if i["kind"] == "result"]
    assert "caught" in r[1]["text"] and "not this" not in r[1]["text"] and len([a for a in link.acts if a["control"] == "move"]) == 1


def test_a_base_move_says_what_it_did_to_the_positions():
    st = lambda x, y, yaw: {"base": {"pose_world": {"xyz": [x, y, 0.1], "yaw_deg": yaw}}}  # noqa: E731
    # facing +y: 0.30 m further along the line to the robot's right (+x) and 0.10 m back (-y): things move to the left (+y) and ahead (+x)
    assert SS.frame_shift(st(1.0, 2.0, 90.0), st(1.3, 1.9, 90.0)) == ("; the action frame moved with the robot: what stands still is now at x +0.100 (100 mm further away), "
                                                                     "y +0.300 from the positions given before")
    assert SS.frame_shift(st(1, 2, 90), st(1, 2, 90)) == "" and SS.frame_shift({}, st(1, 2, 0)) == ""
    assert "turned by +20 deg" in SS.frame_shift(st(1, 2, 170), st(1, 2, -170))


def test_reach_line_does_not_claim_what_is_nearer_than_the_hand_gets(monkeypatch):
    from rua.skills import _facts as AF
    tab = {"z_m": [0.9, 1.1], "y_own_side_m": [-0.6, 0.6], "max_x_m": {k: [[0.5, 0.7], [0.5, 0.7]] for k in ("side", "palm_down", "fingers_down")},
           "min_x_m": {"side": [[0.1, -0.3], [0.1, -0.3]], "palm_down": [[0.2, 0.1], [0.2, 0.1]], "fingers_down": [[0.2, 0.1], [0.2, 0.1]]}}
    monkeypatch.setattr(AF, "reach_table", lambda s: tab)
    monkeypatch.setattr(AF, "at", lambda s, p: list(p))
    monkeypatch.setattr(AF, "front_x", lambda s: 0.28)
    monkeypatch.setattr(AF, "grip_point", lambda s: None)
    t = AF.reach_line(None, [-0.08, 0.60, 1.0], "its grip")
    assert "0.36 m behind the chassis front" in t and "the left hand to x 0.70 palm right, 0.10 .. 0.70 palm down" in t and "the right hand to x 0.10 .. 0.50 palm left" in t
    assert t.endswith("within reach of the left hand (fingers forward with palm right).")


def test_an_orientation_as_one_list_is_the_three_angles():
    s, _m, link = session(replies=("""```python
move('left', [0.4, 0.1, 1.0], [10, 20, -90], speed_m_s=0.1)
move('left', [0.4, 0.1, 1.0], ypr_deg=start_state['hands']['left']['ypr_deg'])
move('left', [0.4, 0.1, 1.0], yaw_deg=[1, 2, 3])
move_both({'xyz': [0.4, 0.1, 1.0], 'ypr': [1, 2, 3]}, {'xyz': [0.4, -0.1, 1.0], 'yaw_deg': 5})
```""", "```python\ndone()\n```"))
    s.run()
    a = link.acts
    assert [a[0].get(k) for k in ("yaw_deg", "pitch_deg", "roll_deg", "speed_m_s")] == [10, 20, -90, 0.1]
    assert [round(a[1][k]) for k in ("yaw_deg", "pitch_deg", "roll_deg")] == [round(v) for v in SS.compact_state(s.start["state"])["hands"]["left"]["ypr_deg"]]
    assert [a[2][k] for k in ("yaw_deg", "pitch_deg", "roll_deg")] == [1, 2, 3]
    assert a[3]["left"] == {"xyz": [0.4, 0.1, 1.0], "yaw_deg": 1, "pitch_deg": 2, "roll_deg": 3} and a[3]["right"] == {"xyz": [0.4, -0.1, 1.0], "yaw_deg": 5}


def test_small_parts_round_a_thing():
    from rua.skills import _facts as AF
    a = {(i, j): 1.72 for i in (-9, -8) for j in (3, 4, 5)}                    # a gauge to the front left, 16 mm higher than the wheel
    b = {(i, j): 1.66 for i in (-6, -5) for j in (-1, 0, 1)}                   # the outlet tube, lower
    r = AF.small_parts({**a, **b}, 0.01)
    assert r == [(-6, -5, -1, 1, 1.66), (-9, -8, 3, 5, 1.72)] and AF.small_parts({}, 0.01) == []


def test_a_refused_move_says_how_far_the_hand_gets_there(monkeypatch):
    from rua.skills import _facts as AF
    tab = {"z_m": [0.9, 1.1], "y_own_side_m": [-0.6, 0.6], "max_x_m": {"side": [[0.5, 0.7], [0.5, 0.7]], "palm_down": [[0.4, 0.6], [0.4, 0.6]], "fingers_down": [[None, 0.5], [None, 0.5]]}}
    monkeypatch.setattr(AF, "reach_table", lambda s: tab)
    assert AF.reach_here(None, "right", [0.9, -0.6, 1.0]) == "x 0.70 palm left, 0.60 palm down (both fingers forward), 0.50 fingers down"
    assert AF.reach_here(None, "left", [0.9, -0.6, 1.0]) == "x 0.50 palm right, 0.40 palm down (both fingers forward), nowhere fingers down"
    assert AF.reach_here(None, "left", [0.9, -0.6, 3.0]).startswith("nowhere")
    out = {"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 60.0, "ik_best_deg": 20.0, "ik_best_xyz": [0.7, -0.6, 1.0], "reach_x": "x 0.70 palm left"}
    t = SS.say({"control": "move", "hand": "right", "xyz": [0.9, -0.6, 1.0]}, out)
    assert "at that height and side its grip point gets at best (any yaw) to x 0.70 palm left" in t


def test_an_axis_by_name_and_the_place_below_a_top():
    s, _m, link = session(replies=("""```python
turn('left', 'z', 30)
turn('left', axis='-y', angle_deg=30)
press('left', [0.4, 0.1, 0.8], '-z')
```""", "```python\ndone()\n```"))
    s.run()
    assert [a["axis"] for a in link.acts[:3]] == [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    t = SS.say({"control": "move", "hand": "left", "xyz": [0.4, 0.1, 0.8]}, {"status": "stopped", "reason": "contact", "contact_with": "L6Room_l6_room/x", "contact_on": "palm",
               "contact_by": "left", "contact_at": [0.346, 0.165, 0.716], "contact_force_n": 14.0, "contact_top_z": 0.760, "pos_err_mm": 213.0})
    assert "met the bench or another fixed part of the room at [0.346, 0.165, 0.716], 44 mm below its top there (z 0.760) with 14 N" in t or \
           "at [0.346, 0.165, 0.716] with 14 N, 44 mm below its top there (z 0.760)" in t


def test_a_touched_instrument_is_named_by_its_own_key_not_by_a_frame_on_its_link():
    from types import SimpleNamespace as NS

    from rua.host2 import session as HS

    cfg = lambda p: NS(cfg=NS(prim_path=p))  # noqa: E731
    root = "/World/envs/env_.*/Articulations_mt_xpr204e"
    art, frame, vial = cfg(root), cfg(root + "/base_link"), cfg("/World/envs/env_.*/RigidObjects_vial")
    every = {"mt_xpr204e": art, "post_place_pan_mt_xpr204e": frame, "vial": vial}

    class Scene(dict):
        articulations, rigid_objects, sensors = {"mt_xpr204e": art}, {"vial": vial}, {"post_place_pan_mt_xpr204e": frame}

    s = HS.TwoHandSession.__new__(HS.TwoHandSession)
    s.inner = NS(env_index=0, env=NS(scene=Scene(every)))
    assert s._key_of_path("/World/envs/env_0/Articulations_mt_xpr204e/base_link/collisions/box") == "mt_xpr204e"
    assert s._key_of_path("/World/envs/env_0/RigidObjects_vial/geometry") == "vial"
    assert s._key_of_path("/World/envs/env_0/L6Room/bench") is None
