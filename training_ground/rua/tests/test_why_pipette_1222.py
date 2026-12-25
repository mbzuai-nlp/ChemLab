"""12-22: one point and two directions for a hand's pose (rua/host2/hand_words.py), the forgiving forms of a call, the pipetting's stages
(rua/skills/pipette/reward.py) and facts, and that no line of the short facts is dropped by the word filter.  No simulator."""
import ast
import inspect
import math
import re
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.host2 import manual as MAN
from rua.host2 import step_session as SS
from rua.bodies._twohand import contract as TC
from rua.skills import _facts as F
from rua.skills import _now as NW
from rua.tests.test_rl_reward_1222 import Inner, boxes, claw, run  # noqa: F401 - boxes: its scene of boxes

G1D, REPO = "unitree_g1d_dex3", Path(SS.__file__).resolve().parents[2]
ANGLES = [(0, 0, 0), (0, 90, 0), (0, 0, -90), (30, 20, 90), (-120, 45, -170), (0, -90, 0)]


# ------------------------------------------------------------------------------------------------ directions
def test_directions_say_what_the_angles_do():
    q = lambda *a: HW.quat(HW.rot_ypr(*a))  # noqa: E731
    assert HW.facing(q(0, 0, 0)) == "fingers forward, palm down" and HW.facing(q(0, 90, 0)) == "fingers down, palm back"
    assert HW.facing(q(0, -90, 0)) == "fingers up, palm forward" and HW.facing(q(0, 0, 90)) == "fingers forward, palm left" and HW.facing(q(90, 0, 0)) == "fingers left, palm down"


@pytest.mark.parametrize("ypr", ANGLES)
def test_turned_points_the_hand_there_and_keeps_the_rest(ypr):
    q0 = HW.quat(HW.rot_ypr(*ypr))
    for f, p in (("forward", "left"), ("down", "back"), ("forward-down", None), (None, "right"), ([0, 0, -1], None)):
        R = np.array(HW.rot(HW.turned(q0, f, p)))
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-4) and abs(np.linalg.det(R) - 1) < 1e-4
        assert f is None or np.dot(R[:, 0], HW.direction(f)) > 0.9999
        assert p is None or np.dot(-R[:, 2], HW.direction(p)) > 0.9999
    assert np.allclose(HW.rot(HW.turned(q0, None, None)), HW.rot(q0), atol=1e-4)


def test_a_palm_along_the_fingers_is_refused_with_the_reason():
    with pytest.raises(TypeError, match="square to the fingers"):
        HW.turned([0, 0, 0, 1], "down", "up")
    with pytest.raises(TypeError, match="is a direction"):
        HW.direction("sideways")


def test_a_palm_along_the_fingers_or_an_unknown_path_is_left_out_with_a_note():
    fields, notes = {"hand", "xyz", "fingers", "palm", "path", "use"}, []
    c, a, k = HW.loose("move", ("left", [0.5, 0, 1.2]), {"fingers": "down", "palm": "up", "path": "above"}, fields, notes)
    assert c == "move" and k == {"fingers": "down"} and len(notes) == 2 and "along the fingers" in notes[0] and "around, straight" in notes[1]
    notes = []
    _, _, k = HW.loose("move", ("left", [0.5, 0, 1.2]), {"fingers": "down", "palm": "left", "path": "straight"}, fields, notes)
    assert k == {"fingers": "down", "palm": "left", "path": "straight"} and not notes
    assert HW.loose("move", ("left", [0.5, 0, 1.2]), {"path": []}, fields, notes)[2] == {} and len(notes) == 1


# ------------------------------------------------------------------------------------------------ one point
class Host:
    """A host whose hand goes where it is sent (its own point, not the grip point); numbers are checked by the real contract."""

    def __init__(self, cls="pipette", man=None):
        self.cls, self.man, self.acts = cls, man if man is not None else MAN.serve(G1D, cls, "short"), []
        self.h = {s: {"xyz": [0.22, y, 1.15], "quat_xyzw": HW.quat(HW.rot_ypr(0, 0, r)), "opening_m": 0.177, "holding": None, "shape": "open"} for s, y, r in (("left", 0.25, -90), ("right", -0.25, 90))}

    def info(self):
        return {"controls": list(TC.CONTROLS), "caps": {"max_primitives": 60}}

    def manual(self, cls):
        return self.man

    def state(self):
        return {"hands": {s: dict(v, xyz=list(v["xyz"]), grip_xyz=list(v["xyz"])) for s, v in self.h.items()}, "base": {"station": "bench", "u_m": 0.0, "v_m": 0.06, "yaw_deg": 0.0}, "remaining_steps": 57}

    def act(self, action):
        from rua.bodies.unitree_g1d_dex3 import spec as S
        from rua.host2 import sandbox as SB

        try:
            a = TC.validate_action(action, S.SPEC)
        except TC.ContractError as exc:
            raise SB.ActionError(f"CONTRACT: {exc}") from None
        self.acts.append(a)
        if a["control"] == "move":
            self.h[a["hand"]]["xyz"] = [round(float(c), 4) for c in a["xyz"]]
            if a.get("quat_xyzw"):
                self.h[a["hand"]]["quat_xyzw"] = list(a["quat_xyzw"])
        if a["control"] == "hand":
            self.h[a["hand"]].update(shape=a["shape"], opening_m=0.03 if a.get("value") == -1 else 0.12)
        return {"outcome": {"control": a["control"], "status": "reached", "hands": self.state()["hands"]}, "state": self.state()}

    def observe(self):
        return {"state": self.state()}


def session(replies, host=None):
    host = host or Host()
    start = {"step_task": "t/v1/pipette", "verb_class": host.cls, "instruction": "Pipette.", "facts": "- F", "state": host.state()}
    s = SS.StepSession(host, start, SS.StandIn(list(replies)), out_dir=None, log=lambda *a: None)
    return s, host


def code(*lines):
    return "```python\n" + "\n".join(lines) + "\n```"


def fed(s):
    """Everything the model was shown after its first message, as one text."""
    return "\n".join(t if isinstance(t, str) else str(t.get("text", t)) for m in s.items for t in (m if isinstance(m, (list, tuple)) else [m]))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("shape", ["open", "pinch", "tip"])
def test_the_hand_shown_is_where_it_was_sent_whatever_its_shape(side, shape):
    s, host = session([code(f"hand('{side}', '{shape}', 1)", f"move('{side}', [0.5, 0.1, 1.2], fingers='down', palm='back')", f"r = state()['hands']['{side}']['xyz']",
                            "print([round(float(c), 3) for c in r])"), "```python\ndone()\n```"])
    s.run()
    a = next(a for a in host.acts if a["control"] == "move")
    R, off = np.array(HW.rot(a["quat_xyzw"])), np.array(s.points[shape]) * [1, 1 if side == "left" else -1, 1]
    assert np.allclose(np.array(a["xyz"]) + R @ off, [0.5, 0.1, 1.2], atol=2e-3) and np.linalg.norm(off) > 0.05
    assert "[0.5, 0.1, 1.2]" in fed(s) and f"{side} hand [0.500, 0.100, 1.200], fingers down, palm back" in fed(s)


def test_a_host_without_points_is_not_converted():
    man = {k: v for k, v in MAN.serve(G1D, "pipette", "short").items() if k != "points"}
    s, host = session([code("move('left', [0.5, 0.1, 1.2])"), "```python\ndone()\n```"], Host(man=man))
    s.run()
    assert next(a for a in host.acts if a["control"] == "move")["xyz"] == [0.5, 0.1, 1.2] and "left hand [0.500, 0.100, 1.200]" in fed(s)


# ------------------------------------------------------------------------------------------------ the forgiving forms of a call
def test_a_number_outside_its_range_is_set_to_the_nearest_and_said():
    s, host = session([code("move('left', [0.5, 0.1, 1.2], speed_m_s=3)"), "```python\ndone()\n```"])
    s.run()
    assert next(a for a in host.acts if a["control"] == "move")["speed_m_s"] == 0.4 and "speed_m_s 3 is outside 0.02 .. 0.4, 0.4 was used" in fed(s)


@pytest.mark.parametrize("call, want", [("hand('left', 'close')", ("power", -1.0)), ("hand('left', 'grasp', -1)", ("power", -1.0)), ("hand('left', 'open', 1)", ("open", None)),
                                        ("hand('left', -1)", ("power", -1.0)), ("hand('left', pinch)", ("pinch", -1.0))])
def test_hand_calls_are_read_as_they_are_meant(call, want):
    s, host = session([code(call), "```python\ndone()\n```"])
    s.run()
    a = next(a for a in host.acts if a["control"] == "hand")
    assert (a["shape"], a.get("value")) == want


class Counted(SS.StandIn):
    """A stand-in that says how many tokens a reply had, as a real server does."""
    max_tokens, n = 1500, 40

    def generate(self, contents, system=None, purpose=None):
        r = super().generate(contents, system, purpose)
        r.output_tokens = self.n
        return r


def test_a_move_with_a_shape_moves_and_says_what_was_left_out(monkeypatch):
    from rua.bodies._twohand import contract as TC
    monkeypatch.setattr(TC, "MOVE_OPEN", False)                          # (HOST2_MOVE_OPEN=1, the shape is taken: test_move_open_1223.py)
    monkeypatch.setitem(TC.FIELDS, "move", TC.FIELDS["move"] - {"shape", "value"})
    s, host = session([code("move('left', [0.5, 0.1, 1.2], shape='pinch')"), "```python\ndone()\n```"])
    s.run()
    assert host.acts[0]["control"] == "move" and "move sets no hand shape, hand() does: shape left out" in fed(s)


def test_what_a_call_did_is_said():
    a = {"control": "actuate", "hand": "left", "tool": "pip", "action": "draw"}
    assert SS.say(a, {"status": "done", "effect": "nothing (the tool is not in the hand)"}).endswith("done; effect: nothing (the tool is not in the hand)")
    r = {"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 108.0, "ik_best_deg": 1.0, "ik_best_xyz": [0.5, 0, 1], "reach_x": "x 0.89 palm left"}
    m = {"control": "move", "hand": "left", "xyz": [0.65, 0.2, 1.2]}
    assert "the arm alone (use 'arm') cannot bring the hand into that pose" in SS.say(dict(m, use="arm"), r) and "x 0.89 palm left with column and waist (use 'whole')" in SS.say(dict(m, use="arm"), r)
    assert "the hand cannot take that pose" in SS.say(m, r) and "with column" not in SS.say(m, r)


@pytest.mark.parametrize("cls, whole, short", [("pick", "actuate", "press turn"), ("pipette", "actuate", "press turn"), ("press", "press", "turn actuate"), ("uncap", "turn", "press actuate")])
def test_a_control_the_step_has_little_use_for_is_said_in_one_sentence(cls, whole, short):
    a = MAN.serve(G1D, cls, "short")["controls"]
    assert set(a) == set(TC.CONTROLS) and all(a[c] == MAN.BRIEF[c][1] for c in short.split()) and (whole == "actuate" and cls == "pick" or a[whole] != MAN.BRIEF[whole][1])


@pytest.mark.parametrize("on, word", [("1", "goes around it when a way is found"), ("0", "nothing is planned around obstacles")])
def test_the_manual_says_how_a_motion_gets_there(monkeypatch, on, word):
    monkeypatch.setenv("HOST2_MOVE_AROUND", on)
    assert word in MAN.serve(G1D, "pick", "short")["text"]


@pytest.mark.parametrize("n, acts", [(40, ["move"]), (1500, [])])
def test_a_block_that_was_not_closed_runs_when_the_reply_ended_by_itself(n, acts):
    host = Host()
    m = Counted(["I go there.\n```python\nmove('left', [0.5, 0.1, 1.2])", "```python\ndone()\n```"])
    m.n = n
    s = SS.StepSession(host, {"step_task": "t/v1/pipette", "verb_class": "pipette", "instruction": "i", "facts": "- F", "state": host.state()}, m, log=lambda *a: None)
    s.run()
    assert [a["control"] for a in host.acts if a["control"] != "done"] == acts and ("cut off at its limit" in fed(s)) == (not acts)


def test_the_system_text_names_the_calls_that_are_left():
    s, _h = session(["```python\ndone()\n```"])
    assert "57 in the step" in s.system() and "60 in the step" not in s.system()


# ------------------------------------------------------------------------------------------------ the pipetting: stages
IN = NS(top=0.08, mouth_r=lambda: 0.017)


def pipetting(n=1, with_inside=True):
    """A pipette hanging at x 0.7 (tip at z 1.0, held place 0.3 above it), a source at x 0.5 and a target at y 0.3, both with a rim at z 0.98 + 0.08."""
    ph = lambda W: NS(W=W, holder=NS(cid="none", type_id="t", base_w=(W[0], W[1], 0.98), part=None))  # noqa: E731
    t = NS(error=None, name="tool", strokes=n, done_strokes=0, loaded=False, spilled=0, tip=[0.7, 0.0, 1.0], T=NS(interior=lambda _t: IN), tool=NS(grip_width_m=0.03),
           phase=lambda k, a: ph([0.5, 0.0, 1.0] if a == "draw" else [0.5, 0.3, 1.05]))
    if not with_inside:
        t.T = NS(interior=lambda _t: 1 / 0)
    t.tool_now = lambda: ([t.tip[0], t.tip[1], t.tip[2] + 0.3], list(t.tip), [0, 0, 1], None)
    mem = {}

    def f(tip=(0.7, 0.0, 1.0), hand=None, held=False, loaded=False, done=0, spilled=0, ok=False, off=None):
        t.tip, t.loaded, t.done_strokes, t.spilled = list(tip), loaded, done, spilled
        h = hand if isinstance(hand, NS) or hasattr(hand, "mouth") else claw(hand if hand is not None else [tip[0], tip[1], tip[2] + 0.3])
        r = {"success": ok, "tool_held": held, "tool_off_dock_mm": 1e3 * (math.dist(tip, (0.7, 0.0, 1.0)) if off is None else off)}
        return run("pipette", Inner({"tool": [[tip[0], tip[1], tip[2]], [0.034, 0.035, 0.211], 0]}), [h], r, mem, tooluse=t)
    return f


@pytest.mark.parametrize("with_inside", [True, False])
def test_every_step_of_a_pipetting_pays(with_inside):
    f = pipetting(1, with_inside)
    way = [f(hand=[0.1, 0.4, 1.0]), f(hand=[0.5, 0.1, 1.2]), f(hand=[0.66, 0.02, 1.27]), f(held=True), f((0.67, 0.0, 1.02), held=True), f((0.6, 0.0, 1.12), held=True),
           f((0.5, 0.0, 1.12), held=True), f((0.5, 0.0, 1.03), held=True), f((0.5, 0.0, 1.0), held=True), f((0.5, 0.0, 1.0), held=True, loaded=True),
           f((0.5, 0.15, 1.12), held=True, loaded=True), f((0.5, 0.3, 1.12), held=True, loaded=True), f((0.5, 0.3, 1.05), held=True, loaded=True), f((0.5, 0.3, 1.05), held=True, done=1),
           f((0.65, 0.05, 1.05), held=True, done=1), f(done=1)]
    v = [x["phi"] for x in way]
    assert v[0] < 0.03 and v[-1] < 1.0 and f(done=1, ok=True)["phi"] == 1.0, v
    drop = [(i, a, b) for i, (a, b) in enumerate(zip(v, v[1:])) if b <= a and not (not with_inside and i in (5, 6, 9, 10, 11))]      # without a known inside only the straight way counts
    assert not drop, v


def test_a_tool_taken_away_from_the_source_earns_no_way():
    f = pipetting()
    f(hand=[0.1, 0.4, 1.0])
    out, far = f((0.63, 0.0, 1.0), held=True)["phi"], f((1.6, 0.9, 1.2), held=True)["phi"]
    assert far <= out + 0.01


def test_a_lost_load_is_worth_half():
    f = pipetting()
    f(hand=[0.1, 0.4, 1.0])
    a, b, c = f((0.5, 0.15, 1.12), held=True, loaded=True)["phi"], f((0.5, 0.15, 1.12), held=True, spilled=1)["phi"], f((0.5, 0.15, 1.12), loaded=True)["phi"]
    assert b < 0.6 * a and c < 0.6 * a


# ------------------------------------------------------------------------------------------------ the facts and the [target] line
def test_the_tools_parts_are_said_where_they_stand():
    tool = NS(spec={"parts": {"shaft": ("cyl", (0, 0, 0.2275), (0.010, 0.105)), "handle": ("box", (0, 0, 0.3375), (0.030, 0.026, 0.115)), "hook": ("box", (0, 0, 0.4), (0.1, 0.1, 0.1))}})
    assert F.tool_parts(tool, 1.0) == "its handle (30 x 26 mm) from z 1.280 to 1.395, its shaft (20 mm across) from z 1.175 to 1.280"
    assert "from 175 to 280 mm" in F.tool_parts(tool) and F.tool_parts(NS(spec={})) == ""


def test_the_target_line_says_the_way_to_the_next_place_and_from_the_hand():
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": None, "held": False, "docked": True, "loaded": False, "from": "a", "to": "b", "done": 0, "loads": 1, "spilled": False, "off_mm": 0.2,
         "ml": 5.0, "at": [0.7, 0.0, 1.0], "end": "the tip's end", "grip_at": [0.7, 0.0, 1.3], "hands": [{"hand": "right", "grip": [0.6, 0, 1.3], "to": [0.1, 0.0, 0.0], "on": []}],
         "next": {"what": "draw", "in": "a", "way": [-0.2, 0.01, 0.02]}}
    t = NW.text(d)                                                          # in its stand: where a hand holds it, no more
    assert "its held place at [0.700, 0.000, 1.300]; from the right hand's grip point it is [+0.100, +0.000, +0.000]" in t and "draw place" not in t and "tip's end" not in t
    d.update(docked=False, hand="right", held=True)
    assert "the tip's end at [0.700, 0.000, 1.000]; the middle of the draw place in a is 200 mm back, 10 mm left, 20 mm higher of it" in NW.text(d)
    d["next"]["mouth"] = {"up_mm": -62.0, "off_mm": 33.0}                   # 18:41: the 27B drew beside the bottle at the liquid's height (r58 k94): it is said where the end is against the opening
    assert "; the tip's end is outside it, 62 mm below its rim" in NW.text(d)
    d["next"]["mouth"] = {"up_mm": 12.0, "off_mm": 33.0}
    assert "; the tip's end is 33 mm beside its opening, 12 mm above its rim" in NW.text(d)
    d["next"]["mouth"] = {"up_mm": 12.0, "off_mm": 0.0}
    assert "; the tip's end is over its opening, 12 mm above its rim" in NW.text(d)
    d["next"].update(way=[0.0, 0.0, 0.0], mouth={"up_mm": -60.0, "off_mm": 0.0})
    assert "; the middle of the draw place in a is there; the tip's end is inside it, 60 mm below its rim" in NW.text(d)
    d.update(done=1, hand="right", held=True, docked=False, grip_at=None, next={"what": "back", "way": [0.2, 0.0, 0.0]})
    assert "from the tool to its place in the stand: [+0.200, +0.000, +0.000]" in NW.text(d)


def _strings(tree):
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_no_line_of_the_short_facts_is_dropped_by_the_word_filter():
    """The filter was made against another body's hand words; in the short facts it dropped the reach line of every verb without a word.  Every text constant the
    short facts are made of (rua/skills/_facts.py, each pack's short_facts) passes the filter the session applies to them, for any body."""
    docs = lambda t: {ast.get_docstring(n, clean=False) for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.Module, ast.ClassDef))}  # noqa: E731
    texts = []
    for p in [REPO / "rua/skills/_facts.py", *sorted((REPO / "rua/skills").glob("*/facts.py"))]:
        tree = ast.parse(p.read_text())
        nodes = [tree] if p.name == "_facts.py" else [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("short")]
        for n in nodes:
            said = docs(n)                                                      # (once a tree: asked anew for every string it took 140 s)
            texts += [(p.parent.name, s) for s in _strings(n) if s not in said and " " in s]
    assert len(texts) > 300
    bad = [(w, s) for w, s in texts if MAN.OTHER_BODY_WORDS.search(s)]
    assert not bad, bad
    kept, dropped = MAN.body_neutral("- the grip point is between the fingers, 5 mm off the pads, the wrist behind", words=MAN.OTHER_BODY_WORDS)
    assert kept and not dropped and MAN.body_neutral("- the gripper's TCP", words=MAN.OTHER_BODY_WORDS)[1]


def test_the_session_uses_that_filter_for_the_short_facts():
    from rua.host2 import session as HS

    assert "OTHER_BODY_WORDS if AF.agent_form(self)" in inspect.getsource(HS.TwoHandSession.facts)


# ------------------------------------------------------------------------------------------------ the ways in, the reach that is said
def test_what_frames_the_way_in_is_named_once_with_its_edge(monkeypatch):
    rows = {"a": [("above it", "hood_1", 1.40, 0.40, 0.44), ("on its right", "hood_1", -0.34, 0.40, 0.60)], "b": [("above it", "hood_1", 1.41, 0.40, 0.44), ("on its left", "gc_1", 0.30, 0.5, 0.7)]}
    monkeypatch.setattr(F, "way_in", lambda sess, p, skip=(): rows[p[3]])
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p[:3]])
    t = F.way_in_line(None, [("its held place", (0.68, 0.02, 1.31, "a")), ("the source", (0.6, 0.1, 1.0, "b"))])
    assert "to its held place (y 0.02, z 1.31): above it hood_1 from z 1.40 on (at x 0.40 to 0.44), on its right hood_1 from y -0.34 on" in t
    assert t.count("hood_1") == 2 and "to the source (y 0.10, z 1.00): on its left gc_1 from y 0.30 on" in t
    monkeypatch.setattr(F, "way_in", lambda *a: [])
    assert F.way_in_line(None, [("x", (0.5, 0, 1, "a"))]) is None


class ReachBody:
    """A body whose right hand gets there only with the fingers turned outward by 45 degrees or more."""
    def __init__(self):
        self.asked = []

    def reaches(self, bs, hand, xyz, R):
        self.asked.append((hand, tuple(xyz)))
        yaw = math.degrees(math.atan2(R[1][0], R[0][0]))
        return yaw <= -40.0 and xyz[0] < 0.9


def test_a_way_is_said_with_the_fingers_direction_that_really_gets_there():
    s = NS(ad=ReachBody(), bs=None)
    w = F.way_here(s, "right", "side", [0.68, -0.52, 1.31], None)
    assert w.startswith("fingers ") and {"right", "forward"} == set(w.split(",")[0].removeprefix("fingers ").split("-"))
    assert F.way_here(s, "right", "side", [1.2, -0.52, 1.31], None) is None                         # the table said yes, the joints do not
    assert F.way_here(NS(), "right", "side", [0.68, -0.52, 1.31], None) == "palm left"              # a body that does not say: the table's word
    w = F.turned_ways(s, "right", [0.68, -0.52, 1.31], HW.quat(HW.rot_ypr(0, 0, 90)), [-0.0145, 0, -0.0708])
    assert [d for d, _ in w] == [-45.0, -90.0]
    for d, said in w:                                                                              # the words are a call's words: they give the same orientation back
        m = re.match(r"fingers (\S+), palm (\S+)$", said)
        q = HW.turned([0, 0, 0, 1], m.group(1), m.group(2))
        want = HW.mat(HW.rot_ypr(d, 0, 0), HW.rot_ypr(0, 0, 90))
        assert max(abs(a - b) for r1, r2 in zip(HW.rot(q), want) for a, b in zip(r1, r2)) < 0.02


def test_the_grip_point_stays_where_it_was_asked_when_the_hand_is_turned():
    s = NS(ad=ReachBody(), bs=None)
    g, grip = [-0.0145, 0.0, -0.0708], [0.68, -0.52, 1.31]
    F.turned_ways(s, "right", grip, HW.quat(HW.rot_ypr(0, 0, 90)), g, (-45.0,))
    q1 = HW.quat(HW.mat(HW.rot_ypr(-45, 0, 0), HW.rot_ypr(0, 0, 90)))
    assert max(abs(a - b) for a, b in zip(HW.shift(s.ad.asked[0][1], q1, g), grip)) < 1e-3


def test_a_refused_pose_says_what_the_joints_can_do_instead():
    m = {"control": "move", "hand": "right", "xyz": [0.68, -0.52, 1.31], "fingers": "forward", "palm": "left"}
    r = {"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 44.0, "ik_best_deg": 0.0, "ik_best_xyz": [0.64, -0.5, 1.31]}
    assert "the same point can be reached with fingers forward-right, palm forward-left" in SS.say(m, dict(r, reach_turned=["fingers forward-right, palm forward-left"]))
    assert "with column and waist too (use 'whole') it can take the same pose" in SS.say(dict(m, use="arm"), dict(r, reach_whole=True))
    assert "gets at best (any yaw) to x 0.55 palm left" in SS.say(m, dict(r, reach_x="x 0.55 palm left"))


# ------------------------------------------------------------------------------------------------ what a block prints
def test_a_key_the_outcome_has_not_is_none_and_the_print_is_short():
    o = SS.Outcome({"control": "move", "status": "reached", "pos_err_mm": 0.1})
    assert o["reason"] is None and o.get("reason", "x") == "x" and "reason" not in o
    o = SS.Outcome({"control": "move", "status": "stopped", "reason": "contact", "contact_with": "hood_1", "contact_at": [0.1, 0.2, 0.3], "contact_force_n": 20.0, "contact_on": "palm"})
    assert repr(o) == "{'control': 'move', 'status': 'stopped', 'reason': 'contact', 'contact_with': 'hood_1'}" and o["contact_at"] == [0.1, 0.2, 0.3]


def test_the_state_prints_as_its_line_and_keeps_its_keys():
    st = {"hands": {s: {"xyz": [0.2, 0.25 * k, 1.15], "quat_xyzw": HW.quat(HW.rot_ypr(0, 0, -90 * k)), "opening_m": 0.177, "holding": None, "shape": "open"} for s, k in (("left", 1), ("right", -1))},
          "base": {"station": "s", "u_m": 0.0, "v_m": 0.06, "yaw_deg": 0.0}, "posture": {"height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0}, "remaining_steps": 60}
    v = SS.State(SS.SB.freeze(SS.compact_state(st)))
    assert v["hands"]["left"]["quat_xyzw"] and v["base"]["station"] == "s"
    assert "quat" not in repr(v) and "[state]" not in repr(v) and "left hand [0.200, 0.250, 1.150], fingers forward, palm right" in str(v) and len(str(v)) < 520


def test_move_both_with_the_hands_named_in_front_of_their_poses():
    a, b, n = {"xyz": [0.4, 0.1, 1.0]}, {"xyz": [0.4, -0.1, 1.0]}, []
    c, args, kw = HW.loose("move_both", ("left", a, "right", b), {"speed_m_s": 0.1}, SS.TC.FIELDS["move_both"], n)
    assert c == "move_both" and not args and kw == {"left": a, "right": b, "speed_m_s": 0.1}
    c, args, kw = HW.loose("move_both", ("right", b), {}, SS.TC.FIELDS["move_both"], n)
    assert c == "move" and args == ("right",) and kw["xyz"] == b["xyz"]


def test_the_target_line_says_how_a_tool_in_the_hand_leans():
    a = math.radians(30.0)
    k = NW.lean([-math.sin(a), 0.0, -math.cos(a)], [0.3 * math.sin(a), 0.0, 0.3 * math.cos(a)], [0.0, 0.0, 0.0], lambda v: list(v))       # its axis points down along it; its top leans forward
    assert k["deg"] == 30 and k["about"] == [0.0, -1.0, 0.0]                              # y down: the right-hand turn that brings the top back up
    R, top = HW.rot([0, -math.sin(a / 2), 0, math.cos(a / 2)]), [math.sin(a), 0, math.cos(a)]
    assert HW.mul(R, top)[2] == pytest.approx(1.0)
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "a", "to": "b", "done": 0, "loads": 1, "spilled": False,
         "off_mm": 80.0, "ml": 5.0, "at": [0.7, 0.0, 1.0], "end": "the tip's end", "lean": k, "next": {"what": "draw", "in": "a", "way": [-0.2, 0.01, 0.02]}}
    assert "the tip's end at [0.700, 0.000, 1.000], leaning 30 deg (upright after a turn of 30 deg about [0.00, -1.00, 0.00]); the middle of the draw place in a is" in NW.text(d)
    assert "leaning 0 deg; the middle of the draw place" in NW.text(dict(d, lean=NW.lean([0, 0, 1.0], [0, 0, 0.3], [0, 0, 0], lambda v: list(v))))


def test_the_message_of_a_refused_pose_does_not_show_the_bodys_own_point():
    o = SS.Outcome({"control": "move", "status": "refused", "reason": "IK_UNREACHABLE", "message": "no joint solution for the left hand"})
    assert "message" not in repr(o) and o["message"]


def test_a_closed_hand_says_what_each_finger_stopped_on():
    a = {"control": "hand", "hand": "right", "shape": "pinch", "value": -1}
    r = {"status": "stopped", "reason": "contact", "fingers_stopped": {"thumb": True, "index": True, "middle": True}, "measured_opening_m": 0.074, "stopped_on": {"thumb": "pip_2", "index": "pip_1", "middle": "pip_1"}}
    assert "thumb stopped on pip_2; index, middle stopped on pip_1; opening 74 mm; holding nothing" in SS.say(a, r)
    assert "thumb, index, middle stopped on something; opening 74 mm" in SS.say(a, dict(r, stopped_on={}))


def test_the_fingers_contacts_come_from_the_report(monkeypatch):
    from rua.host2.session import TwoHandSession
    from rua.skills import _reward as RW
    rows = [{"hand": "right", "link": "right_hand_thumb_2_link", "item": "pip_2", "n": 5.0}, {"hand": "right", "link": "right_hand_thumb_1_link", "item": "pip_1", "n": 1.0},
            {"hand": "left", "link": "left_hand_index_1_link", "item": "x", "n": 9.0}, {"hand": "right", "link": "right_hand_index_1_link", "item": "pip_1", "n": 3.0}]
    monkeypatch.setattr(RW, "touches_of", lambda s: lambda: rows)
    assert TwoHandSession._stopped_on(NS(), "right", {"thumb": True, "index": True, "middle": True}) == {"thumb": "pip_2", "index": "pip_1"}


# ------------------------------------------------------------------------------------------------ turns by verb class
def test_the_turns_of_a_step_go_by_its_class_when_nobody_asks_for_another_number(monkeypatch):
    B, own = SS.turn_budget, lambda n: type("M", (), {"verb_calls": n})()
    monkeypatch.delenv("RUA_TURNS", raising=False)
    assert B(SS.TURNS, own(SS.TURNS), "pipette") == B(None, object(), "press") == SS.TURNS
    monkeypatch.setenv("RUA_TURNS", "12,pipette=24, uncap=20")
    assert [B(SS.TURNS, own(SS.TURNS), c) for c in ("pipette", "uncap", "press", None)] == [24, 20, 12, 12]
    assert B(None, own(None), "pipette") == 24 and B(6, own(SS.TURNS), "pipette") == 6 and B(SS.TURNS, own(8), "pipette") == 8      # another number wins
    monkeypatch.setenv("RUA_TURNS", "15")
    assert B(None, None, "pick") == 15


def test_a_finger_that_would_stand_in_something_is_said_with_the_opening():
    out = {"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_index_0_link", "thing": "tool_x", "depth_mm": 15},
           "hands": {"right": {"xyz": [0.6, 0.0, 1.3], "opening_m": 0.177}}}
    a = {"control": "move", "hand": "right", "xyz": [0.65, 0.0, 1.3]}
    t = SS.say(a, out)
    assert "at that goal, turned this way, the right hand index 0 (hand open 177 mm) would be 15 mm inside tool_x: it stopped clear of it" in t
    out["goal_inside"]["part"] = "right_elbow_link"
    assert "the right elbow would be 15 mm" in SS.say(a, out)


def test_a_list_of_ways_says_where_the_fingers_point():
    from rua.skills import _facts as AF
    assert AF.said_ways(["palm right", "palm down", "fingers down"]) == "fingers forward with palm right or palm down; fingers down"
    assert AF.said_ways(["fingers forward-left, palm right-forward"]) == "fingers forward-left, palm right-forward" and AF.said_ways(["palm left"]) == "fingers forward with palm left"


def test_a_printed_outcome_does_not_repeat_the_calls_own_line():
    o = SS.Outcome({"control": "move", "status": "stopped", "reason": "goal_inside", "went_around": ["a"], "extra_m": 0.1, "goal_inside": {"part": "x"}, "message": "m" * 300})
    assert repr(o) == "{'control': 'move', 'status': 'stopped', 'reason': 'goal_inside'}" and o["went_around"] == ["a"] and o["message"]
    assert "message" in repr(SS.Outcome({"control": "move", "status": "stopped", "reason": "no_progress", "message": "why"}))


@pytest.mark.parametrize("told,whole", (("cut", False), ("whole", True), ("", True), (None, True)))            # not said: whole
def test_a_prompt_begins_with_the_one_before_when_old_turns_stay_whole(monkeypatch, told, whole):
    monkeypatch.delenv("RUA_OLD_TURNS", raising=False)
    if told is not None:
        monkeypatch.setenv("RUA_OLD_TURNS", told)
    s, _h = session([code("state()")] * 6)
    s.calls, texts = 0, []
    for t in range(1, 7):
        s.items += [{"kind": "reply", "turn": t, "text": "thinking" + chr(10) + code("state()")}, {"kind": "result", "turn": t, "text": "r" * 900}]
        s.calls = t
        texts.append(chr(10).join(s.contents(["head"])).split(f"== YOUR TURN {t + 1} of")[0])
    assert all(b.startswith(a) for a, b in zip(texts, texts[1:])) is whole


def test_a_blocked_goal_says_which_openings_fit_there():
    out = {"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_index_0_link", "thing": "tool_x", "depth_mm": 15},
           "hands": {"right": {"xyz": [0.6, 0.0, 1.3], "opening_m": 0.177}}, "clear_open": {"pinch": [0.04, 0.055, 0.075], "power": []}}
    a = {"control": "move", "hand": "right", "xyz": [0.65, 0.0, 1.3]}
    assert "; there the hand stands clear in the shape pinch open 40 to 75 mm" in SS.say(a, out)
    out["clear_open"] = {"pinch": [], "power": []}
    assert "; there it does not stand clear in the shape pinch or power, however far open" in SS.say(a, out)
    out["clear_open"] = {}
    assert "stands clear in" not in SS.say(a, out)


def test_a_body_that_does_not_say_how_open_the_hand_fits():
    from rua.host2 import bodies as BD
    assert BD.HandBody.openings(None, None, "left", {}) is None


def test_a_way_is_said_once():
    out = {"control": "move", "status": "stopped", "reason": "contact", "message": "the right arm met something: 39 N; went around hood (+0.04 m)", "went_around": ["hood"], "extra_m": 0.04}
    t = SS.say({"control": "move", "hand": "right", "xyz": [0.7, 0, 1.4]}, out)
    assert t.count("went around hood") == 1 and "39 N" in t


def test_a_tool_in_the_hand_has_points_along_its_axis():
    tu = NS(name="tool_x", tool_now=lambda: ((0.0, 0.0, 1.2), (0.0, 0.0, 1.0), None, None))
    P = F.tool_axis_points(NS(tooluse=tu), "tool_x")
    assert len(P) == 28 and abs(P[0][2] - 1.0) < 1e-9 and abs(P[-1][2] - 1.31) < 1e-9
    assert F.tool_axis_points(NS(tooluse=tu), "vial_1") is None and F.tool_axis_points(NS(), "tool_x") is None


class OwnShape(Host):
    """A host of either body whose fingers can be set joint by joint: then the middle between the pads is `pads` from the hand's own point (hand frame), as the simulator reports it."""

    def __init__(self, body, pads):
        import importlib
        self.spec, self.pads = importlib.import_module(f"rua.bodies.{body}.spec").SPEC, np.asarray(pads, float)
        super().__init__(man=MAN.serve(body, "pipette", "short"))

    def pad(self, s):
        v = self.h[s]
        off = self.pads if v["shape"] == "custom" else np.zeros(3)
        return [float(c) for c in np.asarray(v["xyz"]) + np.array(HW.rot(v["quat_xyzw"])) @ off]

    def state(self):
        st = super().state()
        for s in st["hands"]:
            st["hands"][s]["grip_xyz"] = self.pad(s)
        return st

    def act(self, action):
        from rua.host2 import sandbox as SB
        try:
            a = TC.validate_action(action, self.spec)
        except TC.ContractError as exc:
            raise SB.ActionError(f"CONTRACT: {exc}") from None
        self.acts.append(a)
        v = self.h[a["hand"]]
        if a["control"] == "fingers":
            v.update(shape="custom", opening_m=0.05)
        elif a["control"] == "hand":
            v.update(shape=a["shape"])
        elif a["control"] == "move":
            v["xyz"] = [round(float(c), 4) for c in a["xyz"]]
            if a.get("quat_xyzw"):
                v["quat_xyzw"] = list(a["quat_xyzw"])
        return {"outcome": {"control": a["control"], "status": "reached", "hands": self.state()["hands"]}, "state": self.state()}


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("body", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_a_hand_with_its_fingers_set_by_hand_goes_where_it_is_asked(body, side):
    """after fingers(..) every move went 5-8 cm beside the point asked."""
    host = OwnShape(body, [-0.014, 0.01, -0.07])
    j = next(iter(host.spec.finger_joints[side]))
    s, host = session([code(f"fingers('{side}', {{'{j}': 0.0}})", f"p = state()['hands']['{side}']['xyz']", f"move('{side}', [float(c) for c in p])",
                            f"move('{side}', [0.5, 0.1, 1.2], fingers='down', palm='back')", f"q = state()['hands']['{side}']['xyz']", f"move('{side}', [0.45, 0.12, 1.1])"),
                       "```python\ndone()\n```"], host)
    own = list(host.h[side]["xyz"])
    s.run()
    a = [a for a in host.acts if a["control"] == "move"]
    assert host.acts[0]["control"] == "fingers" and len(a) == 3
    assert np.allclose(a[0]["xyz"], own, atol=2e-3)                              # to where it is: nothing moves
    R = np.array(HW.rot(a[1]["quat_xyzw"]))
    assert np.allclose(np.array(a[1]["xyz"]) + R @ host.pads, [0.5, 0.1, 1.2], atol=2e-3)
    assert np.allclose(host.pad(side), [0.45, 0.12, 1.1], atol=2e-3)                # the last one, with the orientation kept
    assert f"{side} hand [0.450, 0.120, 1.100]" in fed(s)


def test_a_state_is_shown_once():
    pts = MAN.serve(G1D, "pipette", "short")["points"]
    st = Host().state()
    a = HW.shown(pts, st)
    assert HW.shown(pts, a)["hands"]["left"]["xyz"] == a["hands"]["left"]["xyz"] != st["hands"]["left"]["xyz"]
    assert "grip_off" not in str(SS.compact_state(a))


def test_older_measured_lines_say_after_which_turn_they_were_true(monkeypatch):
    t = "[robot calls] none\n[state] left hand a\n[state] right hand b\n[target] x stands at y"
    assert SS.dated(t, 7) == "[robot calls] none\n[state after turn 7] left hand a\n[state] right hand b\n[target after turn 7] x stands at y"
    assert SS.dated("[state] a", 2) == "[state after turn 2] a"
    monkeypatch.setenv("RUA_OLD_TURNS", "whole")
    s, _h = session([code("state()"), code("done()")])
    s.run()
    p = "\n".join(x for x in s.contents(["head"]) if isinstance(x, str))
    assert p.count("[state after turn 1] left hand") == 1 and p.count("\n[state] left hand") == 0


@pytest.mark.parametrize("cls,same,other,out", [("pipette", "pinch", "power", -1), ("pick", "power", "pinch", 1)])
@pytest.mark.parametrize("side", ["left", "right"])
def test_an_open_hand_that_arrived_says_where_the_other_closing_shape_would_close(side, cls, same, other, out):
    s, host = session([code(f"hand('{side}', 'open')", f"move('{side}', [0.5, 0.1, 1.2], fingers='forward', palm='{'right' if side == 'left' else 'left'}')"), code("done()")], Host(cls))
    s.run()
    line = next(x for x in fed(s).split("\n") if "1.200], fingers forward" in x and "move(" in x)
    y = 0.1 + out * (-0.018 if side == "left" else 0.018)                                    # further out from the palm = the way it faces (the pinch), nearer = the power
    assert f"; {same} would close at that point, {other} at [" in line and "tip at" not in line
    p = [float(c) for c in re.search(other + r" at \[([^]]*)\]", line)[1].split(",")]
    assert abs(p[1] - y) < 2e-3 and abs(p[2] - 1.2) < 1e-3 and abs(p[0] - 0.5) < 0.01
    s, _h = session([code(f"hand('{side}', 'pinch', 1)", f"move('{side}', [0.5, 0.1, 1.2], fingers='forward')"), code("done()")], Host(cls))
    s.run()
    assert "would close at" not in fed(s)


def test_the_manual_says_how_far_the_grip_points_of_the_shapes_are_apart():
    pt, t = MAN.serve(G1D, "pick", "short")["points"], MAN.serve(G1D, "pick", "short")["text"]
    assert f"pinch closes {1e3 * (pt['power'][2] - pt['pinch'][2]):.0f} mm further out from the palm" in t and pt["open"] == pt["power"]
    p2, t2 = MAN.serve(G1D, "pipette", "short")["points"], MAN.serve(G1D, "pipette", "short")["text"]
    assert "open and pinch have the same one, power closes 18 mm nearer the palm" in t2 and p2["open"] == p2["pinch"] != p2["power"] and "grip point (of power)" in t2
    assert f"{1e3 * (pt['power'][1] - pt['tip'][1]):.0f} mm toward the index finger" in t


def test_code_after_a_bare_tool_call_tag_is_read():
    from rua.host2 import sandbox as SB
    assert SB.extract_code("I try the left.\n<tool_call>\nr = move('left', [0.5, 0, 1])\nprint(r)") == "r = move('left', [0.5, 0, 1])\nprint(r)"
    assert SB.extract_code("<tool_call>\n<functionpython>\ndone()\n</function>\n</tool_call>") == "done()"
    for t in ("<tool_call>\n</function>\n</tool_call>", "<tool_call>\nI think the left hand is better", "no code at all", "<tool_call>\nr = move('left', [0.5,"):
        with pytest.raises(ValueError):
            SB.extract_code(t)


def test_the_pipettings_manual_says_the_tool_turns_with_the_hand():
    assert "A pipette in the hand turns with the hand" in MAN.serve(G1D, "pipette", "short")["text"] and "turns with the hand: it stays" not in MAN.serve(G1D, "pick", "short")["text"]


def test_how_open_a_hand_can_be_at_the_held_place(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    monkeypatch.setattr(F, "closing", lambda s: CL)
    monkeypatch.setattr(F, "shape_points", lambda s: MAN.serve(G1D, "pipette", "short")["points"])
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "reach_ways", lambda s, p: ({"left": ["palm right", "palm down", "fingers down"], "right": ["palm left"]}, 0.9))
    asked = []

    def openings(bs, hand, poses):
        asked.append((hand, sorted(poses)))
        return {"pinch": [0.04, 0.055, 0.075], "power": []} if hand == "right" else {"pinch": [], "power": []}
    s = NS(bs=None, ad=NS(openings=openings, TRIED_MM={"pinch": (40, 55, 75, 100, 126), "power": (60, 90)}))
    t = F.clear_open_line(s, [0.7, 0.0, 1.3], "the held place now")
    assert t.endswith("left hand (fingers forward with palm right or palm down): not in either shape; right hand (fingers forward with palm left): pinch open 40 to 75 mm.")
    assert [a for a, _ in asked] == ["left", "left", "right"]                    # 'fingers down' leaves the palm open: not said
    s.ad.openings = lambda bs, hand, poses: {"pinch": [0.04, 0.055, 0.075, 0.1, 0.126], "power": [0.06, 0.09]}
    assert F.clear_open_line(s, [0.7, 0.0, 1.3], "x") is None                    # nothing near: no line
    s.ad.openings = lambda bs, hand, poses: None
    assert F.clear_open_line(s, [0.7, 0.0, 1.3], "x") is None


def test_what_stands_in_the_way_in_is_said_as_that(monkeypatch):
    """'above it X from z 0.94 on, on its left X from y -0.27 on, on its right X from y -0.27 on' for a thing that stands in the line itself."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    monkeypatch.setattr(CL, "_skip", lambda inner, skip: set())
    monkeypatch.setattr(CL, "_rays", lambda w, d, far: (float(w[0]), tuple(float(c) for c in d)))
    vial = lambda x: 0.5 < x < 0.56                                      # it stands on the line there; the hood is 0.3 m over the line everywhere, the GC 20 mm to its right
    monkeypatch.setattr(CL, "first_other", lambda ray, sk: (0.0, "vial_2") if vial(ray[0]) else (0.3, "hood_1") if ray[1][2] > 0 else (0.02, "gc_1") if ray[1][1] < 0 else None)
    monkeypatch.setattr(F, "front_x", lambda sess: 0.1)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    t = F.way_in_line(NS(inner=None), [("the place", (0.8, 0.0, 1.0))])
    assert "to the place (y 0.00, z 1.00): in the way itself vial_2 (at x 0.51 to 0.55), above it hood_1 from z 1.30 on" in t and t.count("vial_2") == 1
    assert "on its right gc_1 from y -0.02 on" in t


def test_the_next_place_of_a_held_tool_is_said_as_the_hands_xyz():
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "a", "to": "b", "done": 0, "loads": 1, "spilled": False,
         "off_mm": 180.0, "ml": 5.0, "at": [0.523, 0.253, 0.974], "end": "the tip's end", "lean": {"deg": 3, "about": None},
         "next": {"what": "draw", "in": "a", "way": [0.047, 0.002, 0.002], "hand_at": [0.602, 0.240, 1.300], "mouth": {"up_mm": -60.0, "off_mm": 30.0}}}
    t = NW.text(d)
    assert "the middle of the draw place in a is 47 mm ahead, 2 mm left, 2 mm higher of it; it is there with the right hand at [0.602, 0.240, 1.300], turned as now" in t
    assert t.endswith("; the tip's end is outside it, 60 mm below its rim")
    d["next"].update(over=True, hand_at=[0.601, 0.247, 1.395])                                          # s58 k96: beside the opening the number said is that of the way in, not of the place behind the wall
    t = NW.text(d)
    assert "higher of it; the tip's end is outside it, 60 mm below its rim; it is over the middle of the opening, 10 mm above the rim with the right hand at [0.601, 0.247, 1.395], turned as now" in t and "it is there" not in t
    d["next"].update(hand_ypr=[90, -35, 0])
    assert t.count("right hand at") == 1 and "10 mm above the rim, upright, with the right hand at [0.601, 0.247, 1.395], ypr [90, -35, 0]" in NW.text(d)
    d.update(done=1, next={"what": "back", "way": [0.2, 0.0, 0.0], "hand_at": [0.8, 0.0, 1.3]})
    assert "from the tool to its place in the stand: [+0.200, +0.000, +0.000]; the tool is in its place with the right hand at [0.800, 0.000, 1.300], turned as now" in NW.text(d)


def test_a_verb_the_scene_cannot_offer_takes_no_turn():
    """a pipetting without a tool plan was asked for all its turns, in every round again."""
    s, _h = session(["```python\ndone()\n```"])
    s.link.reward = lambda: {"phi": 0.0, "stage": "not_available", "terms": {}}
    r = s.run()
    assert r["turns"] == 0 and r["end"] == "not_available" and r["error"] is None and not r["actions"]
    s, _h = session(["```python\ndone()\n```"] * 9)
    s.link.reward = lambda: {"phi": 0.0, "stage": "reach", "terms": {}}
    assert s.run()["turns"] > 0


def test_a_tool_that_turned_in_the_grip_is_given_with_the_hand_that_sets_it_upright():
    """12-22, r57 k14: 35 deg after its shaft met the hot plate; three times 'fingers down', then lost."""
    q = HW.turned(None, "forward", "left")
    g, end = [0.518, 0.127, 1.344], [0.508, 0.001, 1.188]                                    # as the state and the [target] line of its turn 7 had them
    a = math.radians(35.0)
    k = {"deg": 35, "about": [1.0, 0.0, 0.0]}
    way = [0.010, 0.126, -0.167]
    xyz, ypr = NW.hand_for(g, q, k, 7.0, end, way)
    up = [g[i] - end[i] for i in range(3)]
    assert HW.mul([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]], up) == pytest.approx([xyz[i] - end[i] - way[i] for i in range(3)], abs=2e-3)
    assert abs(xyz[1] - (end[1] + way[1])) < 0.02 and xyz[2] == pytest.approx(1.021 + 0.2005, abs=4e-3)          # the hand over the tip: the tool is upright
    R0, R1 = HW.rot(q), HW.rot(HW.quat(HW.rot_ypr(*ypr)))
    assert [R1[i][0] for i in range(3)] == pytest.approx([R0[i][0] for i in range(3)], abs=0.02)                  # turned about its fingers' line: they still point forward
    assert NW.hand_for(g, q, {"deg": 5, "about": [1, 0, 0]}, 7.0, end, way) == ([0.528, 0.253, 1.177], None)       # within the bound: as it is
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "a", "to": "b", "done": 0, "loads": 1, "spilled": False,
         "off_mm": 180.0, "ml": 5.0, "at": end, "end": "the tip's end", "lean": k, "next": {"what": "draw", "in": "a", "way": way, "hand_at": xyz, "hand_ypr": ypr}}
    assert f"; it is there, upright, with the right hand at {NW.xyz(xyz)}, ypr {ypr}" in NW.text(d)


def test_a_tool_that_fell_goes_back_to_its_stand_from_the_next_station_too(monkeypatch):
    """12-22, ester k 94 -> 96: the failed pipetting ends at the far bottle's station; the helper stood there already and left the pipette on the floor where it fell."""
    from rua.host2.labtask import assist as A

    now = {"tool_p": [0.1, 0.0, 0.3, 0, 0, 0, 1], "far_item": [9.0, 9.0, 1.0, 0, 0, 0, 1]}
    then = {"tool_p": [0.7, 0.2, 1.3, 0, 0, 0, 1], "far_item": [9.0, 9.5, 1.0, 0, 0, 0, 1]}
    sc = type("Sc", (dict,), {})({n: NS(data=NS(root_link_pose_w=[p])) for n, p in now.items()})
    sc.rigid_objects, sc.env_origins = dict(sc), [[0.0, 0.0, 0.0]]
    inner, wrote = NS(env=NS(scene=sc), dt=0.01, hold=lambda s: None, env_index=0), {}
    port = NS(_inner=lambda: inner)
    monkeypatch.setattr(A, "_t", lambda x: x)
    monkeypatch.setattr(A, "_god", lambda: (NS(_write_pose=lambda i, n, p, q: wrote.update({n: p})), None, NS(_detach=lambda *a: None, _seat=lambda *a: None)))
    monkeypatch.setattr(A, "_parts", lambda i: [])
    monkeypatch.setattr(A, "_body_xy", lambda port: (0.0, -3.5))                                     # the body stands at the next station, 3.5 m along
    assert A.put_back(port, {"poses": then, "parts": {}})["items"] == [] and not wrote                 # what it was: nothing within reach of THIS station
    r = A.put_back(port, {"poses": then, "parts": {}, "xy": [0.0, 0.0]})                               # where the body stood when the verb opened
    assert [x["item"] for x in r["items"]] == ["tool_p"] and wrote["tool_p"] == pytest.approx((0.7, 0.2, 1.3))


def test_an_opening_is_said_with_the_value_that_asks_for_it():
    """12-22, r30 k185: 'pinch open 40 to 55 mm' was set as value 0.5 = 94 mm, with both hands."""
    from rua.host2.bodies import G1D

    b = G1D.__new__(G1D)
    assert b.open_words("pinch", [0.040, 0.055]) == "pinch open 40 to 55 mm (value -0.37 to -0.13)"
    assert b.open_words("power", [0.177]) == "power open 177 mm (value 1.00)"
    o = {"status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_index_0_link", "depth_mm": 40, "thing": "tool_x"}, "clear_open": {"pinch": [0.040, 0.055], "power": []},
         "clear_words": [b.open_words("pinch", [0.040, 0.055])]}
    assert "; there the hand stands clear in the shape pinch open 40 to 55 mm (value -0.37 to -0.13)" in SS.say({"control": "move", "hand": "right", "xyz": [0.7, 0, 1.3]}, o)


def test_done_behind_a_robot_call_in_one_block_is_a_setting(monkeypatch):
    """12-22: 126 of run1's 1281 verbs ended before their last turn by a done() in the block of a robot call; 5 of them were done."""
    talk = [code("move('right', [0.4, -0.1, 1.0])", "done()"), code("move('right', [0.5, -0.1, 1.0])", "done()"), code("done()")]
    monkeypatch.setenv("RUA_DONE_ALONE", "0")
    s, _h = session(talk)
    assert s.run()["turns"] == 2                                                         # as before: the first done() comes before any outcome was read, the second one counts
    monkeypatch.delenv("RUA_DONE_ALONE")                                                 # on by default
    s, _h = session(talk)
    assert "It counts in a block\n  without a robot call, or on the last turn." in s.system()
    r = s.run()
    assert r["turns"] == 3 and r["done_called"]
    assert "done(): left out" in str(s.items) and "the outcome of this block's robot call(s) has not been read yet" in str(s.items)
