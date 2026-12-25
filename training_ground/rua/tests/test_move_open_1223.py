"""HOST2_MOVE_OPEN: move(.., shape=.., value=..) is hand(..) and then move(..), in every body; the old call is unchanged."""
import copy
import importlib
import math
import subprocess
import sys

import pytest

from rua.bodies._twohand import contract as TC
from rua.host2 import step_session as SS

PTS = {"power": [0.12, 0.0, 0.0], "pinch": [0.14, 0.02, 0.0], "tip": [0.15, 0.02, 0.0]}
HAND = {"xyz": [0.4, 0.2, 1.1], "quat_xyzw": [0, 0, 0, 1.0], "ypr_deg": [0, 0, 0], "shape": "open", "opening_m": 0.177, "holding": None}
STATE = {"hands": {"left": HAND, "right": dict(HAND, xyz=[0.4, -0.2, 1.1])}, "base": {"station": "bench", "u_m": 0.0, "v_m": 0.1, "yaw_deg": 0.0}, "posture": {"height_m": 0.1, "lean_deg": 0.0, "turn_deg": 0.0}}


class Client:
    """A stand-in robot: keeps the shape it was told, comes to where it is sent."""

    def __init__(self, state, refuse=()):
        self.st, self.got, self.refuse = copy.deepcopy(state), [], refuse

    def get(self, path):
        return {}

    def post(self, path, body=None):
        if path != "/rua/act":
            return {}
        a = body["action"]
        self.got.append(a)
        h = self.st["hands"][a["hand"]]
        if a["control"] in self.refuse:
            return {"outcome": {"status": "refused", "reason": "IK_UNREACHABLE", "steps": 0}, "state": copy.deepcopy(self.st)}
        if a["control"] == "hand":
            h.update(shape=a["shape"], opening_m=0.05)
        if a["control"] == "move":
            h["xyz"] = a["xyz"]
        return {"outcome": {"status": "reached", "steps": 5}, "state": copy.deepcopy(self.st)}


@pytest.fixture(params=[False, True])
def on(request, monkeypatch):
    monkeypatch.setattr(TC, "MOVE_OPEN", request.param)
    monkeypatch.setattr(TC, "FIELDS", dict(TC.FIELDS, move=(TC.FIELDS["move"] - {"shape", "value"}) | ({"shape", "value"} if request.param else set())))
    return request.param


def play(code, state=STATE, **kw):
    link = SS.HostLink.__new__(SS.HostLink)
    link.c, link.ep = Client(state, **kw), "E"
    s = SS.StepSession(link, {"verb_class": "pick", "instruction": "Pick it up.", "facts": "F", "state": state}, SS.StandIn([f"```python\n{code}\n```"]), turns=1,
                       manual={"text": "M", "controls": {"move": "the hand's grip point goes to xyz while the hand turns to fingers / palm (or the angles). use: x"}, "points": PTS})
    s.run()
    return s, link.c.got, [x["text"] for x in s.items if x["kind"] == "result"][-1]


def test_the_opening_goes_first_and_the_grip_point_is_that_shapes(on):
    s, got, told = play("r = move('left', [0.5, 0.1, 1.0], fingers='forward', palm='right', shape='pinch', value=0.2)\nprint(r['status'])")
    if not on:
        assert [a["control"] for a in got] == ["move"] and "shape, value left out" in told
        return
    assert [a["control"] for a in got] == ["hand", "move"] and got[0]["shape"] == "pinch" and got[0]["value"] == 0.2
    assert "shape" not in got[1] and "value" not in got[1]
    assert "1. hand(" in told and "2. move(" in told and "left out" not in told
    _s, two, _t = play("hand('left', 'pinch', 0.2)\nmove('left', [0.5, 0.1, 1.0], fingers='forward', palm='right')")
    from rua.host2.shape_place import LEAVING
    assert got[0].pop("note") == LEAVING and LEAVING not in told and "note" not in two[0]      # (an earlier check: the hand is not brought back to the place it leaves; a hand() of the model's own is)
    assert two == got                                                    # else the very same two actions as the two calls


@pytest.mark.parametrize("code", ["move('left', [0.5, 0.1, 1.0], fingers='forward', palm='right')", "move('left', [0.5, 0.1, 1.0], 0, 90, 0)", "move('left', {'xyz': [0.5, 0.1, 1.0], 'yaw_deg': 0})"])
def test_the_old_call_is_unchanged(on, code):
    _s, got, told = play(code)
    assert [a["control"] for a in got] == ["move"] and "shape" not in told.split("\n")[0]


@pytest.mark.parametrize("more,shape,value", [("shape='power'", "power", 1.0), ("value=-0.13", "power", -0.13), ("shape='Tip', value=-1", "tip", -1.0), ("shape='open'", "open", None)])
def test_what_is_left_out(on, more, shape, value):
    if on:
        _s, got, _t = play(f"move('right', xyz=[0.5, -0.1, 1.0], {more})")
        assert [a["control"] for a in got] == ["hand", "move"] and got[0]["shape"] == shape and got[0].get("value") == value and got[0]["hand"] == "right"


def test_in_one_dict(on):
    if on:
        _s, got, _t = play("move('left', {'xyz': [0.5, 0.1, 1.0], 'shape': 'pinch', 'value': 0.2})")
        assert [a["control"] for a in got] == ["hand", "move"]


def test_a_hand_that_holds_something_keeps_it(on):
    st = copy.deepcopy(STATE)
    st["hands"]["left"].update(holding="vial_1", shape="pinch", opening_m=0.012)
    _s, got, told = play("move('left', [0.5, 0.1, 1.0], shape='pinch', value=1)", st)
    assert [a["control"] for a in got] == ["move"]
    assert ("has vial_1 in it: it keeps its grip" in told) == on


def test_it_counts_as_two_robot_calls(on):
    s, _g, _t = play("move('left', [0.5, 0.1, 1.0], shape='pinch', value=0.2)")
    assert len(s.actions) == (2 if on else 1)


def test_without_a_place_it_is_a_hand_call_as_before(on):
    _s, got, _t = play("move('left', shape='pinch', value=0.2)")
    assert [a["control"] for a in got] == ["hand"]


def test_the_text(on):
    s, _g, _t = play("hold(5)")
    t = s.system()
    line = next(l for l in t.split("\n") if l.startswith("- move("))
    assert ("[fingers, palm, shape, value, yaw_deg" in line) == on and (SS.OPEN_WORDS in line) == on and line.endswith("use: x")


def test_no_body_is_sent_a_shape_in_a_move(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import spec as S
    monkeypatch.setattr(TC, "FIELDS", dict(TC.FIELDS, move=TC.FIELDS["move"] | {"shape", "value"}))
    with pytest.raises(TC.ContractError, match="hand action before it"):
        TC.validate_action({"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.0], "shape": "pinch"}, S.SPEC)


@pytest.mark.parametrize("body", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_both_manuals_have_the_sentence_it_goes_behind(body):
    M = importlib.import_module(f"rua.bodies.{body}.manual")
    assert "(or the angles)." in M.CONTROLS_SHORT["move"]
    a = SS.opens_first(M.CONTROLS_SHORT["move"])
    assert a.index(SS.OPEN_WORDS) == a.index("(or the angles).") + len("(or the angles).") and a.replace(SS.OPEN_WORDS, "") == M.CONTROLS_SHORT["move"]


@pytest.mark.parametrize("v,want", [(None, False), ("0", False), ("1", True)])
def test_the_switch(v, want):
    import os
    env = {k: x for k, x in os.environ.items() if k != "HOST2_MOVE_OPEN"}
    if v is not None:
        env["HOST2_MOVE_OPEN"] = v
    r = subprocess.run([sys.executable, "-c", "from rua.host2 import step_session as S; print(S.short_signature('move'))"], env=env, capture_output=True, text=True, timeout=60)
    assert ("shape, value" in r.stdout) == want, r.stderr[-400:]


def test_the_facts_say_an_opening_in_the_words_move_takes(monkeypatch):
    """the words of the facts and of the call are the same ones; without the switch nothing changes."""
    from rua.host2 import first_text as FT
    said = "right hand, yaw_deg 45, pitch_deg 0, roll_deg 90, power open 86 mm (value -0.03), grip point at [0.690, 0.369, 0.962]; pinch open 40 mm (value -0.37) or 65 to 70 mm (value 0.03 to 0.11) or 100 to 126 mm (value 0.59 to 1.00) at z 1.020; tip at z 1.037."
    monkeypatch.delenv("HOST2_MOVE_OPEN", raising=False)
    assert FT.opening_words(said) == said
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    now = "right hand, yaw_deg 45, pitch_deg 0, roll_deg 90, shape power, value -0.03 (86 mm open), grip point at [0.690, 0.369, 0.962]; shape pinch, value -0.37 (40 mm open) or value 0.03 to 0.11 (65 to 70 mm open) or value 0.59 to 1.00 (100 to 126 mm open) at z 1.020; tip at z 1.037."
    assert FT.opening_words(said) == now and FT.opening_words(now) == now
    doors = "shape power at value -0.03 (86 mm open) or 100 to 126 mm (value 0.59 to 1.00)"
    assert FT.opening_words(doors) == "shape power at value -0.03 (86 mm open) or value 0.59 to 1.00 (100 to 126 mm open)"
    assert FT.message(["== FACTS ==\n- " + said, "== THE START =="], "", {}, how=1)[0].endswith(now)


def test_a_door_s_bar_between_the_digits_is_not_let_go_of():
    from rua.host2 import step_session as SS
    notes = []
    kw = {"shape": "power", "value": 1.0, "fingers": "left"}
    assert SS.opening_of(kw, "left", {"hands": {"left": {"between": "its door's grip"}}}, notes) is None and kw == {"fingers": "left"} and "it keeps its grip" in notes[0]
    assert SS.opening_of({"shape": "tip"}, "left", {"hands": {"left": {}}}, []) == ("left", "tip", 1.0)


def test_a_tip_s_one_opening_is_no_early_touch(monkeypatch):
    from rua.skills import _early_touch as ET
    monkeypatch.setenv("HOST2_EARLY_TOUCH", "1")
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    assert ET.sentence(["tip open 50 mm (value 1.00) at z 0.965", "nip open 46 mm (value 1.00)"], 0.012, "vial_2ml_6") == ""
    assert ET.early(["pinch open 100 to 126 mm (value 0.59 to 1.00) at z 0.965", "tip open 50 mm (value 1.00)"], 0.030) == [100]
    monkeypatch.delenv("HOST2_MOVE_OPEN")
    assert ET.early(["tip open 50 mm (value 1.00)"], 0.012) == [50]


def test_angles_shape_and_opening_stand_as_one_call_s_words(monkeypatch):
    from rua.host2 import first_text as FT
    said = "a hand stands clear at: Either hand: yaw_deg 0, pitch_deg 15, roll_deg -90: pinch open 65 to 70 mm (value 0.07) at z 1.020. Right hand also: yaw_deg 30, pitch_deg 0, roll_deg 0: tip open 50 mm (value 1.00) at z 1.031, nip open 46 mm (value 1.00) at z 1.029."
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    assert FT.opening_words(said) == ("a hand stands clear at: Either hand: yaw_deg 0, pitch_deg 15, roll_deg -90, shape pinch, value 0.07 (65 to 70 mm open) at z 1.020. "
                                      "Right hand also: yaw_deg 30, pitch_deg 0, roll_deg 0, shape tip, value 1.00 (50 mm open) at z 1.031, shape nip, value 1.00 (46 mm open) at z 1.029.")
    monkeypatch.setenv("HOST2_MOVE_OPEN", "0")
    assert FT.opening_words(said) == said
