"""HOST2_ASKED_GOAL: after a move made again to the nearest place, what the policy's code gets gives the distance to the goal asked, as the call's line does; after a turn made in part, the
angle asked and the angle made."""
import re

import pytest

from rua.host2 import asked_goal as AG
from rua.host2 import step_session as SS

AT, ASKED = [0.748, -0.170, 1.082], [0.790, -0.176, 1.084]          # next_g4's rehearsal, lab 2, k 148, turn 2: 42.5 mm
NEAR = [0.7484, -0.170, 1.082]


def state(xyz):
    return {"base": {"station": "s", "u_m": 0.0, "v_m": 0.0}, "calls_left": 60, "hands": {h: {"xyz": p, "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "open", "opening_mm": 177}
                                                                                              for h, p in (("left", [0.27, 0.2, 1.15]), ("right", list(xyz)))}}


MOVE = "r = move('right', [0.790, -0.176, 1.084])\nprint(r['status'], r['reason'], r['message'], '|', r['pos_err_mm'])"


def feedback(monkeypatch, sw, second, first=None, code=MOVE):
    """One block with one move through the real session: the text the model gets, and the actions the host got."""
    (monkeypatch.delenv if sw is None else monkeypatch.setenv)("HOST2_ASKED_GOAL", *(() if sw is None else (sw,)), **({"raising": False} if sw is None else {}))
    for k in ("HOST2_PLAIN_MESSAGE", "HOST2_MESSAGE_NAMES", "RUA_MOVE_PART"):
        monkeypatch.delenv(k, raising=False)
    st, got = state(AT), []

    class Link:
        ep, base = "e", "x"

        def act(self, action):
            if action.get("control") not in ("move", "turn"):
                return {"outcome": {"control": action["control"], "status": "done"}, "state": st}
            got.append(action)
            if len(got) == 1 and first is not False:
                return {"outcome": first or {"control": "move", "status": "refused", "reason": "IK_UNREACHABLE", "message": "no joint solution", "ik_best_mm": 42.0, "ik_best_deg": 0.0, "ik_best_xyz": NEAR}, "state": st}
            return {"outcome": dict({"control": "move", "hands": {"right": {"xyz": AT}}, "pos_err_mm": 0.4, "rot_err_deg": 0.0}, **second), "state": st}

        def __getattr__(self, k):
            return lambda *a, **kw: {}

    ses = SS.StepSession(Link(), {"step_task": "t/v1/pick", "verb_class": "pick", "instruction": "Pick up a.", "facts": "- a", "state": st},
                         SS.StandIn([f"```python\n{code}\n```", "```python\ndone()\n```"]),
                         out_dir=None, log=lambda *a: None, eyes=None)
    try:
        ses.run()
    except Exception:  # noqa: BLE001 - the judge's part needs a host; the block has run by then
        pass
    return next(x["text"] for x in ses.items if x["kind"] == "result"), got


REACHED = {"status": "reached", "message": "reached: 0.4 mm / 0.0 deg from the goal; went around tool_rack_analysis (+0.11 m)"}


def test_the_printed_distance_is_the_line_s(monkeypatch):
    fb, got = feedback(monkeypatch, "1", REACHED)
    out, calls = fb.split("[robot calls]")
    assert len(got) == 2 and got[1]["xyz"] == NEAR                        # it was made again
    said, line = re.search(r"([\d.]+) mm / [\d.]+ deg from the goal", out), re.search(r"(\d+) mm from the goal", calls)
    assert "stopped end_of_reach" in out and "reached:" not in out and said and line and said[1] == line[1] == "42"
    assert "as near as the hand gets to that pose from here: 42 mm / 0.0 deg from the goal; went around tool_rack_analysis (+0.11 m) | 42.4" in out


@pytest.mark.parametrize("sw", (None, "0"))
def test_off_it_is_as_before(monkeypatch, sw):
    out = feedback(monkeypatch, sw, REACHED)[0].split("[robot calls]")[0]
    assert "stopped end_of_reach reached: 0.4 mm / 0.0 deg from the goal; went around tool_rack_analysis (+0.11 m) | 0.4" in out


def test_the_line_is_the_same_on_and_off(monkeypatch):
    a, b = (feedback(monkeypatch, sw, REACHED)[0].split("[robot calls]")[1] for sw in ("0", "1"))
    assert a == b


def test_another_end_of_the_second_move(monkeypatch):
    """It met no progress on its way to the nearest place: the words stay, the distance is the one to the goal asked."""
    fb = feedback(monkeypatch, "1", {"status": "stopped", "reason": "no_progress", "message": "no progress: the hand stays 6.0 mm / 1.2 deg from the goal (less than 1 mm gained in 60 steps)"})[0]
    assert all("no progress: the hand stays 42 mm / 1.2 deg from the goal (less than 1 mm gained in 60 steps)" in part for part in fb.split("[robot calls]"))        # printed, and in the line


def test_a_message_without_a_distance_stays(monkeypatch):
    m = "in the way: tube_15ml_1; no way around was found; it stopped clear of it"
    assert m in feedback(monkeypatch, "1", {"status": "stopped", "reason": "in_the_way", "message": m})[0].split("[robot calls]")[0]


def test_a_move_not_made_again_stays(monkeypatch):
    fb, got = feedback(monkeypatch, "1", {"status": "reached", "message": "reached: 0.4 mm / 0.0 deg from the goal"}, first=False)
    assert len(got) == 1 and "reached None reached: 0.4 mm / 0.0 deg from the goal | 0.4" in fb
    far = {"control": "move", "status": "refused", "reason": "IK_UNREACHABLE", "message": "no joint solution: it ends 90 mm / 0.0 deg from the goal", "ik_best_mm": 90.0, "ik_best_deg": 0.0, "ik_best_xyz": NEAR}
    fb, got = feedback(monkeypatch, "1", REACHED, first=far)              # too far off: refused, nothing moved, the first answer's own number is right
    assert len(got) == 1 and "90 mm / 0.0 deg from the goal" in fb


def test_only_the_two_change(monkeypatch):
    monkeypatch.setenv("HOST2_ASKED_GOAL", "1")
    out = {"status": "stopped", "reason": "end_of_reach", "message": REACHED["message"], "pos_err_mm": 0.4, "rot_err_deg": 0.0, "steps": 12, "hands": {"right": {"xyz": AT}}}
    was = dict(out)
    new = AG.plain(out, {"hand": "right", "xyz": ASKED}, NEAR)
    assert out == was and {k for k in was if was[k] != new[k]} == {"message", "pos_err_mm"}
    assert AG.plain(out, {"hand": "right", "xyz": ASKED}, None) is out


# ------------------------------------------------------------------------------------------------- a turn made in part
TURN = "r = turn('right', [0, 0, 1], -90)\nprint(r['status'], r['reason'], r['message'], '|', r['commanded_deg'], r['turned_deg'])\nprint(r)"
SHORT = {"control": "turn", "status": "refused", "reason": "IK_UNREACHABLE", "message": "the joints allow 65 deg of that turn", "reachable_deg": 65.4}
PART = {"control": "turn", "status": "reached", "message": "turned -65.0 deg (commanded -65)", "turned_deg": -65.04, "commanded_deg": -65}


@pytest.mark.parametrize("one_word", (False, True))
def test_a_turn_made_in_part_says_both(monkeypatch, one_word):
    fb, got = feedback(monkeypatch, "1", dict(PART, **({"one_word": {}} if one_word else {})), first=SHORT, code=TURN)
    out, calls = fb.split("[robot calls]")
    assert [a["angle_deg"] for a in got] == [-90, -65]                    # asked, made
    assert "stopped joint_limit turned -65.0 of the -90 deg asked (-65 of them commanded) | -90 -65.04" in out
    assert "(commanded -65)" not in out and out.count("of the -90 deg asked") == 2          # printed whole it says so too
    assert "turned -65 deg of the -90 deg asked" in calls and calls.count("deg asked") == 1


def test_a_turn_stopped_within_its_part(monkeypatch):
    m = "step cap: 2400 steps used; the hand is 32.0 mm / 4.3 deg from the goal; turned -18.7 of -65 deg"
    out = feedback(monkeypatch, "1", dict(PART, status="stopped", reason="step_cap", message=m, turned_deg=-18.73), first=SHORT, code=TURN)[0].split("[robot calls]")[0]
    assert "turned -18.7 of the -90 deg asked (-65 of them commanded)" in out and "of -65 deg" not in out


def test_turn_off_it_is_as_before_and_the_line_never_changes(monkeypatch):
    a, b = (feedback(monkeypatch, sw, PART, first=SHORT, code=TURN)[0].split("[robot calls]") for sw in ("0", "1"))
    assert "stopped joint_limit turned -65.0 deg (commanded -65) | -65 -65.04" in a[0] and a[1] == b[1]


def test_a_whole_turn_stays(monkeypatch):
    whole = dict(PART, message="turned -90.0 deg (commanded -90)", turned_deg=-90.0, commanded_deg=-90)
    fb, got = feedback(monkeypatch, "1", whole, first=False, code=TURN)
    assert len(got) == 1 and "reached None turned -90.0 deg (commanded -90) | -90 -90.0" in fb


def test_the_kept_turn_is_not_touched(monkeypatch):
    monkeypatch.setenv("HOST2_ASKED_GOAL", "1")
    out = dict(PART, status="stopped", reason="joint_limit", part_deg=-65.0)
    was = dict(out)
    new = AG.turned(out, {"angle_deg": -90})
    assert out == was and {k for k in was if was[k] != new[k]} == {"message", "commanded_deg"}
    other = dict(out, message="turned 12.0 of 40 deg")                    # another number than the part: not this turn's own count
    assert AG.turned(other, {"angle_deg": -90})["message"] == other["message"]


# ------------------------------------------------------------------------------------------------- value 2: the end of the part is not the goal
def test_steps_used_up_within_a_part_name_the_end_of_the_part(monkeypatch):
    m = "step cap: 2400 steps used; the hand is 32.0 mm / 4.3 deg from the goal; turned -18.7 of -65 deg"
    second = dict(PART, status="stopped", reason="step_cap", message=m, turned_deg=-18.73)
    a, b = (feedback(monkeypatch, sw, second, first=SHORT, code=TURN)[0].split("[robot calls]") for sw in ("1", "2"))
    assert "4.3 deg from the goal" in a[0] and "4.3 deg from the goal" in a[1]
    for t in b:                                                            # what the code prints and the call's line say the same
        assert "the hand is 32.0 mm / 4.3 deg from the end of the -65 deg commanded" in t and "from the goal" not in t
    assert "turned -18.7 of the -90 deg asked (-65 of them commanded)" in b[0] and b[1] == a[1].replace("from the goal", "from the end of the -65 deg commanded")


def test_value_2_does_all_that_1_does_and_leaves_whole_calls(monkeypatch):
    assert feedback(monkeypatch, "2", REACHED)[0] == feedback(monkeypatch, "1", REACHED)[0]
    m = "step cap: 2400 steps used; the hand is 32.0 mm / 4.3 deg from the goal; turned -18.7 of -90 deg"
    whole = dict(PART, status="stopped", reason="step_cap", message=m, turned_deg=-18.7, commanded_deg=-90)
    fb = feedback(monkeypatch, "2", whole, first=False, code=TURN)[0]
    assert fb == feedback(monkeypatch, "1", whole, first=False, code=TURN)[0] and "4.3 deg from the goal" in fb
