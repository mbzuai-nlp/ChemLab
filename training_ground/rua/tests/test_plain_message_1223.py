"""HOST2_PLAIN_MESSAGE (found by an earlier check): r['message'] and r['contact_with'] as the policy's code gets them name things as the call's own line does.  Messages from run4 and the rehearsal."""
import pytest

from rua.host2 import plain_message as PM
from rua.host2 import step_session as SS

ROOM = "the bench or another fixed part of the room"


@pytest.fixture
def on(monkeypatch):
    for k in ("HOST2_PLAIN_MESSAGE", "HOST2_TRUE_WORDS", "HOST2_ONE_WORD", "HOST2_ROOM_LOOSE"):
        monkeypatch.setenv(k, "1")


CASES = (
    ("at the goal the head would be 48 mm inside Colliders/cav_drawn_hoodstand_1; it stopped clear of it", f"at the goal the head would be 48 mm inside {ROOM}; it stopped clear of it"),
    ("went around Colliders/l6flat_cav_drawn_O1a_9000_0, Colliders/cav_drawn_O1a (+0.20 m); at the goal the left hand thumb 2 would be 15 mm inside pad_analysis_pad_P4",
     f"went around {ROOM} (+0.20 m); at the goal the end of the left thumb would be 15 mm inside analysis_pad:P4"),
    ("in the way: collision_6/geo; no way around was found; it stopped clear of it", f"in the way: {ROOM}; no way around was found; it stopped clear of it"),
    ("reached: 0.0 mm / 0.0 deg from the goal; went around magritek_spinsolve80, magritek_spinsolve80/bore_wall_d, magritek_spinsolve80/bore_floor (+0.37 m)",
     "reached: 0.0 mm / 0.0 deg from the goal; went around magritek_spinsolve80 (+0.37 m)"),
    ("in the way: Articulations_Equipment_parr_4591/Geometry/base_link/vessel; no way", "in the way: parr_4591; no way"),
    ("the left arm met Dressing/mouse_white_01 (largest force on: hand_palm): the contact force on it is 21.4 N", None))


@pytest.mark.parametrize("raw,said", CASES)
def test_words(on, raw, said):
    got = PM.text(raw, SS.thing)
    assert "/" not in got.replace("mm / 0.0 deg", "") and (said is None or got == said)
    assert PM.text(got, SS.thing) == got                              # said twice: the same


@pytest.mark.parametrize("s", ("reached: 0.1 mm / 0.0 deg from the goal", "right closed/away", "2.5 N/mm, 0.15 m/s", "yaw and/or pitch", "stopped 12 mm above bottle_100ml_1", "1/3 of the way"))
def test_words_that_are_no_scene_names_stay(on, s):
    assert PM.text(s, SS.thing) == s


def test_only_the_copy_changes(on):
    out = {"status": "stopped", "reason": "goal_inside", "message": CASES[0][0], "contact_with": "Colliders/B_0", "contact_at": [0.1, 0.2, 0.3], "measured_opening_m": 0.05, "steps": 12}
    was = dict(out); new = PM.plain(out, SS.thing)
    assert out == was and new["contact_with"] == ROOM and {k: v for k, v in new.items() if k not in ("message", "contact_with")} == {k: v for k, v in was.items() if k not in ("message", "contact_with")}
    assert str(SS.Outcome(new)) == str(SS.Outcome(was))  # noqa: S101 - printed whole it already had the thing's own name


def test_off_nothing_changes(monkeypatch):
    monkeypatch.delenv("HOST2_PLAIN_MESSAGE", raising=False)
    out = {"message": CASES[0][0]}
    assert PM.plain(out, SS.thing) is out


def test_no_function_hides_a_function_of_the_file_it_calls():
    """12-23 23:48 to 23:59 (the mistake, found and mended by an earlier check): `PM.plain(out, thing)` stood in a method with a local `thing = lets_go(..)` in another branch, so python took the name for the
    local one and EVERY robot call of the live driver ended in UnboundLocalError, with the switch at 0 as well."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(SS.__file__).read_text())
    own = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            kept = {x.id for x in ast.walk(f) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)} & own
            used = {x.func.id for x in ast.walk(f) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)} | {
                a.id for x in ast.walk(f) if isinstance(x, ast.Call) for a in x.args if isinstance(a, ast.Name)}
            assert not (kept & used & {"thing"} and any(isinstance(x, ast.Call) and getattr(x.func, "attr", "") == "plain" for x in ast.walk(f))), f.name


@pytest.mark.parametrize("sw", ("0", "1"))
def test_a_robot_call_goes_through_the_session(monkeypatch, sw):
    """One block with a real call: its outcome comes back, whatever the switch."""
    monkeypatch.setenv("HOST2_PLAIN_MESSAGE", sw)
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    state = {"base": {"station": "s", "u_m": 0.0, "v_m": 0.0}, "calls_left": 60, "hands": {h: {"xyz": [0.27, y, 1.15], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "open", "opening_mm": 177} for h, y in (("left", 0.2), ("right", -0.2))}}
    raw = "at the goal the head would be 48 mm inside Colliders/cav_drawn_hoodstand_1; it stopped clear of it"

    class Link:
        ep, base = "e", "x"

        def act(self, action):
            return {"outcome": {"control": action["control"], "status": "stopped", "reason": "goal_inside", "message": raw}, "state": state}

        def __getattr__(self, k):
            return lambda *a, **kw: {}

    ses = SS.StepSession(Link(), {"step_task": "t/v1/pick", "verb_class": "pick", "instruction": "Pick up a.", "facts": "- a", "state": state},
                         SS.StandIn(["```python\nr = move('right', [0.5, -0.2, 1.0])\nprint(r['message'])\n```", "```python\ndone()\n```"]), out_dir=None, log=lambda *a: None, eyes=None)
    try:
        ses.run()
    except Exception:  # noqa: BLE001 - the judge's part needs a host; the block has run by then
        pass
    fb = next(x["text"] for x in ses.items if x["kind"] == "result")
    assert "UnboundLocalError" not in fb and "would be 48 mm inside" in fb
    assert (ROOM in fb.split("[robot calls]")[0]) == (sw == "1"), fb[:400]
