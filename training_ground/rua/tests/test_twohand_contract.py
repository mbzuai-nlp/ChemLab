"""The two-handed bodies' action contract (rua/bodies/_twohand/contract.py), checked with a made-up Spec (no body's numbers)."""
import pytest

from rua.bodies._twohand import contract as C

SPEC = C.Spec(
    name="test_body", frame_origin="test", xyz_bounds=((-0.5, 1.5), (-1.0, 1.0), (0.0, 2.2)),
    grasp_point={h: {"link": f"{h}_palm", "xyz": (0.1, 0.0, 0.0)} for h in C.HANDS},
    shapes={"open": {"what": "flat", "aperture_max_m": None}, "power": {"what": "wrap", "aperture_max_m": 0.10}},
    finger_joints={h: {f"{h}_index_0": (-1.5, 0.0)} for h in C.HANDS}, fingertips=("index", "thumb"),
    posture={"height_m": (0.0, 0.42), "lean_deg": (0.0, 90.0), "turn_deg": (-150.0, 150.0)},
    press_force_range_n=(1.0, 20.0), press_force_default_n=10.0, base_v_range_m=(-0.6, 0.06), base_v_default_m=0.06, base_yaw=True,
    move_speed_range_m_s=(0.01, 0.30))


def ok(a):
    return C.validate_action(a, SPEC)


def bad(a, word):
    with pytest.raises(C.ContractError) as e:
        C.validate_action(a, SPEC)
    assert word in str(e.value), str(e.value)


def test_every_control_has_fields_and_a_minimal_action():
    assert set(C.FIELDS) == set(C.REQUIRED) == set(C.CONTROLS)
    minimal = {
        "move": {"hand": "left", "xyz": [0.4, 0.2, 1.0]},
        "move_both": {"left": {"xyz": [0.4, 0.2, 1.0]}, "right": {"xyz": [0.4, -0.2, 1.0], "yaw_deg": 10}},
        "hand": {"hand": "right", "shape": "power"}, "fingers": {"hand": "left", "q": {"left_index_0": -0.5}},
        "posture": {"height_m": 0.2}, "tuck": {}, "base": {"station": "bench_a", "u_m": 1.0},
        "press": {"hand": "right", "xyz": [0.4, 0.0, 1.0], "axis": [2, 0, 0]},
        "turn": {"hand": "right", "axis": [0, 0, 1], "angle_deg": 90},
        "actuate": {"hand": "right", "tool": "pipette", "action": "draw"}, "hold": {"steps": 10}, "done": {}}
    assert set(minimal) == set(C.CONTROLS)
    for c, a in minimal.items():
        out = ok({"control": c, **a})
        assert out["control"] == c and out["note"] == ""
        assert set(out) - {"control", "note"} <= C.FIELDS[c]


def test_defaults():
    assert ok({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0]})["use"] == "whole"
    assert ok({"control": "hand", "hand": "left", "shape": "power"})["value"] == 1.0
    assert "value" not in ok({"control": "hand", "hand": "left", "shape": "open"})
    p = ok({"control": "press", "hand": "left", "xyz": [0.4, 0.2, 1.0], "axis": [0, 0, -3]})
    assert p["axis"] == [0.0, 0.0, -1.0] and p["finger"] == "index" and p["force_n"] == 10.0
    assert ok({"control": "posture", "lean_deg": 30})["keep_hands"] is False
    assert ok({"control": "tuck"})["hand"] == "both" and ok({"control": "tuck", "hand": "left"})["hand"] == "left"
    assert "quat_xyzw" not in p and "yaw_deg" not in p
    assert ok({"control": "press", "hand": "left", "xyz": [0.4, 0.2, 1.0], "axis": [1, 0, 0], "roll_deg": 90})["roll_deg"] == 90.0
    assert ok({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "pitch_deg": 90}) ["yaw_deg"] == 0.0


def test_refusals_say_what_is_wrong():
    bad({"control": "grip"}, "control must be one of")
    bad({"control": "move", "xyz": [0.4, 0.2, 1.0]}, "needs ['hand']")
    bad({"control": "move", "hand": "both", "xyz": [0.4, 0.2, 1.0]}, "hand must be one of")
    bad({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 3.0]}, "xyz.z")
    bad({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "gripper": 1}, "does not take ['gripper']")
    bad({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "quat_xyzw": [0, 0, 0, 1], "yaw_deg": 5}, "not both")
    bad({"control": "move_both", "left": {"xyz": [0.4, 0.2, 1.0]}, "right": {"yaw_deg": 5}}, "right needs xyz")
    bad({"control": "hand", "hand": "left", "shape": "pinch"}, "shape must be one of")
    bad({"control": "hand", "hand": "left", "shape": "open", "value": 0.0}, "no opening")
    bad({"control": "fingers", "hand": "left", "q": {"right_index_0": -0.5}}, "not a finger joint of the left hand")
    bad({"control": "fingers", "hand": "left", "q": {"left_index_0": 0.5}}, "must be a number in")
    bad({"control": "posture"}, "at least one of")
    bad({"control": "posture", "side_deg": 5}, "no posture axis side_deg")
    bad({"control": "posture", "height_m": 0.5}, "height_m must be a number in")
    bad({"control": "press", "hand": "left", "xyz": [0.4, 0.2, 1.0], "axis": [0, 0, 0]}, "must not be zero")
    bad({"control": "press", "hand": "left", "xyz": [0.4, 0.2, 1.0], "axis": [1, 0, 0], "finger": "pinky"}, "finger must be one of")
    bad({"control": "actuate", "hand": "left", "tool": "pipette", "action": "scoop"}, "action must be one of")
    bad({"control": "hold", "steps": 0}, "steps must be an integer")
    bad({"control": "tuck", "hand": "up"}, "hand must be one of")
    bad({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": 0.5}, "speed_m_s must be a number in")
    assert ok({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": 0.03})["speed_m_s"] == 0.03
    assert "speed_m_s" not in ok({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0]})
    import dataclasses
    with pytest.raises(C.ContractError):
        C.validate_action({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": 0.03}, dataclasses.replace(SPEC, move_speed_range_m_s=()))


def test_aperture():
    assert C.aperture_m(SPEC, "power", 1.0) == pytest.approx(0.10)
    assert C.aperture_m(SPEC, "power", 0.0) == pytest.approx(0.05)
    assert C.aperture_m(SPEC, "power", -1.0) is None and C.aperture_m(SPEC, "open", 1.0) is None
