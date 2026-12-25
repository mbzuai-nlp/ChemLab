"""HOST2_WAYS_OPEN=2: a refusal never names the turn that was refused under "turned otherwise"."""
from rua.host2 import hand_words as HW
from rua.host2 import step_session as SS
from rua.skills import _clear_turn as CT

ASKED = HW.quat(HW.rot_ypr(90, 15, 0))
WAYS = [(0, (90, 15, 0), "tip", 1.022, (0.03, 0.05)), (0, (90, 15, 0), "nip", 1.210, (0.02, 0.046)), (0, (60, 15, 0), "tip", 1.022, (0.05,)), (0, (91, 15, 1), "tip", 1.200, (0.05,))]


def test_the_ways_are_told_apart():
    other, higher, here = CT.apart(WAYS, ASKED, 1.0221)
    assert [w[1] for w in other] == [(60, 15, 0)] and [w[3] for w in higher] == [1.210, 1.200] and [w[2:4] for w in here] == [("tip", 1.022)]
    assert CT.apart(WAYS, None, 1.022) == (WAYS, [], [])     # no turn asked for: as before


def said(**out):
    """The refusal's words about how else the hand stands clear."""
    o = {"control": "move", "status": "refused", "reason": "goal_inside", "goal_inside": {"part": "right_hand_index_1_link", "thing": "hach_dr6000", "depth_mm": 30},
         "clear_open": {"tip": [], "nip": []}, "clear_ways": [], **out}
    return SS._way(o, {})


def test_the_words():
    t = said(clear_same_z=["nip open 46 mm at z 1.210"])
    assert "turned as asked, its grip point there, it stands clear in the shape nip open 46 mm at z 1.210" in t and "turned otherwise" not in t and "nor in any closing shape" not in t
    assert "turned otherwise, its grip point there, it stands clear with yaw_deg 60" in said(clear_ways=[["yaw_deg 60, pitch_deg 15, roll_deg 0", ["tip"]]])
    assert "turned otherwise, its grip point over the thing, at [0.393, 0.067], it stands clear with yaw_deg 0" in said(clear_over=[0.393, 0.067], clear_ways=[["yaw_deg 0, pitch_deg 0, roll_deg 0", ["nip"]]])
