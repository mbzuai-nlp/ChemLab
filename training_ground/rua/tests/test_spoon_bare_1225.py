"""HOST2_SPOON_BARE: a bottle that a spatula's spoon is deep in is not in the hand.  No simulator."""
import numpy as np
import pytest

pytest.importorskip("rua.bodies.unitree_g1d_dex3")
from rua.tests import test_around_1222 as TA  # noqa: E402

AT = (0.42, 0.12, 0.93)                                      # the middle of the bottle's floor
W, H = 0.026, 0.066                                          # as bet_ref_alumina: wide, high


def held(monkeypatch, sw, tool):
    """The names of what goes with the hand that holds `tool`, its foot 20 mm over the floor of a small open bottle."""
    monkeypatch.setenv("HOST2_SPOON_BARE", sw)
    monkeypatch.setenv("HOST2_PIPETTE_BARE", "1")
    L, zt = 0.2, AT[2] + 0.02
    a, c = 0.5 * W, np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    pts = np.array([[*(a * v), h] for h in (0.0, H) for v in c]) + np.array(AT) - [0, 0, TA.Z0]
    tris = [t for k in range(4) for t in ((k, (k + 1) % 4, 4 + (k + 1) % 4), (k, 4 + (k + 1) % 4, 4 + k))] + [(0, 1, 2), (0, 2, 3)]          # one mesh, as the bottles of the labs: open above
    jar = [("/r/jar/m", 1, "Mesh", {"pts": pts, "tris": np.array(tris)}, np.eye(4))]
    F = TA.finder([TA.BENCH, *jar, TA.rod(f"/r/{tool}/body", 0, (AT[0], AT[1], zt + 0.5 * L), 0.0015, L)], [f"/r/{tool}", "/r/jar"])
    q = TA.with_hand_at(F, "left", (AT[0], AT[1], zt + 0.14))
    J = F.b["arms"]["left"]
    mv = TA.mover(F, q, J)
    p, R = mv.at(mv.fk(np.array([[q[n] for n in J]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    room = F._room()
    out, _rows = F._held(room, *room.poses(), {"left": [f"/r/{tool}"]}, {"left": (R[0], p[0])}, mv)
    return sorted({n for n, _l, _s in out})


@pytest.mark.parametrize("tool", ["RigidObjects_Prop_tool_longspatula_characterization", "RigidObjects_Prop_tool_spatula_bench", "RigidObjects_Prop_tool_spoon_bench"])
def test_the_bottle_is_not_in_the_hand(monkeypatch, tool):
    """Lab 3, 12-25 05:24 (calcination k 79): "at that goal, turned this way, the held bet_ref_alumina would be 17 mm inside the bench": stopped 27 mm over the solid."""
    assert held(monkeypatch, "0", tool) == [tool, "jar"]
    assert held(monkeypatch, "1", tool) == [tool]


def test_what_rides_in_other_things_still_does(monkeypatch):
    for tool in ("RigidObjects_Prop_tool_tongs_storage", "RigidObjects_Labware_beaker_1"):
        assert held(monkeypatch, "1", tool) == held(monkeypatch, "0", tool) == [tool, "jar"]


def test_a_pipette_is_as_before(monkeypatch):
    assert held(monkeypatch, "0", "RigidObjects_Prop_tool_pipette_bench") == ["RigidObjects_Prop_tool_pipette_bench"]
