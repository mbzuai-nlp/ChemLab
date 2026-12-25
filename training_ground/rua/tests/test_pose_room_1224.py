"""HOST2_POSE_ROOM: at a furnace's slot a pose with no air beside the hand is passed over; off or elsewhere everything as before."""
import types

import numpy as np
import pytest

from rua.skills import _as_said as AS

FREE = {"free": True, "why": None, "turn": -60}
WAYS = types.SimpleNamespace(would=lambda bs, hand, x, R: {"free": True, "why": None})


def told(air):
    f = lambda t, off=(0, 0, 0): (np.array([0.72, -0.085, 1.2]), np.eye(3))            # noqa: E731
    f.air = air
    return f


@pytest.mark.parametrize("said,room,want", [("1", None, False), ("1", "0", False), ("0", "1", False), ("1", "1", True)])
def test_only_with_both_switches(monkeypatch, said, room, want):
    monkeypatch.setenv(AS.ENV, said)
    monkeypatch.delenv(AS.ENV_ROOM, raising=False) if room is None else monkeypatch.setenv(AS.ENV_ROOM, room)
    assert AS.room_on() is want
    if not want:
        assert AS.air_of(types.SimpleNamespace(tongs=object()), "cr", "right") is None


def test_only_at_a_furnace_slot(monkeypatch):
    monkeypatch.setenv(AS.ENV, "1")
    monkeypatch.setenv(AS.ENV_ROOM, "1")
    assert AS.air_of(types.SimpleNamespace(tongs=None), "cr", "right") is None and AS.air_of(types.SimpleNamespace(), "cr", "right") is None


def test_a_pose_without_air_is_passed_over_and_one_with_air_is_not():
    tight = AS.again(WAYS, None, "right", FREE, told(lambda x, R: -0.002), -60)
    assert not tight["free"] and tight["as_said"] and AS.passed_over([{"turn": 0, "free": False}, tight]) == -60
    assert AS.again(WAYS, None, "right", FREE, told(lambda x, R: 0.008), -60) is FREE
    assert AS.again(WAYS, None, "right", FREE, told(lambda x, R: None), -60) is FREE          # not said: as before
    assert AS.again(WAYS, None, "right", FREE, told(lambda x, R: 1 / 0), -60) is FREE         # an error never takes a pose away
    assert AS.again(WAYS, None, "right", FREE, told(None), -60) is FREE                       # switched off


def test_a_spot_beside_the_point_is_not_asked_again():
    assert AS.again(WAYS, None, "right", FREE, told(lambda x, R: -0.002), -60, (0.0, 0.02, 0.004)) is FREE
