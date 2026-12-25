"""HOST2_CAP_PALM_ROOM: a loose cap is laid where the palm and the wrist get over it too, not only the fingers beside it (labtask/assist._hand_room)."""
import math

import pytest

from rua.host2.labtask import assist as A
from rua.tests.test_caps3_1222 import scene  # noqa: F401 - the bench of boxes with rays from above

# lab 4's hood round the 100 mL bottle at P2 (sensitiser k 134 .. 142): the NMR rack with its tubes, the vial at P1, the bottles at P2, P3, P4; the body stands at x 15.26
HOOD = [(15.66, 15.77, 1.12, 1.31, 0.12), (15.66, 15.69, 1.12, 1.29, 0.19), (15.683, 15.711, 1.031, 1.059, 0.062), (15.819, 15.875, 1.057, 1.113, 0.078),
        (15.819, 15.875, 0.947, 1.003, 0.105), (15.669, 15.725, 0.927, 0.983, 0.105)]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_PALM_ROOM", "1")


def test_off_by_default(scene, monkeypatch):  # noqa: F811
    monkeypatch.delenv("HOST2_CAP_PALM_ROOM", raising=False)
    scene += HOOD
    assert A._hand_room(15.7559, 1.0764, 0.0, 0.029, facing=0.0) == A._hand_room(15.7559, 1.0764, 0.0, 0.029)


def test_the_spot_behind_the_rack_has_no_room_for_the_palm(scene, on):  # noqa: F811
    scene += HOOD
    assert not A._hand_room(15.7559, 1.0764, 0.0, 0.029, facing=0.0)


def test_the_free_strip_in_front_has(scene, on):  # noqa: F811
    scene += HOOD
    assert A._hand_room(15.70, 1.405, 0.0, 0.029, facing=0.0)


def test_the_hand_comes_from_the_body_not_through_the_back(scene, on):  # noqa: F811
    scene.append((-0.30, -0.08, -0.30, 0.30, 0.29))                    # a high thing right before the cap, all along: only from behind would there be room
    assert not A._hand_room(0.0, 0.0, 0.0, 0.029, facing=0.0) and A._hand_room(0.0, 0.0, 0.0, 0.029, facing=math.pi)
