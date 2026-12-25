"""HOST2_HOLD_ENDS: what thumb and fingers end on when a hand closes at the grip of a door: the body's picture in a room of boxes (the gas cabinet's right leaf), and the words."""
import numpy as np
import pytest

pytest.importorskip("warp")
from types import SimpleNamespace  # noqa: E402

from rua.bodies._twohand import around as AR  # noqa: E402
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import closes as CO  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import closing as CL  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import kin as KM  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.skills.door import hold_ends as HE  # noqa: E402

GRIP, HALF = np.array([0.685, -0.042, 1.0]), np.array([0.008, 0.008, 0.1])


def _row(xyz, size):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = size
    m[3, :3] = xyz
    return ("/lab/gas_cabinet_flammable/door_right/geo", 0, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m)


@pytest.fixture
def ses(monkeypatch):
    room = RS.RoomShapes.of_rows([_row([0.75, -0.312, 1.05], (0.02, 0.62, 1.9)), _row(GRIP, 2 * HALF)], ["/lab/gas_cabinet_flammable/door_right"], [(np.eye(3), np.zeros(3))], ())
    f = AR.Finder(AW.body_of(KM.Kin(), KM.ROOT), lambda: room, name=lambda p: p.split("/")[-1])
    monkeypatch.setattr(AW, "on", lambda: True)
    monkeypatch.setattr(AW, "finder", lambda _s: f)
    return SimpleNamespace(RA=np.eye(3), oA=np.zeros(3), M={s: np.array(S.PALM_IN_HAND[s]) for s in ("left", "right")})


def _ends(ses, hand, fingers, palm, shape, half=HALF, opens=None):
    return CO.ends_at(ses, hand, shape, HW.rot(HW.orientation({"fingers": fingers, "palm": palm}, [0.0, 0.0, 0.0, 1.0])), GRIP, half, CL.of_hand(CL.grip_from_point(shape), hand), opens)


def test_the_fingers_end_on_the_leaf_beside_the_grip(ses):
    e = _ends(ses, "right", "forward", "right", "power")
    assert e["thumb"] == "it" and e["index"] == e["middle"] == "leaf"
    for hand, f in (("right", "right"), ("left", "left")):
        e = _ends(ses, hand, f, "forward", "pinch")
        assert e["index"] == "it" and e["middle"] == "it"


def test_a_grip_that_is_not_in_the_picture_is_not_spoken_of(ses):
    assert _ends(ses, "right", "forward", "right", "power", half=np.array([0.02, 0.02, 0.2])) is None


def test_words():
    it, off = {"thumb": "it", "index": "it", "middle": "it"}, {"thumb": "it", "index": "leaf", "middle": "leaf"}
    assert HE.told([("left", "left", "forward", "pinch", it), ("right", "left", "forward", "pinch", it)]) == []
    L = HE.told([(h, *w) for h in ("left", "right") for w in (("forward", "right", "power", off), ("left", "forward", "pinch", it))])
    assert L == ["When the hand closes there: fingers forward, palm right (power): the thumb ends on the grip, the fingers on the leaf, not on the grip; in the other ways named a finger ends on the grip."]
    L = HE.told([("left", "forward", "down", "power", {"thumb": None, "index": None, "middle": "leaf"})])
    assert L == ["When the hand closes there: fingers forward, palm down (power): the thumb ends on nothing, the fingers on nothing and the leaf, not on the grip."]


def test_the_closing_begins_from_the_opening_the_hand_goes_in_with(ses):
    """The bar stands 43 mm out of the leaf: a pinch 126 mm open stands in the leaf, one 40 mm open does not: its fingers end on the grip (5 closings of the X-ray instrument's door in run5, all on the grip)."""
    wide, narrow = (_ends(ses, "left", "forward", "left", "pinch", opens=[o]) for o in (0.126, 0.040))
    assert wide["index"] == "leaf" and narrow["index"] == "it"
    assert _ends(ses, "left", "forward", "left", "pinch", opens=[0.126, 0.040])["index"] == "it"
