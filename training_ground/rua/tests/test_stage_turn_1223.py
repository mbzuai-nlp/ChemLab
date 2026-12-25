"""HOST2_STAGE_TURN (rua/skills/_stage_turn.py): the X-ray stage's channel takes the plate lengthwise only; the text names that turn in the hand's numbers, how far the hand gets, and nothing else changes at 0."""
import math
import types

import numpy as np
import pytest

from rua.host2 import first_text as FT, xrd_stage as XS
from rua.skills import _facts as F, _stage_turn as ST, _tenths as TE
from rua.tests.test_place_turn_1223 import sess_of      # hand 0.1 m behind the thing's foot, 0.05 m above it; the place at (0.65, 0.41, 1.0)


def test_the_least_turn_that_lays_the_long_side_along_the_channel_its_two_ends_are_alike():
    r = math.radians
    assert ST.off_deg(r(0), r(90)) == pytest.approx(-90) or ST.off_deg(r(0), r(90)) == pytest.approx(90)
    assert ST.off_deg(r(70), r(90)) == pytest.approx(20) and ST.off_deg(r(250), r(90)) == pytest.approx(20) and ST.off_deg(r(110), r(-90)) == pytest.approx(-20)
    assert ST.off_deg(r(90), r(90)) == pytest.approx(0) and ST.off_deg(r(-90), r(90)) == pytest.approx(0)


def test_the_way_in_is_asked_from_the_seat_outward_and_the_turn_that_gets_nearest_wins():
    asked = []
    def gap(t, o):
        s = round(1e3 * math.hypot(*o)); asked.append((t, s))
        return {-91: -0.0039 if s < 8 else 0.0005 + 1e-4 * s, 89: None}[t]
    r = ST.find(gap, lambda t, o: {"free": math.hypot(*o) > 0.001, "part": "right_hand_index_1_link", "thing": "rigaku"}, (-91, 89), (1.0, 0.0))
    assert r["turn"] == -91 and r["short_m"] == 0.008 and r["gap_m"] == -0.0039 and r["free"] and r["part"] == "right_hand_index_1_link" and r["off"] == (-0.008, 0.0)
    assert [a for a in asked if a[0] == -91] == [(-91, 0), (-91, 4), (-91, 6), (-91, 8)] and max(s for t, s in asked if t == 89) <= 6      # the other end is not asked further out than the first is clear
    r = ST.find(lambda t, o: -0.0015, lambda t, o: {"free": True}, (-91, 89), (1.0, 0.0))
    assert r["short_m"] == 0.0 and r["turn"] == -91                                                              # 1.5 mm inside at the seat: stops 1.5 mm short, 3 are allowed
    assert ST.find(lambda t, o: None, lambda t, o: {"free": True}, (-91, 89), (1.0, 0.0)) is None


def stage(monkeypatch, gaps, free=True, deg=30.0):
    """A plate held as in sess_of, its place at (0.65, 0.41, 1.0), the channel along the action frame's x; gaps(point of the hand) = its air there."""
    from rua.skills import _reward as RW

    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    monkeypatch.setenv("HOST2_STAGE_TURN", "1")
    monkeypatch.setattr(ST, "skew", lambda inner, n: deg)
    monkeypatch.setattr(XS, "channel_yaw", lambda inner: 0.0)
    monkeypatch.setattr(RW, "base_offset", lambda inner, n: 0.0)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(TE, "fine", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda sess, d: "right")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.4, -0.2, 1.05])
    monkeypatch.setattr(F, "turned_pose", lambda sess, d, h, v, t, fine=False: ((round(-61.0 + t, 1), 15.0, 0.0), np.array([-0.1, 0.0, 0.05])))
    s = sess_of()
    s.ctx = {}
    s.inner = types.SimpleNamespace(env=types.SimpleNamespace(scene=types.SimpleNamespace(env_origins=[[0.0, 0.0, 0.0]])), pose=lambda n: ([0.5, -0.2, 1.0], [0.0, 0.0, 0.0, 1.0]))
    s.bs = types.SimpleNamespace(to_action=lambda p: p, hand_pose=lambda h: (np.array([0.4, -0.2, 1.05]), np.eye(3)))
    s.ad._least_gap = lambda bs, h, x, R, skip=(): gaps(np.asarray(x))
    s.ad.would = lambda bs, h, x, R: {"free": free, "part": "right_hand_index_1_link", "thing": "rigaku_miniflex600_external_cooling"}
    return s, dict(n="xrd", base=np.array([0.5, -0.2, 1.0]), top=np.array([0.5, -0.2, 1.002]), tilt=0.0)


def test_off_the_words_are_as_before(monkeypatch):
    for v in (None, "0"):
        monkeypatch.delenv("HOST2_STAGE_TURN", raising=False) if v is None else monkeypatch.setenv("HOST2_STAGE_TURN", v)
        assert not ST.on()
    monkeypatch.setenv("HOST2_STAGE_TURN", "1")
    assert ST.on()


def test_the_two_sentences_are_facts_and_the_short_text_reads_them():
    a = ST.seated("right", [-91.0, 15.0, 0.0], "[0.62, -0.312, 1.405]")
    b = "Its base centre at exactly that point, upright in the right hand as it is held now: the right hand index 1 would be 4 mm inside rigaku_miniflex600_external_cooling" + ST.before("right", [-91.0, 15.0, 0.0], "[0.612, -0.312, 1.405]", 0.008, True) + "."
    for s in (a, b):
        assert "yaw_deg -91.0, pitch_deg 15.0, roll_deg 0.0" in s and "between the rails" in s
        for w in ("should", "better", "try ", "instead", "must", "push"):
            assert w not in s
    assert "8 mm before that point" in b and f"{ST.OUT_MM} mm of the plate nearest" in b and ST.OUT_MM == round(1e3 * XS.OUT_M)
    P = "- The place rigaku_miniflex600_external_cooling:sample: xrd_holder_1's base centre belongs at [0.638, -0.295, 1.325], as the stage's clip takes it (its rule below)."
    H = "- xrd_holder_1 is held in the right hand and turns with it. Its base centre is [-0.002, -0.001, -0.002] from that hand's xyz [0.19, -0.232, 1.002] now."
    hands = {"right": {"holding": "xrd_holder_1", "xyz": [0.19, -0.232, 1.002], "quat_xyzw": [0.0, 0.0, 0.17, 0.985]}}
    s = "\n".join(FT._place([P, H, "- " + a], {"tilt": 0.5}, hands))
    assert "takes the right hand to xyz [0.62, -0.312, 1.405], yaw_deg -91.0, pitch_deg 15.0, roll_deg 0.0" in s and "between the rails" in s
    s = "\n".join(FT._place([P, H, "- " + b], {"tilt": 0.5}, hands))
    assert "Held as now the right hand does not get there: the right hand index 1 would be 4 mm inside" in s and "its xyz is then [0.612, -0.312, 1.405]" in s


def test_said_at_the_seat_and_before_it(monkeypatch):
    s, d = stage(monkeypatch, lambda x: 0.001)
    got = ST.at_stage(s, d, [0.65, 0.41, 1.0])
    assert got.startswith("It stands upright with the right hand at yaw_deg -31.0, pitch_deg 15.0, roll_deg 0.0; turned so, its base centre is there when that hand's xyz is [0.55, 0.41, 1.05].")
    assert s.ctx["place_turn"]["ypr"] == [-31.0, 15.0, 0.0]
    ph = lambda x: float(x[0] + math.cos(math.radians(30.0)) * 0.1)                              # the plate's middle along the channel, from the hand's point at the turned pose   # noqa: E731
    s, d = stage(monkeypatch, lambda x: -0.0039 if ph(x) > 0.65 - 0.0075 else 0.001)
    got = ST.at_stage(s, d, [0.65, 0.41, 1.0])
    assert "would be 4 mm inside" in got and "8 mm before that point: its xyz is then [0.542, 0.41, 1.05]" in got and s.ctx["place_turn"]["stop"] in got
    monkeypatch.setenv("HOST2_STAGE_TURN", "0")
    assert ST.at_stage(s, d, [0.65, 0.41, 1.0]) is None


def test_the_live_line_names_how_far_the_long_side_is_off(monkeypatch):
    for deg, w in ((20.4, "; its long side is 20 deg off the channel's"), (-20.4, "; its long side is 20 deg off the channel's"), (1.5, "")):
        monkeypatch.setattr(ST, "skew", lambda inner, n, deg=deg: deg)
        assert ST.skew_word(None, "xrd") == w


def test_the_clip_waits_for_a_plate_that_is_not_in_it_only_with_its_setting(monkeypatch):
    """HOST2_CLIP_SEATS: the build's fixed joint went on for a plate at rest within 10 mm of the seat; let go 8 mm short it was welded there and no finger pushed it home."""
    c = {"in_clip": False}
    monkeypatch.setattr(XS, "in_clip", lambda inner, n, want: c if want == {"instrument": XS.IID, "slot": "sample"} else None)
    monkeypatch.delenv("HOST2_CLIP_SEATS", raising=False)
    assert XS.clip_waits(None, "xrd") is False
    monkeypatch.setenv("HOST2_CLIP_SEATS", "0")
    assert XS.clip_waits(None, "xrd") is False
    monkeypatch.setenv("HOST2_CLIP_SEATS", "1")
    assert XS.clip_waits(None, "xrd") is True
    c["in_clip"] = True
    assert XS.clip_waits(None, "xrd") is False
    monkeypatch.setattr(XS, "in_clip", lambda *a: None)                        # another stage, the lengthwise stage off
    assert XS.clip_waits(None, "xrd") is False

    def no(*a):
        raise KeyError("no such link")
    monkeypatch.setattr(XS, "in_clip", no)
    assert XS.clip_waits(None, "xrd") is False
