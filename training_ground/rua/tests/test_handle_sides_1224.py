"""HOST2_HANDLE_SIDES: the flat sides of a pipette's handle, and the turns of a hand at which a closed pinch lies flat on them."""
import types

import numpy as np
import pytest

from rua.skills import _handle_sides as HS

G1 = "unitree_g1d_dex3"
BOX = {"handle": ("box", (0.0, 0.0, 0.337), (0.03, 0.026, 0.115)), "shaft": ("cyl", (0, 0, 0.22), (0.01, 0.105))}


def test_the_line_the_pinch_presses_on_is_the_fingers_own():
    """Measured by hand on the 10 mL pipette, 12-24: 14 to 16 deg to the right of the right hand's fingers."""
    assert 14.0 <= HS.press_line(G1, 28.0) <= 20.0
    assert HS.press_line("no_such_body", 28.0) is None


@pytest.mark.parametrize("face", [0.0, 30.0, 60.0, 90.0, -120.0, 148.5])
def test_flat_yaws_put_the_line_on_a_side(face):
    ln = HS.press_line(G1, 28.0)
    for hand in (ln, -ln):
        ys = HS.flat_yaws(face, hand)
        assert len(ys) == 2 and all(abs(((y + hand - face + 45.0) % 90.0) - 45.0) <= 0.6 for y in ys)


def test_the_words_name_sides_and_turns():
    t = HS.words(G1, (30.0, 26.0), 148.5)
    assert "[-0.85, 0.52]" in t and "its 30 mm run along" in t and "ypr [-14, 0, 90]" in t and "ypr [-49, 0, -90]" in t
    t = HS.words(G1, (30.0, 26.0), 148.5, lambda h, y, r: (h, y) == ("right", -14))
    assert "ypr [-14, 0, 90] (right hand, palm left): there the hand gets to the held place" in t and "ypr [76, 0, 90] (right hand, palm left), ypr" in t and t.count("ypr") == 4
    assert "at none of them does the hand get" in HS.words(G1, (30.0, 26.0), 148.5, lambda h, y, r: False)
    assert "ypr" not in HS.words("no_such_body", (30.0, 26.0), 90.0)


def _sess(monkeypatch, yaw, th, fi, up=1.0):
    from rua.skills import _facts as F
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    monkeypatch.setattr(F, "way", lambda sess, d, k=2: [float(v) for v in d])
    monkeypatch.setattr(F, "at", lambda sess, p: [float(v) for v in p])
    tu = types.SimpleNamespace(name="p", tool=types.SimpleNamespace(spec={"parts": BOX}), tool_now=lambda: ((0, 0, 1.3), (0, 0, 1.0), (0, 0, 1), None))
    bs = types.SimpleNamespace(_pad=lambda h, f: np.array(th if f == "thumb" else fi))
    return types.SimpleNamespace(inner=types.SimpleNamespace(_tool_pose=lambda n: ((0, 0, 1.0), [[c, -s, 0], [s, c, 0], [0, 0, up]])), bs=bs), tu


def test_how_far_beside_flat(monkeypatch):
    sess, tu = _sess(monkeypatch, 150.0, (-0.015, 0, 1.32), (0.015, 0, 1.32))
    assert HS.beside_flat(sess, tu, "right") == pytest.approx(30.0)
    sess, tu = _sess(monkeypatch, 90.0, (-0.015, 0, 1.32), (0.015, 0, 1.32))
    assert HS.beside_flat(sess, tu, "right") == pytest.approx(0.0, abs=1e-6)
    sess, tu = _sess(monkeypatch, 90.0, (-0.015, 0, 1.19), (0.015, 0, 1.19))                  # at the shaft: round, nothing to say
    assert HS.beside_flat(sess, tu, "right") is None
    sess, tu = _sess(monkeypatch, 90.0, (-0.015, 0, 1.32), (0.015, 0, 1.32), up=0.5)          # lying
    assert HS.beside_flat(sess, tu, "right") is None


def test_off_says_nothing(monkeypatch):
    monkeypatch.delenv("HOST2_HANDLE_SIDES", raising=False)
    assert not HS.on()


def test_a_round_handle_has_no_sides():
    assert HS.box_of(types.SimpleNamespace(spec={"parts": {"handle": ("cyl", (0, 0, 0.3), (0.012, 0.1))}})) is None


def test_from_the_other_end_of_the_lab_only_the_turns_are_said(monkeypatch):
    """12-24 19:10: the robot 12.6 m from the tool: "at none of them does the hand get to the held place" reads as a word on the turns."""
    from rua.skills import _terms as TM
    asked = []
    monkeypatch.setattr(TM, "body_of", lambda sess: G1)
    monkeypatch.setattr(HS, "free_at", lambda sess, p: lambda *a: asked.append(p) or False)
    sess, tu = _sess(monkeypatch, 150.0, (0, 0, 0), (0, 0, 0))
    assert "does the hand get" not in HS.line(sess, tu, (-12.3, 2.9, 1.27)) and not asked
    assert "at none of them does the hand get" in HS.line(sess, tu, (0.7, 0.2, 1.3)) and asked
