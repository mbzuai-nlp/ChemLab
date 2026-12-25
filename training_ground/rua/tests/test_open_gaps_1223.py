"""HOST2_OPEN_GAPS: at a standards cabinet's grip the hand stands clear 40 mm and 126 mm open and touches at 55, 75 and 100 mm; the text said "pinch open 40 to 126 mm"
and the same sentence that stopped a hand 75 mm open 15 mm inside the leaf said it stands clear there."""
import pytest

from rua.host2 import bodies as B
from rua.skills.door import facts as DF

BODIES = [B.G1D, B.H2Plus]


@pytest.fixture(params=["0", "1"])
def gaps(request, monkeypatch):
    monkeypatch.setenv("HOST2_OPEN_GAPS", request.param)
    return request.param == "1"


@pytest.mark.parametrize("body", BODIES)
def test_a_range_without_a_gap_reads_as_before(body, gaps):
    for shape, tried in body.TRIED_MM.items():
        for i in range(len(tried)):
            for j in range(i + 1, len(tried) + 1):
                o = [1e-3 * t for t in tried[i:j]]
                lo, hi, most = tried[i], tried[j - 1], float(tried[-1])
                v = lambda m: f"{min(1.0, 2.0 * m / most - 1.0):.2f}"
                want = f"{shape} open {lo:.0f}" + (f" to {hi:.0f}" if hi > lo else "") + f" mm (value {v(lo)}" + (f" to {v(hi)}" if hi > lo else "") + ")"
                assert body.open_words(body, shape, o) == want


def test_what_touches_between_two_clear_openings_parts_the_range(gaps):
    t = B.G1D.open_words(B.G1D, "pinch", [0.040, 0.126])
    assert t == ("pinch open 40 mm (value -0.37) or 126 mm (value 1.00)" if gaps else "pinch open 40 to 126 mm (value -0.37 to 1.00)")
    t = B.G1D.open_words(B.G1D, "pinch", [0.040, 0.055, 0.126])
    assert t == ("pinch open 40 to 55 mm (value -0.37 to -0.13) or 126 mm (value 1.00)" if gaps else "pinch open 40 to 126 mm (value -0.37 to 1.00)")


def test_an_opening_that_was_not_in_the_bodys_list_is_named_too(gaps):
    assert "46 mm" in B.G1D.open_words(B.G1D, "pinch", [0.046])


def test_the_opening_a_hold_is_asked_with_is_one_that_was_clear(gaps):
    assert DF._mid([0.040, 0.126]) == (0.040 if gaps else pytest.approx(0.083))
    assert DF._mid([0.040, 0.055, 0.075]) == (0.055 if gaps else pytest.approx(0.0575))
