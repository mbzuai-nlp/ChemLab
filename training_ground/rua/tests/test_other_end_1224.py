"""HOST2_OTHER_END: a connect's facts say which of the two ends it names is asked.  No simulator."""
import types

from rua.skills import _rare as RA

OLD = "No port body in this scene for cyl_h2_1:outlet (that end is not measured)."


def plug(**k):
    return types.SimpleNamespace(**dict(dict(verb="connect", ends=["parr_4591_vessel:gas_in"], unmeasured=["cyl_h2_1:outlet"]), **k))


def test_off_is_the_line_as_it_was(monkeypatch):
    monkeypatch.delenv("HOST2_OTHER_END", raising=False)
    assert RA.other_end(OLD, plug()) == OLD


def test_on_says_which_end_is_asked(monkeypatch):
    monkeypatch.setenv("HOST2_OTHER_END", "1")
    s = RA.other_end(OLD, plug())
    assert "cyl_h2_1:outlet, is taken as made already" in s and "the tube end on parr_4591_vessel:gas_in alone" in s
    port = "Port parr_4591_vessel:gas_in: port point [0.556, 0.075, 1.288]"
    assert RA.other_end(port, plug()) == port
    assert RA.other_end(OLD, plug(verb="disconnect")) == OLD and RA.other_end(OLD, plug(ends=[])) == OLD
