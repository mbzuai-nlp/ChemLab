"""host2 actuate: the held tool's actuate asks the body's hand for its motion (HandBody.actuate_motion) and merges what it
returns; an adapter without actuate_motion holds still as before.  Body-neutral: fake adapters, no simulator."""
import types

from rua.host2 import session as S
from rua.isaac import tool_rua as TU


class _Tool:
    def actuate(self, tool, action):
        return {"status": "ok", "work": f"{tool}:{action}"}


class _Holds:
    physics_dt = 0.01

    def __init__(self):
        self.calls = []

    def hold(self, bs, n):
        self.calls.append(("hold", n))


class _Moves(_Holds):
    def actuate_motion(self, bs, a, n):
        self.calls.append(("motion", a["hand"], n))
        return {"stroke": n}


def _ses(ad):
    s = S.TwoHandSession.__new__(S.TwoHandSession)
    s.__dict__.update(ad=ad, bs=object(), tooluse=_Tool())
    return s


def test_actuate_uses_the_bodys_motion_and_merges_it():
    ad = _Moves()
    out = _ses(ad)._actuate2({"hand": "right", "tool": "pipette", "action": "press"})
    n = max(1, int(round(TU.ACTUATE_S / 0.01)))
    assert ad.calls == [("motion", "right", n)]
    assert out["stroke"] == n and out["steps"] == n and out["status"] == "ok" and out["work"] == "pipette:press"


def test_actuate_without_motion_holds_as_before():
    ad = _Holds()
    out = _ses(ad)._actuate2({"hand": "left", "tool": "scoop", "action": "fill"})
    n = max(1, int(round(TU.ACTUATE_S / 0.01)))
    assert ad.calls == [("hold", n)]
    assert out == {"control": "actuate", "steps": n, "status": "ok", "work": "scoop:fill", "message": ""}


def test_hand_interface_default_holds():
    from rua.host2 import bodies as B

    calls = []
    fake = types.SimpleNamespace(hold=lambda ses, n: calls.append(n))
    assert B.HandBody.actuate_motion(fake, None, {"hand": "right"}, 7) == {} and calls == [7]
