"""The helper opens caps while a clamp still closes (HOST2_JAWS_FIRST): the caps stay on for the wait, then come off and are laid down at once."""
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as AS


def world(monkeypatch, on):
    """Two vessels: a tube in a clamp that closes and a cell with a loose lid; `on`: their caps' state.  -> port, the list of what happened."""
    seen, poses = [], {}
    names = {"tube_a": "tube_1", "cell_a": "cell_1"}
    for i, n in enumerate(names.values()):
        poses[n], poses[f"{n}_cap"] = ((8.0 + i, 1.0, 0.91), (0, 0, 0, 1)), ((8.0 + i, 1.0, 0.95), (0, 0, 0, 1))

    def write(_inner, n, p, q):
        poses[n] = (tuple(p), tuple(q))
        seen.append(("laid", n))
    monkeypatch.setattr(AS, "_god", lambda: (NS(_write_pose=write, _vel=lambda _i, _n: (0.0, 0.0), KICK_W_RAD_S=1.0), None, None))
    monkeypatch.setattr(AS, "_jaws_shut", lambda _i, n, *a, **k: seen.append(("jaws", *n)))
    seat = lambda n: (lambda: ([poses[n][0]], [poses[n][1]]))          # noqa: E731
    caps = {f"{n}/ScrewCap": NS(on=[on], seat_pose_w=seat(n), set_value=lambda v, n=n: seen.append((v.value["action"], n))) for n in names.values()}
    inner = NS(env_index=0, dt=0.01, pose=lambda n: poses[n], P=caps.get, hold=lambda s: seen.append(("step", s)), tilt_deg=lambda _q: 0.0,
               where=lambda _n: ({"place": "pad", "position": "P6"}, "", {}), env=NS(scene={k: 1 for k in poses}),
               scene=NS(containers=names, target=lambda _l, _c: NS(station="s"), cap_target=lambda _s, n, near=None: NS(rest_w=(poses[n][0][0], 1.06, 0.903), key="beside")))
    return NS(_inner=lambda: inner), seen


OFF = {"tube_a": "off", "cell_a": "off"}


@pytest.mark.parametrize("value", [None, "0"])
def test_as_it_was_without_the_switch(monkeypatch, value):
    monkeypatch.delenv(AS.JAWS_FIRST, raising=False) if value is None else monkeypatch.setenv(AS.JAWS_FIRST, value)
    port, seen = world(monkeypatch, True)
    out = AS.set_caps(port, OFF)
    assert seen == [("open", "tube_1"), ("open", "cell_1"), ("step", 0.01), ("jaws", "tube_1", "cell_1"), ("laid", "tube_1_cap"), ("laid", "cell_1_cap"), ("step", 0.15)]
    assert all(r["ok"] and r["cap_at"] == "beside" for r in out.values())


def test_the_jaws_first_and_one_step_between_open_and_laid(monkeypatch):
    monkeypatch.setenv(AS.JAWS_FIRST, "1")
    port, seen = world(monkeypatch, True)
    out = AS.set_caps(port, OFF)
    assert seen == [("jaws", "tube_1", "cell_1"), ("open", "tube_1"), ("open", "cell_1"), ("step", 0.01), ("laid", "tube_1_cap"), ("laid", "cell_1_cap"), ("step", 0.15)]
    assert all(r["ok"] and r["cap_at"] == "beside" for r in out.values())


def test_closing_and_caps_that_are_open_already(monkeypatch):
    monkeypatch.setenv(AS.JAWS_FIRST, "1")
    port, seen = world(monkeypatch, False)
    AS.set_caps(port, OFF)
    assert not [s for s in seen if s[0] in ("open", "close", "laid")]              # open caps stay where they lie
    port, seen = world(monkeypatch, False)
    AS.set_caps(port, {"cell_a": "on"})
    assert [s[0] for s in seen if s[0] in ("open", "close")] == ["close"]
    port, seen = world(monkeypatch, True)
    AS.set_caps(port, {"cell_a": "on"})
    assert not [s for s in seen if s[0] in ("open", "close", "laid")]
