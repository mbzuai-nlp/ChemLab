"""HOST2_HELD_MET, default 0: what a held thing met (rua/host2/held_met.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import held_met as HM

I3 = np.eye(3)


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_MET", "1")
    from rua.isaac import observe as OB
    monkeypatch.setattr(OB, "env_origin", lambda inner: (0.0, 0.0, 0.0))

    def make(push, hits, parts=((np.zeros(3), np.array([0.02, 0.02, 0.005]), I3),)):
        cfg = lambda n: NS(cfg=NS(prim_path=f"/World/envs/env_.*/{n}"))      # noqa: E731
        inner = NS(env=NS(scene={n: cfg(n) for n in ("bot", "bot_cap", "rack")}), pose=lambda n: ([0.5, 0.1, 1.0], [0.0, 0.0, 0.0, 1.0]))
        inner.__dict__["_held_met_boxes"] = {"bot_cap": list(parts), "bot": list(parts)}
        asked = []

        def overlap(half, at, q, say, any_):
            asked.append((half, at, q))
            for h in hits(at):
                say(NS(collision=h))
        s = NS(inner=inner, bs=None, sim_s=10.0, ad=NS(pushed_by_else=lambda bs, n: push), _key_of_path=lambda p: next((k for k in ("bot_cap", "bot", "rack") if p.startswith(f"/World/envs/env_0/{k}/")), None))
        ask = HM.against
        monkeypatch.setattr(HM, "against", lambda sess, n, f: ask(sess, n, f, overlap))
        return s, asked
    yield make


def test_the_bottle_under_its_cap(lab, monkeypatch):
    s, asked = lab([0.0, 0.0, 14.0], lambda at: ["/World/envs/env_0/bot_cap/c", "/World/envs/env_0/bot/c", "/World/envs/env_0/robot_twohand/l"])
    assert HM.of(s, "bot_cap") == {"contact_with": "bot"}
    assert asked[0][1] == pytest.approx((0.5, 0.1, 0.997)) and asked[0][0] == pytest.approx((0.0195, 0.0195, 0.0045))        # 3 mm against the push
    monkeypatch.setenv("HOST2_HELD_MET", "0")
    assert HM.of(s, "bot_cap") == {}


def test_a_bottle_does_not_meet_its_own_cap_nor_the_robot(lab):
    s, _a = lab([0.0, 0.0, 14.0], lambda at: ["/World/envs/env_0/bot_cap/c", "/World/envs/env_0/robot_twohand/l"])
    assert HM.of(s, "bot") == {}


def test_what_meets_most_parts_comes_first(lab):
    parts = [(np.array([0.0, 0.0, z]), np.array([0.01, 0.01, 0.01]), I3) for z in (0.0, 0.1, 0.2)]
    s, asked = lab([5.0, 0.0, 0.0], lambda at: ["/World/envs/env_0/rack/a"] if at[2] > 1.05 else ["/World/envs/env_0/bot/a"], parts)
    assert HM.of(s, "bot_cap") == {"contact_with": "rack"} and len(asked) == 3


def test_the_last_half_second_of_the_call_speaks_when_nothing_pushes_any_more(lab):
    s, asked = lab([0.0, 0.0, 0.1], lambda at: [])
    felt = NS(rows={"bot_cap": [(9.2, 30.0, ("bench",)), (9.7, 3.0, ("bot",)), (9.8, 14.0, ("rack", "bot")), (9.9, 20.0, ())]})
    assert HM.of(s, "bot_cap", felt) == {"contact_with": "rack"} and not asked
    assert HM.of(s, "bot_cap", None) == {} and HM.of(s, "bot", felt) == {}


def test_quat_of_axes():
    from rua.host2.below_it import turned
    for q in ((0.0, 0.0, 0.0, 1.0), (0.5, 0.5, 0.5, 0.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.8, 0.6, 0.0), (0.1, -0.7, 0.1, 0.7)):
        q = np.asarray(q) / np.linalg.norm(q)
        A = np.array([turned(tuple(q), v) for v in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))])
        r = np.asarray(HM.quat(A))
        assert min(np.linalg.norm(r - q), np.linalg.norm(r + q)) < 1e-6


def test_the_call_line_names_it():
    from rua.host2 import step_session as SS
    import inspect
    src = inspect.getsource(SS)
    assert "' in the ' + by + ' hand' if held else" in src and 'out.get("contact_at") else ""' in src      # a name without a spot is worded
