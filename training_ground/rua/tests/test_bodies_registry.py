"""The body registry (rua/bodies/__init__.py): every registered body has a valid card and a manual; the default stays the body the
hosts run (12-19: unitree_g1d_dex3; the Franka is named by its callers); which skill packs each body can run follows from the cards alone."""
import os

import pytest

from rua import bodies, skills

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.parametrize("name", bodies.names())
def test_card_and_manual(name):
    m = bodies.get(name)
    b = m.BODY
    assert b.name == name and b.arms in (1, 2) and b.primitives
    assert not set(b.offers) & set(b.symbolic) and not (set(b.offers) | set(b.symbolic)) & set(b.lacks)
    assert (set(b.offers) | set(b.symbolic) | set(b.lacks)) <= set(skills.ABILITIES)
    for mod in b.code.values():
        assert os.path.isfile(os.path.join(REPO, *mod.split(".")) + ".py"), mod
    parts = m.manual.parts({}, backend="isaac")
    assert len(parts) >= 3 and all(isinstance(p, str) and len(p) > 80 for p in parts)


def test_default_and_unknown():
    assert bodies.DEFAULT == "unitree_g1d_dex3" and bodies.current({}).BODY.name == bodies.DEFAULT     # 12-19: project decision
    assert bodies.current({"body": "unitree_h2plus"}).BODY.name == "unitree_h2plus"
    assert bodies.current({"body": "no_such_body"}).BODY.name == bodies.DEFAULT
    with pytest.raises(KeyError):
        bodies.get("no_such_body")


def test_two_handed_bodies_share_one_contract():
    from rua.bodies._twohand import contract as C

    for name in ("unitree_g1d_dex3", "unitree_h2plus"):
        m = bodies.get(name)
        assert m.BODY.arms == 2 and m.BODY.primitives == tuple(C.CONTROLS)
        assert "two_hands" in m.BODY.offers


def test_runs_table():
    for name in bodies.names():
        table = bodies.runs(name)
        assert set(table) == set(skills.NAMES)
        for pack, (ok, missing, symbolic) in table.items():
            assert ok == (not missing), (name, pack)
