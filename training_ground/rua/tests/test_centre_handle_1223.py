"""a handle that turns about its own middle (parr_4591's vent handle): the way it goes and the force it takes are said at its end; before, way_lines raised and the
robot's place, the hands that fit and the way were all missing (run3, rounds 1-4: 22 of 22 tries of that handle)."""
import types

import numpy as np

from rua.skills import _facts as AF
from rua.skills.door import facts as F
from rua.skills.door import swing as SW

AX, C = np.array([1.0, 0.0, 0.0]), np.array([0.465, -0.234, 1.302])


def _grip(c):
    return {"c": np.asarray(c, float), "ax": [np.eye(3)[2], np.eye(3)[0], np.eye(3)[1]], "h": [0.02, 0.005, 0.005]}


def _lines(monkeypatch, c, v=0.0, goal=np.pi / 2):
    P = SW.Part("revolute", C, AX, [(np.asarray(c, float), np.eye(3), np.array([0.005, 0.005, 0.02]))], v0=v, opens=1.0)
    g = {"grip": _grip(c), "leaf": _grip(c), "point": C, "axis": AX, "type": "revolute"}
    monkeypatch.setattr(F, "moving", lambda sess: (P, "parr_4591", "vent_handle", v, goal))
    monkeypatch.setattr(F, "near_grips", lambda *a, **k: [])
    monkeypatch.setattr(F, "fits_line", lambda *a, **k: ["FITS"])
    monkeypatch.setattr(F, "sides", lambda *a, **k: "")
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: g)
    monkeypatch.setattr(AF, "way", lambda sess, d: [round(float(x), 2) + 0.0 for x in np.asarray(d, float)])
    monkeypatch.setattr(AF, "at", lambda sess, p: [round(float(x), 3) for x in p])
    monkeypatch.setattr(SW, "body_hits", lambda *a, **k: None)
    monkeypatch.setattr(SW, "free_way", lambda *a, **k: (1.0, None, None))
    data = types.SimpleNamespace(joint_friction_coeff=np.array([[0.12]]))
    art = types.SimpleNamespace(joint_names=["vent_handle_joint"], data=data)
    sess = types.SimpleNamespace(observe=lambda: {"state": {"base": {"u_m": 0.0, "v_m": 0.06}}}, step={"instrument": "parr_4591", "gesture": {"joint": "vent_handle_joint"}}, bs=None,
                                 ad=types.SimpleNamespace(base_xy_yaw=lambda bs: (0.0, 0.0, 0.0)), _o0=lambda: [0, 0, 0], inner=types.SimpleNamespace(env=types.SimpleNamespace(scene={"parr_4591": art})))
    return AF.safe([], F.way_lines, sess), AF.part_force(sess, "parr_4591", "vent_handle_joint", g)


def test_a_handle_on_its_own_hinge_line_has_all_its_lines(monkeypatch):
    L, force = _lines(monkeypatch, C)
    assert L[0].startswith("Toward the asked value the end of the grip at [0.465, -0.234, 1.322] starts to move along [0.0, -1.0, 0.0] and arrives moving along [0.0, 0.0, -1.0].")
    assert any("The robot stands at" in x for x in L) and "FITS" in L and any("On its whole way" in x for x in L)
    assert force == "Its hinge has 0.12 N m of friction: about 6.0 N at the end of the grip."


def test_every_other_part_is_said_as_before(monkeypatch):
    L, force = _lines(monkeypatch, C + np.array([0.0, 0.0, 0.3]))
    assert L[0] == "Toward the asked value the grip starts to move along [0.0, -1.0, 0.0] and arrives moving along [0.0, 0.0, -1.0]."
    assert force == "Its hinge has 0.12 N m of friction: about 0.4 N at the grip."
