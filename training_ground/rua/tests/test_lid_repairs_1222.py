"""the round glass desiccator of the rooms as the real DURAN DN 250 is (rua/host2/lid_repairs.py): its lid a free body with a button knob, lying beside the bottom where a task works in it."""
import math
import os

import pytest

from rua.host2 import lid_repairs as LR
from rua.host2 import room as ROOM
from rua.tests import needs

pxr = pytest.importorskip("pxr")
UNIT = "/Env/Room/L6/Storage/duran_desiccator_dn250_01"


def stage_of(lab):
    needs.lab()
    from pxr import Usd

    st = Usd.Stage.CreateInMemory()
    st.DefinePrim("/Env/Room", "Xform").GetReferences().AddReference(ROOM.LABS[lab]["stage"], "/World")
    return st


@pytest.fixture(scope="module")
def lab3():
    st = stage_of("lab3")
    return st, LR.room(st, "/Env/Room", "lab3")


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(LR.ENV, raising=False)
    assert not LR.on()
    monkeypatch.setenv(LR.ENV, "1")
    assert LR.on()


def test_the_lid_is_a_free_body_and_the_bottom_meets_it(lab3):
    from pxr import Usd

    st, out = lab3
    assert [r["unit"] for r in out] == [f"duran_desiccator_dn250_0{k}" for k in (1, 2, 3)] and all(r["bottom_colliders_meeting_the_lid"] == 110 for r in out)
    u = st.GetPrimAtPath(UNIT)
    lid, base = u.GetChild("lid"), u.GetChild("base_link")
    assert not st.GetPrimAtPath(UNIT + "/joints/lid_joint").IsActive() and not u.GetChild("physfix_root_joint").IsActive()      # no slide, no articulation
    assert "PhysicsRigidBodyAPI" in lid.GetAppliedSchemas() and not [s for s in base.GetAppliedSchemas() if "RigidBody" in s or "Articulation" in s]
    assert abs(lid.GetAttribute("physics:mass").Get() - 2.67182) < 1e-4 and lid.GetAttribute("physxRigidBody:enableSpeculativeCCD").Get() is False
    car = st.GetPrimAtPath("/Env/Room/L6/Storage/StaticCarcass_duran_desiccator_dn250_01")
    assert not [p for p in Usd.PrimRange(car) if p.GetRelationship("physics:filteredPairs") and p.GetRelationship("physics:filteredPairs").GetTargets()]


def test_the_knob_is_a_button_on_a_neck_drawn_and_collided(lab3):
    from pxr import UsdGeom

    st, _ = lab3
    P = lambda n: UsdGeom.Mesh(st.GetPrimAtPath(f"{UNIT}/lid/{n}")).GetPointsAttr().Get()  # noqa: E731
    rz = lambda n: {(round(math.hypot(x, y), 4), round(z, 4)) for x, y, z in P(n)}  # noqa: E731
    for n in ("visual_knob/geo", "collision_knob/geo_ngon"):
        assert max(r for r, _z in rz(n)) == 0.031 and max(z for _r, z in rz(n)) == 0.122 and min(z for r, z in rz(n) if r > 0.02) >= 0.107       # 62 mm across, top at the lid's 122 mm
    assert max(math.hypot(x, y) for x, y, _z in P("collision_0/geo_ngon")) == pytest.approx(LR.NECK_R, abs=1e-5)                                 # the neck: 38 mm
    pin = {(r, z) for r, z in rz("visual_0/geo") if z > 0.0865 and r < 0.03}
    assert max(r for r, _z in pin) == 0.019 and max(z for _r, z in pin) < 0.122                                                                  # the drawn pin ends inside the button
    col = st.GetPrimAtPath(f"{UNIT}/lid/collision_knob/geo_ngon")
    assert UsdGeom.Imageable(col).ComputeVisibility() == "invisible" and col.GetRelationship("material:binding:physics").GetTargets()            # glass, as the lid's other colliders
    assert LR.BUTTON[0][1] - 0.08 >= 0.028 - 1e-9                                                                                                # free height under the button, over the dome's flat


@pytest.mark.parametrize("lab, others", [("lab3", 2), ("lab5", 0)])
def test_where_a_task_works_the_lid_lies_beside_the_bottom(lab, others, lab3):
    from pxr import UsdGeom

    st, out = lab3 if lab == "lab3" else (lambda s: (s, LR.room(s, "/Env/Room", lab)))(stage_of(lab))
    xc = UsdGeom.XformCache()
    at = lambda n: xc.GetLocalToWorldTransform(st.GetPrimAtPath(f"/Env/Room/L6/Storage/{n}")).ExtractTranslation()  # noqa: E731
    b, l = at("duran_desiccator_dn250_01/base_link"), at("duran_desiccator_dn250_01/lid")
    assert l[0] - b[0] == pytest.approx(0.345) and abs(l[1] - b[1]) < 1e-9 and abs(l[2] - b[2]) < 1e-9            # flange down on the bench, 25 mm from the bottom's flange
    assert len([r for r in out if r["lid"] == "on the flange"]) == others
    for r in out[1:]:
        assert at(r["unit"] + "/lid")[2] - at(r["unit"] + "/base_link")[2] == pytest.approx(0.235)                 # the others: on their flange, loose


def test_the_body_stands_where_a_hand_reaches_into_it(monkeypatch):
    needs.lab()
    from rua.host2.room import tables as T

    monkeypatch.delenv(LR.ENV, raising=False)
    T.load.cache_clear()
    assert T.load("lab3").stations["desiccator_a2"]["xy"] == [10.225, 2.225]             # switch off: lab 3 as it was (the south side of the bench, out of reach; the helper's verbs)
    monkeypatch.setenv(LR.ENV, "1")
    T.load.cache_clear()
    for lab, edge in (("lab3", 4.05), ("lab5", 7.4)):
        room = T.load(lab)
        y = room.stations["desiccator_a2"]["xy"][1]
        it = room.items["duran_desiccator_dn250_01"]
        assert 0.3 < y - edge < 0.45 and y - it["M"][1][3] < 0.75 and math.isclose(room.stations["desiccator_a2"]["yaw"], -math.pi / 2, abs_tol=1e-5), lab
    assert os.path.exists(ROOM.LABS["lab3"]["stage"])
    T.load.cache_clear()


def test_the_other_labs_keep_their_desiccators():
    st = stage_of("lab1")                                              # labs 1, 2, 4: no task works in theirs, their reference answers did not run with the repair
    assert LR.room(st, "/Env/Room", "lab1") == []
    u = "/Env/Room/L6/Storage/duran_desiccator_dn250_01"
    assert st.GetPrimAtPath(u + "/joints/lid_joint").IsActive() and not st.GetPrimAtPath(u + "/lid/collision_knob").IsValid()
