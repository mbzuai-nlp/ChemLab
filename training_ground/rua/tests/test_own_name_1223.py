"""HOST2_OWN_NAME: a neighbour whose name begins with the thing's own name is a neighbour in the start facts' rays.  No simulator."""
import importlib

import pytest

import rua.skills._facts  # noqa: F401 - installs it
from rua.isaac import clearance as CL
from rua.skills import _own_name as ON

E = "/World/envs/env_0/"
ROSE, B = E + "RigidObjects_Labware_rose_bengal_1mm", E + "RigidObjects_Labware_rose_bengal_1mm_b"
OWN = [E + "Articulations_robot", ROSE, ROSE + "_cap"]


def hits(*rows):
    return [(d, p, p + "/collisions/mesh") for d, p in rows]


def test_the_neighbour_is_seen_with_the_switch_only(monkeypatch):
    h = hits((0.01, ROSE), (0.012, ROSE + "_cap"), (0.029, B), (0.03, B + "_cap"), (0.4, E + "RigidObjects_Labware_bottle_100ml_1"))
    monkeypatch.delenv(ON.ENV, raising=False)
    assert CL.first_other(h, OWN)[0] == 0.4                                    # as before: the bottle beside it is not in any line
    monkeypatch.setenv(ON.ENV, "1")
    d, who = CL.first_other(h, OWN)
    assert d == 0.029 and "rose_bengal_1mm_b" in who
    assert CL.first_other(h[:2], OWN) is None                                  # its own glass and cap, never
    assert CL.first_other(hits((0.02, B + "_cap")), [ROSE])[0] == 0.02 and CL.first_other(hits((0.02, ROSE + "_cap")), [ROSE]) is None      # (its cap counts as its own when only the glass is given)


@pytest.mark.parametrize("path, prefix, want", [
    ("RigidObjects_Labware_nmr_tube_10", "RigidObjects_Labware_nmr_tube_1", False),
    ("RigidObjects_Labware_qtube15_11_cap/collisions/m", "RigidObjects_Labware_qtube15_1", False),
    ("RigidObjects_Labware_nmr_tube_1/collisions/m", "RigidObjects_Labware_nmr_tube_1", True),
    ("RigidObjects_Labware_nmr_tube_1_capillary", "RigidObjects_Labware_nmr_tube_1", False),
    ("Articulations_robot_twohand/left_hand", "Articulations_robot", True),     # the robot is given by its beginning
    ("RigidObjects_Prop_bench_analysis_m1", "RigidObjects_Prop_bench_analysis", True),
    ("Articulations_hach_dr6000/lid", "Articulations_hach_dr6000", True), ("RigidObjects_Labware_x", "RigidObjects_Labware_y", False)])
def test_whose_part_it_is(path, prefix, want):
    assert ON.own(E + path, E + prefix) is want


def test_installed_once_and_the_old_answer_is_the_old_function(monkeypatch):
    f = CL.first_other
    ON.install()
    assert CL.first_other is f and f.own_name
    monkeypatch.setenv(ON.ENV, "0")
    monkeypatch.setattr(CL, "first_other", f)
    old = importlib.util.spec_from_file_location("clearance_as_on_disk", CL.__file__)
    m = importlib.util.module_from_spec(old)
    old.loader.exec_module(m)
    h = hits((0.03, B), (0.2, E + "Articulations_hach_dr6000/base"), (0.1, E + "Articulations_robot/left_hand"))
    assert f(h, OWN) == m.first_other(h, OWN) and f([], OWN) is None is m.first_other([], OWN)
