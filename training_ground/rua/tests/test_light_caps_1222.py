"""light_caps: only the caps of the task's own containers, only below the inventory's value; absent field: nothing."""
import torch

from rua.host2.room import light_caps as LC


class View:
    def __init__(self, m):
        self.m, self.i = torch.tensor([[m]]), torch.ones((1, 9)) * m

    def get_masses(self):
        return self.m

    def get_inertias(self):
        return self.i

    def set_masses(self, m, ix):
        self.m = m

    def set_inertias(self, i, ix):
        self.i = i


class Art:
    def __init__(self, m):
        self.root_view = View(m)


class Inner:
    def __init__(self, **arts):
        self.scene = type("S", (), {"containers": {"nmr_tube_1": "nmr_tube_1", "bottle": "b1"}})()
        self.env = type("E", (), {"scene": arts})()


def test_absent_field_changes_nothing():
    i = Inner(nmr_tube_1_cap=Art(1.5e-4))
    assert LC.install(i, {"items": {"nmr_tube_1": {}}}) == {} and abs(float(i.env.scene["nmr_tube_1_cap"].root_view.m) - 1.5e-4) < 1e-9
    assert LC.install(i, None) == {}


def test_light_cap_raised_heavy_kept():
    i = Inner(nmr_tube_1_cap=Art(1.5e-4), b1_cap=Art(0.012), other_cap=Art(1e-4))
    r = LC.install(i, {"cap_mass_min_kg": 0.002, "items": {"nmr_tube_1": {}, "bottle": {}, "no_cap": {}}})
    assert list(r["caps_g"]) == ["nmr_tube_1"]
    v = i.env.scene["nmr_tube_1_cap"].root_view
    assert abs(float(v.m) - 0.002) < 1e-8 and abs(float(v.i[0, 0]) - 0.002) < 1e-8
    assert abs(float(i.env.scene["b1_cap"].root_view.m) - 0.012) < 1e-8 and abs(float(i.env.scene["other_cap"].root_view.m) - 1e-4) < 1e-9
