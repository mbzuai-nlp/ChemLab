"""12-22: a pour out of a vessel with solids in it (a suspension) starts with a known volume."""
from types import SimpleNamespace as NS

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

from rua.host2.labtask.expand import Expander  # noqa: E402


def _fill(solid, liquid_m3=17.0e-6):
    flask = NS(phases=lambda: ({"water": 1.7e-2}, solid, {}), liquid_volume_m3=lambda: liquid_m3, info={})
    return Expander(NS(containers={"rbf_50ml_1": flask}, robot=NS(spot="pads_fume_hood"))).fill_before("rbf_50ml_1")


def test_a_suspension_has_a_volume():
    f = _fill({"acetanilide": 0.6e-3})
    assert f["src_liquid_ml_before"] == 17.0 and f["src_solid_g_before"] == 0.6
    assert 17.3 < f["src_fill_ml_before"] < 17.7          # 0.6 g at 1.2 g/mL beside 17 mL of liquid


def test_a_clear_liquid_keeps_its_plan():
    assert _fill({}) == {"src_liquid_ml_before": 17.0, "src_liquid_basis": "the lab's record"}


def test_the_judge_takes_it_only_when_it_has_no_reading_of_its_own():
    import inspect

    from rua.skills.pour import scene
    src = inspect.getsource(scene.begin)
    assert src.index("PC.fill_ml(") < src.index('ctx["fill0"][0] is None and plan.get("src_fill_ml_before")') < src.index("PourWatch(")
