"""PYTHONPATH=. python $CHEMLAB_ADDITIONS/test_additions.py      in <your clone>/chemlab, about ten seconds"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import chemlab
from chemlab.world import kinetics as K
from chemlab.world import ledger as LG
from chemlab.world import substances as S
from try_additions import make_lab

REPO = Path(chemlab.__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO / 'chemlab' / 'tests_world'), str(REPO / 'skills' / 'chemistry-lab-assets' / 'scripts')]
# the library's own tests of substances and reactions: imported here, they run once more with our additions in the tables
from test_mass_balance import KineticsSteps, Templates      # noqa: E402,F401

RID, CO2 = 'citric_acid_bicarbonate_fizz', 'carbon_dioxide'


def vessel(masses, temperature_K=298.15):
    c = LG.Container('v', 'test', capacity_m3=20e-6, empty_mass_kg=0.016, closure='screw_cap', cap='off')
    for sid, kg in masses.items():
        c.add(sid, kg)
    c.temperature_K = temperature_K
    return c


def react(c, seconds, dt=1.0):
    k = K.VesselKinetics()
    for _ in range(int(seconds / dt)):
        k.step(c, dt)
        c.vent()
    return k


class Substances(unittest.TestCase):
    def test_every_value_has_a_source(self):
        for f in ('substances.json', 'material_properties.json'):
            for sid, rec in json.loads((HERE / 'data' / f).read_text(encoding='utf-8'))['substances'].items():
                for r in ([rec] if 'formula' in rec else rec.values()):
                    self.assertTrue(r.get('source'), (f, sid))

    def test_it_dissolves_as_the_handbook_says(self):
        self.assertAlmostEqual(S.water_solubility('citric_acid', 293.15), 0.592 / 0.408, places=2)
        c = vessel({'water': 1e-3, 'citric_acid': 2e-3}, 293.15)            # 2 g onto 1 g of water at 20 °C: not all of it
        self.assertAlmostEqual(c.phases()[1]['citric_acid'] * 1e3, 2.0 - 0.592 / 0.408, places=2)


class Reaction(unittest.TestCase):
    N = 0.30e-3 / 0.192123                                                  # mol of citric acid in 0.30 g

    def mix(self, **kw):
        return vessel({'water': 10e-3, 'citric_acid': 0.30e-3, 'sodium_bicarbonate': 0.45e-3}, **kw)

    def test_dry_powder_does_nothing(self):
        c = vessel({'citric_acid': 0.30e-3, 'sodium_bicarbonate': 0.45e-3})
        react(c, 600)
        self.assertEqual(c.vented_kg, {})

    def test_three_co2_leave_per_citric_acid(self):
        c = self.mix()
        before = c.gross_kg()
        react(c, 600)
        self.assertAlmostEqual(c.vented_kg[CO2], 3 * self.N * S.molar_mass(CO2), delta=1e-9)
        self.assertAlmostEqual(before - c.gross_kg(), c.vented_kg[CO2], delta=1e-8)     # what is missing on the balance is the gas
        self.assertAlmostEqual(c.mass('sodium_bicarbonate'), 0.45e-3 - 3 * self.N * S.molar_mass('sodium_bicarbonate'), delta=1e-9)

    def test_the_rate_is_the_one_we_wrote(self):
        for T, tau in ((298.15, 30.0), (308.15, 15.0)):                     # q10 = 2: ten degrees more, twice as fast
            k = react(self.mix(temperature_K=T), 30)
            self.assertAlmostEqual(k.extent_mol[RID] / self.N, 1 - math.exp(-30.0 / tau), places=3)

    def test_too_little_bicarbonate_stops_it(self):
        c = vessel({'water': 10e-3, 'citric_acid': 0.30e-3, 'sodium_bicarbonate': 0.10e-3})
        k = react(c, 600)
        self.assertAlmostEqual(k.extent_mol[RID], 0.10e-3 / S.molar_mass('sodium_bicarbonate') / 3, delta=1e-9)


class Thermometer(unittest.TestCase):
    def test_the_contract_is_valid(self):
        import asset_tool
        c = asset_tool.load_json(HERE / 'dip_thermometer' / 'asset.contract.json')
        self.assertEqual(asset_tool.validate_contract(c, HERE / 'dip_thermometer', check_files=True), [])

    def test_the_probe_lags(self):
        from dip_thermometer.runtime import DipThermometerRuntime
        rt = DipThermometerRuntime('t')
        rt.set_medium(rt.probe_K + 10, True)
        start = rt.probe_K
        for _ in range(4):
            rt.step(1.0)
        self.assertAlmostEqual(rt.probe_K - start, 10 * (1 - math.exp(-1)), places=6)

    def test_in_the_lab(self):
        with tempfile.TemporaryDirectory() as d, make_lab(d) as lab:
            def sh(cmd):
                return lab.sh(cmd)
            self.assertIn('display is dark', sh('chemlab run dip_thermometer measure').err)
            for switch in ('run dip_thermometer on', 'run dip_thermometer off', 'write dip_thermometer power.enabled true'):
                self.assertEqual(sh('chemlab ' + switch).exit_code, 0, switch)
            sh('chemlab robot pick warm_water')
            self.assertIn('is capped', sh('chemlab robot place dip_thermometer:under_probe').err)
            sh('chemlab robot place bench_pad:P3; chemlab robot uncap warm_water; chemlab robot pick warm_water')
            self.assertEqual(sh('chemlab robot place dip_thermometer:under_probe').exit_code, 0)
            shown = json.loads(sh('chemlab run dip_thermometer measure --json').out)['temperature_c']
            true = lab.backend.world.containers['warm_water'].temperature_K - 273.15
            self.assertLess(abs(shown - true), 0.5)
            r = sh('chemlab read dip_thermometer probe.temperature_k')      # the truth is not for the agent
            self.assertNotEqual(r.exit_code, 0)
            self.assertNotIn('probe.temperature_k', sh('chemlab describe dip_thermometer --json').out)


if __name__ == '__main__':
    unittest.main()
