"""Freezing in the material world, the 'dissolved' floor and the BUCHI Lyovapor bridge.

Z1  unitops.freeze_thaw (world spec 'freezing', unitops.FREEZING): latent heat plateau, ideal freezing-point depression, eutectic
    crystallization (formulation library Te), amorphous freeze concentrate (sucrose), ice sublimation (Murphy & Koop 2005), thawing.
Z2  world._dry_floor: an evaporating solution made up with the 'dissolved' flag dries completely (no 1e-44 kg 'a little liquid').
Z4  world/bridges_lyovapor.py on the Lyovapor runtime 1.3.3 plant: loading rules, sublimation into the condenser, collapse above Tc.

    cd chemlab/tests_world && python -m unittest test_freeze      (about 30 s)
"""
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world import unitops as U                     # noqa: E402

LYO = 'buchi_lyovapor_l250_pro'
HS20 = 'labware.agilent_hs_vial_20ml'
WG = 'labware.duran_watch_glass_60mm'


def make_lab(freezing=True, ids=(LYO, 'mt_xpr204e')):
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1, 'freezing': freezing}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_freeze_'), cfg, sandbox=False)


class Freezing(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world

    def vial(self, cid, masses, where='freezer_m20c', dissolved=None, cap='on'):
        c = self.w.new_container(cid, HS20, self.w.parse_location(where), masses=masses, cap=cap)
        c.temperature_K = 295.15
        if dissolved:
            c.info['dissolved'] = set(dissolved)
        return c

    def test_switch_off_water_stays_liquid(self):
        lab = make_lab(freezing=False)
        w = lab.backend.world
        c = w.new_container('v0', HS20, w.parse_location('freezer_m20c'), masses={'water': 10e-3}, cap='on')
        lab.chemlab('wait', '3h')
        self.assertLess(c.temperature_K, 255.0)
        self.assertFalse(c.info.get('frozen'))

    def test_water_freezes_on_a_latent_heat_plateau_and_thaws(self):
        c = self.vial('v1', {'water': 10e-3})
        plateau = []
        for _ in range(18):
            self.lab.chemlab('wait', '10min')
            f = (c.info.get('frozen') or {}).get('water', 0.0)
            if 0 < f < 10e-3:
                plateau.append(c.temperature_K)
        self.assertTrue(plateau and all(abs(t - 273.15) < 0.05 for t in plateau), plateau)
        self.assertAlmostEqual(c.info['frozen']['water'], 10e-3, places=9)
        self.assertLess(c.temperature_K, 258.0)
        _, solid, _ = c.phases()
        self.assertAlmostEqual(solid.get('water', 0.0), 10e-3, places=9)      # ice is filed as solid: a pour finds no liquid
        c.location = {'place': 'bench_pad', 'position': 'P1'}
        self.lab.chemlab('wait', '4h')
        self.assertFalse(c.info.get('frozen'))
        self.assertGreater(c.temperature_K, 285.0)

    def test_ideal_depression_and_eutectic(self):
        c = self.vial('v2', {'water': 10e-3, 'sodium_chloride': 1e-3}, dissolved={'sodium_chloride'})
        x = (10.0 / 18.015) / (10.0 / 18.015 + 2 * 1.0 / 58.443)              # 2 ions per NaCl (unitops.SALT_PARTICLES)
        ideal = 1.0 / (1.0 / 273.15 - S.R_J_MOL_K * math.log(x) / 6010.0)
        self.assertAlmostEqual(U.solution_freezing_point(c, 'water', 0.0), ideal, delta=0.01)
        self.assertAlmostEqual(ideal, 267.1, delta=0.1)                      # -6.0 C ideal for 9.1 % w/w NaCl
        g = self.vial('v3', {'water': 10e-3, 'glycine': 0.5e-3}, dissolved={'glycine'})
        self.lab.chemlab('wait', '3h')
        self.assertIn('glycine', g.info.get('crystallized') or ())          # below Te 269.65 K (formulation library) it crystallizes
        self.assertAlmostEqual(g.info['frozen']['water'], 10e-3, places=8)  # and the ice takes all the water
        g.location = {'place': 'bench_pad', 'position': 'P2'}
        self.lab.chemlab('wait', '4h')
        self.assertIn('glycine', g.info.get('dissolved') or ())              # thawed: back in solution
        self.assertFalse(g.info.get('crystallized'))

    def test_sucrose_freeze_concentrate_keeps_unfrozen_water(self):
        c = self.vial('v4', {'water': 10e-3, 'sucrose': 1e-3}, dissolved={'sucrose'})
        self.lab.chemlab('wait', '3h')
        liquid, _, _ = c.phases()
        self.assertGreater(liquid.get('water', 0.0), 0.05e-3)               # amorphous: an unfrozen concentrate stays
        self.assertLess(liquid.get('water', 0.0), 0.5e-3)
        self.assertEqual(c.info.get('dissolved'), {'sucrose'})

    def test_open_ice_sublimes_in_the_freezer(self):
        c = self.w.new_container('wg1', WG, self.w.parse_location('freezer_m20c'), masses={'water': 4e-3})
        self.lab.chemlab('wait', '3h')
        f0 = c.info['frozen']['water']
        self.lab.chemlab('wait', '10h')
        lost = f0 - c.info['frozen']['water']
        self.assertGreater(lost, 0.0)
        self.assertLess(lost, 1e-3)                                          # p_ice(-20 C) = 103 Pa: slow, not gone
        self.assertAlmostEqual(c.info['frozen']['water'], c.mass('water'), places=12)
        self.assertAlmostEqual(S.ice_vapor_pressure(273.16), 611.657, delta=0.05)

    def test_dissolved_solution_dries_completely(self):
        c = self.w.new_container('wg2', WG, self.w.parse_location('bench_pad:P3'), masses={'methanol': 1.0e-3, 'acetanilide': 20e-6})
        c.info['dissolved'] = {'acetanilide'}
        self.lab.chemlab('wait', '6h')
        self.assertEqual(c.mass('methanol'), 0.0)
        self.assertNotIn('liquid', c.by_eye())
        self.assertAlmostEqual(c.mass('acetanilide'), 20e-6, delta=1e-8)     # (a little sublimes: physics round)


class LyovaporBridge(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world
        self.b = self.w.bridges[LYO]

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def ev(self, sid):
        return self.lab.backend.evaluator_read(LYO, [sid])['observations'][sid]['value']

    def frozen_dish(self, cid, solute, kg_solute, pos):
        c = self.w.new_container(cid, WG, self.w.parse_location('workup_pad:%s' % pos), masses={'water': 3e-3, solute: kg_solute})
        c.info['dissolved'] = {solute}
        for _ in range(20):                                                  # as in the freezer: held at -20 C until frozen
            c.temperature_K = 253.15
            U.freeze_thaw(c)
        c.temperature_K = 253.15
        self.assertGreater(c.info['frozen']['water'], 2.5e-3)
        return c

    def test_default_lab_freeze_dryer_is_vented_and_loading_rules(self):
        self.assertEqual(self.ev('system.status'), 'Standby')
        self.assertAlmostEqual(self.ev('vacuum.pressure_pa'), 101325.0)
        c = self.frozen_dish('d0', 'sucrose', 0.15e-3, 'P1')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 'd0')
        r = self.cl('robot', 'place', LYO + ':shelf_1_p1', ok=False)
        self.assertIn('CHAMBER_CLOSED', r.out + r.err)
        self.cl('call', LYO, 'chamber.set_open', '--open', 'true')
        self.cl('robot', 'place', LYO + ':shelf_1_p1')
        tall = self.w.new_container('t0', 'labware.falcon_tube_50ml', self.w.parse_location('workup_pad:P3'), masses={'water': 1e-3})
        self.cl('robot', 'pick', 't0')
        r = self.cl('robot', 'place', LYO + ':shelf_2_p1', ok=False)
        self.assertIn('DOES_NOT_FIT', r.out + r.err)

    def run_cycle(self, shelf_k, pressure_pa, hours):
        c = self.frozen_dish('d1', 'sucrose', 0.15e-3, 'P1')
        self.cl('call', LYO, 'process.set_parameter', '--pressure_pa', str(pressure_pa), '--shelf_temperature_k', str(shelf_k))
        self.cl('call', LYO, 'thermal.set_protection_temperature', '--temperature_k', '313.15')
        self.cl('call', LYO, 'process.condition')
        self.cl('wait', '45min')
        c.temperature_K = 253.15
        self.cl('call', LYO, 'chamber.set_open', '--open', 'true')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 'd1')
        self.cl('robot', 'place', LYO + ':shelf_1_p1')
        self.cl('call', LYO, 'chamber.set_open', '--open', 'false')
        self.cl('call', LYO, 'process.start')
        self.cl('wait', '%dh' % hours)
        return c

    def test_cold_shelf_dries_below_the_collapse_temperature(self):
        c = self.run_cycle(253.15, 10.0, 2)
        rec = self.b.record['d1']
        self.assertGreater(rec['sublimed_kg'], 0.5e-3)
        self.assertLess(rec['Tp_max_K'], 242.15)                              # sucrose Tc -31 C (formulation library)
        self.assertFalse([e for e in self.w.events if e['kind'] == 'quality'])
        self.assertAlmostEqual(self.ev('condenser.ice_mass_kg'), rec['sublimed_kg'], delta=1e-9)
        self.assertLess(self.ev('vacuum.pressure_pa'), 11.0)
        self.assertLess(c.temperature_K, 242.15)

    def test_warm_shelf_collapses_sucrose(self):
        self.run_cycle(293.15, 20.0, 1)
        q = [e for e in self.w.events if e['kind'] == 'quality' and e['container'] == 'd1']
        self.assertTrue(q and q[0]['rule'] == 'collapse', q)
        self.assertIn('collapsed', self.w.containers['d1'].label)


if __name__ == '__main__':
    unittest.main()
