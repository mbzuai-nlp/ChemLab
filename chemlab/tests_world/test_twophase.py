"""Two liquid phases in a container: world/lle.py, the ledger / robot hooks, the separatory
funnel verbs, and the kinetics agent's small fixes (T0a alkali-metal salts stay in the water, T0b sodium benzoate solubility).

    cd chemlab/tests_world && python -m unittest test_twophase        (about 10 s)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import ledger as LG                     # noqa: E402
from chemlab.world import lle                              # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world import unitops as U                     # noqa: E402

M = S.molar_mass
FUNNEL = 'labware.dwk_duran_separating_funnel_250ml'


def vessel(masses, two_phase=True, cap='off'):
    c = LG.Container('v', 't', capacity_m3=250e-6, empty_mass_kg=0.2, closure='stopper', cap=cap, masses=masses)
    c.two_phase = two_phase
    return c


def crude(two_phase=True):
    """1.0 g benzoic acid + 1.0 g biphenyl in 30 mL ethyl acetate, 20 mL 5 % NaHCO3 (11.9 mmol) on top."""
    return vessel({'ethyl_acetate': 30e-6 * 902.0, 'benzoic_acid': 1.0e-3, 'biphenyl': 1.0e-3, 'water': 0.020,
                   'sodium_bicarbonate': 1.0e-3}, two_phase)


class Salts(unittest.TestCase):
    def test_alkali_salts_are_not_organic(self):                       # T0a
        for sid in ('sodium_acetate', 'sodium_benzoate', 'potassium_hydrogen_phthalate'):
            self.assertTrue(LG.is_ionic(sid), sid)
        self.assertFalse(LG.is_ionic('benzoic_acid'))
        # one organic liquid still dissolves a salt with C and H by the organic rules (rose bengal in methanol: l5_photooxygenation)
        c = LG.Container('m', 't', capacity_m3=1e-4, empty_mass_kg=0.05, masses={'methanol': 0.02, 'rose_bengal': 2e-5})
        self.assertEqual(c.phases()[1], {})
        org, aq = U.partition({'ethyl_acetate': 0.027, 'sodium_benzoate': 1e-3, 'sodium_acetate': 5e-4}, {'water': 0.02}, 10.0)
        self.assertNotIn('sodium_benzoate', org)
        self.assertNotIn('sodium_acetate', org)
        self.assertAlmostEqual(aq['sodium_benzoate'], 1e-3, delta=1e-12)

    def test_sodium_benzoate_solubility(self):                         # T0b: ICSC 63 g/100 mL at 20 C, Merck 1 g / 1.4 mL boiling
        self.assertAlmostEqual(S.water_solubility('sodium_benzoate', 293.15), 0.63, places=6)
        self.assertAlmostEqual(S.water_solubility('sodium_benzoate', 373.15), 0.714, places=6)


class Phases(unittest.TestCase):
    def test_switch_off_keeps_one_liquid(self):
        c = crude(two_phase=False)
        self.assertIsNone(lle.layers(c))
        self.assertTrue(c.by_eye().startswith('liquid ~'))

    def test_immiscible_pair_splits_organic_on_top(self):
        c = vessel({'ethyl_acetate': 30e-6 * 902.0, 'water': 0.020})
        L = lle.layers(c)
        self.assertIsNotNone(L)
        self.assertEqual(L['upper_is'], 'organic')
        sp = L['split']
        # ethyl acetate in the water up to its cited solubility (0.08 kg/kg x 0.98 of the water), water in it up to 3.3 wt %
        self.assertAlmostEqual(sp['aq']['ethyl_acetate'] / sp['aq']['water'], 0.08, delta=0.004)
        self.assertAlmostEqual(sp['org']['water'] / sp['org']['ethyl_acetate'], 0.033 / 0.967, delta=1e-4)
        self.assertIn('two liquid layers', c.by_eye())

    def test_one_phase_rules(self):
        # a little water dissolves in ethyl acetate (3.3 wt %): one phase
        self.assertIsNone(lle.layers(vessel({'ethyl_acetate': 0.030, 'water': 0.0005})))
        # co-solvent rule: more ethanol than water makes one phase
        self.assertIsNone(lle.layers(vessel({'ethyl_acetate': 0.010, 'water': 0.010, 'ethanol': 0.012})))
        # methanol and water: miscible
        self.assertIsNone(lle.layers(vessel({'methanol': 0.010, 'water': 0.010})))

    def test_bicarbonate_takes_the_acid(self):
        c = crude()
        liquid, solid, _ = c.phases()
        self.assertEqual(solid, {})                                     # the acid goes into the water as its salt
        n = lle.degas_co2(c)
        self.assertGreater(n, 0.005)                                    # ~7.5 mmol CO2 above its 1 atm solubility
        self.assertIn('carbon_dioxide', c.phases()[2])
        sp = lle.layers(c)['split']
        self.assertGreater(sp['pH'], 6.5)
        self.assertGreater(sp['aq']['benzoic_acid'] / 1e-3, 0.85)       # most of the acid in the water ...
        self.assertGreater(sp['org']['biphenyl'] / 1e-3, 0.999)         # ... the neutral compound in the ethyl acetate
        c.vent()
        self.assertNotIn('carbon_dioxide', c.masses)                    # an open vessel loses the gas

    def test_drain_and_acidify(self):
        c = crude()
        lle.degas_co2(c)
        c.vent()
        L = lle.layers(c)
        low = lle.take_layer(c, L['V_lower'], 'lower')
        self.assertGreater(low.get('water', 0), 0.018)
        self.assertLess(low.get('biphenyl', 0), 1e-6)
        self.assertGreater(c.mass('biphenyl'), 0.999e-3)
        a = LG.Container('e', 't', capacity_m3=250e-6, empty_mass_kg=0.1, masses=low)
        a.two_phase = True
        self.assertEqual(a.phases()[1], {})
        a.add('hydrochloric_acid', 0.015 * M('hydrochloric_acid'))     # 15 mmol HCl > the 11.9 mmol base
        solid = a.phases()[1].get('benzoic_acid', 0.0)
        self.assertGreater(solid, 0.8 * low['benzoic_acid'])             # the acid comes out

    def test_upper_layer_first(self):
        c = vessel({'ethyl_acetate': 30e-6 * 902.0, 'water': 0.020})
        up = lle.take_layer(c, 10e-6, 'upper')
        self.assertGreater(up.get('ethyl_acetate', 0) / sum(up.values()), 0.9)


class FunnelInTheWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = single(['esco_efa5uduvw'], load_config())
        cfg['inventory'] = 'inventory_default.json'
        cfg['world'] = {'two_phase': True}
        cls.lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_twophase_'), cfg, sandbox=False).start()
        cls.w = cls.lab.backend.world
        if FUNNEL not in cls.w.catalog():
            raise unittest.SkipTest('catalog has no separatory funnel')

    @classmethod
    def tearDownClass(cls):
        cls.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def test_shake_vent_settle_drain(self):
        w = self.w
        f = w.new_container('sf_t', FUNNEL, w.parse_location('hood_pad:P1'), masses={'ethyl_acetate': 30e-6 * 902.0, 'water': 0.020},
                            cap='off')
        b = w.new_container('rx_t', 'labware.duran_gl45_250ml_clear', w.parse_location('hood_pad:P2'), masses={}, cap='off')
        self.cl('robot', 'goto', 'fume_hood')
        r = self.cl('robot', 'drain', 'sf_t', '--to', 'rx_t', '--phase', 'lower', ok=False)    # still mixed? no: never mixed -> settled
        self.assertEqual(r.exit_code, 0, r.out + r.err)
        self.assertLess(f.mass('water'), 0.002)                       # the aqueous layer left, the ethyl acetate stayed
        b.masses.clear()
        f.add('water', 0.020)
        self.cl('robot', 'recap', 'sf_t')
        self.cl('robot', 'swirl', 'sf_t', '--time', '30s')            # a long first shake without venting: safety event
        ev = [e for e in w.events if e.get('rule') == 'separatory_funnel_not_vented']
        self.assertEqual(len(ev), 1, w.events)
        self.cl('robot', 'vent', 'sf_t')
        self.cl('robot', 'swirl', 'sf_t', '--time', '30s')            # after venting: no new event
        self.assertEqual(len([e for e in w.events if e.get('rule') == 'separatory_funnel_not_vented']), 1)
        r = self.cl('robot', 'drain', 'sf_t', '--to', 'rx_t', '--phase', 'lower', ok=False)
        self.assertNotEqual(r.exit_code, 0)                           # stoppered
        self.cl('robot', 'vent', 'sf_t')
        self.cl('robot', 'uncap', 'sf_t')
        self.assertIn('cloudy', f.by_eye())                           # still dispersed right after the shake
        r = self.cl('robot', 'drain', 'sf_t', '--to', 'rx_t', '--phase', 'lower', ok=False)
        self.assertNotEqual(r.exit_code, 0)                           # no interface yet
        self.cl('wait', '2min')
        self.assertIn('two liquid layers', f.by_eye())
        self.cl('robot', 'drain', 'sf_t', '--to', 'rx_t', '--phase', 'lower')
        self.assertGreater(b.mass('water'), 0.018)
        self.assertLess(b.mass('ethyl_acetate'), 0.003)


if __name__ == '__main__':
    unittest.main()
