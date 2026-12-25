"""The digestion model (chemlab/world/digestion.py) and the digestion bridges (world/bridges_digest.py):
element balance of every step, the cited residual-carbon plateaus, metal fines released with their host, acid dissolution of
insoluble solids, UV/H2O2 mineralisation limited by the oxidant, and what the manuals imply each instrument refuses.

    cd chemlab/tests_world && python -m unittest test_bridge_digest      (about 60 s)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import digestion as D                   # noqa: E402
from chemlab.world import elements as E                    # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world.ledger import Container                 # noqa: E402

MW, DP, UV, XPR, HX = 'multiwave_7101', 'scp_digiprepms', 'metrohm_909uv', 'mt_xpr204e', 'buchi_hydrolexh'


def vessel(masses, cap='on'):
    c = Container('v', 'x', capacity_m3=50e-6, empty_mass_kg=0.01, closure='screw_cap', cap=cap)
    for sid, kg in masses.items():
        c.add(sid, kg)
    return c


def acid(ml):      # ledger millilitres of the lab's 65 % nitric acid (the default lab's stock: 904.2 g HNO3 + 486.9 g water)
    return {'nitric_acid': ml * 1e-3 * 0.65, 'water': ml * 1e-3 * 0.35}


def run(c, steps, fn='acid'):
    for T in D.programme(steps):
        c.temperature_K = T
        D.solid_acid_step(c, 1.0, T)
        D.acid_step(c, 1.0, T)
        D.metal_step(c, 1.0, T)
    return c


def elements(c):
    """Element amounts (mol) of the ledger: species moles by the shared table's molar masses x formula counts (the model balances
    moles; the table's molar masses and the CIAAW atomic weights differ by up to 0.3 %, so element kg is not the conserved quantity)."""
    out = {}
    for sid, kg in c.masses.items():
        for el, k in (E.composition_of(sid) or {}).items():
            out[el] = out.get(el, 0.0) + kg / S.molar_mass(sid) * k
    return out


class Model(unittest.TestCase):
    def assertConserved(self, before, c):
        after = elements(c)
        for el in set(before) | set(after):
            self.assertAlmostEqual(before.get(el, 0.0), after.get(el, 0.0), delta=1e-9 * max(1e-9, before.get(el, 0.0)), msg=el)

    def test_balance_and_plateaus(self):
        for org, cls in (('biphenyl', 'lipid'), ('sucrose', 'carbohydrate'), ('acetanilide', 'protein'), ('sulfanilamide', 'protein')):
            self.assertEqual(D.matrix_class(org), cls)
            for T_C, rcc in ((200, D.rcc_inf(cls, 473.15)), (240, D.rcc_inf(cls, 513.15))):
                c = vessel(dict(acid(4.0), **{org: 0.1e-3}))
                el0 = elements(c)
                run(c, [(T_C, 600, 1200)])
                self.assertConserved(el0, c)
                self.assertLess(c.mass(org), 1e-12, org)                         # destroyed above its onset
                self.assertAlmostEqual(D.residual_carbon_fraction(c), rcc, delta=0.01, msg=(org, T_C))
        # the cited points: liver 22 % / 9 %, rice 7 % / 1 % (Garitta 2021 Table 6), viscera 46 % (Gonzalez 2009 Fig. 1)
        self.assertAlmostEqual(D.rcc_inf('protein', 473.15), 0.22)
        self.assertAlmostEqual(D.rcc_inf('protein', 513.15), 0.09)
        self.assertAlmostEqual(D.rcc_inf('carbohydrate', 513.15), 0.01)
        self.assertAlmostEqual(D.rcc_inf('lipid', 448.15), 0.46)

    def test_below_onset_and_dilute_acid_nothing(self):
        c = run(vessel(dict(acid(4.0), biphenyl=0.1e-3)), [(150, 600, 1800)])     # lipid onset 160 C
        self.assertAlmostEqual(c.mass('biphenyl'), 0.1e-3)
        c = run(vessel({'water': 4e-3, 'nitric_acid': 0.1e-3, 'biphenyl': 0.1e-3}), [(240, 600, 600)])   # 0.4 M < 0.7 M
        self.assertAlmostEqual(c.mass('biphenyl'), 0.1e-3)

    def test_oxidant_limits_and_h2o2_first(self):
        c = vessel(dict(acid(0.5), biphenyl=0.2e-3))                              # 0.33 g HNO3 for 0.2 g biphenyl: too little
        run(c, [(240, 600, 1200)])
        self.assertTrue(D.record(c)['oxidant_exhausted'])
        self.assertGreater(c.mass('biphenyl'), 0.0)
        c = vessel(dict(acid(4.0), sucrose=0.05e-3, hydrogen_peroxide=0.3e-3))
        hno3 = c.mass('nitric_acid')
        D._react(c, 'sucrose', 1e-7)
        self.assertLess(c.mass('hydrogen_peroxide'), 0.3e-3)
        self.assertAlmostEqual(c.mass('nitric_acid'), hno3)                        # H2O2 gave the electrons first

    def test_pd_released_with_its_host(self):
        for extra, product in (({}, 'palladium_ii_nitrate'), ({'hydrochloric_acid': 0.5e-3}, 'tetrachloropalladic_acid')):
            c = vessel(dict(acid(4.0), biphenyl=0.1e-3, palladium=10e-9, **extra))
            el0 = elements(c)
            c.temperature_K = 433.0                       # held below the lipid onset: the host stays, so does the Pd
            for _ in range(600):
                D.metal_step(c, 1.0, 433.0)
            self.assertAlmostEqual(c.mass('palladium'), 10e-9, delta=1e-15)
            run(c, [(200, 600, 900)])
            self.assertLess(c.mass('palladium'), 1e-11)                               # 0.1 % left (tau 120 s)
            self.assertAlmostEqual(E.container_elements(c, 'liquid').get('Pd', 0.0), 10e-9, delta=1e-11)
            self.assertGreater(c.mass(product), 0.0)
            self.assertConserved(el0, c)

    def test_insoluble_solids_in_acid(self):
        c = vessel(dict(acid(5.0), calcium_carbonate=0.2e-3, magnesium_oxide=0.1e-3, silica=0.1e-3), cap='off')
        el0 = elements(c)
        run(c, [(95, 600, 1800)])
        self.assertLess(c.mass('calcium_carbonate') + c.mass('magnesium_oxide'), 1e-9)
        self.assertAlmostEqual(c.mass('silica'), 0.1e-3)
        self.assertConserved(el0, c)

    def test_uv_mineralisation_needs_h2o2(self):
        c = vessel({'water': 10e-3, 'acetophenone': 0.2e-6, 'hydrogen_peroxide': 30e-6})
        el0 = elements(c)
        for _ in range(100):
            D.uv_step(c, 30.0 * 1e-9)                      # 30 s at the runtime's host [OH] 1e-9 mol/m3
        self.assertLess(c.mass('acetophenone'), 0.2e-6 * 0.01)
        self.assertConserved(el0, c)
        c = vessel({'water': 10e-3, 'acetophenone': 0.2e-6})
        D.uv_step(c, 3e-6)
        self.assertAlmostEqual(c.mass('acetophenone'), 0.2e-6)
        self.assertTrue(D.record(c)['oxidant_exhausted'])
        c = vessel({'water': 10e-3, 'sulfanilamide': 0.5e-6, 'hydrogen_peroxide': 30e-6})
        D.uv_step(c, 3e-6)
        self.assertAlmostEqual(E.container_elements(c, 'liquid', 'mol').get('S'), 0.5e-6 / S.molar_mass('sulfanilamide'), delta=3e-9)
        self.assertGreater(c.mass('sulfuric_acid'), 0.0)

    def test_uv_organics_share_a_short_oxidant(self):
        # a sugar-rich effluent: 40 mg glucose (about 0.53 mmol e- per 10 mg) on 33 mg H2O2 (1.96 mmol e-): both organics (same
        # default k_OH) mineralise to the same share - the sugar does not take the oxidant first
        c = vessel({'water': 10e-3, 'glucose': 40e-6, 'sulfanilamide': 0.2e-6, 'hydrogen_peroxide': 33.3e-6})
        c.info['dissolved'] = {'glucose'}
        el0 = elements(c)
        for _ in range(200):
            D.uv_step(c, 30.0 * 1e-9)
        f_glc = 1 - c.mass('glucose') / 40e-6
        f_sul = 1 - c.mass('sulfanilamide') / 0.2e-6
        self.assertTrue(D.record(c)['oxidant_exhausted'])
        self.assertLess(c.mass('hydrogen_peroxide'), 33.3e-6 * 0.01)
        self.assertGreater(f_glc, 0.2)
        self.assertLess(f_sul, 0.8)
        self.assertAlmostEqual(f_glc, f_sul, delta=0.05)
        self.assertConserved(el0, c)


def make_lab(ids):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_digest_'), cfg, sandbox=False)


class Bridges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab([MW, DP, UV, XPR, HX])
        cls.w = cls.lab.backend.world

    def cl(self, *a, ok=True, code=None):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            if code:
                self.assertIn(code, r.out + r.err)
        return r

    def test_multiwave_refusals_and_rack(self):
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'digitube_8')
        self.cl('run', MW, 'open', 'door')
        self.cl('robot', 'place', MW + ':pos_1', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'hood_pad:P6')
        self.cl('robot', 'pick', 'mw_vial_8')
        self.cl('robot', 'place', 'hood_pad:P5')
        self.cl('robot', 'uncap', 'mw_vial_8')
        self.cl('robot', 'pick', 'mw_vial_8')
        self.cl('robot', 'place', MW + ':pos_3', ok=False, code='NOT_COVERED')
        self.cl('robot', 'place', 'hood_pad:P5')
        v = self.w.containers['mw_vial_8']
        v.add('water', 6e-3)
        self.cl('robot', 'recap', 'mw_vial_8')
        self.cl('robot', 'pick', 'mw_vial_8')
        self.cl('robot', 'place', MW + ':pos_3', ok=False, code='OVERFILL')
        v.add('water', -3e-3)
        self.cl('run', MW, 'close', 'door')
        self.cl('robot', 'place', MW + ':pos_3', ok=False, code='DOOR_CLOSED')
        self.cl('run', MW, 'open', 'door')
        self.cl('robot', 'place', MW + ':pos_3')
        self.assertTrue(self.lab.backend.evaluator_read(MW, ['rack.occupied_slots'])['observations']['rack.occupied_slots']['value'][2])
        self.cl('robot', 'uncap', 'mw_vial_8', ok=False, code='IN_RACK')
        self.cl('robot', 'pick', 'mw_vial_8')
        self.assertFalse(self.lab.backend.evaluator_read(MW, ['rack.occupied_slots'])['observations']['rack.occupied_slots']['value'][2])
        self.cl('robot', 'place', 'hood_pad:P5')

    def test_digiprep_only_digitubes_and_fill_to_mark(self):
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'digitube_7')
        self.cl('robot', 'place', DP + ':pos_7')
        self.cl('robot', 'pick', 'digitube_7')
        self.cl('robot', 'place', 'hood_pad:P4')
        self.cl('robot', 'uncap', 'digitube_7')
        b = self.w.new_container('wb_test', 'labware.duran_gl45_500ml_clear', self.w.parse_location('hood_pad:P3'), label='water',
                                 masses={'water': 0.2}, cap='off')
        self.assertIsNotNone(b)
        self.cl('robot', 'pick', 'wb_test')
        self.cl('robot', 'fill-to-mark', 'digitube_7', '--mark', '23mL', ok=False, code='NO_SUCH_MARK')
        self.cl('robot', 'fill-to-mark', 'digitube_7', '--mark', '25mL')
        t = self.w.containers['digitube_7']
        self.assertAlmostEqual(t.fill_m3(), 25e-6, delta=0.125e-6)                 # Class A +-0.25 mL at 50 mL, scaled
        self.cl('robot', 'fill-to-mark', 'digitube_7', '--mark', '10mL', ok=False, code='OVER_MARK')
        self.cl('robot', 'place', 'hood_pad:P3')
        self.cl('robot', 'fill-to-mark', 'digitube_7', '--mark', '50mL', ok=False, code='NOTHING_HELD')

    def test_909_quartz_shield_and_sync(self):
        # the sample holder 6.2041.240 goes in and comes out of the wet end whole (909 manual p.17, p.27, p.28)
        H = 'uv909_sample_holder'
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'uv_vessel_12', ok=False, code='NO_ACCESS')         # not one by one out of the wet end
        self.cl('robot', 'pick', H)
        self.cl('robot', 'place', 'analysis_pad:P6')
        vols = self.lab.backend.evaluator_read(UV, ['truth.volume_m3'])['observations']['truth.volume_m3']['value']
        self.assertEqual(vols[11], 0.0)                                              # the runtime knows the holder is out
        self.cl('run', UV, 'method', 'temp=90C', 'hold=60min')
        self.cl('run', UV, 'close', 'shield')
        self.cl('wait', '2')
        self.cl('run', UV, 'start', ok=False, code='NO_HOLDER')                     # no digestion without the holder in the wet end
        self.cl('run', UV, 'open', 'shield')
        self.cl('wait', '2')
        self.cl('robot', 'pick', 'uv_vessel_12')                                     # out of the holder on the bench
        self.cl('robot', 'place', UV + ':pos_12', ok=False, code='NO_ACCESS')
        self.cl('robot', 'place', 'analysis_pad:P5')
        self.cl('robot', 'pick', H)
        self.cl('robot', 'place', UV + ':holder', ok=False, code='NOT_FULL')         # only a fully filled holder goes in
        self.cl('robot', 'place', 'analysis_pad:P6')
        self.cl('robot', 'pick', 'uv_vessel_12')
        self.cl('robot', 'place', H + ':pos_12')
        self.cl('run', UV, 'close', 'shield')
        self.cl('wait', '2')
        self.cl('robot', 'pick', H)
        self.cl('robot', 'place', UV + ':holder', ok=False, code='SHIELD_CLOSED')
        self.cl('run', UV, 'open', 'shield')
        self.cl('wait', '2')
        self.cl('robot', 'place', UV + ':holder')
        vols = self.lab.backend.evaluator_read(UV, ['truth.volume_m3'])['observations']['truth.volume_m3']['value']
        self.assertAlmostEqual(vols[11], 10e-6, delta=0.2e-6)
        self.assertEqual(self.lab.backend.world.containers['uv_vessel_12'].location, {'instrument': UV, 'slot': 'pos_12'})


    def test_hydrolex_filtration_keeps_fat_on_celite(self):
        w = self.w
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'mw_vial_7')
        self.cl('robot', 'place', HX + ':vessel_2', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'digest_rack:V7')
        v, t = w.containers['hx_vessel_2'], w.containers['hx_tube_2']
        for sid, kg in (('water', 0.085), ('hydrochloric_acid', 0.0146), ('tripalmitin', 0.5e-3), ('glucose', 1.0e-3), ('celite_545', 2e-3)):
            v.add(sid, kg)
        t.add('silica', 20e-3)
        t.add('celite_545', 2e-3)
        self.cl('robot', 'pick', 'hx_tube_2')
        self.cl('robot', 'place', HX + ':tube_2')
        self.cl('robot', 'pick', 'hx_vessel_2')
        self.cl('robot', 'place', HX + ':vessel_2')
        self.assertEqual(sorted(self.w.bridges[HX].host.channels), [2])              # the runtime knows the world's vessel
        self.cl('run', HX, 'power', 'on')
        self.cl('run', HX, 'method', 'hold=2min')
        self.cl('run', HX, 'preheat', 'on', '--wait')
        self.cl('run', HX, 'load', '2')
        self.cl('robot', 'pick', 'hx_tube_2', ok=True)                                 # the tube may come out before the run ...
        self.cl('robot', 'place', HX + ':tube_2')
        self.cl('run', HX, 'start')
        self.cl('run', HX, 'wait', '--max', '2h')
        self.cl('robot', 'pick', 'hx_vessel_2', ok=False, code='RACK_DOWN')
        self.cl('call', HX, 'rack.set_raised', '--raised', 'true')
        self.cl('wait', '1min')
        self.cl('call', HX, 'filtration.start')
        self.cl('wait', '3min')
        self.assertAlmostEqual(t.mass('tripalmitin'), 0.5e-3, delta=1e-9)                   # the fat on the Celite bed
        self.assertAlmostEqual(t.mass('celite_545'), 4e-3, delta=1e-9)
        self.assertLess(t.mass('glucose'), 0.05e-3)                                         # dissolved: through to waste (bed holds a little)
        self.assertGreater(w.containers['hydrolex_waste'].mass('hydrochloric_acid'), 0.01)
        self.assertIn('acidic', t.label)                                                    # pH paper before any rinse
        self.assertFalse(v.masses)


if __name__ == '__main__':
    unittest.main()
