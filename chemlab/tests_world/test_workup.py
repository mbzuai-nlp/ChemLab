"""The work-up physics of the material world (chemlab/world/workup.py and the robot rules around it), in a small lab:
ice bath (energy balance with melting ice), vacuum vs gravity filtration on a Büchner funnel, slurry pour vs decanting, hot
pours, where a round-bottom flask may stand (cork rings, Mya 4 inserts), the vacuum holding the funnel, and the substance data
behind them (vapour-pressure reference points, van 't Hoff solubility interpolation).

    cd chemlab/tests_world && python -m unittest test_workup      (about 30 s)
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world import workup as WU                     # noqa: E402

IDS = ['radleys_mya4', 'vacuubrand_pc3001_vario_select', 'ika_plate_rctdigital', 'esco_efa5uduvw']


def make_lab():
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_workup_'), cfg, sandbox=False)


class Workup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab()
        cls.w = cls.lab.backend.world
        need = {f: cls.w.find_type({'family': f}) for f in ('round_bottom_flask', 'buchner_funnel', 'filter_flask', 'filter_paper', 'ice_bath')}
        missing = [f for f, t in need.items() if t is None]
        if missing:
            raise unittest.SkipTest('catalog has no %s yet' % ', '.join(missing))
        cls.rbf50 = cls.w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 50})
        cls.rbf100 = cls.w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 100})

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def new(self, cid, type_id, where, masses, T=None):
        c = self.w.new_container(cid, type_id, self.w.parse_location(where) if isinstance(where, str) else where, masses=masses)
        if T is not None:
            c.temperature_K = T
        return c

    # ------------------------------------------------------------------ ice bath
    def test_ice_bath_energy_balance(self):
        bath = self.w.baths['ice_bath']
        ice0, t0 = bath.ice_kg, self.lab.backend.now()
        c = self.new('ib_rbf', self.rbf50, {'place': 'ice_bath', 'position': bath.positions[-1]}, {'water': 0.020}, T=333.15)
        C = WU.heat_capacity(c)
        q_vessel = C * (333.15 - WU.ICE_K)
        self.cl('wait', '30min')
        self.assertLess(c.temperature_K, WU.ICE_K + 1.0)
        dt = self.lab.backend.now() - t0
        q_room = bath.ua_room() * (self.w.ambient_K - WU.ICE_K) * dt
        melted = ice0 - bath.ice_kg
        self.assertAlmostEqual(melted * WU.LATENT_FUSION_J_KG, q_vessel + q_room, delta=0.03 * (q_vessel + q_room))
        c.location = {'place': 'glassware_cabinet', 'position': 'G99'}

    # ------------------------------------------------------------------ filtration
    def _rig(self, tag, pump):
        flask = self.new('ff_' + tag, self.w.find_type({'family': 'filter_flask'}),
                         {'instrument': 'vacuubrand_pc3001_vario_select', 'slot': 'filter_flask'}, {})
        f = self.new('bf_' + tag, self.w.find_type({'family': 'buchner_funnel'}), {'on': flask.id}, {})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'fit-paper', f.id)
        if pump:
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'setpoint', '200mbar')
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'start')
            self.cl('wait', '1min')
        return flask, f

    def _unrig(self, flask, f, pump):
        if pump:
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'stop')
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'vent')
            self.cl('wait', '30s')
        f.location = {'place': 'glassware_cabinet', 'position': 'G98'}
        flask.location = {'place': 'glassware_cabinet', 'position': 'G97'}

    def test_vacuum_filtration_fast_gravity_slow(self):
        for pump in (True, False):
            flask, f = self._rig('v' if pump else 'g', pump)
            f.put({'water': 0.020, 'aspirin': 0.001})
            self.cl('wait', '1min')
            liquid, solid, _ = f.phases()
            free = WU._volume(liquid) - WU.CAKE_POROSITY / (1 - WU.CAKE_POROSITY) * WU._volume(solid)
            if pump:
                self.assertLess(free, 1e-8, 'under vacuum the free liquid is through in a minute')
                self.cl('wait', '10min')
                self.assertLess(f.info['cake_S'], 0.2)
                r = self.cl('robot', 'pick', f.id, ok=False)
                self.assertIn('VACUUM_HOLDS', r.err)
            else:
                self.assertGreater(free, 5e-6, 'by gravity most of 20 mL is still on the paper after a minute')
                self.assertEqual(f.info.get('cake_S', 1.0), 1.0)
            self.assertGreater(f.mass('aspirin'), 0.0009, 'the paper keeps the crystals')
            self._unrig(flask, f, pump)

    def test_no_paper_lets_solid_through(self):
        flask = self.new('ff_np', self.w.find_type({'family': 'filter_flask'}),
                         {'instrument': 'vacuubrand_pc3001_vario_select', 'slot': 'filter_flask'}, {})
        f = self.new('bf_np', self.w.find_type({'family': 'buchner_funnel'}), {'on': flask.id}, {'water': 0.010, 'aspirin': 0.001})
        self.cl('wait', '5min')
        self.assertGreater(flask.mass('aspirin'), 0.0009)
        self.assertTrue(any(e.get('rule') == 'filtered_without_paper' and e.get('container') == f.id for e in self.w.events))
        self._unrig(flask, f, False)

    # ------------------------------------------------------------------ pours
    def test_slurry_pour_vs_decant(self):
        beaker = self.w.find_type('labutopia.beaker_100ml')
        for swirl in (True, False):
            src = self.new('sl_%d' % swirl, beaker, 'hood_pad:P1', {'water': 0.020, 'aspirin': 0.001})
            dst = self.new('sd_%d' % swirl, beaker, 'hood_pad:P2', {})
            self.cl('robot', 'goto', 'fume_hood')
            if swirl:
                self.cl('robot', 'swirl', src.id, '--time', '10s')
            else:
                self.cl('wait', '2min')
            self.cl('robot', 'pick', src.id)
            self.cl('robot', 'pour', '--to', dst.id, '--all')
            self.cl('robot', 'place', 'hood_pad:P1')
            moved = dst.mass('aspirin') - (S.water_solubility('aspirin', dst.temperature_K) or 0) * dst.mass('water')
            if swirl:
                self.assertGreater(moved, 0.8 * 0.001 * 0.9 * 0.9)
            else:                       # settled: only the fines follow the last of the liquid (robot.DECANT_FINES_SHARE)
                from chemlab.world import robot as RB
                self.assertLess(moved, RB.DECANT_FINES_SHARE * 0.001 * 1.01)
                self.assertGreater(moved, 0.5 * RB.DECANT_FINES_SHARE * 0.001)
            for c in (src, dst):
                c.location = {'place': 'glassware_cabinet', 'position': 'G9%d' % (swirl * 2 + (c is dst))}

    def test_scrape_a_portion(self):
        beaker = self.w.find_type('labutopia.beaker_100ml')
        src = self.new('sp_s', beaker, 'hood_pad:P5', {'aspirin': 0.001})
        dst = self.new('sp_d', self.w.find_type({'family': 'watch_glass'}), 'hood_pad:P6', {})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'scrape', '--from', src.id, '--to', dst.id, '--mass', '5mg')
        self.assertTrue(1e-6 < dst.mass('aspirin') < 1.1e-5, dst.mass('aspirin'))         # about 5 mg, by eye
        self.assertGreater(src.mass('aspirin'), 0.00098)
        for i, c in enumerate((src, dst)):
            c.location = {'place': 'glassware_cabinet', 'position': 'G7%d' % i}

    def test_hot_pour_mixes_enthalpy(self):
        beaker = self.w.find_type('labutopia.beaker_100ml')
        src = self.new('hp_s', beaker, 'hood_pad:P3', {'water': 0.010}, T=360.0)
        dst = self.new('hp_d', beaker, 'hood_pad:P4', {'water': 0.010}, T=295.15)
        expect = WU.mix_temperature(dst, {'water': 0.010}, 360.0)
        self.assertTrue(295.15 < expect < (360.0 + 295.15) / 2)          # the receiver's glass takes some of the heat
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', src.id)
        self.cl('robot', 'pour', '--to', dst.id, '--all')
        self.cl('robot', 'place', 'hood_pad:P3')
        self.assertLess(abs(dst.temperature_K - expect), 3.0)            # within the pour's few seconds of cooling
        for i, c in enumerate((src, dst)):
            c.location = {'place': 'glassware_cabinet', 'position': 'G8%d' % i}

    # ------------------------------------------------------------------ where a round-bottom flask stands
    def test_rbf_support_and_mya4_inserts(self):
        c = self.new('rb_t', self.rbf50, 'hood_pad:R2', {})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', c.id)
        self.addCleanup(self._drop, c)
        for where, code in (('hood_pad:P5', 'NO_STABLE_SUPPORT'), ('radleys_mya4:zone_1', 'NO_STABLE_SUPPORT'),
                            ('radleys_mya4:zone_4', 'DOES_NOT_FIT')):
            r = self.cl('robot', 'place', where, ok=False)
            self.assertIn(code, r.err, where)
        self.cl('robot', 'place', 'radleys_mya4:zone_3')
        self.cl('robot', 'pick', c.id)
        self.cl('robot', 'place', 'hood_pad:R2')

    def test_ice_pan_positions(self):
        bath = self.w.baths['ice_bath']
        specs = bath.position_specs
        excl = [(q, e['excludes']) for q, e in specs.items() if e.get('excludes')]
        if not excl:
            self.skipTest('the ice bath type lists no shared positions')
        vial = self.new('ip_vial', self.w.find_type('labware.agilent_hs_vial_20ml'), 'hood_pad:P6', {})
        big, small = max(excl, key=lambda x: len(x[1])), min(excl, key=lambda x: len(x[1]))
        a = self.new('ip_a', self.rbf50, {'place': 'ice_bath', 'position': small[0]}, {})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', vial.id)
        self.addCleanup(self._drop, vial)
        r = self.cl('robot', 'place', 'ice_bath:%s' % small[1][0], ok=False)       # a vial does not stand in the slurry
        self.assertIn('DOES_NOT_FIT', r.err)
        self.cl('robot', 'place', 'hood_pad:P6')
        b = self.new('ip_b', self.rbf100, 'hood_pad:R2', {})
        self.cl('robot', 'pick', b.id)
        self.addCleanup(self._drop, b)
        r = self.cl('robot', 'place', 'ice_bath:%s' % big[0], ok=False)              # the big position shares room with A/B
        self.assertIn('OCCUPIED', r.err)
        self.cl('robot', 'place', 'hood_pad:R2')
        a.location = {'place': 'glassware_cabinet', 'position': 'G95'}

    def _drop(self, c):
        if self.w.robot.holding == c.id:
            self.w.robot.holding = None
        c.location = {'place': 'glassware_cabinet', 'position': 'G96'}


class SubstanceData(unittest.TestCase):
    def test_vapour_pressure_reference_points(self):
        self.assertAlmostEqual(S.vapor_pressure('methyl_salicylate', 298.15), 0.0343 * 133.322, delta=0.01)
        self.assertAlmostEqual(S.vapor_pressure('nitrobenzene', 293.15), 20.0, delta=0.01)
        edge = min(a['T_min_K'] for a in S.antoine_sets('nitrobenzene'))
        lo, hi = S.vapor_pressure('nitrobenzene', edge - 1e-6), S.vapor_pressure('nitrobenzene', edge + 1e-6)
        self.assertAlmostEqual(lo / hi, 1.0, delta=1e-4)                  # continuous at the Antoine edge

    def test_solubility_vant_hoff_between_points(self):
        s1, s2 = S.water_solubility('acetanilide', 303.15), S.water_solubility('acetanilide', 373.15)
        mid = S.water_solubility('acetanilide', 338.15)
        f = (1 / 338.15 - 1 / 303.15) / (1 / 373.15 - 1 / 303.15)
        self.assertAlmostEqual(math.log(mid), math.log(s1) + f * (math.log(s2) - math.log(s1)), places=9)
        self.assertAlmostEqual(S.water_solubility('aspirin', 273.15), 0.0025, places=9)   # clamped at the 15 C point


if __name__ == '__main__':
    unittest.main()
