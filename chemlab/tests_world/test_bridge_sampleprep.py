"""Sample-preparation bridges (chemlab/world/bridges_sampleprep.py): Eppendorf 5910 Ri, BINDER FD 56,
Elma S 60 H, IKA KS 4000 i control, Genevac miVac Duo - loading rules from the manuals, the runtimes' own refusals acting on what
stands in the slots, and what each process does to the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_sampleprep      (about 30 s)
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
from chemlab.world import particles as P                   # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

IDS = ['eppendorf_5910ri', 'binder_fd056', 'elma_elmasonics60h', 'ika_ks4000', 'genevac_mivac2', 'mt_xpr204e']
CF, FD, EL, KS, MV = IDS[:5]
T50, T15 = 'labware.falcon_tube_50ml', 'labware.falcon_tube_15ml'
WG = 'labware.duran_watch_glass_60mm'
RPM = 2 * math.pi / 60


def make_lab():
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_sampleprep_'), cfg, sandbox=False)


class SamplePrep(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world
        self.cl('robot', 'goto', 'workup')

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok is True:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        elif ok is False:
            self.assertNotEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def add(self, cid, type_id, where, masses, cap=None):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses, cap=cap)

    def put(self, cid, where, ok=True):
        self.cl('robot', 'pick', cid)
        r = self.cl('robot', 'place', where, ok=ok)
        return r

    # ---------------------------------------------------------------- Eppendorf 5910 Ri
    def _pd_tube(self, cid, where, ml=25.0):
        c = self.add(cid, T50, where, {'ethanol': ml * 1e-6 * S.density('ethanol'), 'palladium': 8e-6})
        c.info['mixed_until'] = self.lab.backend.now() + 30.0
        return c

    def _spin(self, rpm=4300, s=600):
        self.cl('call', CF, 'lid.set_angle', '--angle_rad', '0')
        self.cl('call', CF, 'centrifuge.set_method', '--speed_rad_s', '%.4f' % (rpm * RPM), '--temperature_k', '295.15',
                '--duration_s', str(s), '--acceleration_level', '9', '--braking_level', '9')
        return self.cl('call', CF, 'centrifuge.measure', ok=None)

    def _suspended(self, c):
        P.sync(c)
        now = self.lab.backend.now()
        return {n: P.suspended_share(c, 'palladium', n, now) for n in P.book(c, 'palladium')}

    def test_centrifuge_rules_and_balance(self):
        a = self._pd_tube('ta', 'workup_pad:P1')
        b = self.add('tb', T50, 'workup_pad:P2', {'water': 15e-3})
        self.add('vx', 'labware.agilent_hs_vial_20ml', 'workup_pad:P3', {'water': 5e-3})
        r = self.put('vx', CF + ':bucket_1', ok=False)
        self.assertIn('DOES_NOT_FIT', r.err)
        self.cl('robot', 'place', 'workup_pad:P3')
        self.cl('robot', 'uncap', 'ta')
        r = self.put('ta', CF + ':bucket_1', ok=False)
        self.assertIn('OPEN_TUBE', r.err)
        self.cl('robot', 'place', 'workup_pad:P1')
        self.cl('robot', 'recap', 'ta')
        self.put('ta', CF + ':bucket_1')
        # one tube: the runtime's two-tube minimum; the default lab's demonstration samples are not there to balance it
        self.cl('call', CF, 'sample.load', '--slot_id', 'slot_2', '--sample_id', 'tube_a', ok=False)
        r = self._spin()
        self.assertNotEqual(r.exit_code, 0)
        # a lighter tube opposite: the runtime's IMBALANCE refusal (the gross masses of the ledger)
        self.cl('call', CF, 'lid.set_angle', '--angle_rad', '1.57')
        self.put('tb', CF + ':bucket_2')
        self.assertGreater(abs(a.gross_kg() - b.gross_kg()), 1e-3)
        r = self._spin()
        self.assertIn('IMBALANCE', r.out + r.err)
        self.assertFalse(self.w.events)

    def test_centrifuge_clears_palladium_gravity_does_not(self):
        a = self._pd_tube('ta', 'workup_pad:P1')
        g = self._pd_tube('tg', 'workup_pad:P3')                # control: stands on the pad the same time
        bal = self.add('tb', T50, 'workup_pad:P2', {'water': a.contents_kg()})
        self.assertAlmostEqual(a.gross_kg(), bal.gross_kg(), places=6)
        self.put('ta', CF + ':bucket_1')
        self.put('tb', CF + ':bucket_2')
        r = self._spin()
        self.assertEqual(r.exit_code, 0, r.err)
        self.cl('wait', '15min')
        spun, still = self._suspended(a), self._suspended(g)
        self.assertTrue(all(v == 0.0 for v in spun.values()), spun)
        self.assertGreater(still['<0.45um'], 0.9)                  # sub-micron palladium black: days under gravity
        self.assertGreater(still['0.45-1um'], 0.5)
        note = [n for n in self.w.bridges[CF].notes if n.get('run_started')][-1]
        self.assertAlmostEqual(note['rcf_at_r_max'], (4300 * RPM) ** 2 * 0.191 / 9.80665, delta=1.0)
        self.assertGreater(self.w.bridges[CF].spin['ta']['eq_s'], 1e6)
        # the supernatant drawn after the spin carries no palladium; from the control tube it does
        self.cl('call', CF, 'lid.set_angle', '--angle_rad', '1.57')
        self.cl('robot', 'pick', 'ta')
        self.cl('robot', 'place', 'workup_pad:P1')
        for k in ('v1', 'v2'):
            self.add(k, 'labware.agilent_hs_vial_20ml', 'workup_pad:P%d' % (5 if k == 'v1' else 6), {}, cap='off')
        for t in ('ta', 'tg'):
            self.cl('robot', 'uncap', t)
        self.cl('robot', 'pipette', '--from', 'ta', '--to', 'v1', '--volume', '10mL')
        self.cl('robot', 'pipette', '--from', 'tg', '--to', 'v2', '--volume', '10mL')
        self.assertEqual(self.w.containers['v1'].masses.get('palladium', 0.0), 0.0)
        self.assertGreater(self.w.containers['v2'].masses.get('palladium', 0.0), 1e-6)

    # ---------------------------------------------------------------- BINDER FD 56
    def test_fd56_door_racks_flammable_and_drying(self):
        self.cl('call', FD, 'temperature.set', '--temperature_k', '378.15')
        self.cl('wait', '20min')
        wet = self.add('wg_w', WG, 'workup_pad:P1', {'salicylic_acid': 1e-3, 'water': 0.3e-3})
        self.add('wg_e', WG, 'workup_pad:P2', {'salicylic_acid': 1e-3, 'ethanol': 0.3e-3})
        r = self.put('wg_w', FD + ':rack_1_front_left', ok=False)
        self.assertIn('DOOR_CLOSED', r.err)
        self.cl('call', FD, 'door.set', '--angle_rad', '1.5')
        r = self.cl('robot', 'place', FD + ':rack_2_front_left', ok=False)
        self.assertIn('NO_RACK', r.err)
        self.cl('robot', 'place', FD + ':rack_1_front_left')
        self.assertFalse(self.w.events)
        self.put('wg_e', FD + ':rack_3_rear_right')
        self.assertEqual([e['rule'] for e in self.w.events], ['flammable_solvent_in_drying_oven'])
        self.cl('call', FD, 'door.set', '--angle_rad', '0')
        self.cl('wait', '30min')
        self.assertNotIn('water', wet.masses)
        self.assertAlmostEqual(wet.masses['salicylic_acid'], 1e-3, delta=1e-8)
        self.assertGreater(wet.temperature_K, 370.0)

    # ---------------------------------------------------------------- Elma S 60 H
    def test_elma_cover_fit_heating_and_agitation(self):
        bk = self.add('bk', 'labutopia.beaker_50ml', 'workup_pad:P1', {'benzoic_acid': 0.2e-3, 'water': 30e-3})
        self.add('big', 'labutopia.erlenmeyer_1000ml', 'workup_pad:P2', {'water': 50e-3})
        self.assertTrue(bk.phases()[1])                            # more than dissolves at 22 C
        r = self.put('bk', EL + ':basket_1', ok=False)
        self.assertIn('COVER_ON', r.err)
        self.cl('call', EL, 'cover.set_lift', '--lift_m', '0.3')
        self.cl('robot', 'place', EL + ':basket_1')
        r = self.put('big', EL + ':basket_2', ok=False)
        self.assertIn('DOES_NOT_FIT', r.err)
        self.cl('robot', 'place', 'workup_pad:P2')
        r = self.cl('call', EL, 'cover.set_lift', '--lift_m', '0', ok=False)      # the beaker is taller than the closed cover leaves room for
        self.assertIn('LID_BLOCKED', r.err)
        for a in (('power.set', '--enabled', 'true'), ('thermal.set_temperature', '--temperature_k', '333.15'),
                  ('thermal.set_enabled', '--enabled', 'true'), ('timer.configure', '--continuous', 'true', '--duration_s', '1800'),
                  ('ultrasound.start', '--temperature_controlled', 'false')):
            self.cl('call', EL, *a)
        self.cl('wait', '30min')
        self.assertTrue(bk.stirred)
        self.assertGreater(bk.temperature_K, 325.0)
        self.assertFalse(bk.phases()[1])                           # dissolved at the bath temperature (Seidell solubility)

    # ---------------------------------------------------------------- IKA KS 4000
    def test_ks4000_cover_mixing_and_slosh(self):
        e = self.add('er', 'labutopia.erlenmeyer_100ml', 'workup_pad:P1', {'water': 30e-3})
        bk = self.add('bk', 'labutopia.beaker_100ml', 'workup_pad:P2', {'water': 80e-3})
        r = self.put('er', KS + ':clamp_1', ok=False)
        self.assertIn('COVER_CLOSED', r.err)
        self.cl('call', KS, 'hood.set_angle', '--angle_rad', '1.5707')
        self.cl('robot', 'place', KS + ':clamp_1')
        self.put('bk', KS + ':clamp_2')
        self.cl('call', KS, 'hood.set_angle', '--angle_rad', '0')
        self.cl('call', KS, 'power.set', '--enabled', 'true')
        self.cl('call', KS, 'shaking.set_speed', '--speed_rad_s', '%.10f' % (500 * RPM))
        self.cl('call', KS, 'timer.configure', '--mode', 'timed', '--duration_s', '600')
        self.cl('call', KS, 'shaking.start')
        self.cl('wait', '2min')
        self.assertTrue(e.stirred)
        spills = [x for x in self.w.events if x['kind'] == 'spill']
        self.assertEqual([x['container'] for x in spills], ['bk'])     # the full open beaker slops over, the flask does not
        self.assertLess(bk.masses['water'], 80e-3)
        self.assertAlmostEqual(e.masses['water'], 30e-3, delta=2e-5)

    # ---------------------------------------------------------------- Genevac miVac Duo
    def test_mivac_rules_balance_and_evaporation(self):
        a = self.add('f1', T15, 'workup_pad:P1', {'methanol': 5e-6 * S.density('methanol'), 'acetanilide': 15e-6}, cap='on')
        self.add('f2', T15, 'workup_pad:P2', {'methanol': 5e-6 * S.density('methanol'), 'acetanilide': 15e-6}, cap='off')
        self.add('f3', T15, 'workup_pad:P3', {'water': 12e-3}, cap='off')
        self.cl('call', MV, 'lid.set_open', '--open', 'true')
        r = self.put('f1', MV + ':pos_1', ok=False)
        self.assertIn('CAPPED', r.err)
        self.cl('robot', 'place', 'workup_pad:P1')
        self.cl('robot', 'uncap', 'f1')
        self.put('f1', MV + ':pos_1')
        self.put('f2', MV + ':pos_7')
        self.put('f3', MV + ':pos_4')                                 # 17 g with nothing opposite: out of the 10 g balance
        self.cl('call', MV, 'lid.set_open', '--open', 'false')
        self.cl('call', MV, 'run.configure', '--temperature_k', '313.15', '--program', 'alcohol', '--duration_s', '1800',
                '--heating_time_s', '1800', '--auto_display', 'total')
        self.cl('call', MV, 'run.start', '--mode', 'manual')
        self.assertEqual([x['rule'] for x in self.w.events], ['concentrator_rotor_out_of_balance'])
        self.cl('wait', '1min')
        r = self.cl('robot', 'pick', 'f1', ok=False)
        self.assertIn('ROTOR_TURNING', r.err)
        self.cl('wait', '24min')
        self.assertNotIn('methanol', a.masses)
        self.assertAlmostEqual(a.masses['acetanilide'], 15e-6, delta=1e-8)     # the dissolved solid's own vapour takes a trace


if __name__ == '__main__':
    unittest.main()
