"""The ThalesNano H-Cube Pro bridge (chemlab/world/bridges_hcube.py) in a small lab: bottles on the lines and receivers at the
ports, matter moved from the runtime's counters with mass balance, the calibration against the measured H-Cube Pro labels, the
water reservoir, and what the bridge refuses.

    cd chemlab/tests_world && python -m unittest test_bridge_hcube      (about 30 s)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world import bridges_hcube as HB              # noqa: E402

H = 'thalesnano_hcube'
BOTTLE = 'labware.duran_gl45_100ml_clear'
WASTE = 'labware.nalgene_nm_hdpe_1000ml'
VIAL = 'labware.agilent_vial_2ml_screw'


def make_lab():
    cfg = single([H], load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_hcube_'), cfg, sandbox=False)


def feed(conc, ml):
    v = ml * 1e-6
    ca = conc * 1000.0 * v * S.molar_mass('cinnamyl_alcohol')
    return {'cinnamyl_alcohol': ca, 'methanol': (v - ca / S.density('cinnamyl_alcohol')) * S.density('methanol')}


class HCubeBridge(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world
        self.b = self.w.bridges[H]

    def tearDown(self):
        self.lab.stop()

    # ------------------------------------------------------------------ helpers
    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok is not None:
            self.assertEqual(r.exit_code == 0, ok, (a, r.out, r.err))
        return r

    def new(self, cid, type_id, where, masses=None, cap='off'):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)

    def connect(self, pairs):
        self.cl('robot', 'goto', 'fume_hood')
        for cid, slot in pairs:
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', '%s:%s' % (H, slot))

    def run_hcube(self, flow, pressure, sample_s, collect_s, push_s=90):
        self.cl('run', H, 'method', 'flow=%s' % flow, 'h2=42mL/min', 'temp=40C', 'pressure=%s' % pressure, 'time=180min')
        self.cl('call', H, 'inlet.set', '--route', 'solvent')
        self.cl('call', H, 'outlet.set', '--route', 'waste')
        self.cl('run', H, 'start')
        self.cl('wait', '60s')
        self.cl('call', H, 'inlet.set', '--route', 'sample')
        self.cl('wait', '%ds' % sample_s)
        self.cl('call', H, 'outlet.set', '--route', 'product')
        self.cl('wait', '%ds' % collect_s)
        self.cl('call', H, 'inlet.set', '--route', 'solvent')
        self.cl('wait', '%ds' % push_s)
        self.cl('call', H, 'outlet.set', '--route', 'waste')
        self.cl('run', H, 'stop')

    def ids(self):
        return [c.id for c in self.w.containers.values() if c.location.get('instrument') == H or c.id.startswith('t_')]

    def total_kg(self, ids):
        out = sum(self.w.containers[i].contents_kg(gas=True) + sum(self.w.containers[i].vented_kg.values()) for i in ids)
        bal = self.b.balance()
        return out + bal['hold_kg'] + bal['cells_kg'] + bal['vented_kg'] + bal['spilled_kg']

    @staticmethod
    def conversion(c):
        a = c.mass('cinnamyl_alcohol') / S.molar_mass('cinnamyl_alcohol')
        b = c.mass('phenylpropanol') / S.molar_mass('phenylpropanol')
        return b / (a + b) if a + b > 0 else None

    # ------------------------------------------------------------------ tests
    def test_run_moves_matter_with_mass_balance(self):
        self.new('t_feed', BOTTLE, 'hood_pad:P1', feed(0.40, 40))
        self.new('t_solv', BOTTLE, 'hood_pad:P2', {'methanol': 50e-6 * S.density('methanol')})
        self.new('t_prod', BOTTLE, 'hood_pad:P3')
        self.new('t_waste', WASTE, 'hood_pad:P4')
        self.connect([('t_feed', 'sample_inlet'), ('t_solv', 'solvent_inlet'), ('t_prod', 'product_out'), ('t_waste', 'waste_out')])
        ids = ['t_feed', 't_solv', 't_prod', 't_waste', HB.RESERVOIR_ID]
        m0 = self.total_kg(ids)
        water0 = self.b.host.water_kg
        self.run_hcube('1mL/min', '40bar', 180, 600)
        prod = self.w.containers['t_prod']
        self.assertGreater(prod.liquid_volume_phase_m3(), 9e-6)
        self.assertGreater(self.conversion(prod), 0.99)                           # 70 mm CatCart, 0.4 M, 1 mL/min, 40 bar
        m1 = self.total_kg(ids)
        self.assertLess(abs(m1 - m0) / m0, 1e-6, (m0, m1))                         # closes to the molar-mass rounding
        # the water the electrolysis used left the reservoir; its hydrogen and oxygen are booked (H2 reacted is in the product)
        rt = self.b.host
        self.assertAlmostEqual(water0 - rt.water_kg, rt.h2_generated * (S.molar_mass('hydrogen') + 0.5 * S.molar_mass('oxygen')),
                               delta=5e-5 * (water0 - rt.water_kg))       # runtime vs table molar masses
        self.assertAlmostEqual(self.w.containers[HB.RESERVOIR_ID].mass('water'), rt.water_kg, places=12)
        self.assertAlmostEqual(self.b.reconcile_kg, 0.0, places=9)
        runs = self.b.truth()['runs']
        self.assertEqual(len(runs), 1)
        self.assertIn('t_prod', runs[0]['to_container_kg'])
        self.assertEqual([r[1:] for r in runs[0]['routes']], [('solvent', 'waste'), ('sample', 'waste'), ('sample', 'product'),
                                                              ('solvent', 'product'), ('solvent', 'waste')])
        self.assertFalse([e for e in self.w.events if e['kind'] in ('spill', 'safety')])

    def test_calibration_against_the_measured_labels(self):
        """Magritek app note Fig. 8: 0.5 M in methanol, 40 C, 40 bar, 42 mL/min H2: 100 / 73 / 40 % at 1 / 2 / 3 mL/min; the
        fitted model gives 99.7 / 69.1 / 46.1 % (feed 0.49 M here: the twin's limit is 0.50 M and an open bottle concentrates)."""
        self.new('t_feed', BOTTLE, 'hood_pad:P1', feed(0.49, 60))
        self.new('t_solv', BOTTLE, 'hood_pad:P2', {'methanol': 60e-6 * S.density('methanol')})
        self.new('t_waste', WASTE, 'hood_pad:P4')
        self.connect([('t_feed', 'sample_inlet'), ('t_solv', 'solvent_inlet'), ('t_waste', 'waste_out')])
        got = {}
        for i, flow in enumerate((1, 2, 3)):
            v = self.new('t_vial%d' % i, VIAL, 'hood_pad:P%d' % (i + 1) if i else 'hood_pad:P3')
            self.cl('robot', 'pick', v.id)
            self.cl('robot', 'place', '%s:product_out' % H)
            self.run_hcube('%dmL/min' % flow, '40bar', int(120 / flow) + 60, int(60 / flow), push_s=1)
            got[flow] = self.conversion(v)
            self.cl('robot', 'pick', v.id)
            self.cl('robot', 'place', 'hood_pad')
        self.assertGreater(got[1], 0.98)
        self.assertTrue(0.62 <= got[2] <= 0.76, got)
        self.assertTrue(0.40 <= got[3] <= 0.52, got)

    def test_refusals(self):
        self.new('t_tol', BOTTLE, 'hood_pad:P1', {'toluene': 30e-6 * S.density('toluene')})
        self.new('t_capped', BOTTLE, 'hood_pad:P2', {'methanol': 30e-6 * S.density('methanol')}, cap='on')
        self.new('t_conc', BOTTLE, 'hood_pad:P3', feed(0.8, 20))
        self.cl('robot', 'goto', 'fume_hood')
        for cid, slot, code in (('t_tol', 'solvent_inlet', 'INCOMPATIBLE_SOLVENT'), ('t_capped', 'solvent_inlet', 'CAPPED'),
                                ('t_conc', 'sample_inlet', 'TOO_CONCENTRATED')):
            self.cl('robot', 'pick', cid)
            r = self.cl('robot', 'place', '%s:%s' % (H, slot), ok=False)
            self.assertIn(code, r.out + r.err)
            self.cl('robot', 'place', 'hood_pad')
        r = self.cl('robot', 'place', '%s:water_reservoir' % H, ok=False)          # nothing held / built in: refused either way
        self.assertNotEqual(r.exit_code, 0)

    def test_no_change_during_a_run_and_dry_line(self):
        self.new('t_feed', BOTTLE, 'hood_pad:P1', feed(0.3, 30))
        self.new('t_waste', WASTE, 'hood_pad:P4')
        self.new('t_prod', BOTTLE, 'hood_pad:P3')
        self.connect([('t_feed', 'sample_inlet'), ('t_waste', 'waste_out')])
        self.cl('run', H, 'method', 'flow=1mL/min', 'h2=42mL/min', 'temp=40C', 'pressure=40bar', 'time=60min')
        self.cl('call', H, 'inlet.set', '--route', 'solvent')                     # the solvent line is in no bottle
        self.cl('call', H, 'outlet.set', '--route', 'waste')
        m0 = self.total_kg(['t_feed', 't_waste', HB.RESERVOIR_ID])
        self.cl('run', H, 'start')
        r = self.cl('robot', 'pick', 't_feed', ok=False)                           # inlet bottles stay during a run
        self.assertIn('RUNNING', r.out + r.err)
        self.cl('wait', '30s')
        self.assertEqual(self.b.host.phase, 'failed')
        self.assertEqual(self.b.host.fault, 'liquid_feed_empty')                    # the pump drew air: 0.1 mL, then the fault
        self.assertAlmostEqual(self.total_kg(['t_feed', 't_waste', HB.RESERVOIR_ID]), m0, delta=1e-8)   # nothing from nowhere
        # the receiver of the port that is not routed may be swapped; the routed one may not
        self.cl('robot', 'pick', 't_prod')
        self.cl('robot', 'place', '%s:product_out' % H)
        self.cl('call', H, 'inlet.set', '--route', 'sample')
        self.cl('run', H, 'start')
        self.cl('robot', 'pick', 't_prod')                                          # the outlet goes to waste: allowed
        r = self.cl('robot', 'pick', 't_waste', ok=False)
        self.assertIn('GRIPPER_FULL', r.out + r.err)
        self.cl('robot', 'place', 'hood_pad:P3')
        r = self.cl('robot', 'pick', 't_waste', ok=False)
        self.assertIn('RUNNING', r.out + r.err)
        self.cl('run', H, 'stop')
        # taking the feed off rebuilds the runtime with that line in air (the bottle no longer counts)
        self.cl('robot', 'pick', 't_feed')
        self.assertAlmostEqual(self.b.plant['feed_volume_m3'], HB.DRY_LINE_M3)
        self.assertEqual(self.b.plant['substrate_concentration_mol_m3'], 0.0)

    def test_no_receiver_is_a_spill(self):
        self.new('t_solv', BOTTLE, 'hood_pad:P2', {'methanol': 30e-6 * S.density('methanol')})
        self.connect([('t_solv', 'solvent_inlet')])
        self.cl('run', H, 'method', 'flow=1mL/min', 'h2=0mL/min', 'temp=40C', 'pressure=1.1bar', 'time=60min')
        self.cl('call', H, 'inlet.set', '--route', 'solvent')
        self.cl('call', H, 'outlet.set', '--route', 'waste')
        self.cl('run', H, 'start')
        self.cl('wait', '60s')
        self.cl('run', H, 'stop')
        spills = [e for e in self.w.events if e['kind'] == 'spill']
        self.assertEqual(len(spills), 1)
        self.assertGreater(sum(self.b.spilled.values()), 0.5e-3)

    def test_water_reservoir(self):
        self.b.set_water(0.0)
        self.assertEqual(self.w.containers[HB.RESERVOIR_ID].masses, {})
        self.new('t_meoh', BOTTLE, 'hood_pad:P2', {'methanol': 30e-6 * S.density('methanol')})
        self.cl('robot', 'goto', 'bench')
        self.cl('robot', 'pick', 'water_ultrapure_1l')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'place', 'hood_pad:P5')
        self.cl('robot', 'uncap', 'water_ultrapure_1l')
        self.cl('robot', 'pick', 'water_ultrapure_1l')
        r = self.cl('robot', 'pour', '--to', HB.RESERVOIR_ID, '--volume', '100mL', ok=False)
        self.assertIn('LID_CLOSED', r.out + r.err)
        self.cl('run', H, 'open', 'water_lid')
        self.cl('robot', 'pour', '--to', HB.RESERVOIR_ID, '--volume', '100mL')
        kg = self.b.host.water_kg
        self.assertTrue(0.095 < kg < 0.105, kg)
        self.assertAlmostEqual(self.w.containers[HB.RESERVOIR_ID].mass('water'), kg, places=12)
        self.cl('robot', 'pour', '--to', HB.RESERVOIR_ID, '--volume', '250mL')       # over the 300 mL mark: the rest spills
        self.assertAlmostEqual(self.b.host.water_kg, HB.RESERVOIR_M3 * 997.0, places=9)
        self.assertTrue([e for e in self.w.events if e['kind'] == 'spill' and e.get('container') == HB.RESERVOIR_ID])
        self.cl('robot', 'place', 'hood_pad:P5')
        self.cl('robot', 'pick', 't_meoh')
        r = self.cl('robot', 'pour', '--to', HB.RESERVOIR_ID, '--volume', '5mL', ok=False)
        self.assertIn('NOT_DEIONISED_WATER', r.out + r.err)
        self.cl('robot', 'place', 'hood_pad:P2')
        self.cl('run', H, 'close', 'water_lid')
        n = len(self.w.events)
        r = self.cl('robot', 'pipette', '--from', 'water_ultrapure_1l', '--to', HB.RESERVOIR_ID, '--volume', '5mL', ok=None)
        if r.exit_code == 0:                     # a robot that does not ask check_fill on a pipette: the jet hits the closed lid
            self.assertEqual(self.w.events[n]['kind'], 'spill')
        else:                                    # a robot that asks check_fill first: refused
            self.assertIn('LID_CLOSED', r.out + r.err)
        self.assertAlmostEqual(self.b.host.water_kg, HB.RESERVOIR_M3 * 997.0, places=9)

    def test_contaminated_reservoir(self):
        """A pipette has no held source for check_fill: a non-water liquid pipetted in with the lid open fouls the electrolysis
        cells - the reservoir is drained, the H-Cube is out of service (no hydrogen) and it is a safety event."""
        self.new('t_meoh', BOTTLE, 'hood_pad:P2', {'methanol': 30e-6 * S.density('methanol')})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', H, 'open', 'water_lid')
        self.cl('robot', 'pipette', '--from', 't_meoh', '--to', HB.RESERVOIR_ID, '--volume', '1mL')
        self.assertTrue(self.b.out_of_service)
        self.assertEqual(self.b.host.water_kg, 0.0)
        self.assertTrue([e for e in self.w.events if e.get('rule') == 'hcube_reservoir_contaminated'])
        r = self.cl('robot', 'pipette', '--from', 'water_ultrapure_1l', '--to', HB.RESERVOIR_ID, '--volume', '1mL', ok=False)
        self.assertNotEqual(r.exit_code, 0)

    def test_no_catcart_no_run(self):
        self.b.set_catcart(None)
        self.new('t_feed', BOTTLE, 'hood_pad:P1', feed(0.3, 20))
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 't_feed')
        r = self.cl('robot', 'place', '%s:sample_inlet' % H)
        self.assertIn('no CatCart', r.out)
        self.cl('run', H, 'method', 'flow=1mL/min', 'h2=42mL/min', 'temp=40C', 'pressure=40bar', 'time=10min')
        r = self.cl('run', H, 'start', ok=False)
        self.assertIn('NOT_SET_UP', r.out + r.err)
        self.assertAlmostEqual(self.w.containers['t_feed'].liquid_volume_phase_m3(), 20e-6, delta=0.3e-6)

    def test_short_catcart_converts_less(self):
        self.b.set_catcart('30mm')
        self.new('t_feed', BOTTLE, 'hood_pad:P1', feed(0.45, 30))
        self.new('t_solv', BOTTLE, 'hood_pad:P2', {'methanol': 40e-6 * S.density('methanol')})
        self.new('t_prod', VIAL, 'hood_pad:P3')
        self.new('t_waste', WASTE, 'hood_pad:P4')
        self.connect([('t_feed', 'sample_inlet'), ('t_solv', 'solvent_inlet'), ('t_prod', 'product_out'), ('t_waste', 'waste_out')])
        self.run_hcube('1mL/min', '40bar', 180, 60, push_s=1)
        x = self.conversion(self.w.containers['t_prod'])
        self.assertTrue(0.45 < x < 0.70, x)                                         # 70 mm: > 0.99 at the same conditions


if __name__ == '__main__':
    unittest.main()
