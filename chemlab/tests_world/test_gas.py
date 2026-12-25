"""The gas lines of the material world: world/gas.py and world/bridges_gas.py - cylinders, tubing, the Alicat MC,
the PEAK H2 generator, the VICI selector, the P-702CV back-pressure controller, the CEM evaporator, gas washing bottles (Henry,
vapour saturation), venting rules, leaks.

    cd chemlab/tests_world && python -m unittest test_gas      (about 1 min)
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
from chemlab.world import bridges as B                     # noqa: E402
from chemlab.world import gas as G                         # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

MFC, BPR, VICI, PEAK, CEM = ('alicat_mc_1slpm_rev6', 'bronkhorst_p702cv_5bar_gauge_n2', 'vici_euta_2sd6mwe', 'peak_precisionhydrogen',
                             'bronkhorst_cemw')
BOTTLE = 'labware.duran_gl45_100ml_clear'
R, P = S.R_J_MOL_K, S.P_ATM_PA


def make_lab(ids):
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_gas_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()

    def setUp(self):
        self.lab = make_lab(self.IDS)
        self.w = self.lab.backend.world
        self.net = G.network(self.w)

    def cl(self, *a, ok=True, code=None):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            if code:
                self.assertIn(code, r.out + r.err)
        return r

    def bottle(self, cid, where, masses):
        return self.w.new_container(cid, BOTTLE, self.w.parse_location(where), label=cid, masses=masses, cap='on')

    def n2_on(self, cyl='cyl_n2_1', bar='2bar'):
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'valve', cyl, 'open')
        self.cl('robot', 'regulator', cyl, bar)

    def mfc_flow(self, gas, m3_s):
        self.cl('call', MFC, 'gas.select', '--gas_id', gas)
        self.cl('wait', '5')
        self.cl('call', MFC, 'flow.zero')
        self.cl('call', MFC, 'flow.set_setpoint', '--flow_rate_m3_s', repr(m3_s))


class Core(unittest.TestCase):
    def test_data_functions(self):
        self.assertTrue(abs(G.dew_point_K(S.vapor_pressure('water', 295.15) / P, P) - 295.15) < 0.05)
        self.assertTrue(abs(G.frost_point_K(1e-5, P) - 273.15 + 60.5) < 1.0)        # 10 ppmv ~ -60 C frost point
        h, src = G.henry('oxygen')
        self.assertAlmostEqual(h, 1.3e-5, places=9)
        self.assertIn('Sander', src)
        self.assertIsNotNone(G.henry('hydrogen', 'methanol')[0])
        self.assertIsNone(G.henry('helium', 'toluene')[0])
        self.assertAlmostEqual(sum(G.DRY_AIR.values()), 1.0, places=12)
        self.assertEqual(B.PLUGIN_ERRORS.get('bridges_gas'), None)


class MFCWashBottle(Base):
    IDS = (MFC,)

    def test_n2_through_a_wash_bottle_purges_air_and_carries_water_vapour(self):
        b = self.bottle('wash', 'hood_pad:P1', {'water': 0.05})
        self.n2_on()
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'fit-head', 'wash', ok=False, code='CAPPED')
        self.cl('robot', 'uncap', 'wash')
        self.cl('robot', 'fit-head', 'wash')
        self.assertEqual(b.cap, 'on')
        self.cl('robot', 'connect', 'cyl_n2_1:outlet', MFC + ':inlet')
        self.cl('robot', 'connect', MFC + ':outlet', 'wash:gas_in')
        self.cl('robot', 'connect', 'wash:gas_out', 'hood_exhaust:in')
        q = 500e-6 / 60.0
        self.mfc_flow('gas_nitrogen', q)
        t0 = self.lab.backend.now()
        sup0 = self.net.cylinder('cyl_n2_1').supplied.get('nitrogen', 0.0)
        self.cl('wait', '600')
        dt = self.lab.backend.now() - t0
        r = self.cl('read', MFC, 'measurement.standard_flow_m3_s', '--json')
        self.assertIn('8.33', r.out)
        n_mfc = q * P / (R * 298.15) * dt            # Alicat standard conditions 25 C, 1 atm (gas.reference_*)
        drawn = self.net.cylinder('cyl_n2_1').supplied['nitrogen'] - sup0
        self.assertAlmostEqual(drawn, n_mfc, delta=0.03 * n_mfc)
        s = self.net.stream('wash:gas_out')
        self.assertLess(s['y'].get('oxygen', 0.0), 0.005)                       # 10 headspace exchanges: air gone
        self.assertAlmostEqual(s['dew_point_K'], b.temperature_K, delta=0.3)    # saturated at the water's temperature
        vented = self.net.vented[('hood_exhaust:in', 'fume_hood')]
        self.assertGreater(vented['nitrogen'], 0.9 * n_mfc)
        self.assertLess(b.mass('water'), 0.05)                                   # the water the gas carried away
        self.assertFalse([e for e in self.w.events if e['kind'] == 'safety'])

    def test_wrong_gas_selected_reads_wrong(self):
        self.n2_on()
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_n2_1:outlet', MFC + ':inlet')
        self.cl('robot', 'connect', MFC + ':outlet', 'hood_exhaust:in')
        q = 200e-6 / 60.0
        self.mfc_flow('gas_helium', q)               # helium selected, nitrogen in the line
        self.cl('wait', '120')
        v = self.w.bridges[MFC]._values()
        true_q = v['truth.standard_flow_m3_s']
        ind = v['measurement.standard_flow_m3_s']
        self.assertAlmostEqual(ind, q, delta=0.01 * q)                           # the loop servos on the indicated flow
        self.assertGreater(abs(true_q - q) / q, 0.05)                           # the true nitrogen flow is not the set point

    def test_open_line_and_venting_rules(self):
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'valve', 'cyl_h2_1', 'open')
        self.cl('robot', 'regulator', 'cyl_h2_1', '1bar')
        self.cl('robot', 'regulator', 'cyl_h2_1', '20bar', ok=False, code='OUT_OF_RANGE')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_h2_1:outlet', MFC + ':inlet')
        self.mfc_flow('gas_hydrogen', 100e-6 / 60.0)  # outlet free: an open end at the hood station
        self.cl('wait', '60')
        self.assertFalse([e for e in self.w.events if e['kind'] == 'safety'])   # released in the hood
        self.assertGreater(self.net.vented[(MFC + ':outlet', 'fume_hood')]['hydrogen'], 0)
        # disconnect a pressurised line: the gas in the tube escapes (recorded)
        self.cl('call', MFC, 'flow.set_setpoint', '--flow_rate_m3_s', '0')
        self.cl('robot', 'disconnect', MFC + ':inlet')
        self.assertTrue(any(k[0] == MFC + ':inlet' for k in self.net.vented))

    def test_henry_co2_dissolves_in_water(self):
        b = self.bottle('carb', 'hood_pad:P2', {'water': 0.05})
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'valve', 'cyl_co2_ref', 'open')
        self.cl('robot', 'regulator', 'cyl_co2_ref', '1bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'uncap', 'carb')
        self.cl('robot', 'fit-head', 'carb')
        self.cl('robot', 'connect', 'cyl_co2_ref:outlet', MFC + ':inlet')
        self.cl('robot', 'connect', MFC + ':outlet', 'carb:gas_in')
        self.cl('robot', 'connect', 'carb:gas_out', 'hood_exhaust:in')
        self.mfc_flow('gas_carbon_dioxide', 200e-6 / 60.0)
        self.cl('wait', '900')
        diss = b.info['gas_dissolved_mol'].get('carbon_dioxide', 0.0)
        y = self.net.stream('carb:gas_out')['y'].get('carbon_dioxide', 0.0)
        eq = G.henry('carbon_dioxide', 'water', b.temperature_K)[0] * y * P * G.liquid_volume_m3(b)
        self.assertGreater(y, 0.9)
        self.assertAlmostEqual(diss, eq, delta=0.05 * eq)                        # sparged: at equilibrium
        self.assertAlmostEqual(diss, 0.0334 * 0.05 * 0.97, delta=0.3e-3)          # ~1.6 mmol in 50 mL under ~1 atm CO2
        # the head comes off: the dissolved booking goes, the ledger keeps the gas (an open bottle vents it)
        self.cl('robot', 'remove-head', 'carb')
        self.assertNotIn('carb:gas_in', self.net.ports)


class Conservation(Base):
    IDS = (MFC,)

    def test_nitrogen_balance_through_a_wash_bottle(self):
        b = self.bottle('wash', 'hood_pad:P1', {'water': 0.05})
        n_led0 = b.mass('nitrogen') / S.molar_mass('nitrogen')
        self.n2_on()
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'uncap', 'wash')
        self.cl('robot', 'fit-head', 'wash')
        self.cl('robot', 'connect', 'cyl_n2_1:outlet', MFC + ':inlet')
        self.cl('robot', 'connect', MFC + ':outlet', 'wash:gas_in')
        self.cl('robot', 'connect', 'wash:gas_out', 'hood_exhaust:in')
        self.mfc_flow('gas_nitrogen', 300e-6 / 60.0)
        self.cl('wait', '400')
        net = self.net
        sid = 'nitrogen'
        line0 = 0.0                                             # N2 the lines started with: cylinder line N2 + the air in new tubing
        supplied = net.cylinder('cyl_n2_1').supplied.get(sid, 0.0)
        air = net.air_added.get(sid, 0.0)
        in_nodes = sum(p.n.get(sid, 0.0) for p in net.ports.values()) + sum(c.n.get(sid, 0.0) for c in net.connections.values())
        vented = sum(v.get(sid, 0.0) for v in net.vented.values())
        ledger = b.mass(sid) / S.molar_mass(sid) - n_led0
        line0 = G.LAB_LINE_V_M3 * P / (R * self.w.ambient_K) * 1.0     # the fixed cylinder lines start full of their gas at 1 atm
        start = line0 * sum(cy.n0.get(sid, 0.0) / sum(cy.n0.values()) for cy in net.cylinders.values())
        out = in_nodes + vented + ledger
        self.assertAlmostEqual(supplied + air + start, out, delta=1e-6 * max(out, 1.0))


class VesselEqualization(Base):
    IDS = (MFC,)

    def test_regulator_fills_a_vessel_without_backflow_and_h2_into_air_is_recorded(self):
        b = self.bottle('vess', 'hood_pad:P1', {'water': 0.02})
        b.info['pressure_rated'] = 20e5                          # stand-in for a rated vessel (the test only needs a closed headspace)
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'uncap', 'vess')
        self.cl('robot', 'fit-head', 'vess')
        self.n2_on(bar='2bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_n2_1:outlet', 'vess:gas_in')
        self.cl('wait', '20')
        hs1, o1 = G.headspace(self.w, b), b.mass('oxygen')
        self.cl('wait', '60')
        hs2, o2 = G.headspace(self.w, b), b.mass('oxygen')
        self.assertAlmostEqual(hs1['p_pa'], hs2['p_pa'], delta=100.0)                # filled once, then steady (no sloshing)
        self.assertAlmostEqual(o1, o2, delta=1e-4 * o1)                               # its oxygen stays in it (gas + dissolved; the
                                                                                      # line refills what dissolves, with the hose air)
        # hydrogen into a vessel holding air is recorded for the evaluator
        self.cl('robot', 'disconnect', 'vess:gas_in')
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'valve', 'cyl_h2_1', 'open')
        self.cl('robot', 'regulator', 'cyl_h2_1', '4bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_h2_1:outlet', 'vess:gas_in')
        self.cl('wait', '10')
        recs = [r for r in self.net.h2_into_air if 'vess' in r['vessels']]
        self.assertTrue(recs)
        self.assertGreater(recs[0]['o2_max'], 0.05)


class LeakAndTee(Base):
    IDS = (MFC,)

    def test_leak_at_a_fitting_and_tee_branches(self):
        self.n2_on(bar='3bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_n2_1:outlet', 'tee_1:a')
        self.cl('robot', 'connect', 'tee_1:b', MFC + ':inlet')
        self.cl('wait', '30')
        self.assertAlmostEqual(self.net.pressure(MFC + ':inlet'), P + 3e5, delta=1.0)   # tee c capped: pressure holds
        c = self.net.connection_at('tee_1:b')
        self.net.set_leak(c.id, 1e-9)
        self.cl('wait', '60')
        lk = self.net.leaks()
        self.assertEqual(len(lk), 1)
        self.assertAlmostEqual(lk[0]['rate_mol_s']['nitrogen'], 1e-9 * 3e5, delta=0.02 * 3e-4)

    def test_leak_draws_in_below_one_atmosphere_and_spray(self):
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'tee_2:a', 'tee_3:a')            # a closed manifold (other branches capped)
        c = self.net.connection_at('tee_2:a')
        self.net.add_draw('tee_2:b', 1e-4, key='pump')               # a pump evacuates it
        self.net.set_leak(c.id, 1e-10)
        self.net.set_spray(c.id, {'helium': 1.0})
        self.cl('wait', '120')
        self.assertLess(self.net.pressure('tee_2:a'), P)
        self.assertGreater(self.net.leaked_in[c.id].get('helium', 0.0), 0.0)
        self.assertGreater(self.net.drawn('pump')['total'].get('helium', 0.0), 0.0)


class SelectorBPRGenerator(Base):
    IDS = (VICI, BPR, PEAK, MFC)

    def test_selector_routes_the_selected_stream(self):
        self.cl('robot', 'goto', 'storage')
        for cyl in ('cyl_n2_1', 'cyl_he_1'):
            self.cl('robot', 'valve', cyl, 'open')
            self.cl('robot', 'regulator', cyl, '1bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_n2_1:outlet', VICI + ':port_1')
        self.cl('robot', 'connect', 'cyl_he_1:outlet', VICI + ':port_2')
        self.cl('robot', 'connect', VICI + ':common', MFC + ':inlet')
        self.cl('call', VICI, 'valve.select_position', '--position', '2')
        self.cl('wait', '30')
        self.assertGreater(self.net.composition(MFC + ':inlet').get('helium', 0.0), 0.9)
        self.cl('call', VICI, 'valve.select_position', '--position', '1')
        self.cl('wait', '30')
        self.assertEqual(self.net.node_of(VICI + ':common'), self.net.node_of(VICI + ':port_1'))
        self.assertNotEqual(self.net.node_of(VICI + ':common'), self.net.node_of(VICI + ':port_2'))

    def test_generator_feeds_and_bpr_follows_the_node(self):
        self.cl('robot', 'goto', 'analysis')
        self.cl('call', PEAK, 'cycle.start')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', PEAK + ':outlet', MFC + ':inlet')
        self.cl('robot', 'connect', MFC + ':outlet', BPR + ':inlet')
        self.cl('robot', 'connect', BPR + ':outlet', 'hood_exhaust:in')
        self.mfc_flow('gas_hydrogen', 100e-6 / 60.0)
        self.cl('wait', '20')
        # the P-702CV's upstream is the node: same pressure (host_set_upstream, 1.3.2)
        snap = self.lab.backend.host_call(BPR, 'debug_snapshot')
        self.assertAlmostEqual(snap['state']['process.upstream_absolute_pressure_pa'], self.net.pressure(BPR + ':inlet'), delta=50.0)
        self.assertGreater(self.net.composition(BPR + ':inlet').get('hydrogen', 0.0), 0.3)
        led = self.w.bridges[PEAK].ev_invoke('ledger.read', {})['result']['ledger']
        self.assertGreater(led['h2_delivered_mol'], 0.0)                           # the generator delivered what the line drew


class CEMEvaporator(Base):
    IDS = (CEM,)

    def test_water_evaporated_into_the_carrier_leaves_the_feed_bottle(self):
        feed = self.w.new_container('feed', 'labware.duran_gl45_250ml_clear', self.w.parse_location('hood_pad:P2'), label='water',
                                    masses={'water': 0.2}, cap='on')
        self.n2_on('cyl_n2_2', '3bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'connect', 'cyl_n2_2:outlet', CEM + ':gas_in')
        self.cl('robot', 'connect', CEM + ':outlet', 'hood_exhaust:in')
        self.cl('robot', 'pick', 'feed')
        self.cl('robot', 'place', CEM + ':liquid')
        for a in (('power.set', '--on', 'true'), ('heater.set_temperature', '--setpoint_k', '413.15'), ('gas.set_flow', '--setpoint_m3_s', '1.667e-5')):
            self.cl('call', CEM, *a)
        self.cl('wait', '600')
        m0 = feed.mass('water')
        self.cl('call', CEM, 'liquid.set_flow', '--setpoint_kg_s', '1.0e-6')
        self.cl('wait', '900')
        fed = m0 - feed.mass('water')
        self.assertAlmostEqual(fed, 1.0e-6 * 900, delta=0.1e-6 * 900)
        self.cl('robot', 'pick', 'feed', ok=False, code='LIQUID_FLOWING')
        s = self.net.stream(CEM + ':outlet')
        self.assertGreater(s['y'].get('water', 0.0), 0.0)


if __name__ == '__main__':
    unittest.main()
