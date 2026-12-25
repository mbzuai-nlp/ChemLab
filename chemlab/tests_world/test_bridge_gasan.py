"""Gas analysis on the gas lines (chemlab/world/bridges_gasan.py): the nCLD 822 NO/NOx analyzer, the DMT152
dew-point transmitter in its sampling cell, the UL1000 Fab helium sniffer and the RGA100 on its pressure-reducing inlet measure
the gas that is really in the world/gas.py line they are tubed to.

    cd chemlab/tests_world && python -m unittest test_bridge_gasan      (about 30 s)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges_gasan as BG              # noqa: E402
from chemlab.world import gas as G                         # noqa: E402

NCLD, DMT, UL, RGA = 'eco_ncld822', 'vaisala_dmt152', 'inficon_ul1000fab', 'stanford_rga100'


def make_lab(ids):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_gasan_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(list(cls.IDS))
        cls.w = cls.lab.backend.world
        cls.net = G.network(cls.w)

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def read(self, iid, slot):
        import json
        r = self.cl('read', iid, slot, '--json')
        return json.loads(r.out)['observations'][slot]['value']


class NcldOnALine(Base):
    IDS = (NCLD,)

    def test_reads_the_no_in_the_line_and_draws_from_it(self):
        net = self.net
        # a 500 ppm NO in N2 source at 1.02 bar abs tubed to the sample inlet (a test source: the API's FnSource)
        net.add_source('testsrc:out', about='test NO source', pressure=lambda n: 1.02e5,
                       composition={'nitric_oxide': 5e-4, 'nitrogen': 1 - 5e-4}, station='fume_hood')
        self.assertEqual(self.read(NCLD, 'inlet.source'), 'ambient_air')
        net.connect('testsrc:out', BG.NCLD_PORT, by='test')
        self.cl('wait', '120s')
        self.assertEqual(self.read(NCLD, 'inlet.source'), 'sample')
        no = self.read(NCLD, 'display.no_mol_mol')
        self.assertAlmostEqual(no, 5e-4, delta=2e-6)
        drawn = net.drawn('eco_ncld822:pump')['total']
        # 1.0 l/min at 101325 Pa / 298.15 K scaled to 1.02 bar: 6.86e-4 mol/s
        self.assertAlmostEqual(sum(drawn.values()) / 120.0, BG.NCLD_Q_NOM_M3_S * 1.02e5 / (BG.R * 298.15), delta=5e-5)
        # tubing off: room air again
        net.disconnect(BG.NCLD_PORT)
        self.cl('wait', '10s')
        self.assertEqual(self.read(NCLD, 'inlet.source'), 'ambient_air')


class DmtInItsCell(Base):
    IDS = (DMT,)

    def test_cell_gas_is_the_process_gas(self):
        net = self.net
        net.add_source('wetsrc:out', about='test 8 ppm water in N2', pressure=lambda n: 1.5e5,
                       composition={'nitrogen': 1 - 8e-6, 'water': 8e-6}, station='fume_hood')
        net.connect('wetsrc:out', BG.DMT_IN, by='test')
        net.connect(BG.DMT_OUT, 'hood_exhaust:in', by='test')    # an open line: the source flushes the cell, which stands at 1 atm
        self.lab.backend.advance(30)
        b = self.w.bridges[DMT]
        last = [n for n in b.notes if 'pushed' in n][-1]
        self.assertAlmostEqual(last['pushed']['water_umol_mol'], 8.0, delta=0.1)
        self.assertAlmostEqual(last['pushed']['pressure_pa'], BG.P_ATM, delta=1.0)
        self.assertEqual(last['pushed']['gas'], 'nitrogen')
        self.assertTrue(any(n.get('cell_sources') == ['wetsrc:out'] for n in b.notes))


class SnifferAtALeak(Base):
    IDS = (UL, DMT)

    def test_sniffs_the_helium_leaking_at_a_fitting(self):
        net = self.net
        net.connect('cyl_he_1:outlet', BG.DMT_IN, by='test')
        net.connect(BG.DMT_OUT, 'tee_1:a', by='test')            # tee_1's free branches are capped: a dead end under pressure
        net.set_leak(BG.DMT_IN, 4e-14)
        net.set_valve('cyl_he_1', True)
        net.set_regulator('cyl_he_1', 2e5)
        self.cl('wait', '30s')
        for a in [('part.disconnect',), ('sniffer.connect', '--connected', 'true'), ('settings.configure', '--mode', 'sniff'),
                  ('measure.start',)]:
            self.cl('call', UL, *a)
        self.cl('call', UL, 'sniffer.position', '--target', BG.DMT_OUT, '--distance_m', '0')
        self.cl('wait', '5s')
        bg = self.read(UL, 'leak.display_pa_m3_s')
        self.cl('call', UL, 'sniffer.position', '--target', BG.DMT_IN, '--distance_m', '0')
        self.cl('wait', '5s')
        at = self.read(UL, 'leak.display_pa_m3_s')
        note = [n for n in self.w.bridges[UL].notes if n.get('sniffed') == BG.DMT_IN][-1]
        q = note['helium_pa_m3_s']
        self.assertGreater(q, 1e-5)
        self.assertLess(bg, 2e-6)                                  # air helium only (5.24 ppm of the sniff flow)
        self.assertAlmostEqual(at, q + bg, delta=0.15 * q)
        # 2 cm away: the capture law exp(-d / 5 mm) leaves about 2 %
        self.cl('call', UL, 'sniffer.position', '--target', BG.DMT_IN, '--distance_m', '0.02')
        self.cl('wait', '5s')
        self.assertLess(self.read(UL, 'leak.display_pa_m3_s'), bg + 0.05 * q)


class RgaOnItsInlet(Base):
    IDS = (RGA,)

    def test_inlet_gas_loaded_at_scan_start(self):
        net = self.net
        b = self.w.bridges[RGA]
        kind, comps, std, det = b.chamber_charge()
        self.assertEqual(kind, 'blank')                            # inlet capped
        net.connect('cyl_ar_1:outlet', BG.RGA_PORT, by='test')
        net.set_valve('cyl_ar_1', True)
        net.set_regulator('cyl_ar_1', 1e5)
        self.cl('wait', '20s')
        kind, comps, std, det = b.chamber_charge()
        self.assertIn(kind, ('standard', 'sample'))
        self.assertAlmostEqual(det['chamber_p_pa'], BG.RGA_P_PER_ATM * det['inlet_p_pa'] / BG.P_ATM, delta=1e-12)
        self.cl('call', RGA, 'scan.start')
        self.cl('wait', '60s')
        load = [n for n in b.notes if 'loaded' in n][-1]
        self.assertEqual(load['status'], 'succeeded')
        p = self.read(RGA, 'vacuum.pressure_pa')
        self.assertAlmostEqual(p, det['chamber_p_pa'], delta=0.02 * det['chamber_p_pa'])
        self.assertTrue(self.read(RGA, 'filament.enabled'))       # the filament is back on after the sealed load
        self.assertGreater(sum(net.drawn('stanford_rga100:bypass')['total'].values()), 0.0)


class TubeSamplingAndThermalDesorption(Base):
    IDS = ('markes_unityxr', 'agilent_gc8890b', 'alicat_mc_1slpm_rev6')

    def test_tenax_tube_sampled_desorbed_and_handed_to_the_gc(self):
        import json
        from chemlab.labtasks import common as C
        net, w = self.net, self.w
        A, U = 'alicat_mc_1slpm_rev6', 'markes_unityxr'
        net.add_cylinder({'id': 'cyl_tol', 'type': 'labware.gas_cylinder_10l_200bar', 'storage_class': 'compressed_gas',
                          'location': {'place': 'cylinder_rack', 'position': 'C8'},
                          'contents': [{'substance': 'nitrogen', 'amount': {'value': 30.0, 'unit': 'mol'}},
                                       {'substance': 'toluene', 'amount': {'value': 30.0e-6, 'unit': 'mol'}}]})
        C.add(self.lab, 'tube_t', 'labware.markes_tenax_ta_tube_ss', 'td_tube_rack:R1', 'Tenax TA tube', cap='on')
        for a, b in (('cyl_tol:outlet', BG.TD_IN), (BG.TD_OUT, A + ':inlet'), (A + ':outlet', 'hood_exhaust:in')):
            net.connect(a, b, by='test')
        net.set_valve('cyl_tol', True)
        net.set_regulator('cyl_tol', 1e5)
        for a in [('robot', 'goto', 'analysis'), ('robot', 'pick', 'tube_t'), ('robot', 'goto', 'fume_hood'),
                  ('robot', 'place', 'td_sampling:S1'), ('robot', 'uncap', 'tube_t')]:
            self.cl(*a)
        self.cl('call', A, 'gas.select', '--gas_id', 'gas_nitrogen')
        self.cl('wait', '5s')
        self.cl('call', A, 'flow.zero')
        self.cl('call', A, 'flow.reset_total')
        self.cl('call', A, 'flow.set_setpoint', '--flow_rate_m3_s', '1.6666666666666667e-06')      # 100 sccm at 25 C
        self.cl('wait', '300s')
        self.cl('call', A, 'flow.set_setpoint', '--flow_rate_m3_s', '0')
        self.cl('wait', '5s')
        tube = w.containers['tube_t']
        n_gas = sum(tube.info['sampled_mol'].values())
        tol = tube.info['sorbed_mol']['toluene']
        self.assertGreater(n_gas, 0.015)                                   # ~0.5 l at 25 C
        self.assertAlmostEqual(tol, 1e-6 * n_gas, delta=0.02 * 1e-6 * n_gas)   # Vr 76 l >> 0.5 l: nearly all retained
        self.assertEqual(list(tube.info['sampled_from']), ['cyl_tol:outlet'])
        # desorb: sealed position, short method, the GC ready (default lab: on, oven at its set point)
        for a in [('robot', 'recap', 'tube_t'), ('robot', 'pick', 'tube_t'), ('robot', 'goto', 'analysis'), ('robot', 'place', 'td_tube_rack:R2'),
                  ('call', U, 'lid.set', '--lift_m', '0.18'), ('call', U, 'sample_lever.set', '--angle_rad', '1.0'),
                  ('robot', 'uncap', 'tube_t'), ('robot', 'pick', 'tube_t'), ('robot', 'place', U + ':tube'),
                  ('call', U, 'sample_lever.set', '--angle_rad', '0'), ('call', U, 'lid.set', '--lift_m', '0'),
                  ('call', U, 'power.set', '--enabled', 'true')]:
            self.cl(*a)
        m = dict(mode='analyze', tube_k=553.15, tube_hold_s=60.0, trap_low_k=263.15, trap_high_k=573.15, trap_hold_s=60.0,
                 trap_heating='programmed', trap_ramp_k_s=40.0, valve_k=463.15, line_k=473.15, prepurge_s=6.0, trap_purge_s=6.0,
                 purge_flow_m3_s=50e-6 / 60, trap_flow_m3_s=50e-6 / 60, inlet_split_m3_s=0.0, outlet_split_m3_s=20e-6 / 60,
                 column_flow_m3_s=2e-6 / 60, recollect=False)
        self.cl('call', U, 'method.configure', '--args', json.dumps(m))
        self.cl('call', U, 'acquisition.start')
        self.cl('wait', '15min')
        b = w.bridges[U]
        hand = [n for n in b.notes if n.get('handoff')]
        self.assertEqual(hand[-1]['handoff'], 'td-tube_t')
        kg = hand[-1]['composition_kg']['toluene']
        self.assertAlmostEqual(kg, tol * 0.09214 * 2.0 / 22.0, delta=0.05 * tol * 0.09214 * 2.0 / 22.0)   # column 2 / (2 + 20 split)
        self.assertIn('td-tube_t', w.backend.instruments['agilent_gc8890b'].host.host._samples)


class VacuumModeOnALine(Base):
    IDS = (UL, 'vici_euta_2sd6mwe', DMT)

    def test_line_on_the_inlet_is_the_part_and_spray_finds_the_leak(self):
        import json
        net, w = self.net, self.w
        V = 'vici_euta_2sd6mwe'
        net.connect(V + ':common', BG.UL_PORT, by='test')
        net.connect(V + ':port_1', BG.DMT_IN, by='test')
        net.connect(BG.DMT_OUT, 'tee_1:a', by='test')
        q = 1e-6                                                           # helium standard leak rate, Pa m3/s
        net.set_leak(BG.DMT_OUT, q / (BG.UL_P_REF * BG.R * w.ambient_K))
        self.cl('call', V, 'valve.select_position', '--position', '1')
        self.cl('wait', '20s')
        rt = w.backend.instruments[UL].host.host
        self.assertEqual(rt.part['part_id'], BG.UL_PART)                    # the default lab's test chamber gave way to the line
        self.assertEqual([lk['leak_id'] for lk in rt.part['leaks']], [BG.DMT_OUT])
        self.cl('call', UL, 'measure.start')
        self.cl('wait', '180s')
        bg = self.read(UL, 'leak.display_pa_m3_s')
        self.assertLess(net.stream(BG.UL_PORT)['p_pa'], 10.0)                # the line follows the detector's inlet pressure
        self.cl('call', UL, 'spray.set', '--target', BG.DMT_IN, '--on', 'true')
        self.cl('wait', '15s')
        self.assertLess(self.read(UL, 'leak.display_pa_m3_s'), 100 * bg + 1e-10)
        self.cl('call', UL, 'spray.set', '--target', BG.DMT_IN, '--on', 'false')
        self.cl('call', UL, 'spray.set', '--target', BG.DMT_OUT, '--on', 'true')
        self.cl('wait', '15s')
        self.assertAlmostEqual(self.read(UL, 'leak.display_pa_m3_s'), 0.5 * q, delta=0.25 * q)   # spray fraction 0.5 around the fitting
        self.assertTrue(net.spray)                                          # the world fitting has the helium around it too



class TubeBlank(Base):
    """A clean, never-sampled Tenax tube loads as an empty tube (a tube blank / a tube to condition) and
    desorbs; nothing reaches the GC (was refused: 'the twin cannot desorb an empty tube')."""
    IDS = ('markes_unityxr', 'agilent_gc8890b')

    def test_clean_tube_blank_runs(self):
        import json
        from chemlab.labtasks import common as C
        U = 'markes_unityxr'
        C.add(self.lab, 'tube_blank', 'labware.markes_tenax_ta_tube_ss', 'td_tube_rack:R1', 'Tenax TA tube (conditioned)', cap='on')
        for a in [('robot', 'goto', 'analysis'), ('call', U, 'lid.set', '--lift_m', '0.18'), ('call', U, 'sample_lever.set', '--angle_rad', '1.0'),
                  ('robot', 'uncap', 'tube_blank'), ('robot', 'pick', 'tube_blank')]:
            self.cl(*a)
        r = self.cl('robot', 'place', U + ':tube')
        self.assertNotIn('cannot desorb', r.out)
        b, rt = self.w.bridges[U], self.lab.backend.instruments[U].host.host
        self.assertEqual(b.loaded, 'tube_blank')
        self.assertEqual(rt.sample['species'], [])
        for a in [('call', U, 'sample_lever.set', '--angle_rad', '0'), ('call', U, 'lid.set', '--lift_m', '0'), ('call', U, 'power.set', '--enabled', 'true')]:
            self.cl(*a)
        m = dict(mode='analyze', tube_k=553.15, tube_hold_s=60.0, trap_low_k=263.15, trap_high_k=573.15, trap_hold_s=60.0,
                 trap_heating='programmed', trap_ramp_k_s=40.0, valve_k=463.15, line_k=473.15, prepurge_s=6.0, trap_purge_s=6.0,
                 purge_flow_m3_s=50e-6 / 60, trap_flow_m3_s=50e-6 / 60, inlet_split_m3_s=0.0, outlet_split_m3_s=20e-6 / 60,
                 column_flow_m3_s=2e-6 / 60, recollect=False)
        self.cl('call', U, 'method.configure', '--args', json.dumps(m))
        self.cl('call', U, 'acquisition.start')
        self.cl('wait', '15min')
        self.assertEqual(rt.phase, 'succeeded')
        self.assertFalse([n for n in b.notes if n.get('handoff')])            # a clean tube: nothing for the GC

if __name__ == '__main__':
    unittest.main()
