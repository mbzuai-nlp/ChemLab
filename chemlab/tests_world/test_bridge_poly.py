"""The polymer bridges (chemlab/world/bridges_poly.py) and the polymer model (world/polymer.py): Agilent 1290
GPC/SEC vials, Vivaflow 200 tangential-flow feed / permeate, Mflow charge, Eclipse AF4 provided samples, PY-3030D cups - what the
manuals imply is refused, and what the runtimes measure is what is in the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_poly      (about 1 min)
"""
import json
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
from chemlab.world import polymer as P                     # noqa: E402

GPC, TFF, MFLOW, AF4, PYRO = 'agilent_1290infinity', 'sartorius_vivaflow200', 'zwick_mflow', 'wyatt_eclipseaf4', 'frontier_egapy'
VIAL = 'labware.agilent_vial_2ml_screw'
BOTTLE = 'labware.duran_gl45_1000ml_clear'
BOAT = 'labware.globe_weighing_boat_3620'
JAR = 'labware.nalgene_wm_hdpe_250ml'


def make_lab(ids):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_poly_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(list(cls.IDS))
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

    def add(self, cid, type_id, where, masses, cap=None, dissolved=False):
        c = self.w.new_container(cid, type_id, self.w.parse_location(where), label=cid, masses=masses, cap=cap)
        if dissolved:
            c.info['dissolved'] = {s for s in masses if P.is_polymer(s)}
        return c


class PolymerModel(unittest.TestCase):
    def test_blend_moments_and_lognormal(self):
        b = P.blend({'ps_broad_gpc': 0.8, 'ps_std_pl2013_2001': 0.2})['ps']
        mn = 1.0 / (0.8 / 96.0 + 0.2 / P.grade('ps_std_pl2013_2001')['mn'])
        mw = 0.8 * 274.0 + 0.2 * P.grade('ps_std_pl2013_2001')['mw']
        self.assertAlmostEqual(b['mn'], mn, places=9)
        self.assertAlmostEqual(b['mw'], mw, places=9)
        mp, d = P.lognormal(96.0, 274.0)
        self.assertAlmostEqual(mp * math.sqrt(d), 274.0, places=9)               # Mw = Mp sqrt(D)

    def test_sizes_and_sieving(self):
        self.assertAlmostEqual(P.rh('peg_8000', 8.5) * 1e9, 2.92, delta=0.35)      # Armstrong 2004 Table 1: 8.5 kg/mol -> 2.92 nm
        self.assertLess(P.sieving_mass('peg_3350'), P.sieving_mass('peg_8000'))
        self.assertGreater(P.sieving_mass('peg_3350'), 3.35)                       # a linear chain is bigger than a protein of its mass
        eta = P.intrinsic_viscosity_thf('ps', 100.0) * 1e3                          # mL/g
        self.assertAlmostEqual(eta, 0.01363 * 1e5 ** 0.714, places=6)

    def test_pyrolysis_products(self):
        prods, char = P.pyrolysis_products('polystyrene', 1e-7)
        self.assertAlmostEqual(prods['styrene'], 0.40e-7, places=15)              # dimer / trimer have no GC fingerprint
        self.assertAlmostEqual(char, 0.20e-7, places=15)
        prods, _ = P.pyrolysis_products('pmma', 1e-7)
        self.assertGreater(prods['methyl_methacrylate'], 0.9e-7)

    def test_melt_flow_blend_rule(self):
        mvr, T, load, _ = P.melt_mvr({'pbt_ultradur_b4520': 1.0})
        self.assertAlmostEqual(mvr * 6e8, 21.0, places=6)
        blend = P.melt_mvr({'pbt_ultradur_b2500': 1.0, 'pbt_ultradur_b6550': 1.0})[0] * 6e8
        self.assertTrue(9.5 < blend < 45.0)

    def test_plugin_loaded(self):
        B.load_plugins()
        self.assertNotIn('bridges_poly', B.PLUGIN_ERRORS)
        for iid in (GPC, TFF, MFLOW, AF4, PYRO):
            self.assertIn(iid, B.BRIDGES)


class GPCBridge(Base):
    IDS = (GPC,)

    def test_vial_registration_injection_and_refusals(self):
        v = self.add('gv1', VIAL, 'analysis_pad:P1', {'tetrahydrofuran': 1.3e-3, 'ps_std_pl2013_5001': 1.5e-6}, cap='on', dissolved=True)
        self.add('gbk', 'labutopia.beaker_100ml', 'analysis_pad:P2', {'tetrahydrofuran': 0.05})
        self.cl('robot', 'goto', 'analysis')
        self.cl('run', GPC, 'close', 'drawer')
        self.cl('robot', 'pick', 'gv1')
        self.cl('robot', 'place', 'agilent_1290infinity:vial', ok=False, code='DRAWER_CLOSED')
        self.cl('run', GPC, 'open', 'drawer')
        r = self.cl('robot', 'place', 'agilent_1290infinity:vial')
        self.assertIn('as sample gv1', r.out)
        self.assertTrue(self.cl('read', GPC, 'sample.loaded', '--json').out.count('true') >= 1)
        self.cl('call', GPC, 'template.read', '--substance_id', 'ps_std_pl2013_5001', ok=False, code='UNKNOWN_REFERENCE')
        reg = [n for n in self.w.bridges[GPC].notes if n.get('registered') == 'gv1'][-1]
        self.assertAlmostEqual(reg['truth']['ps']['mw'], P.grade('ps_std_pl2013_5001')['mw'], places=9)
        self.cl('robot', 'pick', 'gbk', ok=False, code='NOT_GRASPABLE') if not self.w.containers['gbk'].info.get('graspable', True) else None
        self.cl('run', GPC, 'close', 'drawer')
        self.cl('run', GPC, 'method', 'flow=1mL/min', 'inj=10uL', 'run=150s', 'column-temp=40C')
        self.cl('run', GPC, 'flow', 'on')
        before = v.mass('ps_std_pl2013_5001')
        self.cl('run', GPC, 'run', '--wait-ready', '600')
        self.assertAlmostEqual(before - v.mass('ps_std_pl2013_5001'), reg['concentrations_kg_m3']['ps_std_pl2013_5001'] * 1e-8,
                               delta=1e-15)                                            # one 10 uL injection drawn from the vial
        self.assertTrue(any(n.get('run_started') for n in self.w.bridges[GPC].notes))

    def test_beaker_does_not_fit(self):
        self.add('gbk2', 'labware.agilent_hs_vial_20ml', 'analysis_pad:P3', {'tetrahydrofuran': 0.005}, cap='on')
        self.cl('robot', 'goto', 'analysis')
        self.cl('run', GPC, 'open', 'drawer')
        if self.w.occupant({'instrument': GPC, 'slot': 'vial'}) is not None:
            return
        self.cl('robot', 'pick', 'gbk2')
        self.cl('robot', 'place', 'agilent_1290infinity:vial', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'analysis_pad:P3')

class VivaflowBridge(Base):
    IDS = (TFF,)

    def test_refusals_priming_and_mass_balance(self):
        self.add('vf_feed', BOTTLE, 'workup_pad:P1', {'water': 0.8, 'peg_8000': 0.0016}, cap='on')
        self.add('vf_small', BOTTLE, 'workup_pad:P2', {'water': 0.3, 'peg_8000': 0.0006}, cap='off')
        self.add('vf_thf', BOTTLE, 'workup_pad:P3', {'tetrahydrofuran': 0.7, 'water': 0.1}, cap='off')
        self.add('vf_perm', BOTTLE, 'workup_pad:P4', {}, cap='off')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 'vf_feed')
        self.cl('robot', 'place', 'sartorius_vivaflow200:reservoir', ok=False, code='CAPPED')
        self.cl('robot', 'place', 'workup_pad:P1')
        self.cl('robot', 'uncap', 'vf_feed')
        for cid, code in (('vf_small', 'FEED_VOLUME'), ('vf_thf', 'NOT_COMPATIBLE')):
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', 'sartorius_vivaflow200:reservoir', ok=False, code=code)
            self.cl('robot', 'place', 'workup_pad:P%s' % ('2' if cid == 'vf_small' else '3'))
        self.cl('robot', 'pick', 'vf_feed')
        self.cl('robot', 'place', 'sartorius_vivaflow200:reservoir')
        self.cl('robot', 'pick', 'vf_perm')
        self.cl('robot', 'place', 'sartorius_vivaflow200:permeate')
        self.cl('run', TFF, 'method', 'mode=concentrate', 'retentate=200mL', 'circulation=300mL/min', 'tmp=2.5bar', 'diavolumes=1',
                'timeout=4h')
        self.assertTrue(self.w.bridges[TFF].primed)
        job = json.loads(self.cl('run', TFF, 'start', '--json').out)['job']
        self.cl('wait', job, '--max', '4h')
        feed, perm = self.w.containers['vf_feed'], self.w.containers['vf_perm']
        lost = self.w.bridges[TFF].lost
        self.assertAlmostEqual(feed.mass('peg_8000') + perm.mass('peg_8000') + lost.get('peg_8000', 0.0), 0.0016, places=10)
        self.assertGreater(perm.mass('water'), 0.55)
        vol = feed.phases()[0]['water'] / 1000.0 * 1e6
        self.assertAlmostEqual(vol, 199.0, delta=4.0)                               # 200 mL minus the < 1 mL hold-up
        self.assertGreater(feed.mass('peg_8000') / 0.0016, 0.97)


class MflowBridge(Base):
    IDS = (MFLOW,)

    def test_charge_and_refusals(self):
        self.add('mf_mix', BOAT, 'characterization_pad:P1', {'pbt_ultradur_b4520': 0.003, 'pbt_ultradur_b6550': 0.003})
        self.add('mf_boat', BOAT, 'characterization_pad:P2', {'pbt_ultradur_b4520': 0.006})
        self.cl('robot', 'goto', 'characterization')
        self.cl('robot', 'pick', 'mf_mix')
        self.cl('robot', 'place', 'zwick_mflow:funnel', ok=False, code='MIXED_CHARGE')
        self.cl('robot', 'place', 'characterization_pad:P1')
        self.cl('robot', 'pick', 'mf_boat')
        self.cl('robot', 'place', 'zwick_mflow:funnel')
        self.lab.backend.advance(60.0)
        st = json.loads(self.cl('run', MFLOW, 'status', '--json').out)['state']
        self.assertTrue(st['charge'] and st['piston_on_charge'])
        self.assertEqual(self.w.containers['mf_boat'].mass('pbt_ultradur_b4520'), 0.0)
        self.assertTrue(any(n.get('charged') == 'pbt_ultradur_b4520' for n in self.w.bridges[MFLOW].notes))


class AF4Bridge(Base):
    IDS = (AF4,)

    def test_provided_blind_sample_and_loop_draw(self):
        v = self.add('af_v', VIAL, 'analysis_pad:P1', {'water': 1.3e-3, 'peg_8000': 2.6e-6}, cap='on', dissolved=True)
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'af_v')
        r = self.cl('robot', 'place', 'wyatt_eclipseaf4:vial')
        self.assertIn('sample af_v', r.out)
        before = v.mass('water')
        self.cl('run', AF4, 'load', 'af_v', '--volume', '20uL')
        self.assertAlmostEqual(before - v.mass('water'), 20e-9 * 1000.0, delta=1e-7)


class PyrolyzerBridge(Base):
    IDS = (PYRO,)

    def test_cup_pyrolysis_and_refusals(self):
        self.add('py_jar', JAR, 'analysis_pad:P1', {'polystyrene': 0.002}, cap='off')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'py_jar')
        self.cl('robot', 'place', 'frontier_egapy:sampler', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('robot', 'scrape', '--from', 'py_jar', '--to', 'ecocup_1', '--mass', '0.1mg')
        self.cl('robot', 'pick', 'ecocup_1')
        # the cup goes onto the sampler only while the sampler is off the pyrolyzer
        self.cl('robot', 'place', 'frontier_egapy:sampler', ok=False, code='SAMPLER_ON_PYROLYZER')
        self.cl('robot', 'place', 'frontier_egapy:stand', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'polymer_tray:Y1')
        self.cl('robot', 'pick', 'egapy_sampler')
        self.cl('run', PYRO, 'method', 'mode=single', 'pyrolysis-temp=600C', 'pyrolysis-time=0.1min')
        self.cl('run', PYRO, 'power', 'on')
        self.cl('run', PYRO, 'start', ok=False, code='NO_SAMPLER')
        self.cl('robot', 'place', 'frontier_egapy:sampler', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'frontier_egapy:stand')
        self.cl('run', PYRO, 'start', ok=False, code='NO_SAMPLER')
        self.cl('robot', 'scrape', '--from', 'py_jar', '--to', 'egapy_sampler', '--mass', '0.1mg', ok=False, code='NOT_A_VESSEL')
        self.cl('robot', 'pick', 'ecocup_1')
        self.cl('robot', 'place', 'frontier_egapy:sampler_base', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'frontier_egapy:sampler')
        self.assertFalse(self.w.bridges[PYRO].current.get('ecocup_1'))            # not the runtime's sample yet
        self.cl('robot', 'pick', 'egapy_sampler')
        self.cl('robot', 'place', 'frontier_egapy:sampler_base')
        self.assertEqual(self.w.bridges[PYRO].current.get('ecocup_1'), 'ecocup_1')
        self.assertEqual(self.w.containers['ecocup_1'].location, {'instrument': PYRO, 'slot': 'sampler'})
        self.cl('robot', 'pick', 'ecocup_1', ok=False, code='SAMPLER_ON_PYROLYZER')
        self.cl('run', PYRO, 'start')
        self.cl('robot', 'pick', 'egapy_sampler', ok=False, code='RUNNING')
        self.cl('run', PYRO, 'inject', '--wait')
        self.cl('run', PYRO, 'wait')
        notes = [n for n in self.w.bridges[PYRO].notes if 'pyrolysate' in n]
        self.assertTrue(notes and notes[-1]['pyrolysate'].get('styrene', 0.0) > 0)
        self.cl('robot', 'pick', 'ecocup_1', ok=False, code='SAMPLER_ON_PYROLYZER')
        self.cl('robot', 'pick', 'egapy_sampler', ok=False, code='HOT')
        self.lab.backend.advance(900.0)
        self.cl('robot', 'pick', 'egapy_sampler')
        self.cl('robot', 'place', 'frontier_egapy:stand')
        self.cl('robot', 'pick', 'ecocup_1')
        cup = self.w.containers['ecocup_1']
        self.assertLess(cup.mass('polystyrene'), 1e-9)
        self.assertGreater(cup.mass('graphite'), 0.0)


class PyrolysisGC(Base):
    """The cup drop starts the GC 8890B run through its trusted front-end inlet (host_inlet_injection); the GC result of that run is
    recorded with the pyrolysate."""
    IDS = (PYRO, 'agilent_gc8890b')

    def status(self):
        return json.loads(self.cl('run', 'agilent_gc8890b', 'status', '--json').out)['state']

    def test_front_end_run_and_gc_result(self):
        self.add('pm_jar', JAR, 'analysis_pad:P1', {'pmma': 0.002}, cap='off')
        self.cl('run', 'agilent_gc8890b', 'method', 'oven=40C:1min..300C@30C/min:2min', 'inlet=300C', 'split=50')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'scrape', '--from', 'pm_jar', '--to', 'ecocup_2', '--mass', '0.1mg')
        self.cl('robot', 'pick', 'egapy_sampler')
        self.cl('robot', 'place', 'frontier_egapy:stand')
        self.cl('robot', 'pick', 'ecocup_2')
        self.cl('robot', 'place', 'frontier_egapy:sampler')
        self.cl('robot', 'pick', 'egapy_sampler')
        self.cl('robot', 'place', 'frontier_egapy:sampler_base')
        self.cl('run', PYRO, 'method', 'mode=single', 'pyrolysis-temp=600C', 'pyrolysis-time=0.1min')
        self.cl('run', PYRO, 'power', 'on')
        for _ in range(80):
            if self.status().get('ready'):
                break
            self.cl('wait', '30s')
        self.cl('run', PYRO, 'start')
        self.cl('run', PYRO, 'inject', '--wait')
        self.cl('wait', '30s')
        self.assertTrue(self.status().get('running'))
        for _ in range(80):
            if not self.status().get('running'):
                break
            self.cl('wait', '30s')
        b = self.w.bridges[PYRO]
        hand = [n for n in b.notes if 'pyrolysate' in n]
        res = [n for n in b.notes if n.get('gc_result')]
        self.assertTrue(hand and hand[-1]['pyrolysate'].get('methyl_methacrylate', 0.0) > 0, hand[-1:])
        self.assertTrue(res, [n for n in b.notes][-3:])
        peaks = res[-1]['last_run']['peaks']
        chrom = json.loads(self.cl('run', 'agilent_gc8890b', 'chromatogram', '--json').out)['chromatogram']['peaks']
        main = max(peaks, key=lambda p: p.get('area_C') or 0.0)['retention_time_s']
        self.assertAlmostEqual(main, max(chrom, key=lambda p: p['area'])['rt_s'], delta=0.5)


if __name__ == '__main__':
    unittest.main()
