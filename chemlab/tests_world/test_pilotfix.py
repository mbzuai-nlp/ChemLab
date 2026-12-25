"""Superseded sample registrations are refused (S1), the evaluator's
measurement records survive unloading and later samples (D1: GC 8890B, FT-IR 4700, MP70), provenance through a chain of pours, and a bottle topped up on an H-Cube line during a run feeds the pump (S2).

    cd chemlab/tests_world && python -m unittest test_pilotfix      (about 2 min)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.compile.tasks.common import Check                     # noqa: E402
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.labtasks import common as C                            # noqa: E402
from chemlab.world import bridges_hcube as HB                       # noqa: E402
from chemlab.world import substances as S                           # noqa: E402

GC, IR, MP, H = 'agilent_gc8890b', 'jasco_ftir4700', 'mt_mp70', 'thalesnano_hcube'
VIAL = 'labware.agilent_vial_2ml_screw'
BOTTLE = 'labware.duran_gl45_100ml_clear'
WASTE = 'labware.nalgene_nm_hdpe_1000ml'
WATCH = 'labware.duran_watch_glass_60mm'
GC_METHOD = ('oven=40C:2min..200C@20C/min:0min', 'inlet=250C', 'split=50')


def make_lab(iids):
    cfg = single(list(iids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_pilotfix_'), cfg, sandbox=False)


def ml(sid, v):
    return v * 1e-6 * S.density(sid)


class Base(unittest.TestCase):
    IIDS = ()

    def setUp(self):
        self.lab = make_lab(self.IIDS)
        self.w = self.lab.backend.world

    def tearDown(self):
        self.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok is not None:
            self.assertEqual(r.exit_code == 0, ok, (a, r.out, r.err))
        return r

    def new(self, cid, type_id, where, masses=None, cap='off'):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)

    def check(self):
        return Check({'id': 'pilotfix_test'}, self.lab)


class GCRecords(Base):
    IIDS = (GC,)

    def gc_run(self, vial, method=GC_METHOD):
        self.cl('run', GC, 'method', *method)
        self.cl('run', GC, 'load', vial)
        r = self.cl('run', GC, 'run', '--wait-ready', '30min', '--json')
        import json
        job = json.loads(r.out)['job']
        self.cl('wait', job, '--max', '1h')

    def put(self, cid, where):
        self.cl('robot', 'pick', cid)
        self.cl('robot', 'place', where)

    def test_stale_registration_refused_and_records_kept(self):
        b = self.w.bridges[GC]
        self.new('t_prod', BOTTLE, 'analysis_pad:P1', {'ethyl_acetate': ml('ethyl_acetate', 5), 'methyl_benzoate': ml('methyl_benzoate', 20)})
        self.new('t_std', BOTTLE, 'analysis_pad:P2', {'toluene': ml('toluene', 20)})
        self.new('t_v1', VIAL, 'analysis_pad:P3')
        self.new('t_v2', VIAL, 'analysis_pad:P4')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pipette', '--from', 't_prod', '--to', 't_v1', '--volume', '1mL')
        self.cl('robot', 'pipette', '--from', 't_std', '--to', 't_v2', '--volume', '1mL')
        self.cl('run', GC, 'open')
        self.put('t_v1', '%s:vial' % GC)                                   # registered as t_v1
        self.put('t_v1', 'analysis_pad:P3')                                # taken out (the bridge unloads nothing: not loaded)
        self.cl('robot', 'pipette', '--from', 't_prod', '--to', 't_v1', '--volume', '0.5mL')
        self.put('t_v1', '%s:vial' % GC)                                   # registered again: t_v1-2; t_v1 is superseded
        self.assertEqual(b.current['t_v1'], 't_v1-2')
        self.assertIn('t_v1', b.retired)
        r = self.cl('call', GC, 'sample.load', '--sample_id', 't_v1', ok=False)   # before: this loaded the old contents silently
        self.assertIn('PRECONDITION_FAILED', r.out + r.err)                # the 8890B runtime's refusal of an unknown sample id
        self.assertFalse(self.check().ev(GC).get('sample.loaded'))
        # the product vial is measured, unloaded and taken out; a standard runs after it with another method
        self.gc_run('t_v1-2')
        self.cl('run', GC, 'unload')
        self.cl('run', GC, 'open')
        self.put('t_v1', 'analysis_pad:P3')
        self.put('t_v2', '%s:vial' % GC)
        self.gc_run('t_v2', ('oven=60C:1min..220C@25C/min:1min', 'inlet=250C', 'split=100'))
        c = self.check()
        recs = C.measurements(c, GC)
        self.assertEqual([(r['sample_id'], r['container'], r['completed']) for r in recs], [('t_v1-2', 't_v1', True), ('t_v2', 't_v2', True)])
        self.assertEqual(recs[0]['settings']['inlet']['split_ratio'], 50.0)
        self.assertEqual(recs[1]['settings']['inlet']['split_ratio'], 100.0)
        self.assertEqual(recs[0]['result']['sample_id'], 't_v1-2')
        # the product's run is found from the record (the GC now holds another run, another method, no product vial)
        ok, area, npk, det = C.gc_product_assessment(c, 't_prod', 'methyl_benzoate')
        self.assertTrue(ok, det)
        self.assertGreater(area, 50.0)
        self.assertEqual(det['sample'], 't_v1-2')
        self.assertEqual(npk, len(recs[0]['result']['peaks']))
        # the standard is not the product; a vial filled from the product only after its run would not be either
        self.assertEqual([r['sample_id'] for r in C.measured_samples(c, GC, 't_std')], ['t_v2'])
        self.assertEqual(C.measured_samples(c, GC, 'nothing_like_it'), [])

    def test_aborted_run_is_no_measurement(self):
        self.new('t_prod', BOTTLE, 'analysis_pad:P1', {'ethyl_acetate': ml('ethyl_acetate', 5), 'methyl_benzoate': ml('methyl_benzoate', 20)})
        self.new('t_v1', VIAL, 'analysis_pad:P3')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pipette', '--from', 't_prod', '--to', 't_v1', '--volume', '1mL')
        self.cl('run', GC, 'open')
        self.put('t_v1', '%s:vial' % GC)
        self.cl('run', GC, 'method', *GC_METHOD)
        self.cl('run', GC, 'load', 't_v1')
        import json
        job = json.loads(self.cl('run', GC, 'run', '--wait-ready', '30min', '--json').out)['job']
        self.cl('wait', '120s')
        self.cl('cancel', job)                                             # half a run
        c = self.check()
        recs = C.measurements(c, GC, completed=False)
        self.assertEqual(len(recs), 1)
        self.assertFalse(recs[0]['completed'])
        self.assertEqual(C.measurements(c, GC), [])
        ok, area, npk, det = C.gc_product_assessment(c, 't_prod', 'methyl_benzoate')
        self.assertFalse(ok)
        self.assertIsNone(area)


    def test_chromatogram_read_before_the_run_ended_is_not_the_samples(self):
        from chemlab.labtasks.l4_workflows import gc_runs
        import json
        self.new('t_prod', BOTTLE, 'analysis_pad:P1', {'ethyl_acetate': ml('ethyl_acetate', 5), 'methyl_benzoate': ml('methyl_benzoate', 20)})
        self.new('t_std', BOTTLE, 'analysis_pad:P2', {'toluene': ml('toluene', 20)})
        self.new('t_v1', VIAL, 'analysis_pad:P3')
        self.new('t_v2', VIAL, 'analysis_pad:P4')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pipette', '--from', 't_prod', '--to', 't_v1', '--volume', '1mL')
        self.cl('robot', 'pipette', '--from', 't_std', '--to', 't_v2', '--volume', '1mL')
        self.cl('run', GC, 'open')
        self.put('t_v2', '%s:vial' % GC)
        self.gc_run('t_v2')                                                # a standard first: its chromatogram is on the screen
        self.cl('run', GC, 'chromatogram')
        self.cl('run', GC, 'unload')
        self.cl('run', GC, 'open')
        self.put('t_v2', 'analysis_pad:P4')
        self.put('t_v1', '%s:vial' % GC)
        self.cl('run', GC, 'load', 't_v1')
        job = json.loads(self.cl('run', GC, 'run', '--wait-ready', '30min', '--json').out)['job']
        self.cl('wait', '60s')
        self.cl('run', GC, 'chromatogram')                                 # half a run: not the product's chromatogram
        self.assertEqual(gc_runs(self.check(), 't_v1'), [])
        self.assertEqual(len(gc_runs(self.check(), 't_v2')), 1)
        self.cl('wait', job, '--max', '1h')
        self.cl('run', GC, 'chromatogram')
        runs = gc_runs(self.check(), 't_v1')
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]['sample'], 't_v1')


class IRRecords(Base):
    IIDS = (IR,)

    def test_spectrum_record_after_unload(self):
        b = self.w.bridges[IR]
        self.new('t_ester', VIAL, 'analysis_pad:P1', {'isoamyl_acetate': ml('isoamyl_acetate', 1)})
        self.new('t_other', VIAL, 'analysis_pad:P2', {'isoamyl_alcohol': ml('isoamyl_alcohol', 1)})
        self.cl('robot', 'goto', 'analysis')
        for verb in (('power', 'on'), ('blank',), ('open', 'lid')):
            self.cl('run', IR, *verb)
        self.cl('robot', 'pick', 't_ester')
        self.cl('robot', 'place', '%s:atr' % IR)
        self.cl('run', IR, 'load', 't_ester')
        self.cl('run', IR, 'close', 'lid')
        self.cl('run', IR, 'measure', '--wait')
        self.cl('run', IR, 'open', 'lid')
        self.cl('run', IR, 'unload')                                       # normal practice: the crystal is cleaned
        self.cl('robot', 'pick', 't_ester')
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('robot', 'pick', 't_ester')
        self.cl('robot', 'place', '%s:atr' % IR)                           # registered again: t_ester-2 ...
        r = self.cl('call', IR, 'sample.load', '--sample_id', 't_ester', ok=False)   # ... the first drop is gone
        self.assertIn('Unknown sample_id', r.out + r.err)
        self.assertIn('t_ester', b.retired)
        c = self.check()
        self.assertIsNone(c.ev(IR).get('sample.id'))                        # the instrument holds nothing now
        band, det = C.ir_product_band(c, 't_ester', 1650, 1850)
        self.assertIsNotNone(band, det)
        self.assertTrue(1700 <= band <= 1780, band)
        self.assertIsNone(C.ir_product_band(c, 't_other', 1650, 1850)[0])      # never measured
        # a wrong sample measured afterwards is not the product's spectrum (and does not hide it)
        self.cl('run', IR, 'load', 't_ester-2')
        self.cl('run', IR, 'unload')
        self.cl('robot', 'pick', 't_ester')
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('robot', 'pick', 't_other')
        self.cl('robot', 'place', '%s:atr' % IR)
        self.cl('run', IR, 'load', 't_other')
        self.cl('run', IR, 'close', 'lid')
        self.cl('run', IR, 'measure', '--wait')
        c = self.check()
        self.assertEqual([r['sample_id'] for r in C.measured_samples(c, IR, 't_ester')], ['t_ester'])
        self.assertEqual([r['sample_id'] for r in C.measured_samples(c, IR, 't_other')], ['t_other'])
        self.assertEqual(C.ir_product_band(c, 't_ester', 1650, 1850)[0], band)


class NMRStale(Base):
    IIDS = ('magritek_spinsolve80',)

    def test_superseded_tube_refused(self):
        b = self.w.bridges['magritek_spinsolve80']
        self.new('t_tube', 'labware.norell_nmr_tube_5mm_7in', 'analysis_pad:P1', {'methyl_benzoate': ml('methyl_benzoate', 0.1),
                                                                                  'methanol': ml('methanol', 0.5)})
        self.cl('robot', 'goto', 'analysis')
        for _ in range(2):
            self.cl('robot', 'pick', 't_tube')
            self.cl('robot', 'place', 'magritek_spinsolve80:probe')
            self.cl('robot', 'pick', 't_tube')
            self.cl('robot', 'place', 'analysis_pad:P1')
        self.assertEqual(b.current['t_tube'], 't_tube-2')
        self.assertIn('t_tube', b.retired)
        r = self.cl('call', 'magritek_spinsolve80', 'sample.insert', '--sample_id', 't_tube', ok=False)
        self.assertIn('t_tube', r.out + r.err)
        self.cl('call', 'magritek_spinsolve80', 'sample.insert', '--sample_id', 't_tube-2')


class MPRecords(Base):
    IIDS = (MP,)

    def test_result_kept_when_the_operator_takes_the_capillary_out(self):
        self.new('t_a', WATCH, 'analysis_pad:P1', {'acetanilide': 0.2e-3})
        self.new('t_b', WATCH, 'analysis_pad:P2', {'acetanilide': 0.2e-3})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 't_a')
        r = self.cl('robot', 'place', '%s:sample' % MP)
        self.assertIn('channel 3', r.out)                                  # channels 1-2 hold the lab's benzoic acid capillaries
        self.cl('call', MP, 'method.configure', '--method_id', 'acn', '--start_k', '383.15', '--end_k', '403.15', '--ramp_k_s', '0.016667',
                '--criterion', 'transmission')
        self.cl('call', MP, 'method.select', '--method_id', 'acn')
        self.cl('run', MP, 'measure', '--wait', '--max', '2h')
        c = self.check()
        first = C.mp_results(c, 't_a')
        self.assertEqual(len(first), 1)
        self.assertTrue(110.0 <= first[0][1] <= 118.0, first)
        refs0 = [(C.mp_preloaded_result(c, ch) or {}).get('onset_k') for ch in (0, 1)]
        self.cl('robot', 'pick', 't_a')
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('run', MP, 'set-temp', '40C')                              # furnace below 50 C before the next fill
        self.cl('wait', '30min')
        self.cl('robot', 'pick', 't_b')
        self.cl('robot', 'place', '%s:sample' % MP)                       # the operator takes the used capillaries out first
        c = self.check()
        self.assertIsNone(c.ev(MP).get('channel_2.onset_k'))               # ... so the instrument no longer shows it
        self.assertEqual(C.mp_results(c, 't_a'), first)                    # the record still does
        self.assertEqual(C.mp_results(c, 't_b'), [])                       # filled, not measured
        self.assertEqual([(C.mp_preloaded_result(c, ch) or {}).get('onset_k') for ch in (0, 1)], refs0)


class Provenance(Base):
    IIDS = ('esco_efa5uduvw',)

    def test_chain_of_pours(self):
        self.new('t_out', BOTTLE, 'hood_pad:P1', {'ethyl_acetate': ml('ethyl_acetate', 20)})
        self.new('t_f2', BOTTLE, 'hood_pad:P2')
        self.new('t_f1', BOTTLE, 'hood_pad:P3')
        self.new('t_x', BOTTLE, 'hood_pad:P4', {'water': ml('water', 10)})
        self.cl('robot', 'goto', 'fume_hood')
        t0 = self.lab.backend.now()
        self.cl('robot', 'pick', 't_out')
        self.cl('robot', 'pour', '--to', 't_f2', '--all')
        self.cl('robot', 'place', 'hood_pad:P1')
        self.cl('robot', 'pick', 't_f2')
        self.cl('robot', 'pour', '--to', 't_f1', '--all')                  # before: outlet bottle -> flask 2 -> flask 1
        self.cl('robot', 'place', 'hood_pad:P2')
        t1 = self.lab.backend.now()
        self.cl('robot', 'pick', 't_f1')
        self.cl('robot', 'pour', '--to', 't_x', '--volume', '1mL')
        self.cl('robot', 'place', 'hood_pad:P3')
        self.assertTrue(C.derived_from(self.w, 't_f1', 't_out', after=t0))
        self.assertTrue(C.derived_from(self.w, 't_x', 't_out'))
        self.assertFalse(C.derived_from(self.w, 't_x', 't_out', before=t1))   # matter reached it only later
        self.assertFalse(C.derived_from(self.w, 't_f1', 't_out', after=t1))   # the hops came before the outlet's run
        self.assertFalse(C.derived_from(self.w, 't_out', 't_f1'))             # not backwards


class HCubeTopUp(Base):
    IIDS = (H,)

    def feed(self, conc, ml_):
        v = ml_ * 1e-6
        ca = conc * 1000.0 * v * S.molar_mass('cinnamyl_alcohol')
        return {'cinnamyl_alcohol': ca, 'methanol': (v - ca / S.density('cinnamyl_alcohol')) * S.density('methanol')}

    def total_kg(self, ids):
        b = self.w.bridges[H]
        out = sum(self.w.containers[i].contents_kg(gas=True) + sum(self.w.containers[i].vented_kg.values()) for i in ids)
        bal = b.balance()
        return out + bal['hold_kg'] + bal['cells_kg'] + bal['vented_kg'] + bal['spilled_kg']

    def test_top_up_during_a_run_feeds_the_pump(self):
        b = self.w.bridges[H]
        self.new('t_feed', BOTTLE, 'hood_pad:P1', self.feed(0.3, 1.5))
        self.new('t_meoh', BOTTLE, 'hood_pad:P2', {'methanol': ml('methanol', 50)})
        self.new('t_waste', WASTE, 'hood_pad:P4')
        self.cl('robot', 'goto', 'fume_hood')
        for cid, slot in (('t_feed', 'sample_inlet'), ('t_waste', 'waste_out')):
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', '%s:%s' % (H, slot))
        ids = ['t_feed', 't_meoh', 't_waste', HB.RESERVOIR_ID]
        m0 = self.total_kg(ids)
        self.cl('run', H, 'method', 'flow=1mL/min', 'h2=42mL/min', 'temp=40C', 'pressure=40bar', 'time=60min')
        self.cl('call', H, 'inlet.set', '--route', 'sample')
        self.cl('call', H, 'outlet.set', '--route', 'waste')
        self.cl('run', H, 'start')
        self.cl('wait', '30s')                                             # ~0.5 mL of the 1.5 mL drawn
        self.cl('robot', 'pipette', '--from', 't_meoh', '--to', 't_feed', '--volume', '2mL')    # the rinse
        self.assertEqual(b.host.phase, 'running')
        self.assertGreater(b.host.feed, 2.5e-6)                            # the runtime's line holds the bottle's ~3 mL
        self.cl('wait', '90s')                                             # past the old 1.5 mL (dry 39 s after the rinse)
        self.assertEqual(b.host.phase, 'running', b.host.fault)
        self.assertEqual(b.host.fault, '')
        self.cl('run', H, 'stop')
        self.assertLess(abs(self.total_kg(ids) - m0) / m0, 1e-6)          # nothing from nowhere
        self.assertAlmostEqual(b.debt_mol, 0.0, places=12)                 # the runtime draws the diluted feed: no phantom substrate
        self.assertAlmostEqual(b.reconcile_kg, 0.0, places=9)
        self.assertLess(self.w.containers['t_feed'].liquid_volume_phase_m3(), 1.6e-6)   # the pump drew the added liquid


if __name__ == '__main__':
    unittest.main()
