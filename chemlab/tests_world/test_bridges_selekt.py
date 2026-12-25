"""The Biotage Selekt bridge (chemlab/world/bridges_selekt.py): retention fitted to the Rf data, the UV representation that
keeps the detector on the ledger, one full run with mass balance, and the refusals (load after the run took its sample, tubes
while collecting, a column under pressure, the default lab's demonstration channel).

    cd chemlab/tests_world && python -m unittest test_bridges_selekt      (about 20 s)
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.labtasks import l4_flash as F                 # noqa: E402
from chemlab.world import bridges_selekt as SB              # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world.world import WorldError                 # noqa: E402

FAMILY = 'hexane/ethyl_acetate'


class Data(unittest.TestCase):
    def test_rf_points_and_fit(self):
        for sid in ('biphenyl', 'benzoic_acid', 'acetanilide'):
            pts = SB.rf_points(sid, FAMILY)
            self.assertGreaterEqual(len(pts), 6, sid)
            # an isocratic fit reproduces k = 1/Rf - 1 at a measured ratio inside the window
            phi, rf = next((p, r) for p, r, _ in pts if 0.2 <= p <= 0.3)
            k0, s, rms = SB.fit_lss(pts, phi, phi)
            k = k0 * math.exp(-s * phi)
            want = 1.0 / min(max(rf, SB.RF_CLIP[0]), SB.RF_CLIP[1]) - 1.0
            self.assertAlmostEqual(math.log(k), math.log(want), delta=0.05, msg=sid)
        # polarity order on silica in 3:1 hexane / ethyl acetate: biphenyl > benzoic acid > acetanilide (Rf)
        rf = {sid: dict((round(p, 3), r) for p, r, _ in SB.rf_points(sid, FAMILY))[0.25] for sid in ('biphenyl', 'benzoic_acid', 'acetanilide')}
        self.assertGreater(rf['biphenyl'], rf['benzoic_acid'])
        self.assertGreater(rf['benzoic_acid'], rf['acetanilide'])

    def test_proxies_reproduce_the_absorbance(self):
        for sid in ('benzoic_acid', 'acetanilide', 'biphenyl'):
            for wl in ([254e-9, 230e-9], [254e-9, 280e-9], [220e-9, 254e-9]):
                target = [1e-3 * SB.epsilon(sid, w) for w in wl]
                prox, err = SB.plan_proxies(target, wl, set(), own=SB.RUNTIME_IDS.get(sid))
                got = [sum(a * SB._lib_eps(rid, w) for rid, a in prox.items()) for w in wl]
                for g, t in zip(got, target):
                    self.assertLess(abs(g - t), 1e-3 * max(t, 1e-9) + 1e-12, (sid, wl, prox))
        # a species in the runtime library is represented by itself
        prox, _ = SB.plan_proxies([SB.epsilon('biphenyl', 254e-9), SB.epsilon('biphenyl', 230e-9)], [254e-9, 230e-9], set(), own='pcad_043')
        self.assertEqual(list(prox), ['pcad_043'])


class Run(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_selekt_'), F.lab_config(['biotage_selekt', 'esco_efa5uduvw']), sandbox=False)
        cls.w = cls.lab.backend.world
        cls.b = cls.w.bridges['biotage_selekt']
        SB.make_cartridge(cls.w, 'col_t', 'FSRD-0445-0010', {'place': 'hood_pad', 'position': 'P1'})
        c = cls.w.new_container('crude_t', 'labware.agilent_hs_vial_20ml', {'place': 'hood_pad', 'position': 'P2'}, label='test crude',
                                masses={'biphenyl': 50e-6, 'benzoic_acid': 40e-6, 'ethyl_acetate': 0.9e-3}, cap='on')
        c.info['dissolved'] = {'biphenyl', 'benzoic_acid'}

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def test_full_run(self):
        for a in ('robot goto fume_hood', 'robot pick col_t', 'robot place biotage_selekt:column_1', 'robot uncap col_t', 'robot uncap crude_t',
                  'robot pick crude_t', 'robot pour --to col_t --all', 'robot place hood_pad:P2', 'robot recap col_t'):
            self.cl(*a.split())
        rt = self.b._rt()
        self.assertIsNotNone(rt.columns[0])
        self.assertAlmostEqual(rt.columns[0]['void_volume_m3'], 15e-6)            # Sfär 10 g: CV 15 mL (Biotage PPS385 p.7)
        self.cl('run', 'biotage_selekt', 'method', 'flow=12mL/min', 'gradient=0:0%,75s:0%,13.75min:50%,17.5min:50%', 'wl=254nm,230nm',
                'threshold_absorbance=0.05', 'fraction_volume_m3=9e-6', 'timeout_s=4000')
        rec = self.b.reg[0]
        self.assertIsNotNone(rec)
        self.assertEqual(rec['status'], 'succeeded')
        self.assertEqual(set(rec['loaded_kg']), {'biphenyl', 'benzoic_acid', 'ethyl_acetate'})
        # the load is the run's: more sample is refused
        with self.assertRaises(WorldError) as e:
            self.b.check_fill(self.w.containers['col_t'], 'column_1')
        self.assertEqual(e.exception.code, 'ALREADY_LOADED')
        self.cl('run', 'biotage_selekt', 'run')
        self.cl('wait', '5min')
        # mid-run: the detector shows what the ledger's species would give (the runtime's raw absorbance of its flow cell now)
        rt = self.b._rt()
        wl = rec['wavelengths_m']
        want = np.zeros(2)
        for g in rec['groups']:
            reg = sum(g['proxies'].values())
            share = sum(float(rt.detmol[i]) for i in g['index']) / reg
            for sid, n in g['members'].items():
                want += np.array([SB.epsilon(sid, x) for x in wl]) * n * share
        want = want / rt.plant['detector_volume_m3'] * rt.plant['optical_path_m']
        got = rt.epsilon @ rt.detmol / rt.plant['detector_volume_m3'] * rt.plant['optical_path_m'] * rt.plant['uv_response_scale']
        for g_, w_ in zip(got, want):
            self.assertLess(abs(g_ - w_), 1e-6 + 1e-6 * abs(w_), (got, want))
        # tubes cannot be taken while it collects
        tubes = [k for k in self.b.tubes]
        self.assertTrue(tubes)
        self.assertNotEqual(self.cl('robot', 'pick', tubes[0], ok=False).exit_code, 0)
        self.cl('wait', '20min')
        self.assertNotEqual(self.b._rt().phase, 'running')
        tr = self.b.truth()
        bal = tr['loads'][0]['balance_kg']
        for sid, x in bal.items():
            self.assertLess(abs(x['closure']), 1e-9 * max(x['loaded'], 1e-9), (sid, x))
        # the tubes hold what the evaluator record says went to the tubes
        for sid in ('biphenyl', 'benzoic_acid'):
            # (what an open tube lost by evaporation since counts too: dissolved biphenyl has a vapour pressure)
            in_tubes = sum(self.w.containers[k].masses.get(sid, 0.0) + self.w.containers[k].vented_kg.get(sid, 0.0) for k in self.b.tubes)
            self.assertAlmostEqual(in_tubes, bal[sid]['to_tubes_kg'], delta=1e-12)
            self.assertGreater(in_tubes, 0.95 * bal[sid]['loaded'])
        # biphenyl (Rf 0.56 in hexane) comes off before benzoic acid (Rf 0.06 at 2 % ethyl acetate)
        first = {sid: min(self.b.tubes[k] for k in self.b.tubes if self.w.containers[k].masses.get(sid, 0.0) > 1e-7)
                 for sid in ('biphenyl', 'benzoic_acid')}
        self.assertLess(first['biphenyl'], first['benzoic_acid'])
        # every tube's eluent is hexane / ethyl acetate from the plant, at most 9 mL (the method's fraction volume), plus in the
        # first tubes the crude's own solvent pushed off the column (0.9 g ethyl acetate = 1.0 mL).  The open
        # tubes no longer lose ~0.5 mL of hexane by evaporation in 20 min (the headspace model), which used to hide that.
        crude_ml = 0.9e-3 / S.density('ethyl_acetate')
        for k in self.b.tubes:
            c = self.w.containers[k]
            eluent = sum(m / S.density(sid) for sid, m in c.masses.items() if sid in ('hexane', 'ethyl_acetate'))
            self.assertLessEqual(eluent, 9.05e-6 + crude_ml)
        # the column is still wet with eluent and holds its silica
        col = self.w.containers['col_t']
        self.assertAlmostEqual(col.masses['silica'], 10e-3)
        self.assertGreater(col.masses.get('hexane', 0.0) + col.masses.get('ethyl_acetate', 0.0), 5e-3)

    def test_demo_channel_of_the_default_lab(self):
        cfg = single(['biotage_selekt'], load_config())
        cfg['inventory'] = 'inventory_default.json'
        cfg['world'] = {}
        lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_selekt_demo_'), cfg, sandbox=False)
        w = lab.backend.world
        b = w.bridges['biotage_selekt']
        self.assertEqual(b.demo, [True, False])
        c = SB.make_cartridge(w, 'col_d', 'FSRD-0445-0010', {'place': 'hood_pad', 'position': 'P1'})
        with self.assertRaises(WorldError) as e:
            b.check_place(c, 'column_1')
        self.assertEqual(e.exception.code, 'CHANNEL_TAKEN')
        b.check_place(c, 'column_2')                              # the other channel is free
        # the demonstration sample stays the runtime's own: the class verbs work as before
        r = lab.chemlab('run', 'biotage_selekt', 'method', 'flow=20mL/min')
        self.assertEqual(r.exit_code, 0, (r.out, r.err))
        self.assertEqual(b.loads, [])


if __name__ == '__main__':
    unittest.main()
