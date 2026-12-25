"""Distillation in the material world: world/vle.py (activity models, bubble points, the batch column and the
wiped film) and world/bridges_distill.py (PILODIST 104, UIC KDL 1 BASIC through their runtimes' world coupling, 1.0.2).

    cd chemlab/tests_world && python -m unittest test_bridge_distill        (about 1-2 min)
"""
import math
import os
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single                  # noqa: E402
from chemlab.labbackend import load_config                    # noqa: E402
from chemlab.world import bridges_distill as BD               # noqa: E402
from chemlab.world import substances as S                     # noqa: E402
from chemlab.world import vle as V                            # noqa: E402
from chemlab.world.world import WorldError                    # noqa: E402

PILO, KDL = BD.PILODIST, BD.KDL


def make_lab(ids):
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_distill_'), cfg, sandbox=False)


def close(lab):
    try:
        lab.stop()                         # the server was never started (in-process lab): nothing to stop
    except Exception:                      # noqa: BLE001
        pass


def inv(lab, iid, cap, args):
    r = lab.backend.evaluator_invoke(iid, cap, args, 'test-%s-%.6f' % (cap, time.time()))
    assert r.get('status') in ('succeeded', 'accepted'), (cap, r.get('error'))
    return r


def world_total(w, sid):
    return sum(c.mass(sid) + c.vented_kg.get(sid, 0.0) for c in w.containers.values())


class Thermodynamics(unittest.TestCase):
    def test_parameter_file_sources(self):
        p = V.params()
        for key in ('unifac', 'nrtl', 'azeotropes'):
            self.assertTrue(p[key].get('source') and p[key].get('url') and p[key].get('sha256'), key)
        self.assertGreater(len(p['unifac']['interactions_K']), 600)
        self.assertIn('ethanol', p['unifac']['groups'])

    def test_vapour_pressure_is_the_worlds(self):
        for sid in ('ethanol', 'water', 'toluene', 'methyl_salicylate', 'heptadecane'):
            ps = V.Psat([sid])
            for T in (300.0, 351.0, 420.0):
                want = S.vapor_pressure(sid, T)
                self.assertAlmostEqual(ps.p(np.array([T]))[0, 0] / want, 1.0, delta=2e-3, msg=(sid, T))

    def test_cited_azeotropes(self):
        """NRTL (DECHEMA via ChemSep) reproduces the azeotropes of Lange's / CRC tables: ethanol-water within 1 wt% and 0.3 K, the
        other ethanol azeotropes within 3 wt% and 1 K."""
        for rec in V.cited_azeotropes():
            a, b = rec['components']
            if 'ethanol' not in (a, b) or rec['source_in_table'].startswith("Lange's 10th ed. only") or 'methyl_acetate' in (a, b):
                continue
            act, _ = V.thermo([a, b])
            self.assertEqual(act.kind, 'nrtl', (a, b))
            az = V.azeotrope(a, b)
            self.assertIsNotNone(az, (a, b))
            x, T = az
            wt2 = 100 * (1 - V.mass_fraction([a, b], [x, 1 - x], a))
            tol_w, tol_T = (1.0, 0.3) if {a, b} == {'ethanol', 'water'} else (3.0, 1.0)
            self.assertAlmostEqual(wt2, rec['wt_pct_second'], delta=tol_w, msg=(a, b, wt2))
            self.assertAlmostEqual(T - 273.15, rec['T_C'], delta=tol_T, msg=(a, b, T))

    def test_no_azeotrope_and_models(self):
        self.assertIsNone(V.azeotrope('methanol', 'water'))
        self.assertEqual(V.thermo(['cyclohexane', 'toluene'])[0].kind, 'unifac')
        self.assertEqual(V.thermo(['ethanol', 'water', 'sodium_chloride'])[0].kind, 'nrtl')
        T, y = V.bubble_point(['ethanol', 'water'], [0.1, 0.9], S.P_ATM_PA)
        self.assertAlmostEqual(T - 273.15, 86.4, delta=0.6)          # classic data (x 0.0966: 86.4 C, y 0.4375)
        self.assertAlmostEqual(y['ethanol'], 0.44, delta=0.02)


class Column(unittest.TestCase):
    def test_conservation_and_enrichment(self):
        col = V.BatchColumn(10, 0.01, 0.02, 295.15)
        sids = ['cyclohexane', 'toluene']
        pot = np.array([4.0, 4.0])
        col.ensure(sids)
        rec = np.zeros(2)
        start = pot.copy()
        for k in range(1800):
            x = pot / pot.sum()
            T, K, _ = V.bubble(sids, x[None], 1e5)
            y = K[0] * x
            y /= y.sum()
            to_pot, to_rec, from_pot = col.step(1.0, x, y, 0.004, 0.8, k > 600, 1e5)
            pot = pot - from_pot + to_pot
            rec += to_rec
        tot = pot + rec + np.array([col.m[:, i].sum() + col.mc[i] for i in range(2)])
        np.testing.assert_allclose(tot, start, rtol=1e-9)
        self.assertGreater(rec[0] / rec.sum(), 0.99)                   # 10 stages, R = 4: almost pure cyclohexane
        self.assertLess(col.T[-1], col.T[0])


class Pilodist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab([PILO])
        cls.w = cls.lab.backend.world
        cls.b = cls.w.bridges[PILO]

    @classmethod
    def tearDownClass(cls):
        close(cls.lab)

    def test_1_attached_and_fixed_parts(self):
        st = self.b.status()
        self.assertEqual(st['column']['effective_stages'], BD.DEFAULT_COLUMN['effective_stages'])
        self.assertFalse(self.lab.backend.evaluator_read(PILO, ['sample.configured'])['observations']['sample.configured']['value'])
        boiler = self.w.containers[BD.BOILER_ID]
        self.assertFalse(boiler.info['graspable'])
        with self.assertRaises(WorldError):
            self.b.check_place(boiler, 'boiler')
        self.assertIn('vented', self.b.look_extra()[0])
        self.assertAlmostEqual(BD.flood_load_ml_h('wire_gauze', S.P_ATM_PA), 3000.0)
        self.assertAlmostEqual(BD.flood_load_ml_h('wire_gauze', S.P_ATM_PA / 4), 1500.0)

    def test_2_distillation(self):
        lab, w, b = self.lab, self.w, self.b
        inv(lab, PILO, 'method.configure', dict(bath_target_k=393.15, pressure_pa=1e5, reflux_ratio=4.0, total_reflux=False,
                                                 cut_volume_m3=9e-4, duration_s=7200.0, timeout_s=7200.0, min_boiler_volume_m3=5e-5))
        boiler = w.containers[BD.BOILER_ID]
        boiler.put({'cyclohexane': 0.12, 'toluene': 0.14})
        b.on_fill(boiler, 'boiler')
        start = {s: world_total(w, s) for s in ('cyclohexane', 'toluene')}
        inv(lab, PILO, 'power.set', {'enabled': True})
        inv(lab, PILO, 'acquisition.start', {})
        with self.assertRaises(WorldError):                            # a running still is not charged
            b.check_fill(boiler, 'boiler')
        lab.backend.advance(3600.0)
        rec = w.containers[BD.RECEIVER_IDS[0]]
        self.assertGreater(rec.mass('cyclohexane'), 0.01)
        self.assertGreater(rec.mass('cyclohexane') / sum(rec.masses.values()), 0.99)
        ev = lab.backend.evaluator_read(PILO)['observations']
        self.assertAlmostEqual(ev['thermal.top_temperature_k']['value'], b.col.T_head, delta=0.01)
        self.assertAlmostEqual(ev['thermal.boiler_temperature_k']['value'], boiler.temperature_K, delta=0.01)
        tb = S.boiling_point_at('cyclohexane', 1e5)
        self.assertAlmostEqual(b.col.T_head, tb, delta=1.0)
        with self.assertRaises(WorldError):                            # the collector delivers into receiver 0
            b.check_reach(rec, 'receiver_0', 'pipette')
        for s, m in start.items():
            self.assertAlmostEqual(world_total(w, s), m, delta=1e-9)
        inv(lab, PILO, 'acquisition.stop', {})
        lab.backend.advance(30.0)
        with self.assertRaises(WorldError) as e:                       # vented, stopped: still screwed into the distributor
            b.check_reach(rec, 'receiver_0', 'pipette')
        self.assertIn('screwed into its cap', str(e.exception))
        self.assertFalse(any(e.get('rule') == 'column_flooded' for e in w.events))


class Azeotrope(unittest.TestCase):
    def test_distillate_never_beyond_the_azeotrope(self):
        lab = make_lab([PILO])
        try:
            w, b = lab.backend.world, lab.backend.world.bridges[PILO]
            inv(lab, PILO, 'method.configure', dict(bath_target_k=423.15, pressure_pa=1e5, reflux_ratio=20.0, total_reflux=False,
                                                     cut_volume_m3=9e-4, duration_s=7200.0, timeout_s=7200.0, min_boiler_volume_m3=5e-5))
            boiler = w.containers[BD.BOILER_ID]
            boiler.put({'ethanol': 0.3, 'water': 0.9})
            b.on_fill(boiler, 'boiler')
            inv(lab, PILO, 'power.set', {'enabled': True})
            inv(lab, PILO, 'acquisition.start', {})
            lab.backend.advance(5400.0)
            rec = w.containers[BD.RECEIVER_IDS[0]]
            e, wa = rec.mass('ethanol'), rec.mass('water')
            self.assertGreater(e + wa, 0.005)
            x_az, _ = V.azeotrope('ethanol', 'water', 1e5)
            w_az = 100 * V.mass_fraction(['ethanol', 'water'], [x_az, 1 - x_az], 'ethanol')
            self.assertLessEqual(100 * e / (e + wa), w_az + 0.05)
            self.assertGreater(100 * e / (e + wa), 92.0)
        finally:
            close(lab)


class KDL1(unittest.TestCase):
    def run_kdl(self, Tw_C, P_pa, Tc_C, feed):
        lab = make_lab([KDL])
        try:
            w, b = lab.backend.world, lab.backend.world.bridges[KDL]
            inv(lab, KDL, 'method.configure', dict(wall_temperature_k=Tw_C + 273.15, condenser_temperature_k=Tc_C + 273.15, pressure_pa=P_pa,
                                                    feed_rate_kg_s=3e-3 / 60, wiper_speed_rad_s=31.4, duration_s=900.0, timeout_s=1200.0))
            f = w.containers[BD.FEED_ID]
            f.put(feed)
            b.on_fill(f, 'feed')
            start = {s: world_total(w, s) for s in feed}
            inv(lab, KDL, 'power.set', {'enabled': True})
            with self.assertRaises(WorldError):                          # nothing is poured into a distillate flask
                b.check_fill(w.containers[BD.DIST_IDS[0]], 'distillate_0')
            inv(lab, KDL, 'acquisition.start', {})
            lab.backend.advance(1000.0)
            for s, m in start.items():
                self.assertAlmostEqual(world_total(w, s), m, delta=1e-9, msg=s)
            return {k: dict(w.containers[c].masses) for k, c in (('dist', BD.DIST_IDS[0]), ('res', BD.RES_IDS[0]), ('trap', BD.TRAP_ID))}
        finally:
            close(lab)

    def test_distils_the_product_from_its_acid(self):
        feed = {'methyl_salicylate': 0.030, 'salicylic_acid': 0.003, 'methanol': 0.004}
        cold = self.run_kdl(55.0, 5.0, -15.0, feed)
        d = cold['dist']
        self.assertGreater(d.get('methyl_salicylate', 0.0), 0.7 * 0.030)
        self.assertLess(d.get('salicylic_acid', 0.0), 0.01 * sum(d.values()))
        self.assertGreater(cold['trap'].get('methanol', 0.0), 0.003)            # methanol does not condense: cold trap
        warm = self.run_kdl(55.0, 5.0, 15.0, feed)                               # a warm condenser loses product to the trap
        self.assertLess(warm['dist'].get('methyl_salicylate', 0.0), cold['dist'].get('methyl_salicylate', 0.0) - 0.003)


if __name__ == '__main__':
    unittest.main()
