"""Powders: world/powder.py (particle-size book, surface, packing, breakage, sieving, Gy, specimens,
dispersions) and world/bridges_powder.py (RETSCH PM 100 / AS 200 / PT 100, Specac Atlas press, Malvern Panalytical LeNeo).

    cd chemlab/tests_world && python -m unittest test_powder      (about 1-2 min)
"""
import math
import os
import statistics
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import particles as P                   # noqa: E402
from chemlab.world import powder as W                      # noqa: E402
from chemlab.world import bridges_powder as B              # noqa: E402

IDS = ['retsch_pm100', 'retsch_as200', 'retsch_pt100', 'malvern_leneo', 'specac_atlasmanual', 'mt_xpr204e', 'jasco_ftir4700']


def make_lab(ids=IDS):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 3}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_powder_'), cfg, sandbox=False)


class PowderModel(unittest.TestCase):
    """Pure functions of powder.py (no lab)."""

    def test_grid_and_lognormal_quantiles(self):
        self.assertEqual(W.NB, 88)
        self.assertIn(1e-6, [round(e, 12) for e in W.EDGES_M])
        p = W.lognormal(20e-6, 2.0)
        self.assertAlmostEqual(sum(p['f']), 1.0, places=12)
        self.assertLess(abs(W.d50(p) - 20e-6) / 20e-6, 0.01)
        z = 1.2815516
        self.assertLess(abs(W.d10(p) - 20e-6 * math.exp(-z * math.log(2.0))) / W.d10(p), 0.02)
        self.assertLess(abs(W.d90(p) - 20e-6 * math.exp(z * math.log(2.0))) / W.d90(p), 0.02)

    def test_msmpr_and_rrsb(self):
        self.assertLess(abs(W.d50(W.msmpr(50e-6)) - 50e-6) / 50e-6, 0.01)
        q = W.rrsb(1e-3, 1.2)
        self.assertLess(abs(W.cdf(q, 1e-3) - (1 - math.exp(-1))), 0.01)          # Q3(x63) = 63.2 %

    def test_surface_of_spheres(self):
        p = W.monodisperse(10e-6, psi=1.0)
        s = W.specific_surface(p, 2000.0)
        self.assertLess(abs(s - 6.0 / (2000.0 * 10e-6)) / s, 0.05)             # 6 / (rho d) within the bin spread (+-9 % in d)
        self.assertGreater(W.specific_surface(W.monodisperse(10e-6, psi=0.65), 2000.0), s)
        f = dict(W.monodisperse(10e-6), form='fibre')
        self.assertLess(W.specific_surface(f, 2000.0), s)                       # 4/(rho d) < 6/(rho d)

    def test_cut_classify_conserve(self):
        p = W.lognormal(80e-6, 2.0)
        share, lo, hi = W.cut(p, 63e-6)
        self.assertAlmostEqual(share, W.cdf(p, 63e-6), places=9)
        self.assertLessEqual(W.d90(lo), 63e-6 * 1.0001)
        self.assertGreaterEqual(W.d10(hi), 63e-6 * 0.9999)
        cs, pc, pf = W.classify(p, lambda d: 1.0 if d > 63e-6 else 0.0)
        self.assertAlmostEqual(cs + share, 1.0, delta=0.06)

    def test_breakage_conserves_and_grinds(self):
        p = W.rrsb(1e-3, 1.2)
        q = W.apply_breakage(p, lambda d: 0.05 * (d / 1e-3), 120.0)
        self.assertAlmostEqual(sum(q['f']), 1.0, places=9)
        self.assertLess(W.d50(q), 0.5 * W.d50(p))
        # the PM 100 calibration reproduces Bond's law at the reference point (P80 = 100 um after Bond's energy)
        tau, f80 = B._tau_ref()
        feed = W.rrsb(B.REF_FEED[1], B.REF_FEED[2])
        r = W.apply_breakage(feed, lambda d: B._shape(d, B.REF_BALL, B.X_LIM_DRY), tau, B.BREAK_PHI, B.BREAK_GAMMA, B.BREAK_BETA)
        self.assertLess(abs(W.quantile(r, 0.8) - 100e-6) / 100e-6, 0.01)
        self.assertGreater(B.selection_rate_per_w('potassium_bromide'), B.selection_rate_per_w('silica'))   # softer breaks faster
        self.assertIsNone(B.selection_rate_per_w('palladium'))                  # ductile metal

    def test_packing_and_gy(self):
        coarse = W.packing(W.lognormal(300e-6, 1.3), 'sodium_chloride')
        fine = W.packing(W.lognormal(3e-6, 1.5), 'sodium_chloride')
        self.assertAlmostEqual(coarse['bulk_porosity'], W.COARSE_LOOSE_POROSITY, places=6)
        self.assertGreater(fine['bulk_porosity'], coarse['bulk_porosity'])
        self.assertGreater(fine['hausner'], coarse['hausner'])
        # Gy: halving the grain size cuts the relative sd by 2^1.5; a bigger sample by sqrt
        a = W.fundamental_error(1e-3, 0.05, 0.02, 2700, 2650, 1e-3)
        self.assertAlmostEqual(W.fundamental_error(1e-3, 0.05, 0.02, 2700, 2650, 0.5e-3), a / 2 ** 1.5, delta=a * 0.01)
        self.assertLess(W.fundamental_error(4e-3, 1e9, 0.02, 2700, 2650, 1e-3), W.fundamental_error(1e-3, 1e9, 0.02, 2700, 2650, 1e-3))
        self.assertEqual(W.fundamental_error(1e-3, 0.05, 1.0, 2700, 2650, 1e-3), 0.0)

    def test_palladium_default_matches_particles(self):
        p = W.default_psd('palladium')
        self.assertLess(abs(W.sauter(p) - P.PD_BLACK_FSSS_M) / P.PD_BLACK_FSSS_M, 0.05)

    def test_heckel(self):
        D = W.heckel_density(7 * 9806.65 / (math.pi * 0.0065 ** 2), 1 - 0.363, W.P_Y_HALIDE_PA)
        self.assertAlmostEqual(D, 0.99, delta=0.002)                              # calibration point (manual's typical 7 t)
        self.assertLess(W.heckel_density(1e8, 0.637, W.P_Y_HALIDE_PA), 0.95)


class PowderWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab()
        cls.w = cls.lab.backend.world
        cls.n = 0
        cls.cl('robot', 'goto', 'prep')

    @classmethod
    def cl(cls, *a, ok=True):
        r = cls.lab.chemlab(*a)
        if ok and r.exit_code != 0:
            raise AssertionError((a, r.out, r.err))
        return r

    def new(self, typ, masses, pos='P1', cap='off'):
        PowderWorld.n += 1
        cid = 't%d' % PowderWorld.n
        for c in list(self.w.containers.values()):                      # clear the pad position
            if c.location == {'place': 'prep_pad', 'position': pos}:
                c.location = {'place': 'glassware_cabinet', 'position': 'G%02d' % (40 + PowderWorld.n % 50)}
        c = self.w.new_container(cid, typ, {'place': 'prep_pad', 'position': pos}, masses=masses)
        if c.closure:
            c.cap = cap
        return c

    def test_1_book_follows_transfers_and_dissolution(self):
        a = self.new('labware.nalgene_wm_hdpe_250ml', {'potassium_bromide': 0.01}, 'P1')
        b = self.new('labutopia.beaker_100ml', {}, 'P2')
        W.set_psd(a, 'potassium_bromide', W.lognormal(5e-6, 1.8, origin='milled'), note='test')
        self.cl('robot', 'scrape', '--from', a.id, '--to', b.id, '--mass', '3g')
        self.assertLess(abs(W.d50(W.get(b, 'potassium_bromide')) - 5e-6) / 5e-6, 0.02)
        b.add('water', 0.05)                                            # KBr dissolves: the PSD goes with the solid
        W.sync(b)
        self.assertNotIn('potassium_bromide', b.info.get('powder') or {})
        # mass that comes in by another path gets the default, mixed by mass
        W.set_psd(a, 'potassium_bromide', W.lognormal(5e-6, 1.8, origin='milled'))
        a.add('potassium_bromide', a.masses['potassium_bromide'])
        mix = W.get(a, 'potassium_bromide')
        self.assertAlmostEqual(W.cdf(mix, 20e-6), 0.5 * (1.0 + W.cdf(W.default_psd('potassium_bromide'), 20e-6)), delta=0.02)

    def test_2_mill(self):
        jar = self.w.containers['jar_zro2_50ml_1']
        lot = self.new('labware.nalgene_wm_hdpe_250ml', {'calcium_carbonate': 0.015}, 'P1')
        W.set_psd(lot, 'calcium_carbonate', W.rrsb(1.2e-3, 1.5, origin='crushed'))
        self.cl('robot', 'uncap', jar.id)
        self.cl('robot', 'scrape', '--from', lot.id, '--to', jar.id)
        m0 = jar.masses['calcium_carbonate']
        d0 = W.d50(W.get(jar, 'calcium_carbonate'))
        self.cl('robot', 'recap', jar.id)
        self.cl('robot', 'pick', jar.id)
        r = self.cl('robot', 'place', 'retsch_pm100:jar', ok=False)
        self.assertIn('LID_CLOSED', r.err)
        self.cl('call', 'retsch_pm100', 'lid.set', '--angle_rad', '1.0')          # part-way: the jar goes in only with the lid fully open
        self.cl('wait', '30s')
        r = self.cl('robot', 'place', 'retsch_pm100:jar', ok=False)
        self.assertIn('LID_CLOSED', r.err)
        self.cl('call', 'retsch_pm100', 'lid.set', '--angle_rad', '1.55')
        self.cl('wait', '30s')
        self.cl('robot', 'place', 'retsch_pm100:jar')
        self.cl('call', 'retsch_pm100', 'lid.set', '--angle_rad', '0')
        self.cl('wait', '30s')
        self.cl('run', 'retsch_pm100', 'method', 'speed=400rpm', 'time=2min')
        self.cl('run', 'retsch_pm100', 'start')
        self.cl('run', 'retsch_pm100', 'wait')
        self.assertAlmostEqual(jar.masses['calcium_carbonate'], m0, places=12)          # mass conserved
        d1 = W.d50(W.get(jar, 'calcium_carbonate'))
        self.assertLess(d1, 0.2 * d0)
        notes = [n for n in self.w.bridges['retsch_pm100'].notes if 'run_end' in n]
        self.assertTrue(notes and notes[-1]['ground_s'] > 100)
        self.cl('call', 'retsch_pm100', 'lid.set', '--angle_rad', '1.55')
        self.cl('wait', '30s')
        self.cl('robot', 'pick', jar.id)
        self.cl('robot', 'place', 'prep_pad:P3')
        # an over-filled jar is refused (manual p.38)
        self.cl('robot', 'uncap', jar.id)
        big = self.new('labware.nalgene_wm_hdpe_250ml', {'calcium_carbonate': 0.06}, 'P4')
        self.cl('robot', 'scrape', '--from', big.id, '--to', jar.id)
        self.cl('robot', 'recap', jar.id)
        self.cl('robot', 'pick', jar.id)
        r = self.cl('robot', 'place', 'retsch_pm100:jar', ok=False)
        self.assertIn('JAR_OVERFILLED', r.err)
        self.cl('robot', 'place', 'prep_pad:P3')

    def test_3_sieve_stack(self):
        self.cl('robot', 'pick', 'sieve_125um')
        r = self.cl('robot', 'place', 'retsch_as200:sieve_7', ok=False)
        self.assertIn('COVER_CLOSED', r.err)
        self.cl('robot', 'place', 'sieve_rack:R6')
        self.cl('robot', 'unclamp', 'retsch_as200')
        self.cl('call', 'retsch_as200', 'cover.set', '--lift_m', '0.14')         # part-way: the stack is changed with the lid lifted off (0.5 m)
        self.cl('wait', '20s')
        self.cl('robot', 'pick', 'sieve_125um')
        r = self.cl('robot', 'place', 'retsch_as200:sieve_7', ok=False)
        self.assertIn('COVER_CLOSED', r.err)
        self.cl('robot', 'place', 'sieve_rack:R6')
        self.cl('call', 'retsch_as200', 'cover.set', '--lift_m', '0.5')
        self.cl('wait', '20s')
        self.cl('robot', 'pick', 'sieve_125um')
        r = self.cl('robot', 'place', 'retsch_as200:sieve_7', ok=False)
        self.assertIn('NO_PAN', r.err)
        self.cl('robot', 'place', 'sieve_rack:R6')
        for cid, slot in (('sieve_pan', 'pan'), ('sieve_63um', 'sieve_8'), ('sieve_125um', 'sieve_7')):
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', 'retsch_as200:' + slot)
        self.cl('robot', 'pick', 'sieve_250um')
        r = self.cl('robot', 'place', 'retsch_as200:sieve_8', ok=False)           # under 125 / occupied
        self.assertTrue('OCCUPIED' in r.err or 'NOT_ON_TOP' in r.err)
        self.cl('robot', 'place', 'sieve_rack:R5')
        r = self.cl('robot', 'pick', 'sieve_63um', ok=False)                       # not the top one
        self.assertIn('NOT_ON_TOP', r.err)
        lot = self.new('labware.nalgene_wm_hdpe_250ml', {'silica': 0.02}, 'P5')
        W.set_psd(lot, 'silica', W.lognormal(90e-6, 1.8, origin='test'))
        true63, true125 = W.cdf(W.get(lot, 'silica'), 63e-6), W.cdf(W.get(lot, 'silica'), 125e-6)
        self.cl('robot', 'scrape', '--from', lot.id, '--to', 'sieve_125um')
        tot0 = sum(sum(self.w.containers[c].phases()[1].values()) for c in ('sieve_125um', 'sieve_63um', 'sieve_pan'))
        self.cl('call', 'retsch_as200', 'cover.set', '--lift_m', '0')
        self.cl('wait', '20s')
        self.cl('robot', 'clamp', 'retsch_as200')
        self.cl('run', 'retsch_as200', 'method', 'amplitude=1.5mm', 'time=10min')
        self.cl('run', 'retsch_as200', 'start')
        self.cl('run', 'retsch_as200', 'wait')
        m = {c: sum(self.w.containers[c].phases()[1].values()) for c in ('sieve_125um', 'sieve_63um', 'sieve_pan')}
        self.assertAlmostEqual(sum(m.values()), tot0, places=12)                   # mass conserved
        self.assertLess(abs(m['sieve_pan'] / tot0 - true63), 0.06)                 # sieving efficiency: near-mesh grains lag
        self.assertLess(abs((m['sieve_pan'] + m['sieve_63um']) / tot0 - true125), 0.06)
        self.assertLessEqual(W.d90(W.get(self.w.containers['sieve_pan'], 'silica')), 63e-6 * 1.001)

    def test_4_divider(self):
        b = self.w.bridges['retsch_pt100']
        self.assertEqual(b.head_outlet(), 1)
        for k in range(1, 9):
            if k > 1:      # the stopped head is turned by hand, outlet k to the loading position
                self.assertIn('outlet %d stands at the loading position' % k, self.cl('robot', 'turn-head', 'retsch_pt100', '--outlet', str(k)).out)
                self.assertEqual(b.head_outlet(), k)
            self.cl('robot', 'uncap', 'pt_bottle_%d' % k)
            self.cl('robot', 'pick', 'pt_bottle_%d' % k)
            self.cl('robot', 'place', 'retsch_pt100:bottle_%d' % k)
        lot = self.new('labware.nalgene_wm_hdpe_250ml', {'sodium_chloride': 0.0485, 'potassium_chloride': 0.0015}, 'P6')
        W.set_psd(lot, 'sodium_chloride', W.lognormal(400e-6, 1.6))
        W.set_psd(lot, 'potassium_chloride', W.lognormal(500e-6, 1.5))
        self.cl('robot', 'scrape', '--from', lot.id, '--to', 'pt100_hopper')
        self.cl('run', 'retsch_pt100', 'power', 'on')
        self.cl('call', 'retsch_pt100', 'feeder.set_power', '--enabled', 'true')
        self.cl('call', 'retsch_pt100', 'hopper.set_gap', '--gap_m', '0.008')
        self.cl('run', 'retsch_pt100', 'method', 'time=3min', 'intensity=40')
        self.cl('wait', '10s')
        self.cl('run', 'retsch_pt100', 'start')
        self.cl('run', 'retsch_pt100', 'wait')
        ms = [sum(self.w.containers['pt_bottle_%d' % k].phases()[1].values()) for k in range(1, 9)]
        kcl = [self.w.containers['pt_bottle_%d' % k].masses.get('potassium_chloride', 0) / m for k, m in zip(range(1, 9), ms)]
        self.assertLess(statistics.pstdev(ms) / statistics.mean(ms), 0.02)
        self.assertLess(abs(statistics.mean(kcl) - 0.03) / 0.03, 0.1)
        self.assertTrue(any(n.get('divided_to') for n in self.w.bridges['retsch_pt100'].notes))

    def test_5_pellet_and_ir(self):
        kbr = self.new('labware.duran_gl45_100ml_clear', {'potassium_bromide': 0.02}, 'P1')
        smp = self.new('labware.agilent_vial_2ml_screw', {'aspirin': 0.0005}, 'P2')
        self.cl('robot', 'scrape', '--from', kbr.id, '--to', 'agate_mortar', '--mass', '200mg')
        self.cl('robot', 'scrape', '--from', smp.id, '--to', 'agate_mortar', '--mass', '3mg')
        self.cl('robot', 'grind', 'agate_mortar', '--time', '3min')
        self.assertLess(W.d90(W.get(self.w.containers['agate_mortar'], 'aspirin')), 10e-6)
        self.cl('robot', 'scrape', '--from', 'agate_mortar', '--to', 'pellet_die_13mm')
        r = self.cl('robot', 'extract', 'pellet_die_13mm', '--to', 'pellet_holder_1', ok=False)
        self.assertIn('NOT_PRESSED', r.err)
        self.cl('run', 'specac_atlasmanual', 'open', 'guard')
        self.cl('robot', 'pick', 'pellet_die_13mm')
        self.cl('robot', 'place', 'specac_atlasmanual:bolster')
        for a in (('run', 'specac_atlasmanual', 'close', 'guard'), ('run', 'specac_atlasmanual', 'method', 'load=68.6kN', 'hold=15s'),
                  ('run', 'specac_atlasmanual', 'leadscrew', '73mm'), ('run', 'specac_atlasmanual', 'valve', 'close'),
                  ('call', 'specac_atlasmanual', 'vacuum.set', '--enabled', 'true'), ('run', 'specac_atlasmanual', 'start'),
                  ('run', 'specac_atlasmanual', 'pump', '--to', '68.6kN', '--hold'), ('wait', '15s'),
                  ('run', 'specac_atlasmanual', 'valve', 'open'), ('wait', '10s'), ('run', 'specac_atlasmanual', 'open', 'guard')):
            self.cl(*a)
        self.cl('robot', 'pick', 'pellet_die_13mm')
        self.cl('robot', 'place', 'prep_drawer:D4')
        sp = W.specimen(self.w.containers['pellet_die_13mm'])
        self.assertEqual(sp['kind'], 'pellet')
        self.assertGreater(sp['relative_density'], 0.985)
        self.assertTrue(sp['evacuated'])
        self.cl('robot', 'extract', 'pellet_die_13mm', '--to', 'pellet_holder_1')
        h = self.w.containers['pellet_holder_1']
        ir = W.pellet_ir(h)
        self.assertTrue(ir['usable'])
        self.assertEqual(ir['substance_id'], 'aspirin')
        self.assertIsNone(W.specimen(self.w.containers['pellet_die_13mm']))
        if 'pellet' in self.w.bridges['jasco_ftir4700'].slots:
            self.cl('robot', 'pick', 'pellet_holder_1')
            self.cl('robot', 'goto', 'analysis')
            self.cl('run', 'jasco_ftir4700', 'open', 'lid')
            r = self.cl('robot', 'place', 'jasco_ftir4700:pellet')
            self.assertIn('as sample', r.out)
            self.cl('robot', 'pick', 'pellet_holder_1')
            self.cl('robot', 'goto', 'prep')
            self.cl('robot', 'place', 'prep_drawer:D5')

    def test_6_fusion_loi(self):
        flux = self.new('labware.nalgene_wm_hdpe_250ml', {'lithium_tetraborate': 0.05}, 'P4')
        smp = self.new('labware.agilent_hs_vial_20ml', {'calcium_carbonate': 0.002}, 'P5')
        cru = self.w.containers['fusion_crucible_1']
        self.cl('robot', 'scrape', '--from', smp.id, '--to', cru.id, '--mass', '600mg')
        self.cl('robot', 'scrape', '--from', flux.id, '--to', cru.id, '--mass', '6g')
        s0 = cru.masses['calcium_carbonate']
        self.cl('robot', 'pick', cru.id)
        self.cl('robot', 'place', 'malvern_leneo:crucible')
        self.cl('call', 'malvern_leneo', 'door.set_open', '--open', 'false')
        self.cl('wait', '30s')
        self.cl('run', 'malvern_leneo', 'method', 'segments=10min@1065C,9min@1065C')
        self.cl('run', 'malvern_leneo', 'start')
        self.cl('wait', '45min')
        bead = W.specimen(self.w.containers['fusion_mould_1'])
        self.assertEqual(bead['kind'], 'bead')
        self.assertTrue(bead['homogeneous'])
        self.assertAlmostEqual(bead['loi_fraction'], 1 - 56.077 / 100.087, delta=0.003)
        self.assertAlmostEqual(sum(cru.vented_kg.values()) / s0, 1 - 56.077 / 100.087, delta=0.003)
        self.assertFalse([e for e in self.w.events if e.get('kind') == 'safety'])
        self.cl('call', 'malvern_leneo', 'door.set_open', '--open', 'true')
        self.cl('wait', '30s')
        self.cl('robot', 'pick', cru.id)
        self.cl('robot', 'place', 'prep_drawer:D8')
        # a metal sample is refused (it alloys with the platinum crucible)
        cru.masses.clear()
        cru.info.pop('specimen', None)
        cru.add('copper', 0.0005)
        self.cl('robot', 'pick', cru.id)
        r = self.cl('robot', 'place', 'malvern_leneo:crucible', ok=False)
        self.assertIn('METAL_IN_PLATINUM', r.err)
        self.cl('robot', 'place', 'prep_drawer:D8')

    def test_7_dispersion_and_portion(self):
        sol = self.new('labutopia.beaker_100ml', {'water': 0.05}, 'P1')
        W.add(sol, 'silica', 0.0005, W.lognormal(100e-9, 1.1, psi=1.0, origin='colloidal silica (test)'), now=self.w.backend.now())
        self.cl('wait', '1h')
        v = self.new('labware.agilent_hs_vial_20ml', {}, 'P2')
        self.cl('robot', 'pipette', '--from', sol.id, '--to', v.id, '--volume', '2mL')
        if v.masses.get('silica'):
            self.assertAlmostEqual(v.masses['silica'] / v.masses['water'], 0.0005 / 0.05, delta=0.001)
            self.assertLess(abs(W.d50(W.get(v, 'silica')) - 100e-9) / 100e-9, 0.05)
        # a spatula portion of a coarse mixture scatters around the lot's composition (Gy), unbiased
        fr = []
        for k in range(12):
            lot = self.new('labware.nalgene_wm_hdpe_250ml', {'silica': 0.049, 'sodium_chloride': 0.001}, 'P3')
            W.set_psd(lot, 'silica', W.lognormal(500e-6, 1.5))
            W.set_psd(lot, 'sodium_chloride', W.lognormal(800e-6, 1.4))
            dst = self.new('labware.agilent_hs_vial_20ml', {}, 'P4')
            self.cl('robot', 'scrape', '--from', lot.id, '--to', dst.id, '--mass', '300mg')
            s = dst.phases()[1]
            fr.append(s.get('sodium_chloride', 0.0) / sum(s.values()))
        self.assertGreater(statistics.pstdev(fr), 0.002)
        self.assertLess(abs(statistics.mean(fr) - 0.02), 0.01)

    def test_8_portion_keeps_the_remainder(self):
        """a spatula portion of a two-species powder with process PSDs leaves the remainder's PSD and book
        as they were (portion_error read the book with a sync after the ledger take: the portion was booked out twice and the gap
        refilled with the default PSD - d50 240 -> 190 um)."""
        src = self.new('labware.nalgene_wm_hdpe_250ml', {'silica': 0.053, 'sodium_chloride': 0.0028}, 'P5')
        for sid in ('silica', 'sodium_chloride'):
            W.set_psd(src, sid, W.lognormal(240e-6, 1.4, origin='granulated (test)'))
        dst = self.new('labware.nalgene_wm_hdpe_250ml', {}, 'P6')
        rng_state = self.w.rng.getstate()
        self.cl('robot', 'scrape', '--from', src.id, '--to', dst.id, '--mass', '7g')
        _, solid, _ = src.phases()
        for c in (src, dst):
            for sid in ('silica', 'sodium_chloride'):
                self.assertLess(abs(W.d50(W.get(c, sid)) - 240e-6) / 240e-6, 0.01, (c.id, sid))
                self.assertEqual(W.get(c, sid).get('origin'), 'granulated (test)')
        bk = src.info.get('powder') or {}
        for sid in ('silica', 'sodium_chloride'):
            self.assertAlmostEqual(bk[sid]['kg'], solid[sid], places=12)                 # book = ledger, nothing refilled
        self.assertNotEqual(self.w.rng.getstate(), rng_state)                          # (the spatula's own draw: world.rng)
        st = self.w.rng.getstate()
        W.portion_error(self.w, src, {'silica': 0.001, 'sodium_chloride': 0.0001})
        self.assertEqual(self.w.rng.getstate(), st)                                    # the portion model never draws from world.rng


if __name__ == '__main__':
    unittest.main()
