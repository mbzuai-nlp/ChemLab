"""Particle sizes in filtration: chemlab/world/particles.py with workup.filter_step and the robot's pours.

* the palladium-black size classes come from the cited Sauter size and sum to 1; the media retain by size (paper 11 um,
  membrane 0.45 um, a Celite pad by depth filtration);
* Pd black in a mainly-water slurry with an organic solid is held by it (host rule) and stays on the paper with the crude;
* dissolved off the paper with ethanol, the fines run through a plain paper - and through a second paper again (no false
  remedy: retention is a property of the medium, not of the number of passes); a Celite pad or a membrane holds them back;
* a thicker pad and a slower filtrate hold back more; the pad's resistance and hold-up come from its permeability and wet density;
* fit-paper --box with a membrane box lays a membrane on the paper (needs the paper, refuses a loaded funnel);
* a settled filtrate keeps its sub-micron Pd in suspension (Stokes) and a pour carries it.

    cd chemlab/tests_world && python -m unittest test_filtration_media      (about 1 min)
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import particles as P                   # noqa: E402
from chemlab.world import workup as WU                     # noqa: E402

IDS = ['vacuubrand_pc3001_vario_select', 'esco_efa5uduvw']
MEMBRANE_TYPE = 'labware.whatman_nl17_membrane_50mm'
JAR_TYPE = 'labware.nalgene_wm_hdpe_500ml'
PD = 'palladium'


def make_lab():
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_filtmedia_'), cfg, sandbox=False)


class FiltrationMedia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab()
        cls.w = cls.lab.backend.world
        if MEMBRANE_TYPE not in cls.w.catalog():
            raise unittest.SkipTest('catalog has no %s yet' % MEMBRANE_TYPE)
        cls.n = 0
        jar = cls.w.new_container('celite_jar', JAR_TYPE, {'place': 'hood_pad', 'position': 'P1'}, label='Celite 545',
                                  masses={'celite_545': 0.120}, cap='off')
        cls.jar = jar
        box = cls.w.new_container('membrane_box', MEMBRANE_TYPE, {'place': 'hood_shelf', 'position': 'S2'}, label='box of NL 17 membranes')
        box.info['count'], box.info['graspable'] = 100, True
        cls.lab.chemlab('robot', 'goto', 'fume_hood')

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

    def tag(self):
        FiltrationMedia.n += 1
        return 't%d' % FiltrationMedia.n

    def rig(self, celite_g=0.0, membrane=False, setpoint='300mbar'):
        """A clean suction flask on the line and a funnel with a paper (+ a membrane, + a Celite pad wetted with ethanol and
        pulled through, the flask then swapped for a clean one).  Returns (funnel, flask)."""
        t = self.tag()
        for c in list(self.w.containers.values()):              # earlier rigs off the line
            if c.location.get('instrument') == 'vacuubrand_pc3001_vario_select' or c.location.get('on'):
                c.location = {'place': 'glassware_cabinet', 'position': 'X%s_%s' % (t, c.id)}
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'stop', ok=False)
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'vent', ok=False)
        flask = self.new('ff_' + t, self.w.find_type({'family': 'filter_flask'}),
                         {'instrument': 'vacuubrand_pc3001_vario_select', 'slot': 'filter_flask'}, {})
        f = self.new('bf_' + t, self.w.find_type({'family': 'buchner_funnel'}), {'on': flask.id}, {})
        self.cl('robot', 'fit-paper', f.id)
        if membrane:
            self.cl('robot', 'fit-paper', f.id, '--box', 'membrane_box')
        if celite_g:
            self.cl('robot', 'scrape', '--from', 'celite_jar', '--to', f.id, '--mass', '%gg' % celite_g)
            wet = self.new('wet_' + t, 'labutopia.beaker_100ml', {'place': 'hood_pad', 'position': 'P3'}, {'ethanol': 0.012})
            self.cl('robot', 'pick', wet.id)
            self.cl('robot', 'pour', '--to', f.id, '--all')
            self.cl('robot', 'place', 'hood_pad:P3')
            wet.location = {'place': 'glassware_cabinet', 'position': 'W' + t}
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'setpoint', setpoint)
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'start')
            self.cl('wait', '3min')
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'stop')
            self.cl('run', 'vacuubrand_pc3001_vario_select', 'vent')
            self.cl('wait', '1min')
            flask.location = {'place': 'glassware_cabinet', 'position': 'F' + t}       # the pre-wash filtrate away
            flask = self.new('ff2_' + t, self.w.find_type({'family': 'filter_flask'}),
                             {'instrument': 'vacuubrand_pc3001_vario_select', 'slot': 'filter_flask'}, {})
            f.location = {'on': flask.id}
        return f, flask

    def run_through(self, f, src_masses, setpoint='300mbar', minutes=4, mixed=True):
        """Pour a beaker of src_masses (swirled) onto f under vacuum, wait, stop and vent."""
        b = self.new('src_' + self.tag(), 'labutopia.beaker_100ml', {'place': 'hood_pad', 'position': 'P4'}, src_masses)
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'setpoint', setpoint)
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'start')
        if mixed:
            self.cl('robot', 'swirl', b.id, '--time', '10s')
        self.cl('robot', 'pick', b.id)
        self.cl('robot', 'pour', '--to', f.id, '--all')
        self.cl('robot', 'place', 'hood_pad:P4')
        self.cl('wait', '%dmin' % minutes)
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'stop')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'vent')
        self.cl('wait', '30s')
        b.location = {'place': 'glassware_cabinet', 'position': 'B' + b.id}
        return b

    # ------------------------------------------------------------------ data
    def test_classes_from_cited_size(self):
        cl = P.DISTRIBUTIONS[PD]
        self.assertAlmostEqual(sum(s for _, s, _ in cl), 1.0, places=9)
        # Hatch-Choate: the Sauter diameter of the class mixture is close to the FSSS size it was made from
        inv = sum(s / d for _, s, d in cl)
        self.assertLess(abs(1.0 / inv - P.PD_BLACK_FSSS_M) / P.PD_BLACK_FSSS_M, 0.35)
        below_paper = sum(s for _, s, d in cl if d < 11e-6)
        self.assertGreater(below_paper, 0.99)                 # a Pd black runs through an 11 um paper
        d, eps, rho_bed, k = P.celite_bed('celite_545')
        self.assertAlmostEqual(eps, 1 - 437 / 2360, places=6)
        self.assertAlmostEqual(k, 4.1 * P.DARCY_M2, places=20)
        self.assertTrue(5e-6 < d < 9e-6)                       # Kozeny-Carman diameter of the pad
        self.assertEqual(P.classes_of('benzoic_acid'), (('crystal', 1.0, P.CRYSTAL_M),))

    def test_depth_filter_trends(self):
        d, eps, _, _ = P.celite_bed('celite_545')
        args = dict(mu=1.1e-3, rho_f=789.0, T=295.0)
        lay = lambda L: [('celite_545', d, eps, L)]           # noqa: E731
        p = lambda n, L, U: P.penetration(PD, n, [], lay(L), U, **args)      # noqa: E731
        sub = '<0.45um'
        self.assertLess(p(sub, 6e-3, 0.01), p(sub, 3e-3, 0.01))            # deeper pad holds back more
        self.assertLess(p(sub, 4e-3, 1e-3), p(sub, 4e-3, 0.03))            # slower filtrate holds back more
        self.assertLess(p('1-2.5um', 4e-3, 0.03), 1e-3)                     # micron fines are caught
        self.assertEqual(P.penetration(PD, '2.5-6um', [11e-6], [], 0.01, **args), 1.0)      # through the paper
        self.assertEqual(P.penetration(PD, '2.5-6um', [11e-6, 0.45e-6], [], 0.01, **args), 0.0)   # not through the membrane
        self.assertEqual(P.penetration(PD, sub, [11e-6, 0.45e-6], [], 0.01, **args), 1.0)

    # ------------------------------------------------------------------ the host rule and plain paper
    def test_crude_in_water_keeps_pd_then_ethanol_frees_it(self):
        f, flask = self.rig()
        self.run_through(f, {'water': 0.010, 'biphenyl': 0.0007, PD: 5e-6})
        self.assertLess(flask.mass(PD), 1e-9)                  # held in the organic solid: stays with the crude
        self.assertAlmostEqual(f.mass(PD), 5e-6, delta=0.6e-6)
        on_paper = f.mass(PD)
        self.run_through(f, {'ethanol': 0.012})                # the crude dissolves; its Pd is free
        self.assertLess(f.mass('biphenyl'), 1e-4)
        self.assertGreater(flask.mass(PD), 0.95 * on_paper)    # ... and runs through a plain paper
        cls = P.book(flask, PD)
        self.assertAlmostEqual(sum(cls.values()), flask.mass(PD), delta=1e-12)

    def test_second_paper_is_no_remedy(self):
        f, flask = self.rig()
        self.run_through(f, {'ethanol': 0.012, PD: 4e-6})
        through1 = flask.mass(PD)
        self.assertGreater(through1, 0.95 * (through1 + f.mass(PD)))      # a swirled pour leaves 10 % in the beaker
        f2, flask2 = self.rig()
        flask.location = {'place': 'hood_pad', 'position': 'P5'}
        self.cl('robot', 'swirl', flask.id, '--time', '10s')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'start')
        self.cl('robot', 'pick', flask.id)
        self.cl('robot', 'pour', '--to', f2.id, '--all')
        self.cl('robot', 'place', 'hood_pad:P5')
        self.cl('wait', '3min')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'stop')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'vent')
        moved = through1 - flask.mass(PD)
        self.assertGreater(moved, 0.5 * through1)
        self.assertGreater(flask2.mass(PD), 0.95 * moved)      # the second paper holds back nothing more
        flask.location = {'place': 'glassware_cabinet', 'position': 'Y' + flask.id}

    # ------------------------------------------------------------------ Celite pad and membrane
    def test_celite_pad_holds_pd_fines(self):
        f, flask = self.rig(celite_g=5.0)
        cel = f.mass('celite_545')
        self.assertTrue(3.0e-3 < cel < 7.5e-3, cel)
        self.assertLess(flask.mass('celite_545'), 1e-12)
        self.run_through(f, {'ethanol': 0.012, PD: 5e-6})
        frac = flask.mass(PD) / 5e-6
        self.assertLess(frac, 0.15)                            # mostly held back (only sub-micron Pd gets through)
        self.assertGreater(sum(P.deposited(f, PD).values()), 0.8 * 5e-6)
        passed = P.book(flask, PD)
        self.assertFalse({k for k, v in passed.items() if v > 1e-12} - {'<0.45um', '0.45-1um'}, passed)

    def test_pad_laid_as_a_slurry(self):
        """The other way to lay a pad: Celite slurried in ethanol in a beaker, swirled and poured onto the paper (the beaker rinsed
        once); the pad then holds the Pd fines back like a spatula-laid one."""
        f, flask = self.rig()
        sl = self.new('slurry_' + self.tag(), 'labutopia.beaker_100ml', {'place': 'hood_pad', 'position': 'P3'},
                      {'celite_545': 0.005, 'ethanol': 0.016})
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'setpoint', '300mbar')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'start')
        for _ in range(2):
            self.cl('robot', 'swirl', sl.id, '--time', '10s')
            self.cl('robot', 'pick', sl.id)
            self.cl('robot', 'pour', '--to', f.id, '--all')
            self.cl('robot', 'place', 'hood_pad:P3')
            sl.add('ethanol', 0.008)                            # the rinse
        self.cl('wait', '2min')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'stop')
        self.cl('run', 'vacuubrand_pc3001_vario_select', 'vent')
        self.assertGreater(f.mass('celite_545'), 0.98 * 0.005)
        self.assertLess(flask.mass('celite_545'), 1e-12)
        sl.location = {'place': 'glassware_cabinet', 'position': 'L' + sl.id}
        flask.location = {'place': 'glassware_cabinet', 'position': 'K' + flask.id}
        flask2 = self.new('ffs_' + self.tag(), self.w.find_type({'family': 'filter_flask'}),
                          {'instrument': 'vacuubrand_pc3001_vario_select', 'slot': 'filter_flask'}, {})
        f.location = {'on': flask2.id}
        self.run_through(f, {'ethanol': 0.012, PD: 5e-6})
        self.assertLess(flask2.mass(PD) / 5e-6, 0.15)

    def test_thicker_pad_and_gentle_vacuum_hold_more(self):
        f1, fl1 = self.rig(celite_g=2.0)
        self.run_through(f1, {'ethanol': 0.012, PD: 5e-6}, setpoint='300mbar')
        f2, fl2 = self.rig(celite_g=6.0)
        self.run_through(f2, {'ethanol': 0.012, PD: 5e-6}, setpoint='800mbar', minutes=8)
        a, b = fl1.mass(PD) / 5e-6, fl2.mass(PD) / 5e-6
        self.assertLess(b, a)

    def test_pad_resistance_and_hold_up(self):
        solid = {'celite_545': 0.005}
        A = 1.5205e-3
        _, eps, rho_bed, k = P.celite_bed('celite_545')
        self.assertAlmostEqual(WU.cake_resistance(solid, A), 0.005 / (rho_bed * A) / k, delta=1.0)
        self.assertAlmostEqual(WU.hold_up_volume(solid), eps / (1 - eps) * 0.005 / 2360.0, delta=1e-12)
        self.assertAlmostEqual(WU.cake_resistance({'benzoic_acid': 0.002}, A), WU.cake_alpha({'benzoic_acid': 0.002}) * 0.002 / A)

    def test_membrane_fit_rules_and_retention(self):
        t = self.tag()
        flask = self.new('ffm_' + t, self.w.find_type({'family': 'filter_flask'}), {'place': 'hood_pad', 'position': 'P6'}, {})
        f = self.new('bfm_' + t, self.w.find_type({'family': 'buchner_funnel'}), {'on': flask.id}, {})
        r = self.cl('robot', 'fit-paper', f.id, '--box', 'membrane_box', ok=False)
        self.assertNotEqual(r.exit_code, 0)
        self.assertIn('NO_SUPPORT', r.out + r.err)
        self.cl('robot', 'fit-paper', f.id)
        f.add('celite_545', 1e-3)
        r = self.cl('robot', 'fit-paper', f.id, '--box', 'membrane_box', ok=False)
        self.assertIn('NOT_EMPTY', r.out + r.err)
        f.add('celite_545', -1e-3)
        n0 = self.w.containers['membrane_box'].info['count']
        self.cl('robot', 'fit-paper', f.id, '--box', 'membrane_box')
        self.assertEqual(self.w.containers['membrane_box'].info['count'], n0 - 1)
        self.assertIn('membrane', f.agent_view()['looks'])
        R = f.info['membrane']['R_m']
        self.assertAlmostEqual(R, 0.9e5 / (WU.MU_WATER * 20e-6 / 60 / 1e-4), delta=1e6)
        flask.location = {'place': 'glassware_cabinet', 'position': 'M' + t}
        f.location = {'place': 'glassware_cabinet', 'position': 'N' + t}
        fm, flm = self.rig(membrane=True)
        self.run_through(fm, {'ethanol': 0.012, PD: 5e-6})
        share = sum(s for n, s, d in P.DISTRIBUTIONS[PD] if d < 0.45e-6)
        poured = flm.mass(PD) + fm.mass(PD)
        self.assertAlmostEqual(flm.mass(PD) / poured, share, delta=0.02)      # only the sub-0.45 um class passes

    def test_settled_filtrate_keeps_submicron_pd_suspended(self):
        f, flask = self.rig()
        self.run_through(f, {'ethanol': 0.012, PD: 5e-6})
        self.cl('wait', '10min')
        pd0 = flask.mass(PD)
        dst = self.new('rx_' + self.tag(), 'labutopia.beaker_100ml', {'place': 'hood_pad', 'position': 'P2'}, {})
        f.location = {'place': 'glassware_cabinet', 'position': 'Q' + f.id}
        flask.location = {'place': 'hood_pad', 'position': 'P5'}
        self.cl('robot', 'pick', flask.id)
        self.cl('robot', 'pour', '--to', dst.id, '--all')
        self.cl('robot', 'place', 'hood_pad:P5')
        moved = dst.mass(PD) / pd0
        sub = sum(s for _, s, d in P.DISTRIBUTIONS[PD] if d < 0.45e-6)
        big = sum(s for _, s, d in P.DISTRIBUTIONS[PD] if d > 2.5e-6)
        self.assertGreater(moved, 0.8 * sub)                   # sub-micron Pd stays suspended and goes with the liquid
        self.assertLess(moved, 1.0 - 0.9 * big)                # the coarser classes settled and stay behind
        self.assertAlmostEqual(sum(P.book(dst, PD).values()), dst.mass(PD), delta=1e-12)
        flask.location = {'place': 'glassware_cabinet', 'position': 'S' + flask.id}
        dst.location = {'place': 'glassware_cabinet', 'position': 'D' + dst.id}

    def test_crystals_unchanged_by_the_model(self):
        """Without a tracked species the filtration is the plain one: every crystal stays on the paper."""
        f, flask = self.rig()
        self.run_through(f, {'water': 0.010, 'benzoic_acid': 0.002})
        self.assertLess(flask.mass('benzoic_acid'), 0.0001)
        self.assertFalse(f.info.get('psd'))


if __name__ == '__main__':
    unittest.main()
