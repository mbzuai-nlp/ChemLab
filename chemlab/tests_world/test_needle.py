"""Needles on syringes: B. Braun Sterican Luer-Lock needles in boxes on a needle tray
at the analysis, fume hood and prep stations (layout.NEEDLE_TRAYS) with a Medibox sharps container; ``robot fit-needle SYRINGE --needle
BOX`` on the held syringe, ``robot remove-needle SYRINGE`` into the station's sharps container.  The world keeps the needle on the
syringe (its mass is on the balance) and the ports decide: a septum takes a syringe only with a needle, a Luer fitting only without
one (factual refusals, no rule that steers).

    cd chemlab/tests_world && python -m unittest test_needle        (about a minute)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single                        # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import layout as L                               # noqa: E402

IDS = ['metrohm_899', 'thermo_dionexintegrion', 'mt_xpr204e']
SYR = 'syringe_2ml_1'


def make_lab():
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 3}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_needle_'), cfg, sandbox=False)


class Needle(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world

    def cl(self, *a, code=None):
        r = self.lab.chemlab(*a)
        if code is None:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            self.assertIn(code, r.err)
        return r

    def filled_syringe(self, needle):
        """syringe_2ml_1 with 1 mL of water, held at the analysis (with a 70 mm needle if asked)."""
        w = self.w
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', SYR)
        if needle:
            self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm')
        w.container(SYR).add('water', 1e-3)
        return w.container(SYR)

    def test_trays_are_stocked(self):
        for pid, st in L.NEEDLE_TRAYS.items():
            pre = pid[:-len('_needle_tray')]
            self.assertEqual(self.w.places[pid]['station'], st)
            for key, tid, pos in L.NEEDLE_BOXES:
                c = self.w.container('%s_%s' % (pre, key))
                self.assertEqual((c.type_id, c.where(), c.info['count'], c.closure), (tid, '%s:%s' % (pid, pos), 100, None))
            s = self.w.container('%s_sharps' % pre)
            self.assertEqual((s.family, s.info['needles']), ('sharps_container', 0))
            self.assertGreater(s.info['needle_capacity'], 100)

    def test_fit_and_remove(self):
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm', code='NOT_HELD')
        self.cl('robot', 'pick', SYR)
        m0 = self.w.container(SYR).gross_kg()
        self.cl('robot', 'fit-needle', SYR, code='WHICH_NEEDLE')              # two boxes here: the command names one
        r = self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm')
        self.assertIn('0.90 x 70 mm', r.out)
        n = self.w.container(SYR).info['needle']
        self.assertEqual((n['type'], n['length_m'], n['od_m']), ('labware.bbraun_sterican_0p90x70_4665791b', 0.07, 0.0009))
        self.assertAlmostEqual(self.w.container(SYR).gross_kg() - m0, n['mass_kg'])     # the needle is on the balance with it
        self.assertGreater(n['mass_kg'], 0.0)
        self.assertEqual(self.w.container('analysis_needles_70mm').info['count'], 99)
        self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_120mm', code='NEEDLE_ON')
        self.assertIn('needle on its Luer tip', self.cl('robot', 'look', SYR).out)
        self.cl('robot', 'remove-needle', SYR)
        self.assertNotIn('needle', self.w.container(SYR).info)
        self.assertAlmostEqual(self.w.container(SYR).gross_kg(), m0)
        self.assertEqual(self.w.container('analysis_sharps').info['needles'], 1)
        self.assertIn('1 used needle in it', self.cl('robot', 'look', 'analysis_sharps').out)
        self.cl('robot', 'remove-needle', SYR, code='NO_NEEDLE')

    def test_no_needles_or_sharps_at_the_bench(self):
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', SYR)
        self.cl('robot', 'goto', 'bench')
        self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm', code='NOT_AT_STATION')
        self.cl('robot', 'fit-needle', SYR, code='NO_NEEDLES')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm')
        self.cl('robot', 'goto', 'bench')
        self.cl('robot', 'remove-needle', SYR, code='NO_SHARPS_CONTAINER')

    def test_septum_needs_a_needle(self):
        self.filled_syringe(needle=False)
        self.cl('robot', 'place', 'metrohm_899:septum', code='NO_NEEDLE')
        self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm')
        self.cl('robot', 'place', 'metrohm_899:septum')

    def test_luer_port_takes_the_bare_tip(self):
        self.filled_syringe(needle=True)
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('call', 'thermo_dionexintegrion', 'door.set', '--angle_rad', '1.5')
        self.cl('robot', 'pick', SYR)
        self.cl('robot', 'place', 'thermo_dionexintegrion:injection_port', code='NEEDLE_ON')
        self.cl('robot', 'remove-needle', SYR)
        r = self.lab.chemlab('robot', 'place', 'thermo_dionexintegrion:injection_port')
        self.assertNotIn('NEEDLE_ON', r.err)

    def test_syringe_stand(self):                                            #: the stand as a place, base + clamp
        for pid, st in L.SYRINGE_STANDS.items():
            self.assertEqual((self.w.places[pid]['station'], self.w.places[pid]['positions']),
                             (st, ['base', 'clamp', 'base_2', 'clamp_2', 'base_3', 'clamp_3']))
        self.assertTrue(self.w.in_hood({'place': 'hood_pad', 'position': 'P1'}))
        self.assertFalse(self.w.in_hood({'place': 'hood_syringe_stand', 'position': 'base'}))   # it stands left of the hood
        self.assertFalse(self.w.in_hood({'place': 'analysis_pad', 'position': 'P1'}))
        self.assertEqual(self.w.places['analysis_clamp']['positions'], ['C1'])                   # the post clamp was dropped
        self.filled_syringe(needle=True)
        self.cl('robot', 'place', 'analysis_syringe_stand:clamp')
        self.assertEqual(self.w.container(SYR).where(), 'analysis_syringe_stand:clamp')
        tid = self.w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 100})
        f = self.w.new_container('test_rbf', tid, {'place': 'analysis_pad', 'position': 'P2'})
        self.cl('robot', 'pick', f.id)
        self.cl('robot', 'place', 'analysis_pad:P3', code='NO_STABLE_SUPPORT')   # a flat pad: it would roll
        self.cl('robot', 'place', 'analysis_syringe_stand:base')                 # the cork ring on the stand's base seats it
        f.capacity_m3 = 5e-4                                                      # a 500 mL flask does not fit the 50-250 mL ring
        self.cl('robot', 'pick', f.id)
        self.cl('robot', 'place', 'analysis_syringe_stand:base', code='DOES_NOT_FIT')

    def test_septum_closure(self):                                           # a needle goes through a septum cap
        self.cl('robot', 'goto', 'analysis')
        src = self.w.new_container('test_septum_vial', 'labware.antonpaar_monowave_vial_g10', {'place': 'analysis_pad', 'position': 'P2'})
        src.add('acetonitrile', 0.005)
        self.assertTrue(src.info.get('septum') and src.closure and src.cap == 'on')
        self.cl('robot', 'pipette', '--from', src.id, '--to', SYR, '--volume', '1mL', code='CAPPED')      # no needle on the syringe
        self.cl('robot', 'pick', SYR)
        self.cl('robot', 'fit-needle', SYR, '--needle', 'analysis_needles_70mm')
        self.cl('robot', 'place', 'analysis_syringe_stand:clamp')
        self.cl('robot', 'pipette', '--from', src.id, '--to', SYR, '--volume', '1mL')                     # through the closed cap
        self.assertEqual(src.cap, 'on')
        self.assertGreater(self.w.container(SYR).liquid_volume_phase_m3(), 0.9e-6)
        src.info['crimped'] = True                                                                        # a Sure/Seal-type crown
        self.cl('robot', 'uncap', src.id, code='CRIMPED')
        beaker = self.w.new_container('test_beaker2', 'labutopia.beaker_100ml', {'place': 'analysis_pad', 'position': 'P3'})
        self.cl('robot', 'pipette', '--from', src.id, '--to', beaker.id, '--volume', '1mL', code='SEPTUM_CLOSED')
        self.cl('robot', 'pick', src.id)
        self.cl('robot', 'pour', '--to', beaker.id, '--volume', '1mL', code='SEPTUM_CLOSED')

    def test_a_draw_needs_no_needle(self):                                       # no rule: the text world draws without one
        self.cl('robot', 'goto', 'analysis')
        self.assertIsNone(self.w.container(SYR).info.get('needle'))
        src = self.w.new_container('test_beaker', 'labutopia.beaker_100ml', {'place': 'analysis_pad', 'position': 'P2'})
        src.add('water', 0.02)
        self.cl('robot', 'pipette', '--from', src.id, '--to', SYR, '--volume', '1mL')


if __name__ == '__main__':
    unittest.main()
