"""The HepatoChem PhotoRedOx Box bridge (chemlab/world/bridges_photoredox.py) in a small lab: the brochure's photon flux into a
vial, its scaling with the fill and the UV/Vis modules, the O2-limited rate of an open stirred vial, a capped vial stopping at its
headspace O2 and refilled by recapping, stirring, LEDs outside the sensitiser's band, the place/remove rules, a reach into the
closed box, the default lab's left-over vial, and evaporation from an open vial.

    cd chemlab/tests_world && python -m unittest test_bridge_photoredox      (about 1 min)
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges_photoredox as BP         # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

IDS = ['hepatochem_photoredoxbox', 'esco_efa5uduvw']
BOX = BP.IID
HS = 'labware.agilent_hs_vial_20ml'
RHO_TERP = 835.5


def make_lab(nm=550, fit=True):
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_photoredox_'), cfg, sandbox=False)
    if fit:
        BP.fit_leds(lab.backend.world, nm)
    return lab


def mix(meoh_ml=8.0, terp_ml=0.1, rb_umol=0.4, mb_umol=0.0):
    m = {'methanol': meoh_ml * 1e-6 * 791.4}
    if terp_ml:
        m['alpha_terpinene'] = terp_ml * 1e-6 * RHO_TERP
    if rb_umol:
        m['rose_bengal'] = rb_umol * 1e-6 * S.molar_mass('rose_bengal')
    if mb_umol:
        m['methylene_blue'] = mb_umol * 1e-6 * S.molar_mass('methylene_blue')
    return m


class Box(unittest.TestCase):
    def setUp(self):
        self.lab = None

    def tearDown(self):
        if self.lab is not None:
            self.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def start(self, masses, *, nm=550, cap='off', stir='600rpm', cid='rx', intensity=None):
        self.lab = make_lab(nm)
        self.w = self.lab.backend.world
        self.br = self.w.bridges[BOX]
        self.w.new_container(cid, HS, self.w.parse_location('hood_pad:P1'), masses=masses, cap='on')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', BOX, 'power', 'on')
        self.cl('run', BOX, 'open', 'lid')
        self.cl('robot', 'pick', cid)
        self.cl('robot', 'place', '%s:pos_1' % BOX)
        if cap == 'off':
            self.cl('robot', 'uncap', cid)
        self.cl('run', BOX, 'close', 'lid')
        self.cl('run', BOX, 'set-temp', '30C')
        if stir:
            self.cl('run', BOX, 'stir', stir)
        if intensity is not None:
            self.cl('run', BOX, 'light', intensity)
        self.cl('run', BOX, 'method', 'time=6h')
        self.cl('run', BOX, 'start')
        return self.w.containers[cid]

    @staticmethod
    def asc_mol(c):
        return c.mass('ascaridole') / S.molar_mass('ascaridole')

    # ------------------------------------------------------------------ light
    def test_brochure_photon_flux_and_fill(self):
        for ml, nm, spec in ((10.0, 550, 1e-6), (5.0, 550, 1e-6), (10.0, 275, 0.05e-6)):
            c = self.start(mix(meoh_ml=ml, terp_ml=0, rb_umol=0.5), nm=nm)
            self.cl('wait', '60s')
            q = sum((self.br._photons.get(c.id) or {}).values()) / self.br._dt
            v_ml = c.liquid_volume_phase_m3() * 1e6
            self.assertAlmostEqual(q / (spec * v_ml), 1.0, delta=0.03, msg=(ml, nm, q))
            self.lab.stop()
            self.lab = None

    def test_wavelength_outside_band_does_nothing(self):
        c = self.start(mix(), nm=650)                    # rose bengal under 650 nm modules
        self.cl('wait', '30min')
        self.assertEqual(c.mass('ascaridole'), 0.0)
        self.lab.stop()
        c = self.start(mix(rb_umol=0, mb_umol=0.4), nm=650)          # methylene blue does absorb there
        self.cl('wait', '30min')
        self.assertGreater(c.mass('ascaridole'), 0.0)

    # ------------------------------------------------------------------ O2
    def test_open_stirred_vial_is_o2_transfer_limited(self):
        c = self.start(mix())
        self.cl('wait', '30min')
        n1, t1 = self.asc_mol(c), self.lab.backend.now()
        self.cl('wait', '30min')
        rate = (self.asc_mol(c) - n1) / (self.lab.backend.now() - t1)
        T = c.temperature_K
        p_o2 = BP.AIR_O2 * (BP.P_ATM - self.br.p_vap(c, T))
        expect = BP.KLA_STIRRED_S * self.br.o2_saturation_mol_m3(c, T, p_o2) * c.liquid_volume_phase_m3()
        self.assertAlmostEqual(rate / expect, 1.0, delta=0.1, msg=(rate, expect))
        photon_rate = 0.8 * sum((self.br._photons.get(c.id) or {}).values()) / self.br._dt
        self.assertGreater(photon_rate, 20 * rate)        # light is in large excess: O2 limits

    def test_unstirred_is_slower(self):
        c = self.start(mix(), stir=None)
        self.cl('wait', '60min')
        slow = self.asc_mol(c)
        self.lab.stop()
        c = self.start(mix())
        self.cl('wait', '60min')
        self.assertGreater(self.asc_mol(c), 5 * slow)

    def test_capped_vial_stops_at_its_headspace_and_recap_refills(self):
        c = self.start(mix(), cap='on')
        hs0 = None
        self.cl('wait', '1min')
        hs0 = c.info['o2_headspace']['mol'] + self.br.o2_log.get(c.id, 0.0)
        self.cl('wait', '150min')
        made = self.asc_mol(c)
        self.assertAlmostEqual(made / hs0, 1.0, delta=0.05, msg=(made, hs0))
        self.cl('wait', '20min')
        self.assertAlmostEqual(self.asc_mol(c), made, delta=0.01 * made)          # stalled
        self.cl('run', BOX, 'stop')
        self.cl('run', BOX, 'open', 'lid')
        self.cl('robot', 'uncap', c.id)
        self.cl('robot', 'recap', c.id)
        self.cl('run', BOX, 'close', 'lid')
        self.cl('run', BOX, 'start')
        self.cl('wait', '60min')
        self.assertGreater(self.asc_mol(c), 1.5 * made)

    def test_open_vial_evaporation_is_a_slow_stefan_flux(self):
        c = self.start(mix(terp_ml=0, rb_umol=0.4))
        self.cl('wait', '10min')
        m1, t1 = c.mass('methanol'), self.lab.backend.now()
        self.cl('wait', '60min')
        g_h = (m1 - c.mass('methanol')) * 1e3 / ((self.lab.backend.now() - t1) / 3600)
        self.assertTrue(0.01 < g_h < 0.2, g_h)             # tens of mg per hour through the vial's neck, not grams

    # ------------------------------------------------------------------ rules
    def test_place_and_remove_rules(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world
        self.w.new_container('v20', HS, self.w.parse_location('hood_pad:P1'), masses=mix())
        self.w.new_container('v2', 'labware.agilent_vial_2ml_screw', self.w.parse_location('hood_pad:P2'), masses={'methanol': 0.001})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'v20')
        r = self.cl('robot', 'place', '%s:pos_1' % BOX, ok=False)
        self.assertIn('LID_CLOSED', r.err)
        self.cl('run', BOX, 'power', 'on')
        self.cl('run', BOX, 'open', 'lid')
        r = self.cl('robot', 'place', '%s:pos_5' % BOX, ok=False)
        self.assertIn('UNKNOWN_SLOT', r.err)
        self.cl('robot', 'place', '%s:pos_1' % BOX)
        self.cl('robot', 'pick', 'v2')
        r = self.cl('robot', 'place', '%s:pos_2' % BOX, ok=False)
        self.assertIn('DOES_NOT_FIT', r.err)
        self.cl('robot', 'place', 'hood_pad:P2')
        self.cl('run', BOX, 'stir', '600rpm')
        r = self.cl('robot', 'pick', 'v20', ok=False)
        self.assertIn('STIRRING', r.err)
        self.cl('run', BOX, 'stir', 'off')
        self.cl('robot', 'pick', 'v20')
        self.assertEqual(self.w.bridges[BOX].rt.samples, {})

    def test_reach_into_closed_box_is_refused(self):
        c = self.start(mix())
        self.w.new_container('tube', 'labware.norell_nmr_tube_5mm_7in', self.w.parse_location('hood_pad:P5'), cap='off')
        self.cl('run', BOX, 'stop')                       # light off but the lid stays shut
        r = self.cl('robot', 'pipette', '--from', c.id, '--to', 'tube', '--volume', '0.3mL', ok=False)
        self.assertIn('LID_CLOSED', r.err)                # the robot cannot reach into the closed box (Bridge.check_reach)
        c.take_liquid(3e-7)                               # had it happened anyway, the bridge still flags it after the step
        self.cl('wait', '10s')
        self.assertTrue(any(e['kind'] == 'impossible' for e in self.w.events), self.w.events)

    def test_default_lab_left_over_vial(self):
        self.lab = make_lab(fit=False)                    # default set-up: 8 x 4 mL holder, a vial in position 1
        self.w = self.lab.backend.world
        self.w.new_container('v2', 'labware.agilent_vial_2ml_screw', self.w.parse_location('hood_pad:P2'), masses={'methanol': 0.001})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', BOX, 'open', 'lid')
        self.cl('robot', 'pick', 'v2')
        r = self.cl('robot', 'place', '%s:pos_1' % BOX, ok=False)
        self.assertIn('OCCUPIED', r.err)
        self.cl('robot', 'place', '%s:pos_2' % BOX)


class Data(unittest.TestCase):
    def test_o2_solubility_and_diffusivity(self):
        self.assertAlmostEqual(BP._interp(BP.X_O2_1ATM['methanol'], 298.15), 4.15)
        self.assertAlmostEqual(BP._interp(BP.X_O2_1ATM['methanol'], 300.65), (4.15 + 4.12) / 2)
        d = BP.gas_diffusivity_m2_s('methanol', 298.15)
        self.assertAlmostEqual(d * 1e4, 0.16, delta=0.01)                 # Fuller: about 0.16 cm2/s for methanol in air
        self.assertAlmostEqual(BP.photon_energy_j_mol(550e-9), 217500, delta=200)

    def test_module_power(self):
        p = BP.module_power_w(550e-9, '4x20ml')
        self.assertAlmostEqual(p * 4 * 0.2 * BP.WALL_TRANSMISSION / BP.photon_energy_j_mol(550e-9), 10e-6, delta=1e-9)


if __name__ == '__main__':
    unittest.main()
