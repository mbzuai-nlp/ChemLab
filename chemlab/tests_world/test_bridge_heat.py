"""Reaction calorimetry and fast kinetics in the material world (world/calorimetry.py, world/bridges_heat.py) -
the RC1mx reactor (charge by pouring, dosing from the feed bottle, the ledger mirrors the runtime's moles), the MMC 315 ARC (operator
opens the module, a titanium sphere goes onto the pressure line, decomposition booked back), the TAM IV (sealed ampoule on the
lifter, the world's first-order process in the runtime), the SX20 (reservoir syringes load the drive syringes, k' = k2 [partner]).

    cd chemlab/tests_world && python -m unittest test_bridge_heat      (about 1 min)
"""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import bridges as B                              # noqa: E402
from chemlab.world import calorimetry as K                          # noqa: E402
from chemlab.world import substances as S                           # noqa: E402

RC1, ARC, TAM, SX, XPR = 'mt_rc1mxhfcal', 'netzsch_mmc315', 'ta_tamiv', 'applied_sx20', 'mt_xpr204e'
BOTTLE100, BOTTLE1000 = 'labware.duran_gl45_100ml_clear', 'labware.duran_gl45_1000ml_clear'


def make_lab(iids):
    cfg = single(list(iids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_b2heat_'), cfg, sandbox=False)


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

    def new(self, cid, type_id, where, masses=None, cap='on', dissolved=()):
        c = self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)
        if dissolved:
            c.info['dissolved'] = set(dissolved)
        return c


class Models(unittest.TestCase):
    def test_plugin_and_verb(self):
        B.load_plugins()
        self.assertNotIn('bridges_heat', B.PLUGIN_ERRORS)
        for iid in (RC1, ARC, TAM, SX):
            self.assertIn(iid, B.BRIDGES)
        self.assertIn('calorimeter', B.ROBOT_PLUGIN_VERBS)

    def test_heat_release_and_safety_numbers(self):
        t = S.templates()['di_tert_butyl_peroxide_decomposition']
        m = {'di_tert_butyl_peroxide': 1e-3, 'toluene': 4e-3}
        q, r = K.heat_release_w(m, 393.15, [t])
        k = 4.2e15 * math.exp(-153460.0 / (K.R_J_MOL_K * 393.15))
        self.assertAlmostEqual(r[t['reaction_id']], k * 1e-3 / S.molar_mass('di_tert_butyl_peroxide'), delta=1e-15)
        self.assertAlmostEqual(q, 201800.0 * r[t['reaction_id']], places=9)
        self.assertEqual(K.heat_release_w(m, 373.15, [t])[0], 0.0)                     # below the template's window
        self.assertAlmostEqual(K.phi_factor(5.74e-3, 2099.3, 10.028e-3, 576.8), 1.48, places=2)   # the NETZSCH example
        self.assertAlmostEqual(K.first_order_accumulation(1e-3, 1800.0), (1 - math.exp(-1.8)) / 1.8, places=12)
        h = S.templates()['acetic_anhydride_hydrolysis']
        item = K.rc1_kinetics(h, {'reactants': {'acetic_anhydride': 1, 'water': 1}})
        self.assertAlmostEqual(10 ** item['log10_a'], 341123.5, delta=0.5)
        self.assertEqual({o['substance_id']: o['order'] for o in item['orders']}, {'acetic_anhydride': 1.0, 'water': 0.0})


class RC1Reactor(Base):
    IIDS = (RC1,)

    def test_charge_dose_and_refusals(self):
        b = self.w.bridges[RC1]
        reactor = self.w.containers['rc1_reactor']
        start = sum(reactor.masses.values())                     # the lab's demonstration charge (water + acetic acid)
        self.assertGreater(start, 0.8)
        self.assertIn('acetic_anhydride_hydrolysis', b.configured)
        self.new('water_b', BOTTLE1000, 'hood_pad:P1', {'water': 0.3})
        self.new('tech', BOTTLE100, 'hood_pad:P2', {'acetic_anhydride': 0.045, 'acetic_acid': 0.005})
        self.new('salty', BOTTLE100, 'hood_pad:P3', {'water': 0.05, 'sodium_chloride': 0.002}, dissolved=('sodium_chloride',))
        self.cl('robot', 'goto', 'fume_hood')
        for cid in ('water_b', 'tech', 'salty'):
            self.cl('robot', 'uncap', cid)
        self.cl('robot', 'pick', 'water_b')
        self.cl('robot', 'pour', '--to', 'rc1_reactor', '--all')
        self.cl('robot', 'place', 'hood_pad:P1')
        self.assertAlmostEqual(sum(reactor.masses.values()), start + 0.3, places=6)
        self.assertAlmostEqual(b.host.n['water'] * S.molar_mass('water'), reactor.masses['water'], places=9)
        self.cl('robot', 'pick', 'salty')
        r = self.cl('robot', 'pour', '--to', 'rc1_reactor', '--volume', '10mL', ok=False)
        self.assertIn('NOT_A_LIBRARY_LIQUID', r.out + r.err)
        self.cl('robot', 'place', 'hood_pad:P3')
        r = self.cl('robot', 'pipette', '--from', 'rc1_reactor', '--to', 'tech', '--volume', '1mL', ok=False)
        self.assertIn('NO_SAMPLING_PORT', r.out + r.err)
        # dosing with no feed bottle: the dose ends at once, nothing enters
        self.cl('run', RC1, 'stir', '200rpm')
        self.cl('run', RC1, 'dose', 'acetic_anhydride', '--rate', '6g/min', '--mass', '10g')
        self.assertIsNone(b.host.dosing)
        self.assertEqual(b.doses[-1]['stopped'], 'NO_FEED')
        # the technical lot on the dosing balance: 90 % anhydride + acetic acid go in, the bottle loses the mass
        self.cl('robot', 'pick', 'tech')
        self.cl('robot', 'place', '%s:dosing_feed' % RC1)
        self.cl('run', RC1, 'dose', 'acetic_anhydride', '--rate', '6g/min', '--mass', '20g')
        self.cl('wait', '5min')
        tech = self.w.containers['tech']
        self.assertAlmostEqual(sum(tech.masses.values()), 0.030, delta=2e-4)
        d = b.doses[-1]
        self.assertAlmostEqual(d['taken']['acetic_anhydride'] / sum(d['taken'].values()), 0.9, places=3)   # the open bottle loses a little acid
        led = b.host.ledger()
        self.assertAlmostEqual(led['dosed_kg'], 0.020, delta=1e-9)
        self.assertGreater(led['reaction_heat_j'], 0.0)
        self.assertAlmostEqual(sum(reactor.masses.values()), start + 0.3 + 0.020, delta=1e-5)
        r = self.cl('robot', 'pick', 'tech')                     # the dose is over: the bottle comes off the balance
        self.cl('robot', 'place', 'hood_pad:P2')


class ARCModule(Base):
    IIDS = (ARC,)

    def test_sphere_through_an_hws_test(self):
        b = self.w.bridges[ARC]
        self.assertTrue(self.w.containers['arc_sphere_1'].location.get('place') == 'calorimetry_tray')
        self.new('sph', 'labware.netzsch_arc_sphere_ti_1in_035', 'hood_pad:P3', {'di_tert_butyl_peroxide': 0.8e-3, 'toluene': 3.2e-3})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'sph')
        r = self.cl('robot', 'place', '%s:cell' % ARC, ok=False)
        self.assertIn('MODULE_CLOSED', r.out + r.err)
        self.cl('robot', 'place', 'hood_pad:P3')
        self.cl('robot', 'calorimeter', ARC, 'open')
        self.cl('robot', 'pick', 'sph')
        self.cl('robot', 'place', '%s:cell' % ARC)
        args = b.tests[-1]['args']
        self.assertEqual(args['template_id'], 'di_tbutyl_peroxide')
        self.assertAlmostEqual(args['reactant_mass_fraction'], 0.2, places=6)
        self.assertAlmostEqual(args['heat_of_decomposition_j_kg'], 201800.0 / S.molar_mass('di_tert_butyl_peroxide'), places=3)
        self.assertEqual(args['gas_yield_mol_per_mol'], 1.0)
        self.cl('robot', 'calorimeter', ARC, 'close')
        self.cl('call', ARC, 'power.set', '--enabled', 'true')
        self.cl('call', ARC, 'method.configure', '--mode', 'hws', '--start_temperature_k', '363.15', '--end_temperature_k', '493.15',
                '--step_k', '10', '--heat_rate_k_min', '2', '--wait_min', '15', '--search_min', '15', '--threshold_k_min', '0.02',
                '--max_pressure_pa', '1.4e7', '--max_rate_k_min', '50', '--iso_temperature_k', 'null', '--iso_hours', 'null',
                '--cool_to_k', '323.15', '--data_interval_s', '30')
        self.cl('call', ARC, 'test.start')
        self.cl('wait', '14h')
        res = b.host._result()
        self.assertEqual(res['phase'], 'succeeded')
        self.assertTrue(370.0 < res['exotherms'][0]['onset_temperature_k'] < 400.0)
        sph = self.w.containers['sph']
        self.assertLess(sph.mass('di_tert_butyl_peroxide'), 1e-9)                   # decomposed, booked as acetone + ethane
        n0 = 0.8e-3 / S.molar_mass('di_tert_butyl_peroxide')
        self.assertAlmostEqual(sph.mass('acetone'), 2 * n0 * S.molar_mass('acetone'), delta=1e-9)
        r = self.cl('robot', 'pick', 'sph', ok=False)                              # the module is closed after the test
        self.assertIn('MODULE_CLOSED', r.out + r.err)
        self.cl('robot', 'calorimeter', ARC, 'open')
        self.cl('robot', 'pick', 'sph')
        self.assertEqual(sph.mass('ethane'), 0.0)                                    # vented through the pressure line
        self.assertAlmostEqual(sph.vented_kg.get('ethane', 0.0), n0 * S.molar_mass('ethane'), delta=1e-9)
        self.assertIsNone(b.host.sample)


class TAMChannel(Base):
    IIDS = (TAM,)

    def test_world_ampoule_heat_flow(self):
        b = self.w.bridges[TAM]
        self.new('amp', 'labware.agilent_hs_vial_20ml', 'analysis_pad:P2', {'aibn': 0.1e-3, 'toluene': 1.9e-3}, cap='off', dissolved=('aibn',))
        self.cl('robot', 'goto', 'analysis')
        self.cl('run', TAM, 'power', 'on')
        self.cl('run', TAM, 'set-temp', '70C')
        self.cl('robot', 'pick', 'amp')
        r = self.cl('robot', 'place', '%s:sample' % TAM, ok=False)
        self.assertIn('NOT_SEALED', r.out + r.err)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'recap', 'amp')
        self.cl('robot', 'pick', 'amp')
        r = self.cl('robot', 'place', '%s:sample' % TAM, ok=False)                 # the default lab's ampoule is lowered
        self.assertIn('LIFTER_DOWN', r.out + r.err)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'calorimeter', TAM, 'raise')
        self.cl('robot', 'pick', 'amp')
        self.cl('robot', 'place', '%s:sample' % TAM)
        self.assertEqual(b.loads[-1]['template'], 'aibn_decomposition')
        self.cl('robot', 'calorimeter', TAM, 'lower')
        self.cl('run', TAM, 'wait-temp', '--max', '2h')
        self.cl('wait', '1h')
        h = b.host
        k = K.rate_constant(S.templates()['aibn_decomposition'], h._temperature(1))
        self.assertAlmostEqual(h.sample['first_order_rate_s_inv'], k, delta=0.01 * k)
        n0 = 0.1e-3 / S.molar_mass('aibn')
        P = h.read('agent')['calorimeter.indicated_w']
        self.assertAlmostEqual(P, 226100.0 * k * (n0 - h.sample['converted']), delta=0.02 * P)
        amp = self.w.containers['amp']
        self.assertAlmostEqual(amp.mass('aibn'), 0.1e-3 - h.sample['converted'] * S.molar_mass('aibn'), delta=1e-10)
        self.assertGreater(amp.mass('tetramethylsuccinonitrile'), 0.0)
        r = self.cl('robot', 'pick', 'amp', ok=False)
        self.assertIn('LIFTER_DOWN', r.out + r.err)
        self.cl('robot', 'calorimeter', TAM, 'raise')
        self.cl('robot', 'pick', 'amp')
        self.assertIsNone(h.sample)


class SX20StoppedFlow(Base):
    IIDS = (SX,)

    def test_reagent_pair_and_shot(self):
        b = self.w.bridges[SX]
        V = 0.1e-3
        self.new('dcpip_r', BOTTLE100, 'analysis_pad:P1', {'water': 0.1, 'dcpip': 0.08e-3 * V * 1e3 * S.molar_mass('dcpip'),
                                                         'oxalic_acid': 0.2 * V * 1e3 * S.molar_mass('oxalic_acid')}, dissolved=('dcpip', 'oxalic_acid'))
        self.new('aa_r', BOTTLE100, 'analysis_pad:P2', {'water': 0.1, 'ascorbic_acid': 2e-3 * V * 1e3 * S.molar_mass('ascorbic_acid'),
                                                      'oxalic_acid': 0.2 * V * 1e3 * S.molar_mass('oxalic_acid')}, dissolved=('ascorbic_acid', 'oxalic_acid'))
        self.cl('robot', 'goto', 'analysis')
        for sy, src, port in (('sx_syringe_1', 'dcpip_r', 'reservoir_a'), ('sx_syringe_2', 'aa_r', 'reservoir_b')):
            self.cl('robot', 'uncap', src)
            self.cl('robot', 'pipette', '--from', src, '--to', sy, '--volume', '5mL')
            self.cl('robot', 'pick', sy)
            self.cl('robot', 'place', '%s:%s' % (SX, port))
        ld = b.loads[-1]
        self.assertEqual((ld['absorber'], ld['partner'], ld['template']), ('dcpip', 'ascorbic_acid', 'ascorbic_acid_dcpip_reduction'))
        c_aa = b._conc(self.w.containers['sx20_drive_b'], 'ascorbic_acid') * 0.5
        k2 = K.rate_constant(S.templates()['ascorbic_acid_dcpip_reduction'], self.w.ambient_K)
        self.assertAlmostEqual(ld['args']['k1_s_inv'], k2 * c_aa, places=6)
        self.cl('run', SX, 'power', 'off')
        self.cl('run', SX, 'method', 'mode=absorbance', 'wavelength=520nm', 'path=10mm', 'time=0.2s', 'points=101')
        self.cl('run', SX, 'power', 'on')
        self.cl('run', SX, 'measure', '--wait')
        r = self.cl('run', SX, 'analyze', 'kinetics', '--json')
        self.assertAlmostEqual(json.loads(r.out)['result']['k_s_inv'], k2 * c_aa, delta=1e-3 * k2 * c_aa)
        waste = self.w.containers['sx20_waste']
        self.assertAlmostEqual(waste.liquid_volume_phase_m3(), 140e-9, delta=2e-9)    # the stop volume left the drive syringes
        # a repeat shot from the same load (runtime 1.0.3: no flush after every shot - manual p.30, p.44): same rate constant,
        # one more stop volume to waste, no reload booked
        n_loads = len(b.loads)
        self.cl('run', SX, 'measure', '--wait')
        r = self.cl('run', SX, 'analyze', 'kinetics', '--json')
        self.assertAlmostEqual(json.loads(r.out)['result']['k_s_inv'], k2 * c_aa, delta=2e-3 * k2 * c_aa)
        self.assertAlmostEqual(waste.liquid_volume_phase_m3(), 280e-9, delta=4e-9)
        self.assertEqual(len(b.loads), n_loads)
        self.cl('robot', 'pick', 'sx_syringe_2')                                     # a reload still works (a new solution on B)
        self.cl('robot', 'place', 'calorimetry_tray:K6')
        self.cl('robot', 'pick', 'sx_syringe_2')
        self.cl('robot', 'place', '%s:reservoir_b' % SX)
        self.cl('run', SX, 'measure', '--wait')
        self.assertEqual(len(b.shots), 3)


if __name__ == '__main__':
    unittest.main()
