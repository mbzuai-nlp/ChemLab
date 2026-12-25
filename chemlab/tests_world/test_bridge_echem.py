"""The electrochemistry bridges (chemlab/world/bridges_echem.py): Gamry Reference 620 cell stand, Pine WaveVortex 10
RRDE driven by the Gamry, IKA ElectraSyn 2.0 world cell + Faraday chemistry, CHI 440C EQCM plating, CHI 920D SECM solution - what the
manuals imply is refused, and what the runtimes measure follows what is in the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_echem      (about 1 min)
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
from chemlab.world import echem as E                       # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

GAMRY, PINE, ESYN, EQCM, SECM = 'gamry_reference620', 'pine_wavevortex10', 'ika_electrasyn2', 'ch_chi440c', 'ch_chi920d'
F = 96485.33212


def make_lab(ids):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_echem_'), cfg, sandbox=False)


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

    def add(self, cid, type_id, where, masses, dissolved=(), cap=None):
        c = self.w.new_container(cid, type_id, self.w.parse_location(where), label=cid, masses=masses, cap=cap)
        if dissolved:
            c.info['dissolved'] = set(dissolved)
        return c

    def call_json(self, *a):
        r = self.cl(*a, '--json')
        return json.loads(r.out)


def fc_solution(ml, mm, electrolyte=True):
    v = ml * 1e-6
    m = {'acetonitrile': v * 787.0, 'ferrocene': mm * v * S.molar_mass('ferrocene')}
    if electrolyte:
        m['tetraethylammonium_tetrafluoroborate'] = 100.0 * v * S.molar_mass('tetraethylammonium_tetrafluoroborate')
    return m


class Gamry(Base):
    IDS = (GAMRY,)

    def setUp(self):
        self.cl('robot', 'goto', 'analysis')

    def mount(self, cell):   # the cell onto the pedestal under the raised top, the top with its electrodes down onto it
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'place', '%s:cell' % GAMRY)
        self.cl('robot', 'lower-top', GAMRY)

    def unmount(self, cell, back='analysis_pad:P5'):
        self.cl('robot', 'raise-top', GAMRY)
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'place', back)

    def cv(self):
        r = self.call_json('call', GAMRY, 'electrochem.template_cv', '--e_start_v', '0.0', '--e_vertex_v', '0.8', '--scan_rate_v_s', '0.1')
        return r.get('result') or {}

    def test_ferrocene_cv_electrolyte_leads_and_time(self):
        # world-text-3: the stand is a CHI220 simple cell stand and takes only its glass cell (CHI222, 25 x 40 mm)
        self.add('beaker_x', 'labutopia.beaker_100ml', 'analysis_pad:P3', fc_solution(15, 2.0))
        self.cl('robot', 'pick', 'beaker_x')
        self.cl('robot', 'place', '%s:cell' % GAMRY, ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.add('fc_a', 'labware.chi_chi222_glass_cell', 'analysis_pad:P1', fc_solution(10, 2.0))
        self.add('fc_b', 'labware.chi_chi222_glass_cell', 'analysis_pad:P2', fc_solution(10, 2.0, electrolyte=False))
        # the three electrodes start mounted in the stand's cell top, which stands raised; it does not come down on the bare pedestal
        self.assertEqual({e: self.w.containers[e].location for e in ('electrode_gc_1', 'electrode_sce_1', 'electrode_pt_1')},
                         {'electrode_gc_1': {'instrument': GAMRY, 'slot': 'port_1'}, 'electrode_sce_1': {'instrument': GAMRY, 'slot': 'port_2'},
                          'electrode_pt_1': {'instrument': GAMRY, 'slot': 'port_3'}})
        self.cl('robot', 'lower-top', GAMRY, ok=False, code='NO_CELL')
        self.mount('fc_a')
        self.cl('run', GAMRY, 'power', 'on')
        # wrong leads: reference lead on the Pt wire -> no cell for the runtime
        self.cl('run', GAMRY, 'connect', 'working=electrode_gc_1', 'reference=electrode_pt_1', 'counter=electrode_sce_1', 'cell=fc_a')
        self.cl('call', GAMRY, 'electrochem.template_cv', '--e_start_v', '0.0', '--e_vertex_v', '0.8', '--scan_rate_v_s', '0.1', ok=False)
        self.cl('run', GAMRY, 'connect', 'working=electrode_gc_1', 'reference=electrode_sce_1', 'counter=electrode_pt_1', 'cell=fc_a')
        t0 = self.lab.backend.now()
        res = self.cv()
        self.assertAlmostEqual(res['half_wave_potential_v'], 0.40, delta=0.005)       # Fc+/Fc E1/2 in MeCN vs SCE (library record)
        self.assertLess(res['peak_separation_v'], 0.085)
        self.assertIsNone(res['randles_sevcik_peak_current_a'])                        # evaluator only (runtime 1.1.3)
        ip = res['anodic_peak']['current_a']
        self.assertAlmostEqual(self.lab.backend.now() - t0, 16.0, delta=0.5)           # 2 x 0.8 V / 0.1 V/s on the lab clock
        # the cell top must go up before the cell comes off; raised, the electrodes are out of the solution: no cell for the runtime
        self.cl('robot', 'pick', 'fc_a', ok=False, code='TOP_DOWN')
        self.cl('robot', 'raise-top', GAMRY)
        self.cl('call', GAMRY, 'electrochem.template_cv', '--e_start_v', '0.0', '--e_vertex_v', '0.8', '--scan_rate_v_s', '0.1', ok=False)
        self.cl('robot', 'lower-top', GAMRY)
        self.assertAlmostEqual(self.cv()['anodic_peak']['current_a'], ip, delta=0.02 * abs(ip))
        self.unmount('fc_a')
        # without supporting electrolyte: R_u at the MOhm ceiling, no peaks, tiny currents
        self.mount('fc_b')
        self.cl('run', GAMRY, 'connect', 'working=electrode_gc_1', 'reference=electrode_sce_1', 'counter=electrode_pt_1', 'cell=fc_b')
        res = self.cv()
        self.assertIsNone(res['anodic_peak'])
        self.assertLess(max(abs(p['current_a']) for p in res['curve']), 0.05 * ip)
        note = [n for n in self.w.bridges[GAMRY].notes if n.get('loaded')][-1]
        self.assertTrue(note['ru_clamped'])
        self.unmount('fc_b', 'analysis_pad:P6')
        # the ferrocene is not used up by a CV (stated)
        self.assertAlmostEqual(self.w.containers['fc_a'].mass('ferrocene'), fc_solution(10, 2.0)['ferrocene'], delta=1e-12)
        # no cell in the stand: the template cell is taken out
        self.assertIsNone(self.w.bridges[GAMRY]._rt_inst().get('template_cell'))


def cu_bath(ml, mm, acid_mm=100.0):
    v = ml * 1e-6
    return {'water': v * 998.0, 'copper_sulfate': mm * v * S.molar_mass('copper_sulfate'),
            'sulfuric_acid': acid_mm * v * S.molar_mass('sulfuric_acid')}


class PineLevich(Base):
    IDS = (GAMRY, PINE)

    def test_levich_current_driven_by_the_gamry(self):
        cu = 4.0
        self.add('cu_cell', 'labware.pine_rrpg022_rde_cell', 'analysis_pad:P1', cu_bath(40, cu), dissolved=('copper_sulfate',))
        self.add('cu_beaker', 'labutopia.beaker_100ml', 'analysis_pad:P2', cu_bath(40, cu), dissolved=('copper_sulfate',))
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'rrde_tip_1')
        self.cl('robot', 'place', '%s:shaft' % PINE, ok=False, code='WINDOW_DOWN')      # the window down (p.28/p.30)
        self.cl('run', PINE, 'open')
        self.cl('run', PINE, 'power', 'on')
        self.cl('robot', 'place', '%s:shaft' % PINE, ok=False, code='POWER_ON')          # rotator off to change a tip (p.28)
        self.cl('run', PINE, 'power', 'off')
        self.cl('robot', 'place', '%s:shaft' % PINE, ok=False, code='HEAD_DOWN')         # the motor unit up first: no room under it
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'raise-probe', PINE)
        self.cl('robot', 'pick', 'rrde_tip_1')
        self.cl('robot', 'place', '%s:shaft' % PINE)
        self.cl('robot', 'pick', 'cu_beaker')                  # a beaker stands on the mat but has no port for an electrode
        self.cl('robot', 'place', '%s:cell' % PINE)
        self.cl('robot', 'pick', 'electrode_agcl_1')
        self.cl('robot', 'place', '%s:port_1' % PINE, ok=False, code='NO_PORT')
        self.cl('robot', 'place', 'rde_tray:T1')
        self.cl('robot', 'pick', 'cu_beaker')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'pick', 'cu_cell')
        self.cl('robot', 'place', '%s:cell' % PINE)
        for e, p in (('electrode_agcl_1', 'port_1'), ('electrode_ptcoil_1', 'port_2')):
            self.cl('robot', 'pick', e)
            self.cl('robot', 'place', '%s:%s' % (PINE, p))
        self.cl('robot', 'lower-probe', PINE)                  # the tip into the solution
        self.cl('run', PINE, 'close')
        self.cl('run', PINE, 'power', 'on')

        def acquire(rpm):
            self.cl('run', PINE, 'rotate', '%drpm' % rpm)
            self.cl('wait', '5')
            self.cl('run', PINE, 'start', '--time', '3s', '--interval', '1s')
            self.cl('run', PINE, 'wait')
            d = self.call_json('call', PINE, 'process.measure')
            return d['result']['points'][-1]['disk_current_a']

        i_oc = acquire(900)                                    # the potentiostat holds nothing: open circuit
        self.assertAlmostEqual(i_oc, 0.0, delta=1e-8)
        self.cl('run', GAMRY, 'power', 'on')
        self.cl('run', GAMRY, 'connect', 'working=rrde_tip_1', 'reference=electrode_agcl_1', 'counter=electrode_ptcoil_1', 'cell=cu_cell')
        self.assertAlmostEqual(E.electrode_reference_vs_she(self.w, self.w.containers['electrode_agcl_1']), 0.199)      # Pine RREF0021 page
        self.assertAlmostEqual(E.electrode_reference_vs_she(self.w, self.w.containers['electrode_sce_1']), 0.241)       # CHI150 sheet, as before
        self.cl('run', GAMRY, 'technique', 'ca', '--potential', '-0.5V', '--time', '200s', '--interval', '1s')
        self.cl('run', GAMRY, 'start')
        A, D, nu = math.pi * 0.0025 ** 2, 7.33e-10, E.WATER_NU_M2_S
        for rpm in (400, 1600):
            i = acquire(rpm)
            om = rpm * 2 * math.pi / 60
            levich = 0.620 * 2 * F * A * D ** (2 / 3) * om ** 0.5 * nu ** (-1 / 6) * cu
            self.assertAlmostEqual(-i / levich, 1.0, delta=0.02, msg=(rpm, i, levich))
        self.assertGreater(self.w.containers['rrde_tip_1'].mass('copper'), 0.0)        # plated copper on the disk
        self.assertLess(self.w.containers['cu_cell'].mass('copper_sulfate'), cu_bath(40, cu)['copper_sulfate'])


class PineShallowAndLook(Base):
    IDS = (GAMRY, PINE)

    def test_shallow_cell_is_not_measurable_and_look_says_why(self):
        self.add('cu_small', 'labutopia.beaker_100ml', 'analysis_pad:P1', cu_bath(20, 5.0), dissolved=('copper_sulfate',))
        self.cl('robot', 'goto', 'analysis')
        self.cl('run', PINE, 'open')
        self.cl('robot', 'raise-probe', PINE)
        self.cl('robot', 'pick', 'rrde_tip_1')
        self.cl('robot', 'place', '%s:shaft' % PINE)
        self.cl('robot', 'pick', 'cu_small')
        r = self.cl('robot', 'place', '%s:cell' % PINE)
        self.assertIn('no measurable solution under the tip', r.out)            # 20 mL in a 100 mL beaker: 8 mm of liquid
        look = self.cl('robot', 'look', PINE).out
        self.assertIn('the potentiostat working lead is not on the tip', look)
        self.assertIn('the tip does not reach', look)
        look = self.cl('robot', 'look', GAMRY).out
        self.assertIn('the default set-up cell', look)                          # the default lab's cell until a world cell comes in
        self.cl('run', GAMRY, 'connect', 'working=rrde_tip_1', 'reference=electrode_sce_1', 'counter=electrode_pt_1', 'cell=cu_small')
        self.assertIn('drives the rotating disk', self.cl('robot', 'look', GAMRY).out)
        self.assertIsNone(self.w.bridges[GAMRY]._rt_inst().get('template_cell'))   # the potentiostat now works on the rotator cell


class ElectraSyn(Base):
    IDS = (ESYN,)

    def test_silver_plating_to_a_charge(self):
        mmol, v = 0.4, 8e-6
        stock = {'water': 3 * v * 998.0, 'silver_nitrate': 3 * mmol * 1e-3 * S.molar_mass('silver_nitrate'),
                 'nitric_acid': 3 * 0.01 * 1000 * v * S.molar_mass('nitric_acid')}
        self.add('ag_stock', 'labware.duran_gl45_100ml_clear', 'hood_pad:P1', stock, dissolved=('silver_nitrate',), cap='off')
        self.cl('robot', 'goto', 'fume_hood')
        # world-text-3: IKA OI p.14 order - electrodes into the vial's lid while it is off, the lid on, the vial in
        self.cl('robot', 'pick', 'electrasyn_vial_1')
        self.cl('robot', 'place', 'hood_pad:P2')
        self.cl('robot', 'pick', 'electrode_graphite_1')
        self.cl('robot', 'place', 'electrasyn_vial_1:we', ok=False, code='LID_ON')
        self.cl('robot', 'place', '%s:we' % ESYN, ok=False, code='UNKNOWN_SLOT')       # the instrument has no lid positions now
        self.cl('robot', 'place', 'hood_pad:P3')
        self.cl('robot', 'uncap', 'electrasyn_vial_1')
        self.cl('robot', 'pipette', '--from', 'ag_stock', '--to', 'electrasyn_vial_1', '--volume', '8mL')
        self.cl('robot', 'pick', 'ag_stock')
        self.cl('robot', 'place', 'electrasyn_vial_1:we', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'hood_pad:P1')
        for e, p in (('electrode_graphite_1', 'we'), ('electrode_graphite_2', 'ce')):
            self.cl('robot', 'pick', e)
            self.cl('robot', 'place', 'electrasyn_vial_1:%s' % p)
        self.assertEqual(self.w.containers['electrode_graphite_1'].where(), 'electrasyn_vial_1:we')
        self.cl('robot', 'recap', 'electrasyn_vial_1')
        self.cl('robot', 'pick', 'electrasyn_vial_1')
        self.cl('robot', 'place', '%s:vial' % ESYN)
        st = self.lab.backend.evaluator_read(ESYN, ['cap.lift_m'])['observations']
        self.assertLess(st['cap.lift_m']['value'], 0.01)                                # the lid's contacts in the head
        vial = self.w.containers['electrasyn_vial_1']
        mol = vial.mass('silver_nitrate') / S.molar_mass('silver_nitrate')
        q = round(0.5 * mol * F, 3)
        self.cl('call', ESYN, 'method.configure', '--mode', 'constant_current', '--current_a', '0.05', '--cell_voltage_v', '4.0',
                '--voltage_limit_v', '10.0', '--stop_by', 'charge', '--duration_s', '360000', '--charge_target_c', '%.3f' % q)
        self.cl('run', ESYN, 'stir', '600rpm')
        self.cl('run', ESYN, 'start')
        self.cl('run', ESYN, 'wait')
        ag = self.w.containers['electrode_graphite_1'].mass('silver')
        self.assertAlmostEqual(ag, q / F * S.molar_mass('silver'), delta=1e-9)            # Faraday, n = 1, onto the cathode (WE)
        self.assertAlmostEqual(vial.mass('silver_nitrate') / S.molar_mass('silver_nitrate'), mol - q / F, delta=1e-9)
        self.assertEqual(self.w.containers['electrode_graphite_2'].mass('silver'), 0.0)
        # the electrode comes out of the lid with the lid off; the vial out with the stirrer stopped
        self.cl('robot', 'pick', 'electrode_graphite_1', ok=False, code='LID_ON')
        self.cl('robot', 'pick', 'electrasyn_vial_1', ok=False, code='STIRRING')
        self.cl('run', ESYN, 'stir', '0')
        self.cl('wait', '30')
        self.cl('robot', 'pick', 'electrasyn_vial_1')
        self.cl('robot', 'place', 'hood_pad:P2')
        self.cl('robot', 'uncap', 'electrasyn_vial_1')
        self.cl('robot', 'pick', 'electrode_graphite_1')
        self.cl('robot', 'place', 'hood_pad:P3')



class ElectraSynNoElectrolyte(Base):
    IDS = (ESYN,)

    def test_no_electrolyte_hits_the_voltage_limit(self):
        self.add('pure_water', 'labware.duran_gl45_100ml_clear', 'hood_pad:P2', {'water': 0.05}, cap='off')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'electrasyn_vial_2')
        self.cl('robot', 'place', 'hood_pad:P3')
        self.cl('robot', 'uncap', 'electrasyn_vial_2')
        self.cl('robot', 'pipette', '--from', 'pure_water', '--to', 'electrasyn_vial_2', '--volume', '8mL')
        for e, p in (('electrode_graphite_3', 'we'), ('electrode_graphite_4', 'ce')):
            self.cl('robot', 'pick', e)
            self.cl('robot', 'place', 'electrasyn_vial_2:%s' % p)
        self.cl('robot', 'recap', 'electrasyn_vial_2')
        self.cl('robot', 'pick', 'electrasyn_vial_2')
        self.cl('robot', 'place', '%s:vial' % ESYN)
        self.cl('call', ESYN, 'method.configure', '--mode', 'constant_current', '--current_a', '0.01', '--cell_voltage_v', '4.0',
                '--voltage_limit_v', '10.0', '--stop_by', 'time', '--duration_s', '60', '--charge_target_c', '1')
        self.cl('run', ESYN, 'start')
        self.cl('wait', '5')
        ev = self.lab.backend.evaluator_read(ESYN, ['cycle.fault', 'electrochem.charge_c'])['observations']
        self.assertEqual(ev['cycle.fault']['value'], 'voltage_limit')
        self.assertEqual(ev['electrochem.charge_c']['value'], 0.0)


class EQCMandSECM(Base):
    IDS = (EQCM, SECM)

    def test_eqcm_sauerbrey_equals_faraday(self):
        self.add('bath', 'labware.duran_gl45_100ml_clear', 'analysis_pad:P1', cu_bath(50, 50.0), dissolved=('copper_sulfate',), cap='off')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pipette', '--from', 'bath', '--to', 'eqcm_cell', '--volume', '2mL', ok=False, code='LID_CLOSED')
        self.cl('run', EQCM, 'open')
        self.cl('robot', 'pipette', '--from', 'bath', '--to', 'eqcm_cell', '--volume', '2mL')
        self.cl('run', EQCM, 'close')
        self.cl('run', EQCM, 'power', 'on')
        self.cl('wait', '5')
        self.cl('run', EQCM, 'zero')
        self.cl('run', EQCM, 'technique', 'cp', '--current', '100uA', '--time', '60s', '--interval', '1s')
        self.cl('run', EQCM, 'start')
        self.cl('run', EQCM, 'wait')
        ev = self.lab.backend.evaluator_read(EQCM, ['mass.inferred_delta_kg', 'film.true_mass_kg'])['observations']
        faraday = 100e-6 * 60 / (2 * F) * S.molar_mass('copper')
        self.assertAlmostEqual(ev['film.true_mass_kg']['value'], faraday, delta=1e-13)
        self.assertAlmostEqual(ev['mass.inferred_delta_kg']['value'] / faraday, 1.0, delta=0.01)   # Sauerbrey, 0.05 Hz counter
        self.assertAlmostEqual(self.w.containers['eqcm_cell'].mass('copper'), faraday, delta=1e-13)  # the film is in the ledger
        # a new bath on the plated crystal only after the old one is out
        self.cl('run', EQCM, 'open')
        self.cl('robot', 'pipette', '--from', 'bath', '--to', 'eqcm_cell', '--volume', '1mL', ok=False, code='FILM_ON_CRYSTAL')
        # SECM: the mediator solution goes to the runtime
        self.cl('robot', 'pipette', '--from', 'bath', '--to', 'secm_cell', '--volume', '3mL')
        n = [x for x in self.w.bridges[SECM].notes if x.get('registered')][-1]
        self.assertEqual(n['args']['substance_id'], 'cu_2_cation2')
        self.assertAlmostEqual(n['args']['concentration_mol_m3'], 50.0, delta=1.0)


if __name__ == '__main__':
    unittest.main()
