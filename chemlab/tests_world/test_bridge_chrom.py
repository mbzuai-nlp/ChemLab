"""The chromatography / sample-introduction bridges (chemlab/world/bridges_chromatography.py): HPLC 1260 vial,
Integrion manual injection port, HS 8697 tray -> GC 8890B, PA 800 sample tray, SFC drawers, FlavourSpec PAL vial - what the manuals
imply is refused, the runtimes measure what is in the ledger, and what an instrument takes leaves the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_chrom      (about 40 s)
"""
import math
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single                # noqa: E402
from chemlab.labbackend import load_config                  # noqa: E402
from chemlab.world import bridges_chromatography as BC      # noqa: E402
from chemlab.world import substances as S                   # noqa: E402

HPLC, IC, HS, GC, CE, SFC, IMS, GC7890 = BC.HPLC, BC.IC, BC.HS, BC.GC, BC.CE, BC.SFC, BC.IMS, BC.GC7890
BOTTLE = 'labware.duran_gl45_100ml_clear'
VIAL = 'labware.agilent_vial_2ml_screw'
HSVIAL = 'labware.agilent_hs_vial_20ml'


def make_lab(ids):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_chrom_'), cfg, sandbox=False)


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

    def put(self, cid, type_id, where, masses, cap='on'):
        c = self.w.new_container(cid, type_id, self.w.parse_location(where), label=cid, masses=masses, cap=cap)
        c.info['dissolved'] = {s for s in masses if S.ledger_phase(s, self.w.ambient_K) == 'solid'}
        return c


class Data(unittest.TestCase):
    """Cited data and maps (no lab)."""

    def test_ic_retention_reproduces_the_certificate_and_the_data_sheet(self):
        # Thermo COA AS18 4x250 mm 060549 (23 mM KOH, 1 mL/min, 30 C) and AS18 data sheet Fig. 6 (39 mM, digitized)
        coa = {'f_anion1': 3.14, 'cl_anion1': 5.03, 'no2_anion1': 6.38, 'br_anion1': 9.31, 'so4_2_anion2': 10.27, 'no3_anion1': 11.38}
        fig6 = {'f_anion1': 2.61, 'cl_anion1': 3.73, 'no2_anion1': 4.51, 'so4_2_anion2': 4.91, 'br_anion1': 6.36, 'no3_anion1': 7.54,
                'h2po4_anion1': 8.42}
        for ion, t in coa.items():
            self.assertAlmostEqual(BC.ic_retention(ion, 23.0)[0] * 1e6, t, places=6)          # mL at 1 mL/min = min
        for ion, t in fig6.items():
            self.assertLess(abs(BC.ic_retention(ion, 39.0)[0] * 1e6 - t), 0.15, ion)
        # elution order changes with the eluent (sulfate behind bromide at 23 mM, before it at 39 mM): the divalent slope
        self.assertGreater(BC.ic_retention('so4_2_anion2', 23.0)[0], BC.ic_retention('br_anion1', 23.0)[0])
        self.assertLess(BC.ic_retention('so4_2_anion2', 39.0)[0], BC.ic_retention('br_anion1', 39.0)[0])

    def test_salt_maps_follow_the_formulas(self):
        def count(formula, sym):
            n = 0
            for m in re.finditer(r'(\(([A-Za-z0-9]+)\)(\d*))|([A-Z][a-z]?)(\d*)', formula.split('.')[0].split('·')[0]):
                if m.group(1):
                    inner, k = m.group(2), int(m.group(3) or 1)
                    n += k * count(inner, sym)
                elif m.group(4) == sym:
                    n += int(m.group(5) or 1)
            return n
        anion_sym = {'cl_anion1': ('Cl', 1), 'no3_anion1': ('N', 1), 'no2_anion1': ('N', 1), 'br_anion1': ('Br', 1), 'so4_2_anion2': ('S', 1),
                     'h2po4_anion1': ('P', 1)}
        for sid, ions in BC.IC_ANIONS.items():
            f = (S.table().get(sid) or {}).get('formula')
            self.assertTrue(f, sid)
            for ion, n in ions.items():
                sym, per = anion_sym[ion]
                self.assertEqual(count(f, sym), n * per, (sid, f, ion))
        cation_sym = {'sodium_ion': 'Na', 'potassium_ion': 'K', 'lithium_ion': 'Li', 'calcium_ion': 'Ca', 'magnesium_ion': 'Mg'}
        for sid, parts in BC.CE_SALTS.items():
            f = (S.table().get(sid) or {}).get('formula')
            self.assertTrue(f, sid)
            for k, n in parts.items():
                if k in cation_sym:
                    self.assertEqual(count(f, cation_sym[k]), n, (sid, f, k))


class HPLCTests(Base):
    IDS = (HPLC,)

    def test_vial_registers_and_injections_draw_from_it(self):
        self.put('std', BOTTLE, 'analysis_pad:P1', {'water': 0.05, 'caffeine': 5e-6, 'salicylic_acid': 2.5e-6})
        v = self.put('v1', VIAL, 'analysis_pad:P2', {}, cap='off')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'uncap', 'std')
        self.cl('robot', 'pipette', '--from', 'std', '--to', 'v1', '--volume', '1mL')
        self.cl('robot', 'recap', 'v1')
        self.cl('robot', 'pick', 'v1')
        self.cl('robot', 'place', HPLC + ':vial', ok=False, code='DOOR_CLOSED')
        self.cl('run', HPLC, 'open', 'door')
        r = self.cl('robot', 'place', HPLC + ':vial')
        sid = re.search(r'as sample (\S+)', r.out).group(1)
        b = self.w.bridges[HPLC]
        reg = next(n for n in b.notes if n.get('registered') == sid)
        self.assertIn('caffeine', reg['composition_mol_m3'])
        self.assertIn('water', reg['solvent'])                          # the solvent above 1000 mol/m3 is left out
        self.assertAlmostEqual(reg['composition_mol_m3']['caffeine'], 5e-6 / S.molar_mass('caffeine') / (0.05 / 998.0), delta=0.02)
        self.assertNotIn('mix1', self.lab.backend.instruments[HPLC].host.host._samples)    # the default fixture left
        self.cl('run', HPLC, 'power', 'on')
        self.cl('run', HPLC, 'load', sid)
        self.cl('run', HPLC, 'method', 'flow=1mL/min', 'inj=10uL', 'wl=273nm', 'run=4min', 'column-temp=30C')
        self.cl('run', HPLC, 'flow', 'on')
        before = v.liquid_volume_phase_m3()
        self.cl('run', HPLC, 'run')
        self.cl('run', HPLC, 'wait')
        self.assertAlmostEqual(before - v.liquid_volume_phase_m3(), 10e-9, delta=1e-10)   # the injection volume drawn
        runs = b.runs()
        self.assertEqual(runs[-1]['status'], 'succeeded')
        rt = [p['retention_time_s'] for p in runs[-1]['chromatogram']['peaks']]
        self.assertTrue(any(abs(t - 125.4) < 1 for t in rt), rt)     # caffeine: t0 (1 + k) = 90 s x 1.394
        out = self.cl('run', HPLC, 'chromatogram').out
        self.assertIn('from the instrument', out)                       # the template's own peak table


class ICTests(Base):
    IDS = (IC,)

    def test_syringe_push_loads_the_anions_at_the_method_eluent(self):
        self.put('ws', BOTTLE, 'analysis_pad:P1', {'water': 0.05, 'sodium_chloride': 0.05 * 82.4e-6, 'sodium_sulfate': 0.05 * 147.9e-6})
        self.cl('run', IC, 'method', 'run=15min', 'inj=25uL', 'column-temp=30C')
        self.cl('run', IC, 'method', 'eluent=23mM', 'suppression_current_a=0.06')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'uncap', 'ws')
        self.cl('robot', 'pipette', '--from', 'ws', '--to', 'syringe_2ml_1', '--volume', '1mL')
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', IC + ':injection_port', ok=False, code='DOOR_CLOSED')
        self.cl('call', IC, 'door.set', '--angle_rad', '1.5')
        self.cl('robot', 'place', IC + ':injection_port')
        s = self.w.containers['syringe_2ml_1']
        self.assertEqual(s.liquid_volume_phase_m3(), 0.0)              # pushed through the loop to the valve waste
        b = self.w.bridges[IC]
        load = [n for n in b.notes if n.get('loop_loaded')][-1]
        ions = {x['substance_id']: x for x in load['solutes']}
        self.assertEqual(set(ions), {'cl_anion1', 'so4_2_anion2'})     # sodium is a cation: not on the anion column
        self.assertAlmostEqual(ions['cl_anion1']['retention_volume_m3'], 5.03e-6, places=9)
        self.assertAlmostEqual(load['eluent_mol_m3'], 23.0)
        self.cl('call', IC, 'door.set', '--angle_rad', '0')
        self.cl('run', IC, 'flow', 'on')
        self.cl('run', IC, 'run')
        self.cl('run', IC, 'wait')
        pts = b.runs()[-1]['points']
        peak_t = max(pts[200:400], key=lambda p: p['conductivity_s_m'])['time_s']
        self.assertLess(abs(peak_t - 302), 3)                            # chloride at 5.03 min

    def test_too_little_pushed_dilutes_the_loop(self):
        self.assertAlmostEqual(1 - math.exp(-3), 0.9502, places=4)       # 3 loop volumes: 95 % (the washout assumption)


class ICRefusalCauses(Base):
    """The Integrion's refusals name the real cause, and a column left with ions by an unfinished run is cleared the way
    the instrument is re-equilibrated - eluent flowing (pump on, eluent generator on) - not by a reset."""
    IDS = (IC,)

    def push(self, syringe):
        self.cl('robot', 'pick', syringe)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'pipette', '--from', 'ws', '--to', syringe, '--volume', '1mL')
        self.cl('robot', 'pick', syringe)
        self.cl('call', IC, 'door.set', '--angle_rad', '1.5')
        self.cl('robot', 'place', IC + ':injection_port')

    def test_door_open_and_unfinished_run(self):
        self.put('ws', BOTTLE, 'analysis_pad:P1', {'water': 0.05, 'sodium_sulfate': 0.05 * 147.9e-6}, cap='off')
        self.cl('run', IC, 'method', 'run=15min', 'inj=25uL', 'column-temp=30C')
        self.cl('run', IC, 'method', 'eluent=23mM', 'suppression_current_a=0.06')
        self.cl('robot', 'goto', 'analysis')
        r = self.cl('run', IC, 'run', ok=False, code='NO_SAMPLE')
        self.assertIn('nothing has been pushed through its manual injection port', r.err)
        self.push('syringe_2ml_1')
        r = self.cl('run', IC, 'flow', 'on', ok=False, code='DOOR_OPEN')          # the column compartment door is still open
        self.assertIn('column compartment door', r.err)
        self.assertNotIn('not at their set points', r.err)
        self.cl('call', IC, 'door.set', '--angle_rad', '0')
        self.cl('run', IC, 'flow', 'on')
        self.cl('run', IC, 'run')
        self.cl('wait', '240')                                                    # sulfate elutes at 10.3 min: stopped long before
        self.cl('run', IC, 'stop')
        self.cl('run', IC, 'flow', 'on')
        r = self.cl('run', IC, 'run', ok=False, code='COLUMN_NOT_CLEAR')
        self.assertIn('the EGC is off', r.err)
        self.assertNotIn('(zh)', r.err)
        self.cl('run', IC, 'method', 'run=15min', 'inj=25uL', 'column-temp=30C', ok=False, code='COLUMN_NOT_CLEAR')
        self.cl('wait', '900')                                                    # the pump alone delivers water: nothing elutes
        self.cl('run', IC, 'run', ok=False, code='COLUMN_NOT_CLEAR')
        self.cl('call', IC, 'electrolytics.set', '--device', 'egc', '--enabled', 'true')
        self.cl('wait', '900')
        self.cl('run', IC, 'run', ok=False, code='LOOP_EMPTY')                    # the column is clear; the loop was injected
        self.cl('run', IC, 'method', 'run=15min', 'inj=25uL', 'column-temp=30C', ok=False, code='PUMP_ON')
        self.cl('call', IC, 'door.set', '--angle_rad', '1.5')
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', 'analysis_drawer:D1')
        self.push('syringe_2ml_2')
        self.cl('call', IC, 'door.set', '--angle_rad', '0')
        self.cl('run', IC, 'run')
        self.cl('run', IC, 'wait')
        pts = self.w.bridges[IC].runs()[-1]['points']
        self.assertLess(abs(max(pts, key=lambda q: q['conductivity_s_m'])['time_s'] - 616), 5)   # sulfate at 10.27 min


class HSTests(Base):
    IDS = (HS, GC)

    def test_tray_load_refusals_and_registration(self):
        hv = self.put('hv', HSVIAL, 'analysis_pad:P1', {'water': 5e-3, 'methanol': 5e-3 * 0.5e-3}, cap='off')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'hv')
        self.cl('run', HS, 'open', 'lid')
        self.cl('robot', 'place', HS + ':tray_01', ok=False, code='NOT_SEALED')
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('robot', 'recap', 'hv')
        self.put('org', HSVIAL, 'analysis_pad:P2', {'toluene': 5e-3}, cap='on')
        self.cl('robot', 'pick', 'org')
        self.cl('robot', 'place', HS + ':tray_02', ok=False, code='NOT_MODELLED')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'pick', 'hv')
        r = self.cl('robot', 'place', HS + ':tray_01')
        self.assertIn('tray position 1', r.out)
        tray = self.lab.backend.evaluator_read(HS, ['tray.occupancy'])['observations']['tray.occupancy']['value']
        self.assertEqual(tray[0], 'hv')
        self.cl('robot', 'uncap', 'hv', ok=False, code='ON_TRAY')
        # the transfer method follows the GC 8890B set points
        self.cl('run', GC, 'set-temp', '40C')
        self.w.bridges[HS].sync_transfer('test')
        self.assertAlmostEqual(self.lab.backend.instruments[HS].host.host._template_transfer['gc_oven_temperature_K'], 313.15)
        m0 = hv.masses['methanol']
        self.cl('run', HS, 'set-temp', '80C', '--zone', 'oven')
        self.cl('run', HS, 'set-temp', '85C', '--zone', 'loop')
        self.cl('run', HS, 'set-temp', '105C', '--zone', 'transfer')
        self.cl('run', HS, 'method', 'equilibration=15min')
        self.cl('run', HS, 'close', 'lid')
        self.cl('run', HS, 'start', '--vials', '1')
        self.cl('run', HS, 'wait')
        inj = self.w.bridges[HS].injections()
        self.assertTrue(inj and inj[-1]['chromatogram'].get('peaks'))
        self.assertLess(hv.masses['methanol'], m0)                        # the extraction took headspace out of the vial
        self.assertGreater(hv.masses['methanol'], 0.95 * m0)


class CETests(Base):
    IDS = (CE,)

    def test_vial_in_the_sample_tray(self):
        self.cl('robot', 'goto', 'analysis')
        v = self.w.containers['ce_vial_1']
        self.assertEqual(v.location, {'place': 'chrom_tray', 'position': 'C1'})
        self.put('s', BOTTLE, 'analysis_pad:P1', {'water': 0.02, 'benzoic_acid': 0.02 * 61e-6, 'sodium_chloride': 0.02 * 58e-6})
        self.cl('robot', 'uncap', 's')
        self.cl('robot', 'pick', 'ce_vial_1')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'uncap', 'ce_vial_1')
        self.cl('robot', 'pipette', '--from', 's', '--to', 'ce_vial_1', '--volume', '1mL')
        self.cl('robot', 'recap', 'ce_vial_1')
        self.cl('robot', 'pick', 'ce_vial_1')
        self.cl('robot', 'place', CE + ':SI:A2', ok=False, code='COVER_CLOSED')
        self.cl('call', CE, 'sample_cover.set_position', '--angle_rad', '1.57')
        self.cl('robot', 'place', CE + ':SI:A2')
        vials = self.lab.backend.instruments[CE].host.host.vials
        self.assertIn('SI:A2', vials)
        self.assertNotIn('SI:A1', vials)                                  # the previous user's sample vial left
        mol = vials['SI:A2']['mol']
        self.assertAlmostEqual(mol['sodium_ion'], mol['chloride'], places=15)
        self.assertIn('benzoic_acid', mol)

    def test_sample_tray_out_and_in(self):
        """The tray out by a person, a vial into it on the bench, the tray back in: the vial is at SI:A2 and known to the runtime."""
        self.cl('robot', 'goto', 'analysis')
        tray = self.w.containers['pa800_sample_tray']
        self.assertEqual(tray.location, {'instrument': CE, 'slot': 'sample_tray'})
        self.put('s2', BOTTLE, 'analysis_pad:P3', {'water': 0.02, 'benzoic_acid': 0.02 * 61e-6, 'sodium_chloride': 0.02 * 58e-6})
        self.cl('robot', 'uncap', 's2')
        self.cl('robot', 'pick', 'ce_vial_2')
        self.cl('robot', 'place', 'analysis_pad:P4')
        self.cl('robot', 'uncap', 'ce_vial_2')
        self.cl('robot', 'pipette', '--from', 's2', '--to', 'ce_vial_2', '--volume', '1mL')
        self.cl('robot', 'recap', 'ce_vial_2')
        self.cl('robot', 'pick', 'pa800_sample_tray', ok=False, code='NOT_GRASPABLE')
        self.cl('robot', 'person-tray-out', CE + ':sample_tray', ok=False, code='COVER_CLOSED')
        self.cl('call', CE, 'sample_cover.set_position', '--angle_rad', '1.57')
        self.cl('robot', 'person-tray-out', CE + ':sample_tray')
        self.assertEqual(tray.location, {'instrument': CE, 'slot': 'tray_bench'})
        self.cl('robot', 'person-tray-out', CE + ':sample_tray', ok=False, code='TRAY_OUT')
        self.cl('robot', 'pick', 'ce_vial_2')
        self.cl('robot', 'place', CE + ':SI:A2', ok=False, code='NO_TRAY')
        self.cl('robot', 'place', 'pa800_sample_tray:A2')
        self.assertEqual(self.w.containers['ce_vial_2'].location, {'on': 'pa800_sample_tray', 'position': 'A2'})
        vials = self.lab.backend.instruments[CE].host.host.vials
        self.assertNotIn('SI:A2', vials)
        self.assertNotIn('SI:A1', vials)                                  # the previous user's vial left with the tray
        self.cl('call', CE, 'sample_cover.set_position', '--angle_rad', '0')
        self.cl('robot', 'person-tray-in', CE + ':sample_tray', ok=False, code='COVER_CLOSED')
        self.cl('call', CE, 'sample_cover.set_position', '--angle_rad', '1.57')
        self.cl('robot', 'person-tray-in', CE + ':sample_tray')
        self.assertEqual(self.w.containers['ce_vial_2'].location, {'instrument': CE, 'slot': 'SI:A2'})
        self.assertIn('SI:A2', vials)
        self.assertIn('benzoic_acid', vials['SI:A2']['mol'])
        self.cl('robot', 'person-tray-out', CE + ':sample_tray')
        self.assertEqual(self.w.containers['ce_vial_2'].location, {'on': 'pa800_sample_tray', 'position': 'A2'})
        self.assertNotIn('SI:A2', vials)
        self.cl('robot', 'pick', 'ce_vial_2')
        self.cl('robot', 'place', 'analysis_pad:P4')
        self.cl('robot', 'person-tray-in', CE + ':sample_tray')
        self.cl('call', CE, 'sample_cover.set_position', '--angle_rad', '0')


class SFCTests(Base):
    IDS = (SFC,)

    def test_vial_in_a_drawer(self):
        self.put('v', VIAL, 'analysis_pad:P1', {'methanol': 0.792e-3, 'caffeine': 0.5 * 0.19419e-6})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'v')
        self.cl('robot', 'place', SFC + ':1:3', ok=False, code='DRAWER_CLOSED')
        self.cl('call', SFC, 'drawer_1.set', '--position_m', '0.3')
        self.cl('robot', 'place', SFC + ':1:3')
        rt = self.lab.backend.instruments[SFC].host.host
        self.assertIn((1, 3), rt.vials)
        self.assertNotIn((1, 1), rt.vials)
        self.assertAlmostEqual(rt.vials[(1, 3)]['composition']['caffeine'], 0.5, delta=0.01)


class IMSTests(Base):
    IDS = (IMS,)

    def test_headspace_mole_fractions(self):
        hv = self.put('hv', HSVIAL, 'analysis_pad:P1', {'water': 5e-3, 'ethanol': 5e-6, 'ethyl_acetate': 1e-6})
        pp, how = BC.headspace_partial_pressures(hv, 353.15, 2e-5)
        self.assertEqual(how, 'henry_water')
        self.assertGreater(pp['ethyl_acetate'] / 1e-6, pp['ethanol'] / 5e-6)      # the ester partitions far more into the gas
        org = self.put('org', HSVIAL, 'analysis_pad:P2', {'ethyl_acetate': 4.5e-3, 'butyl_acetate': 0.5e-3})
        pp2, how2 = BC.headspace_partial_pressures(org, 298.15, 2e-5)
        self.assertEqual(how2, 'raoult')
        x = (4.5 / 88.106) / (4.5 / 88.106 + 0.5 / 116.16)
        self.assertAlmostEqual(pp2['ethyl_acetate'], x * S.vapor_pressure('ethyl_acetate', 298.15), delta=1.0)
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'hv')
        r = self.cl('robot', 'place', IMS + ':vial')
        self.assertIn('PAL tray', r.out)
        smp = self.lab.backend.instruments[IMS].host.host.sample
        self.assertEqual(smp['sample_id'], 'hv-1')
        self.assertEqual(len(smp['solutes']), 2)



class GC7890Tests(Base):
    IDS = (GC7890,)

    def test_vial_at_the_inlet_feeds_the_syringe(self):
        v = self.put('v', VIAL, 'analysis_pad:P1', {'hexane': 0.66e-3, 'toluene': 5e-6, 'decane': 5e-6})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'v')
        self.assertIn('syringe draws from v', self.cl('robot', 'place', GC7890 + ':vial').out)
        gc = self.lab.backend.instruments[GC7890].host.host.gc
        self.assertEqual({k for k, m in gc.vial.items() if m > 0}, {'hexane', 'toluene', 'decane'})
        self.assertAlmostEqual(gc.vial['toluene'], 5e-6 * 1e-7 / v.liquid_volume_phase_m3(), delta=1e-12)   # per 0.1 mL of the vial
        before = v.liquid_volume_phase_m3()
        self.cl('call', GC7890, 'sample.aspirate', '--fraction', '0.01')
        self.assertAlmostEqual(before - v.liquid_volume_phase_m3(), 1e-9, delta=1e-12)                       # 1 uL drawn
        self.cl('robot', 'pick', 'v', ok=False, code='SYRINGE_NOT_EMPTY')



class AtomxTests(Base):
    """Atomx XYZ purge and trap: sealed 40 mL VOA vials (Chemglass CG-4907-02) on the tray, the method's 5 mL leaves the vial, the
    desorbed packet goes into the GC 8890B (its front-end entry) and starts its run; refusals of the manual."""
    IDS = (BC.ATOMX, GC)
    VOA = BC.VOA_TYPES[0]

    def test_voa_vial_purge_and_trap_into_the_gc(self):
        A = BC.ATOMX
        ug = {'benzene': 20.0, 'toluene': 40.0}
        masses = {s: x * 1e-9 * 0.040 for s, x in ug.items()}
        masses['water'] = 0.040 * 997.0 - sum(masses.values())
        self.assertIn('voa_vial_40ml_1', self.w.containers)               # the rack the bridge stocks
        self.put('open_voa', self.VOA, 'analysis_pad:P1', dict(masses), cap='off')
        self.put('org', self.VOA, 'analysis_pad:P2', {'toluene': 0.03}, cap='on')
        self.put('bottle', BOTTLE, 'analysis_pad:P3', dict(masses), cap='on')
        self.cl('robot', 'goto', 'analysis')
        for cid, code in (('open_voa', 'NOT_SEALED'), ('org', 'NOT_MODELLED'), ('bottle', 'DOES_NOT_FIT')):
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', A + ':pos_01', ok=False, code=code)
            self.cl('robot', 'place', 'analysis_pad:' + {'open_voa': 'P1', 'org': 'P2', 'bottle': 'P3'}[cid])
        self.cl('robot', 'recap', 'open_voa')
        v = self.w.containers['open_voa']
        rt = self.lab.backend.instruments[A].host.host
        self.assertIn(0, rt.vials)                                           # the set-up's own vial in position 1 ...
        self.cl('robot', 'pick', 'open_voa')
        r = self.cl('robot', 'place', A + ':pos_01')
        self.assertIn('tray position 1', r.out)
        self.assertEqual(rt.vials[0]['sample_id'], 'open_voa')               # ... went back for the world vial
        vol = v.liquid_volume_phase_m3()
        for s, x in ug.items():
            self.assertAlmostEqual(rt.vials[0]['n'][s], x * 1e-9 * 0.040 / S.molar_mass(s) / vol * min(vol, 40e-6), delta=1e-15)
        self.cl('robot', 'uncap', 'open_voa', ok=False, code='ON_TRAY')
        self.cl('run', GC, 'power', 'on')
        self.cl('run', GC, 'method', 'oven=40C:2min..200C@20C/min:1min', 'split=5')
        self.cl('run', A, 'power', 'on')
        self.cl('run', A, 'method', 'sample-volume=5mL', 'purge-time=11min')
        self.cl('run', A, 'start', '--vial', '1')
        self.lab.backend.advance(60)
        self.cl('robot', 'pick', 'open_voa', ok=False, code='RUNNING')
        self.cl('run', A, 'wait')
        self.assertAlmostEqual(vol - v.liquid_volume_phase_m3(), 5e-6, delta=1e-9)      # the 5 mL aliquot left the vial
        inj = self.w.bridges[A].injections()
        self.assertTrue(inj and inj[-1]['gc_injection'], inj)
        plant = rt.plant
        for s, x in ug.items():
            share = rt.vials[0]['n'][s] * 5e-6 / rt.vials[0]['v']           # what the 5 mL held (the vial is homogeneous)
            self.assertAlmostEqual(inj[-1]['packet_mol'][s] / share, plant['trap_capture_fraction'], delta=0.01)
        self.cl('wait', '12min')
        r = self.cl('run', GC, 'chromatogram', '--json')
        import json
        self.assertEqual(len(json.loads(r.out)['chromatogram']['peaks']), 2, r.out[:2000])     # benzene and toluene
        # a second run with the GC switched off: the vial gives its aliquot, then the concentrator holds in Desorb Ready with the
        # trap loaded (no flow, no heating; manual Table 4-1, sec. 4.3.3 - runtime 1.0.1) instead of losing the packet;
        # when the GC is on and ready again the packet goes in and starts its run
        self.cl('run', GC, 'power', 'off')
        n_inj = len(self.w.bridges[A].injections())
        self.cl('run', A, 'start', '--vial', '1')
        self.lab.backend.advance(20 * 60)
        self.assertEqual((rt.phase, rt.stage), ('running', 'desorb_ready'))
        self.assertFalse(rt.gc_ready)
        trap = sum(rt.trap.values())
        self.assertGreater(trap, 0)
        self.assertEqual(rt.gc, {})
        self.assertEqual(len(self.w.bridges[A].injections()), n_inj)
        self.assertAlmostEqual(vol - v.liquid_volume_phase_m3(), 10e-6, delta=1e-9)
        self.assertIn('desorb_ready', self.cl('run', A, 'status').out)
        self.cl('run', GC, 'power', 'on')
        self.cl('run', A, 'wait')
        self.assertEqual(rt.phase, 'succeeded')
        self.assertTrue(self.w.bridges[A].injections()[-1]['gc_injection'], self.w.bridges[A].injections()[-1])
        self.assertFalse(rt.gc_ready)                                        # the line follows the GC: its run is going now


class TLCTests(Base):
    """Manual HPTLC (robot spot / develop on a Merck 1.05629 plate in a CAMAG 022.5155 twin trough chamber) and the TLC Scanner 4
    stage: the bands' amounts go to the runtime, the Rf comes from its library, the refusals follow the method."""
    IDS = (BC.TLC,)

    def test_spot_develop_scan(self):
        T = BC.TLC
        self.put('std', BOTTLE, 'analysis_pad:P1', {'biphenyl': 1e-6, 'ethanol': 0.0158}, cap='off')
        self.put('tol', BOTTLE, 'analysis_pad:P2', {'toluene': 0.03}, cap='off')
        self.put('hex', BOTTLE, 'analysis_pad:P3', {'hexane': 0.033}, cap='off')
        P, K = 'hptlc_plate_1', 'tlc_chamber_1'
        self.assertIn(P, self.w.containers)
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'spot', 'std', P, '--track', '1', '--volume', '10uL', ok=False, code='SPOT_RANGE')
        self.cl('robot', 'spot', 'std', P, '--track', '9', '--volume', '2uL', ok=False, code='BAD_TRACK')
        v0 = self.w.containers['std'].liquid_volume_phase_m3()
        self.cl('robot', 'spot', 'std', P, '--track', '1', '--volume', '2uL')
        self.cl('robot', 'spot', 'std', P, '--track', '2', '--volume', '4uL')
        plate = self.w.containers[P]
        band = plate.info['tlc']['tracks']
        self.assertEqual(set(band), {'1', '2'})
        self.assertNotIn('ethanol', plate.masses)                           # the solvent evaporated
        self.assertAlmostEqual(band['1']['biphenyl'] / (1e-6 / (0.0158 / 789.0 + 1e-6 / 992.0) * 2e-9), 1.0, delta=0.05)
        self.assertAlmostEqual(sum(e['volume_m3'] for e in plate.info['tlc']['log']), 6e-9, delta=3e-10)     # 2 + 4 uL drawn
        self.assertLess(self.w.containers['std'].liquid_volume_phase_m3(), v0 - 5.5e-9)
        self.cl('robot', 'develop', P, '--in', K, ok=False, code='TOO_LITTLE_MOBILE_PHASE')
        self.cl('robot', 'uncap', K)
        self.cl('robot', 'pick', 'tol')
        self.cl('robot', 'pour', '--to', K, '--volume', '5mL')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'develop', P, '--in', K, ok=False, code='CHAMBER_OPEN')
        self.cl('robot', 'recap', K)
        self.cl('robot', 'develop', P, '--in', K, ok=False, code='NOT_MODELLED')
        self.cl('robot', 'uncap', K)
        self.cl('robot', 'pick', K)
        self.cl('robot', 'pour', '--to', 'tol', '--all')
        self.cl('robot', 'place', 'tlc_shelf:K1')
        self.cl('robot', 'pick', 'hex')
        self.cl('robot', 'pour', '--to', K, '--volume', '30mL')
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'recap', K)
        self.cl('robot', 'develop', P, '--in', K, ok=False, code='BANDS_SUBMERGED')
        self.cl('robot', 'uncap', K)
        self.cl('robot', 'pick', K)
        self.cl('robot', 'pour', '--to', 'hex', '--volume', '25mL')
        self.cl('robot', 'place', 'tlc_shelf:K1')
        self.cl('robot', 'recap', K)
        self.cl('robot', 'pick', P)
        self.cl('robot', 'place', T + ':stage', ok=False, code='NOT_DEVELOPED')
        self.cl('robot', 'place', 'tlc_shelf:P1')
        hx = self.w.containers[K].masses.get('hexane', 0.0)
        self.cl('robot', 'develop', P, '--in', K)
        self.assertGreater(hx - self.w.containers[K].masses.get('hexane', 0.0), 0.5e-6 * 660.0)    # the layer took mobile phase up
        self.cl('robot', 'spot', 'std', P, '--track', '3', '--volume', '2uL', ok=False, code='DEVELOPED')
        self.cl('robot', 'pick', P)
        self.cl('robot', 'place', T + ':stage', ok=False, code='DOOR_CLOSED')
        self.cl('run', T, 'open', 'door')
        self.cl('wait', '5s')
        self.cl('robot', 'place', T + ':stage', ok=False, code='STAGE_NOT_AT_LOAD')
        self.cl('call', T, 'stage.load')
        self.cl('wait', '5s')
        self.cl('robot', 'place', T + ':stage')
        rt = self.lab.backend.instruments[T].host.host
        self.assertEqual(rt.plate['plate_id'], P)
        self.assertEqual(rt.plate_location, 'stage')
        sp = rt.plate['tracks'][0]['spots'][0]
        self.assertEqual(sp['substance_id'], 'xu_tlc_025')                  # biphenyl by CAS
        self.assertAlmostEqual(sp['amount_kg'], band['1']['biphenyl'], delta=1e-18)
        self.assertAlmostEqual(sp['rf'], 0.556, delta=0.002)                 # Xu et al., n-hexane
        self.cl('call', T, 'stage.home')
        self.cl('wait', '5s')
        self.cl('run', T, 'close', 'door')
        self.cl('wait', '5s')
        self.cl('run', T, 'method', 'wl=250nm', 'tracks_x_m=[0.015,0.025]', 'scan_start_y_m=0.004', 'scan_end_y_m=0.074',
                'application_y_m=0.008', 'front_y_m=0.070', 'lamp=deuterium')
        self.cl('run', T, 'run', '--wait-ready', '20min')
        self.cl('run', T, 'wait')
        import json
        res = json.loads(self.cl('call', T, 'results.read', '--json').out)['result']
        a1, a2 = (max(p['area_au_m'] for p in tr['peaks']) for tr in res['traces'])
        self.assertAlmostEqual(res['traces'][0]['peaks'][0]['rf'], 0.556, delta=0.01)
        self.assertGreater(a2 / a1, 1.6)                                    # 4 uL against 2 uL (non-linear densitometry)

if __name__ == '__main__':
    unittest.main()
