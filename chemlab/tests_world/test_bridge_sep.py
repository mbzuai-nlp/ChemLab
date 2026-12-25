"""Extraction and preparative separation bridges (chemlab/world/bridges_sep.py + sorption.py): Biotage Extrahera
(SPE), SFT-110 (SFE), Gilson CPC 250, PCCell ED 64002 (with the Metrohm 914 conductance of salt solutions, template 1.2.5) and BUCHI
SpeedExtractor E-916 - what the manuals imply is refused, and matter is conserved between the ledger and the runtimes.

    cd chemlab/tests_world && python -m unittest test_bridge_sep      (about 2-3 min: the CPC run is 40 min of lab time)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab                        # noqa: E402
from chemlab.labtasks import common as C                   # noqa: E402
from chemlab.world import sorption as SP                   # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

EXH, SFE, CPC, ED, PSE, PH = ('biotage_extrahera_classic', 'sft_sft110', 'gilson_cpc250', 'pccell_ed64002', 'buchi_speedextractore',
                              'metrohm_914')
BOTTLE = 'labware.duran_gl45_100ml_clear'


def make_lab(ids, world=None):
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_sep_'), C.world_config(list(ids), world=world), sandbox=False)


class Base(unittest.TestCase):
    IDS = ()
    WORLD = None

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(cls.IDS, cls.WORLD)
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

    def add(self, cid, tid, where, masses, cap=None, dissolved=()):
        c = C.add(self.lab, cid, tid, where, cid, masses, cap=cap)
        if dissolved:
            c.info['dissolved'] = set(dissolved)
        return c


def _ml(sid, v_ml):
    return {sid: v_ml * 1e-6 * (S.density(sid) or 1000.0)}


class Sorption(unittest.TestCase):
    """C18 retention: log k = logP + delta - S phi on the neutral fraction (Henderson-Hasselbalch at the cell pH)."""

    def run_bed(self, analyte, extra):
        bed = SP.SPEBed('isolute_c18')
        bed.push(_ml('methanol', 1.0))
        bed.push(_ml('water', 1.0))
        sample = dict({'water': 5e-3, analyte: 0.5e-6}, **extra)
        lost = bed.push(sample).get(analyte, 0.0)
        lost += bed.push({'water': 1e-3}).get(analyte, 0.0)
        eluted = sum(bed.push(_ml('methanol', 1.0)).get(analyte, 0.0) for _ in range(2))
        return lost / 0.5e-6, eluted / 0.5e-6

    def test_neutral_retained_and_eluted_by_methanol(self):
        lost, eluted = self.run_bed('methyl_benzoate', {})
        self.assertLess(lost, 0.02)
        self.assertGreater(eluted, 0.95)

    def test_acid_runs_through_at_ph8_and_is_retained_two_units_below_its_pka(self):
        bicarb = {'sodium_bicarbonate': 0.05 * 5e-3 * S.molar_mass('sodium_bicarbonate')}
        self.assertGreater(SP.liquid_ph(dict({'water': 5e-3}, **bicarb)), 7.5)
        lost, _ = self.run_bed('benzoic_acid', bicarb)
        self.assertGreater(lost, 0.9)                                              # the benzoate anion is not retained
        acid = dict(bicarb, hydrochloric_acid=0.1 * 5e-3 * S.molar_mass('hydrochloric_acid'))
        self.assertLess(SP.liquid_ph(dict({'water': 5e-3}, **acid)), 2.2)
        lost, eluted = self.run_bed('benzoic_acid', acid)
        self.assertLess(lost, 0.05)
        self.assertGreater(eluted, 0.9)


class Extrahera(Base):
    IDS = (EXH,)
    WORLD = {EXH: {'lab_reservoirs': False}}

    def test_spe_run_conserves_the_analyte(self):
        b = self.w.bridges[EXH]
        self.add('s_tube', 'labware.chromatographydirect_tt_b_13100', 'hood_pad:P1', {'water': 5e-3, 'methyl_benzoate': 0.5e-6},
                 dissolved=('methyl_benzoate',))
        self.add('wash_b', BOTTLE, 'hood_pad:P2', {'water': 0.05}, cap='on')
        self.add('elute_b', BOTTLE, 'hood_pad:P3', {'methanol': 0.04}, cap='on')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 's_tube')
        self.cl('robot', 'place', '%s:load' % EXH, ok=False, code='DOOR')               # the door is closed
        self.cl('robot', 'place', 'hood_pad:P1')
        self.cl('run', EXH, 'open', 'door')
        for cid, slot in (('s_tube', 'load'), ('wash_b', 'wash'), ('elute_b', 'elute')):
            if self.w.containers[cid].cap == 'on':
                self.cl('robot', 'uncap', cid)
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', '%s:%s' % (EXH, slot))
        self.cl('run', EXH, 'close', 'door')
        self.cl('run', EXH, 'power', 'on')
        self.cl('run', EXH, 'method', 'load=1mL', 'wash=1mL', 'elute=1mL', 'flow=3mL/min', 'drain=3mL/min', 'load.reps=5', 'elute.reps=2')
        self.cl('call', EXH, 'manifold.set_position', '--z_m', '0')
        self.cl('run', EXH, 'pressure', '1bar')
        job = self.cl('run', EXH, 'start', '--json')
        import json
        self.cl('wait', json.loads(job.out)['job'], '--max', '2h')
        coll = self.w.containers['spe_collection_tube']
        got = coll.mass('methyl_benzoate')
        waste = b.waste.get('methyl_benzoate', 0.0)
        on_col = sum(c['held_kg'].get('methyl_benzoate', 0.0) for c in b.columns) + (b.bed.held().get('methyl_benzoate', 0.0) if b.bed else 0.0)
        left = self.w.containers['s_tube'].mass('methyl_benzoate')
        self.assertAlmostEqual((got + waste + left + on_col + b.spilled.get('methyl_benzoate', 0.0)) / 0.5e-6, 1.0, delta=0.01)
        self.assertGreater(got / 0.5e-6, 0.9)                                      # retained on C18, eluted with 2 mL methanol
        self.assertGreater(coll.mass('methanol'), 1.0e-3)


class SFT110(Base):
    IDS = (SFE,)
    WORLD = {SFE: {'lab_sample': False}}

    def test_refusals_and_caffeine_to_the_vial(self):
        b = self.w.bridges[SFE]
        self.add('basket', 'labware.sft_sample_basket_100ml', 'hood_pad:P1', {'caffeine': 0.10e-3, 'silica': 10e-3})
        self.add('vial', 'labware.agilent_hs_vial_20ml', 'hood_pad:P2', {}, cap='off')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'vial')
        self.cl('robot', 'place', '%s:vessel' % SFE, ok=False)                       # only the sample basket fits the vessel
        self.cl('robot', 'place', '%s:collection' % SFE)
        self.cl('run', SFE, 'method', 'temp=40C', 'pressure=200bar', 'flow=10mL/min', 'static=5min', 'dynamic=20min', 'restrictor=80C',
                'timeout=2h', 'modifier=0')
        import json
        self.cl('robot', 'pick', 'basket')
        # the robot opens the vessel itself - the cover up, the screw cap off - and closes it again
        self.cl('robot', 'place', '%s:vessel' % SFE, ok=False, code='COVER_CLOSED')
        self.cl('robot', 'place', 'hood_pad:P1')
        self.cl('robot', 'pick', 'sft_vessel_cap', ok=False, code='COVER_CLOSED')
        self.cl('wait', '300')                                                       # the oven warms the closed vessel: vent it
        r = self.lab.chemlab('read', SFE, 'pressure.indicated_gauge_pa', '--json')
        if json.loads(r.out)['observations']['pressure.indicated_gauge_pa']['value'] > 100:
            self.cl('wait', json.loads(self.cl('run', SFE, 'vent', '--json').out)['job'], '--max', '1h')
        self.cl('run', SFE, 'open', 'door')
        self.cl('robot', 'pick', 'basket')
        self.cl('robot', 'place', '%s:vessel' % SFE, ok=False, code='VESSEL_CLOSED')
        self.cl('robot', 'place', 'hood_pad:P1')
        self.cl('robot', 'pick', 'sft_vessel_cap')
        self.cl('robot', 'place', '%s:cap_rest' % SFE)
        self.cl('robot', 'pick', 'basket')
        self.cl('robot', 'place', '%s:vessel' % SFE)
        self.assertIsNotNone(b.reg)                                                 # registered while the vessel is open
        self.cl('run', SFE, 'close', 'door')
        self.cl('run', SFE, 'start', ok=False, code='VESSEL_OPEN')                   # the open vessel holds no pressure
        self.cl('robot', 'pick', 'sft_vessel_cap')
        self.cl('robot', 'place', '%s:vessel_cap' % SFE, ok=False, code='COVER_CLOSED')
        self.cl('run', SFE, 'open', 'door')
        self.cl('robot', 'place', '%s:vessel_cap' % SFE)
        self.cl('run', SFE, 'close', 'door')
        self.cl('wait', json.loads(self.cl('run', SFE, 'start', '--json').out)['job'], '--max', '2h')
        tr = b.truth()
        vial = self.w.containers['vial'].mass('caffeine')
        self.assertGreater(vial / 0.10e-3, 0.9)
        self.assertAlmostEqual((vial + tr['deposit_kg'] + tr['dissolved_kg'] + max(0.0, tr['residue_kg'])) / 0.10e-3, 1.0, delta=0.01)
        self.assertEqual(len(tr['runs']), 1)
        self.assertAlmostEqual(tr['runs'][0]['collected_kg'], vial, delta=1e-9)


class CPC250(Base):
    IDS = (CPC,)
    WORLD = {CPC: {'lab_sample': False}}

    def test_mobile_phase_only_and_fractions_conserve_the_solutes(self):
        b = self.w.bridges[CPC]
        self.add('mix', 'labware.agilent_hs_vial_20ml', 'hood_pad:P1', {'water': 4e-3, 'hexanedione_2_5': 20e-6}, cap='off',
                 dissolved=('hexanedione_2_5',))
        self.add('mix_meoh', 'labware.agilent_hs_vial_20ml', 'hood_pad:P3', {'methanol': 3e-3, 'hexanedione_2_5': 20e-6}, cap='off')
        self.add('syr', 'labware.antonpaar_syringe_2ml_luer_51974', 'hood_pad:P2', {})
        self.add('syr2', 'labware.antonpaar_syringe_2ml_luer_51974', 'hood_pad:P4', {})
        self.cl('robot', 'goto', 'fume_hood')
        for c, p in (('syr', 'P2'), ('syr2', 'P4')):                              # the loop's needle port is a septum
            self.cl('robot', 'pick', c)
            self.cl('robot', 'fit-needle', c, '--needle', 'hood_needles_70mm')
            self.cl('robot', 'place', 'hood_pad:%s' % p)
        self.cl('robot', 'pipette', '--from', 'mix_meoh', '--to', 'syr', '--volume', '1mL')
        self.cl('run', CPC, 'method', 'speed=2000rpm', 'flow=10mL/min', 'run=40min', 'direction=DSC', 'phase_system=water_1octanol',
                'collection_start_s=0', 'collection_end_s=2400', 'fraction_volume_m3=2e-5', 'exceptional_speed_reviewed=true')
        self.cl('robot', 'pick', 'syr')
        self.cl('robot', 'place', '%s:needle_port' % CPC, ok=False, code='SAMPLE_SOLVENT')   # methanol is not the mobile phase (DSC: water)
        self.cl('robot', 'place', 'hood_pad:P2')
        self.cl('robot', 'pipette', '--from', 'mix', '--to', 'syr2', '--volume', '2mL')
        self.cl('robot', 'pick', 'syr2')
        self.cl('robot', 'place', '%s:needle_port' % CPC)
        import json
        self.cl('wait', json.loads(self.cl('run', CPC, 'run', '--json').out)['job'], '--max', '2h')
        put = 20e-6 - self.w.containers['mix'].mass('hexanedione_2_5')               # what went into the syringe (about 10 mg)
        tubes = sum(c.mass('hexanedione_2_5') for k, c in self.w.containers.items() if k.startswith('cpc_'))
        tr = b.truth()
        booked = sum(f['solutes_kg'].get('hexanedione_2_5', 0.0) for f in tr['fractions'])
        self.assertAlmostEqual(tubes, booked, delta=1e-9)                         # the tubes hold what the runtime collected
        self.assertGreater(tubes / put, 0.9)                                       # K = Kow 0.54: out within 40 min at 10 mL/min
        self.assertLessEqual(tubes / put, 1.0 + 1e-6)


class ED64002(Base):
    IDS = (ED, PH)
    WORLD = {ED: {'lab_sample': False}}

    def test_desalting_conserves_salt_and_the_914_reads_the_conductance(self):
        import json
        b = self.w.bridges[ED]
        M = S.molar_mass('sodium_chloride')
        self.add('dil', 'labutopia.erlenmeyer_250ml', 'workup_pad:P1', {'water': 0.15, 'sodium_chloride': 0.15e-3 * 0.8 * M, 'sucrose': 1.5e-3},
                 dissolved=('sodium_chloride', 'sucrose'))
        self.add('con', 'labutopia.erlenmeyer_500ml', 'workup_pad:P2', {'water': 0.4, 'sodium_chloride': 0.4e-3 * 0.2 * M},
                 dissolved=('sodium_chloride',))
        n0 = sum(self.w.containers[k].mass('sodium_chloride') for k in ('dil', 'con'))
        # the 914: conductance of the feed (1:1 salt + a non-electrolyte) from the template's limiting law
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'beaker_914_buffer')
        self.cl('robot', 'place', 'analysis_pad:P5')
        self.cl('run', PH, 'power', 'on')
        self.cl('run', PH, 'method', 'probe=conductance', 'hold=5s', 'tolerance=0.5%')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 'dil')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'place', '%s:beaker' % PH)
        sol = self.w.bridges[PH].solution(self.w.containers['dil'])
        self.assertEqual(sol['kind'], 'solution')
        self.assertEqual(sol['electrolytes'][0]['substance_id'], 'nacl')
        self.cl('run', PH, 'measure', '--wait')
        g0 = json.loads(self.cl('run', PH, 'result', '--json').out)['value']
        self.assertAlmostEqual(g0 * 100 * 1e4, 0.8 * 123.6 * (1 + 0.0191 * (self.w.containers['dil'].temperature_K - 298.15)), delta=2.0)  # uS/cm
        self.cl('robot', 'pick', 'dil')
        self.cl('robot', 'goto', 'workup')
        # both tanks: the loops fill; the method is then fixed
        self.cl('run', ED, 'method', 'mode=constant_current', 'voltage=20V', 'current=10mA', 'flow=2mL/s', 'time=5min', 'timeout=10min',
                'endpoint=0mS/cm')
        self.cl('robot', 'place', '%s:diluate' % ED)
        self.cl('robot', 'pick', 'con')
        r = self.cl('robot', 'place', '%s:concentrate' % ED)
        self.assertIn('the method is fixed', r.out)
        self.assertIsNotNone(b.loaded)
        self.cl('run', ED, 'method', 'time=6min', ok=False)
        self.cl('run', ED, 'power', 'on')
        self.cl('wait', json.loads(self.cl('run', ED, 'start', '--json').out)['job'], '--max', '1h')
        self.cl('robot', 'pick', 'dil')                                            # drains the loops into the tanks
        self.assertIsNone(b.loaded)
        dil, con = self.w.containers['dil'], self.w.containers['con']
        self.assertAlmostEqual((dil.mass('sodium_chloride') + con.mass('sodium_chloride')) / n0, 1.0, delta=1e-6)
        self.assertLess(dil.mass('sodium_chloride') / (0.15e-3 * 0.8 * M), 0.4)         # tau ~ 3 min: most of it moved in 5 min
        self.assertAlmostEqual(dil.mass('sucrose'), 1.5e-3, delta=1e-12)           # the non-electrolyte stays
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'place', '%s:beaker' % PH)
        self.cl('run', PH, 'measure', '--wait')
        g1 = json.loads(self.cl('run', PH, 'result', '--json').out)['value']
        self.assertLess(g1 / g0, 0.45)


class PH914SameBeaker(Base):
    IDS = (PH,)

    def test_salt_added_in_the_stand_updates_the_reading(self):
        import json
        M = S.molar_mass('sodium_chloride')
        self.add('b1', 'labutopia.beaker_100ml', 'analysis_pad:P1', {'water': 0.05, 'sodium_chloride': 0.05e-3 * M}, dissolved=('sodium_chloride',))
        self.add('st', 'labutopia.beaker_100ml', 'analysis_pad:P2', {'water': 0.05, 'sodium_chloride': 1.0e-3 * M}, dissolved=('sodium_chloride',))
        self.add('na2so4', 'labutopia.beaker_100ml', 'analysis_pad:P3', {'water': 0.05, 'sodium_sulfate': 0.05e-3 * S.molar_mass('sodium_sulfate')},
                 dissolved=('sodium_sulfate',))
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'beaker_914_buffer')
        self.cl('robot', 'place', 'analysis_pad:P5')
        self.cl('run', PH, 'power', 'on')
        self.cl('run', PH, 'method', 'probe=conductance', 'hold=5s', 'tolerance=0.5%')
        self.cl('robot', 'pick', 'b1')
        self.cl('robot', 'place', '%s:beaker' % PH)
        self.cl('run', PH, 'measure', '--wait')
        g1 = json.loads(self.cl('run', PH, 'result', '--json').out)['value']
        self.cl('robot', 'pipette', '--from', 'st', '--to', 'b1', '--volume', '5mL')
        self.cl('run', PH, 'measure', '--wait')
        g2 = json.loads(self.cl('run', PH, 'result', '--json').out)['value']
        self.assertGreater(g2 / g1, 2.4)                                           # 1 -> 2.7 mmol/L in the same beaker
        b = self.w.bridges[PH]
        self.assertNotIn('electrolytes', b.solution(self.w.containers['na2so4']) or {})   # not a 1:1 salt: no conductance model
        big = self.add('nacl50', 'labutopia.beaker_100ml', 'analysis_pad:P4', {'water': 0.05, 'sodium_chloride': 2.5e-3 * M},
                       dissolved=('sodium_chloride',))
        self.assertNotIn('electrolytes', b.solution(big))                            # 50 mmol/L: beyond the limiting law


class SpeedExtractor(Base):
    IDS = (PSE,)
    WORLD = {PSE: {'lab_sample': False}}

    def test_cell_to_vial(self):
        b = self.w.bridges[PSE]
        self.add('cell', 'labware.buchi_e916_cell_20ml', 'hood_pad:P1', {'silica': 15e-3, 'naphthalene': 50e-6}, cap='on')
        self.add('vialx', 'labware.buchi_e916_collection_60ml', 'hood_pad:P2', {}, cap='on')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', PSE, 'method', 'temp=100C', 'pressure=100bar', 'cycles=2', 'hold=2min', 'discharge=1min', 'solvents=1,0,0,0',
                'flush=0s', 'nitrogen=2min', 'vial=60', 'cell=20mL')
        self.cl('robot', 'pick', 'cell')
        self.cl('robot', 'place', '%s:cell_1' % PSE, ok=False)                    # shield down / drawer in / block cold
        self.cl('robot', 'place', 'hood_pad:P1')
        self.cl('run', PSE, 'set-temp', '100C')
        self.cl('run', PSE, 'open', 'shield')
        self.cl('run', PSE, 'open', 'drawer')
        self.cl('robot', 'pick', 'cell')
        from chemlab.world import bridges_sep as _BS
        if _BS.PSE_GRIPPER:   # the bare hand has no hold on a cell in the block; the cell gripper sets it
            self.cl('robot', 'place', '%s:cell_1' % PSE, ok=False)
            for a in (('place', _BS.PSE_PAD + ':C1'), ('pick', _BS.PSE_TOOL_ID), ('grip', 'cell'), ('set', '%s:cell_1' % PSE),
                      ('place', _BS.PSE_REST + ':G1')):
                self.cl('robot', *a)
        else:
            self.cl('robot', 'place', '%s:cell_1' % PSE)
        self.cl('run', PSE, 'close', 'drawer')
        self.cl('run', PSE, 'close', 'shield')
        from chemlab.world import bridges_e916_tray as _ET
        self.cl('robot', 'pick', 'vialx')
        if _ET.FLAG:   # the vial goes into the collection unit pulled out; the robot pushes the unit onto the fixture
            unit, fix = _ET.TRAY, '%s:%s' % (PSE, _ET.SLOT)
            self.cl('robot', 'place', '%s:vial_1' % PSE, ok=False)                # under the hood and the needles
            self.cl('robot', 'place', '%s:1' % unit, ok=False)                     # the unit is on its fixture
            self.cl('robot', 'place', 'hood_pad:P1')
            self.cl('robot', 'person-tray-out', fix)
            self.cl('run', PSE, 'start', ok=False)                                 # no run without the unit on its fixture
            self.cl('robot', 'pick', 'vialx')
            self.cl('robot', 'slide', unit, fix, ok=False)                         # the hand is not empty
            self.cl('robot', 'place', '%s:1' % unit)
            self.cl('robot', 'person-tray-in', fix, ok=False)                      # pushed by the robot, not a person step
            self.cl('robot', 'slide', unit, fix)
            self.assertEqual(self.w.containers['vialx'].location, {'instrument': PSE, 'slot': 'vial_1'})
            self.cl('robot', 'slide', unit, '%s:%s' % (PSE, _ET.STAND), ok=False)  # no handle: the fingers do not draw it back
        else:
            self.cl('robot', 'place', '%s:vial_1' % PSE)
        import json
        self.cl('wait', json.loads(self.cl('run', PSE, 'start', '--json').out)['job'], '--max', '2h')
        vial = self.w.containers['vialx']
        self.assertGreater(vial.mass('naphthalene') / 50e-6, 0.95)
        self.assertGreater(vial.mass('acetone'), 10e-3)
        self.assertAlmostEqual((vial.mass('naphthalene') + self.w.containers['cell'].mass('naphthalene') + b.spilled.get('naphthalene', 0.0))
                               / 50e-6, 1.0, delta=0.01)


if __name__ == '__main__':
    unittest.main()
