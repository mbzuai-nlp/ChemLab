"""The molecular-spectroscopy bridges (chemlab/world/bridges_spectroscopy.py): JASCO FP-8350 (inner filter),
J-1500 (camphorsulfonate CD), NRS-5500 (RRUFF organic solids), Bruker ESR5000 (TEMPO), Edinburgh FLS1000 (lifetimes, operator lid),
JASCO CPL-300 and HELIOS (minimal), Bruker minispec mq20 (oil / water by T2) - what the manuals imply is refused, and what the runtimes measure is what is in the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_spec      (about 1 min)
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges as B                     # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

FP, CD, NRS, ESR, FLS, CPL, TA = ('jasco_fp8350', 'jasco_j1500', 'jasco_nrs5500', 'bruker_magnettechesr5000', 'edinburgh_fls1000tcspc',
                                  'jasco_cpl300', 'ultrafast_helios')
MQ = 'bruker_minispecmq20'
VIAL = 'labware.agilent_hs_vial_20ml'


def make_lab(ids, cfg_edit=None):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    if cfg_edit:
        cfg_edit(cfg)
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_spec_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()
    EDIT = None

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(list(cls.IDS), cls.EDIT)
        cls.w = cls.lab.backend.world
        cls.cl(cls, 'robot', 'goto', 'analysis')

    def cl(self, *a, ok=True, code=None):
        r = self.lab.chemlab(*a)
        if ok:
            assert r.exit_code == 0, (a, r.out, r.err)
        else:
            assert r.exit_code != 0, (a, r.out)
            if code:
                assert code in r.out + r.err, (code, r.out, r.err)
        return r

    def fill(self, cid, solvent, sid=None, mol_per_l=0.0, ml=3.0, extra=None):
        c = self.w.containers[cid]
        c.cap = 'off'
        for k in list(c.masses):
            c.add(k, -c.masses[k])
        c.add(solvent, ml * 1e-6 * (S.density(solvent) or 1000.0))
        for k, v in (extra or {}).items():
            c.add(k, v)
        if sid:
            c.add(sid, mol_per_l * ml * 1e-3 * S.molar_mass(sid))
            c.info['dissolved'] = {sid}
        return c

    def run_(self, *a):
        return json.loads(self.cl(*a, '--json').out)


class Plugins(unittest.TestCase):
    def test_module_imports(self):
        B.load_plugins()
        self.assertNotIn('bridges_spectroscopy', B.PLUGIN_ERRORS)
        for iid in (FP, CD, NRS, ESR, FLS, CPL, TA, MQ):
            self.assertIn(iid, B.BRIDGES)


class Fluorometer(Base):
    IDS = (FP,)

    def test_cells_and_inner_filter(self):
        self.cl('run', FP, 'power', 'on')
        self.cl('run', FP, 'source', 'on', '--wait')
        self.cl('run', FP, 'method', 'mode=time', 'ex=350nm', 'em=450nm', 'ex-bw=5nm', 'em-bw=5nm', 'time=0.1s', 'interval_s=0.1', 'duration_s=1')
        acid = {'sulfuric_acid': 0.05 * 3e-3 * S.molar_mass('sulfuric_acid')}       # 0.05 mol/L in 3 mL
        self.fill('fl_cell_1', 'water', extra=acid)
        self.fill('fl_cell_2', 'water', 'quinine_sulfate_dihydrate', 1e-3 / 324.42 / 2, extra=acid)      # 1 mg/L quinine (2 per salt)
        self.fill('fl_cell_3', 'water', 'quinine_sulfate_dihydrate', 80e-3 / 324.42 / 2, extra=acid)     # 80 mg/L (tonic water)
        self.fill('fl_cell_4', 'water', extra=acid, ml=1.5)
        self.cl('run', FP, 'open', 'lid')
        # an absorption cell (two frosted sides) and an underfilled cell are refused
        self.cl('robot', 'pick', 'fl_cell_4')
        self.cl('robot', 'place', FP + ':cell', ok=False, code='UNDERFILLED')
        self.cl('robot', 'place', 'spec_drawer:F4')
        inten = {}
        for cid, kind in (('fl_cell_1', 'blank'), ('fl_cell_2', 'measure'), ('fl_cell_3', 'measure')):
            self.cl('run', FP, 'open', 'lid')
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', FP + ':cell')
            self.cl('run', FP, 'close', 'lid')
            self.cl('run', FP, kind, '--wait')
            y = self.run_('run', FP, 'spectrum')['y']
            inten[cid] = sum(y) / len(y)
            self.cl('run', FP, 'open', 'lid')
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', 'spec_drawer:F%s' % cid[-1])
        notes = [n for n in self.w.bridges[FP].notes if n.get('measured') == 'sample']
        a1, a80 = notes[0]['absorbance_ex_10mm'], notes[1]['absorbance_ex_10mm']
        ratio_c = 80.0 / 1.0
        self.assertGreater(a80, 1.0)                        # far beyond the dilute range
        self.assertLess(inten['fl_cell_3'] / inten['fl_cell_2'], 0.4 * ratio_c)    # the inner filter: far below proportional
        self.assertLess(a1, 0.03)


class CircularDichroism(Base):
    IDS = (CD,)

    def test_csa_scale_check_and_plastic_cell(self):
        # the J-1500 manual's CD scale check: 0.06 % (w/v) ammonium d-10-camphorsulfonate in a 10 mm cell, 190.4 +/- 2 mdeg at 291 nm;
        # the same molar amount of the free acid in water is the same camphorsulfonate anion
        c = self.fill('cd_cell_1', 'water')
        c.add('camphorsulfonic_acid_1s', 0.6 / 249.33 * 3e-3 * S.molar_mass('camphorsulfonic_acid_1s'))
        c.info['dissolved'] = {'camphorsulfonic_acid_1s'}
        self.fill('cd_cell_2', 'water')
        self.cl('run', CD, 'power', 'on')
        self.cl('run', CD, 'purge', '2L/min')
        self.cl('run', CD, 'open', 'lid')
        self.cl('robot', 'pick', 'cd_cell_2')
        self.cl('robot', 'place', CD + ':cell')
        self.cl('run', CD, 'close', 'lid')
        self.cl('run', CD, 'purge', '2L/min', '--wait')
        self.cl('run', CD, 'source', 'on', '--wait')
        self.cl('run', CD, 'method', 'from=295nm', 'to=287nm', 'step=1nm', 'mode=step', 'bw=1nm', 'time=1s', 'scans=1')
        self.cl('run', CD, 'blank', '--wait')
        self.cl('run', CD, 'open', 'lid')
        self.cl('robot', 'pick', 'cd_cell_2')
        self.cl('robot', 'place', 'spec_drawer:F8')
        self.cl('robot', 'pick', 'cd_cell_1')
        self.cl('robot', 'place', CD + ':cell')
        self.cl('run', CD, 'close', 'lid')
        self.cl('run', CD, 'purge', '2L/min', '--wait')
        self.cl('run', CD, 'measure', '--wait')
        sp = self.run_('run', CD, 'spectrum')
        v = {round(x * 1e9): y * 57295.78 for x, y in zip(sp['x'], sp['y'])}
        self.assertAlmostEqual(v[291], 190.4, delta=2.0)
        reg = [n for n in self.w.bridges[CD].notes if n.get('registered')]
        self.assertEqual(tuple(reg[-1]['window_m']), (200e-9, 2500e-9))      # Hellma 100-QS quartz


class Raman(Base):
    IDS = (NRS,)

    def test_aspirin_bands_and_unknown_solid(self):
        j = self.w.new_container('jar_asp', VIAL, self.w.parse_location('analysis_pad:P1'), label='aspirin', masses={'aspirin': 0.002}, cap='off')
        k = self.w.new_container('jar_x', VIAL, self.w.parse_location('analysis_pad:P2'), label='benzoic acid', masses={'benzoic_acid': 0.002},
                                 cap='off')
        self.assertTrue(j and k)
        self.cl('robot', 'scrape', '--from', 'jar_asp', '--to', 'slide_1', '--mass', '5mg')
        self.cl('robot', 'scrape', '--from', 'jar_x', '--to', 'slide_2', '--mass', '5mg')
        self.cl('run', NRS, 'power', 'on')
        self.cl('run', NRS, 'close', 'door')
        self.cl('robot', 'pick', 'slide_1')
        self.cl('robot', 'place', NRS + ':stage', ok=False, code='DOOR_CLOSED')
        self.cl('run', NRS, 'open', 'door')
        self.cl('robot', 'place', NRS + ':stage', ok=False, code='STAGE_UP')
        self.cl('run', NRS, 'lower', 'stage')
        self.cl('robot', 'place', NRS + ':stage')
        self.cl('run', NRS, 'raise', 'stage')
        self.cl('run', NRS, 'close', 'door')
        self.cl('run', NRS, 'source', 'on')
        self.cl('run', NRS, 'method', 'from=200cm-1', 'to=1300cm-1', 'time=1s')
        self.cl('run', NRS, 'measure', '--wait')
        pk = self.run_('run', NRS, 'analyze', 'peaks', 'prominence=500', '--full')['result']['peak_shift_m_inv']
        got = [round(x / 100) for x in pk]
        for band in (751, 785, 1046, 1192, 1293):          # RRUFF D120010 aspirin bands
            self.assertTrue(any(abs(band - g) <= 3 for g in got), (band, got))
        # benzoic acid has no 532 nm reference record: nothing is loaded, said so
        self.cl('run', NRS, 'open', 'door')
        self.cl('run', NRS, 'lower', 'stage')
        self.cl('robot', 'pick', 'slide_1')
        self.cl('robot', 'place', 'spec_drawer:F19')
        self.cl('robot', 'pick', 'slide_2')
        r = self.cl('robot', 'place', NRS + ':stage')
        self.assertIn('no record', r.out)


class EPR(Base):
    IDS = (ESR,)

    def test_tempo_ratio_and_water_refused(self):
        rho = S.density('toluene') or 866.9
        for cid, mm in (('epr_tube_1', 0.0), ('epr_tube_2', 1.0), ('epr_tube_3', 0.5)):
            c = self.w.containers[cid]
            c.add('toluene', 0.15e-6 * rho)
            if mm:
                c.add('tempo', mm * 1e-3 * 0.15e-6 * 1e3 * S.molar_mass('tempo'))
                c.info['dissolved'] = {'tempo'}
        self.w.containers['epr_tube_4'].add('water', 0.15e-6 * 1000)
        self.cl('run', ESR, 'power', 'on')
        self.cl('run', ESR, 'method', 'center=338.4mT', 'width=8mT', 'power=1mW', 'mod=0.1mT', 'points=401')
        self.cl('run', ESR, 'open', 'lid')
        self.cl('robot', 'pick', 'epr_tube_4')
        self.cl('robot', 'place', ESR + ':tube', ok=False, code='LOSSY_SOLVENT')
        self.cl('robot', 'place', 'spec_drawer:F14')
        di = {}
        for cid, kind in (('epr_tube_1', 'blank'), ('epr_tube_2', 'measure'), ('epr_tube_3', 'measure')):
            self.cl('run', ESR, 'open', 'lid')
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', ESR + ':tube')
            self.cl('run', ESR, 'close', 'lid')
            self.cl('run', ESR, 'source', 'on')
            self.cl('run', ESR, kind, '--wait')
            if kind == 'measure':
                di[cid] = self.run_('run', ESR, 'analyze', 'g-factor', 'isolated=no')['result']['double_integral_t2']
            self.cl('run', ESR, 'open', 'lid')
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', 'spec_drawer:F%d' % (10 + int(cid[-1])))
        self.assertAlmostEqual(di['epr_tube_3'] / di['epr_tube_2'], 0.5, delta=0.01)


def _epl375(cfg):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'scripts'))
    from asset_runtime.edinburgh_fls1000tcspc import PLANT_EXAMPLE
    for e in cfg['instruments']:
        if e['id'] == FLS:
            for st in e['setup']:
                if st['capability'] == 'plant.configure':
                    st['arguments'] = dict(PLANT_EXAMPLE, source_model='EPL-375')


class Lifetime(Base):
    IDS = (FLS,)
    EDIT = staticmethod(_epl375)

    def test_irf_and_popop_lifetime(self):
        self.fill('fl_cell_1', 'cyclohexane')
        self.fill('fl_cell_2', 'cyclohexane', 'popop', 4e-6)
        self.cl('run', FLS, 'power', 'on')
        self.cl('robot', 'pick', 'fl_cell_1')
        r = self.cl('robot', 'place', FLS + ':cell')
        self.assertIn('armed', r.out)
        m = ('ex=375nm', 'rate=10MHz', 'window=100ns', 'bins=2048', 'counts=10000', 'time=3s')
        self.cl('run', FLS, 'method', 'em=375nm', *m)
        self.cl('run', FLS, 'blank', '--wait')
        self.cl('run', FLS, 'spectrum', '--save-to', 'irf.json')
        self.cl('robot', 'pick', 'fl_cell_1')
        self.cl('robot', 'place', 'spec_drawer:F1')
        self.cl('robot', 'pick', 'fl_cell_2')
        self.cl('robot', 'place', FLS + ':cell')
        self.cl('run', FLS, 'method', 'em=407nm', *m)
        self.cl('run', FLS, 'measure', '--wait')
        tau = self.run_('run', FLS, 'analyze', 'lifetime', 'irf=irf.json', 'tau=3ns')['result']['lifetimes_s'][0]
        self.assertAlmostEqual(tau, 1.12e-9, delta=0.15e-9)


class CplAndHelios(Base):
    IDS = (CPL, TA)

    def test_camphorquinone_sign_scalemic_and_helios(self):
        self.fill('fl_cell_1', 'ethanol')
        self.fill('fl_cell_2', 'ethanol', 'camphorquinone_1s', 0.02)
        self.fill('fl_cell_3', 'ethanol', 'camphorquinone_1r', 0.02)
        c = self.fill('fl_cell_4', 'ethanol', 'camphorquinone_1s', 0.01)
        c.add('camphorquinone_1r', 0.01 * 3e-3 * S.molar_mass('camphorquinone_1r'))
        self.fill('fl_cell_5', 'cyclohexane', 'anthracene', 5e-5)
        self.cl('run', CPL, 'power', 'on')
        self.cl('run', CPL, 'source', 'on', '--wait')
        self.cl('run', CPL, 'method', 'ex=450nm', 'from=490nm', 'to=560nm', 'step=5nm')
        g = {}
        for cid, kind in (('fl_cell_1', 'blank'), ('fl_cell_2', 'measure'), ('fl_cell_3', 'measure')):
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', CPL + ':cell')
            self.cl('run', CPL, kind, '--wait')
            if kind == 'measure':
                y = [v for v in self.run_('run', CPL, 'spectrum')['y'] if v is not None]
                g[cid] = sum(y) / len(y)
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', 'spec_drawer:F%s' % cid[-1])
        self.assertGreater(g['fl_cell_2'], 0)
        self.assertLess(g['fl_cell_3'], 0)
        self.cl('robot', 'pick', 'fl_cell_4')
        r = self.cl('robot', 'place', CPL + ':cell')
        self.assertIn('enantiopure', r.out)
        self.cl('robot', 'pick', 'fl_cell_4')
        self.cl('robot', 'place', 'spec_drawer:F4')
        self.cl('run', TA, 'power', 'on')
        self.cl('robot', 'pick', 'fl_cell_5')
        self.cl('robot', 'place', TA + ':cell')
        reg = [n for n in self.w.bridges[TA].notes if n.get('registered')]
        self.assertEqual(reg[-1]['args']['lifetimes_s'], [5.3e-9])      # Boens et al. 2007, anthracene in cyclohexane


class Minispec(Base):
    IDS = (MQ,)

    def test_oil_water_pools_polarisation_and_lid(self):
        self.w.containers['mq_tube_1'].add('olive_oil', 3e-4)
        self.w.containers['mq_tube_1'].add('water', 5e-4)
        self.w.containers['mq_tube_2'].add('water', 5e-4)
        self.cl('run', MQ, 'power', 'on')
        # the dust cover is a loose part on the sample orifice (user manual E1400011 p.24); nothing drives it
        cover = self.w.containers['mq20_dust_cover']
        self.assertEqual(cover.location, {'instrument': MQ, 'slot': 'dust_cover'})
        self.cl('run', MQ, 'open', 'lid', ok=False, code='NO_LID_DRIVE')
        self.cl('run', MQ, 'close', 'lid', ok=False, code='NO_LID_DRIVE')
        self.cl('robot', 'pick', 'mq_tube_1')
        self.cl('robot', 'place', MQ + ':tube', ok=False, code='COVER_ON')         # the cover lies on the orifice
        self.cl('robot', 'place', MQ + ':cover_rest', ok=False, code='DOES_NOT_FIT')   # the cover's place takes the cover only
        self.cl('robot', 'place', 'spec_drawer:F15')
        self.cl('robot', 'pick', 'mq20_dust_cover')
        self.cl('robot', 'place', MQ + ':tube', ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', MQ + ':cover_rest')
        self.cl('robot', 'pick', 'mq_tube_1')
        self.cl('robot', 'place', MQ + ':tube')
        reg = [n for n in self.w.bridges[MQ].notes if n.get('registered')][-1]
        self.assertEqual(sorted(reg['substances']), ['olive_oil', 'water'])
        self.cl('robot', 'pipette', '--from', 'mq_tube_1', '--to', 'mq_tube_3', '--volume', '0.1mL', ok=False, code='NO_ACCESS')
        self.cl('robot', 'pick', 'mq20_dust_cover')
        self.cl('robot', 'place', MQ + ':dust_cover', ok=False, code='TUBE_IN_ORIFICE')   # not over a tube in the orifice
        self.cl('robot', 'place', MQ + ':cover_rest')
        self.cl('run', MQ, 'method', 'sequence=cpmg', 'power=100W', 'p90=50us', 'p180=100us', 'delay=30s', 'echo=2ms', 'points=1500', 'scans=1')
        self.cl('run', MQ, 'measure', '--wait')
        f = self.run_('call', MQ, 'relaxation.fit', '--components', '2')['result']['components']
        self.assertAlmostEqual(f[0]['time_s'], 1 / 7.0473, delta=0.003)       # olive oil T2 at 37 C (Okay 2023: 96.28 ms + 3.80 ms/C x 12)
        self.assertGreater(f[1]['time_s'], 4.2)                                # water: T2 = T1 = 4.48 s at 37 C (Simpson & Carr 1958)
        a_oil = f[0]['amplitude']
        # a fresh tube of water measured at once (no 30 s before the first pulse) reads low: it enters the magnet unpolarised
        self.cl('robot', 'pick', 'mq_tube_1')
        self.cl('robot', 'place', 'spec_drawer:F15')
        self.cl('robot', 'pick', 'mq_tube_2')
        self.cl('robot', 'place', MQ + ':tube')
        self.cl('run', MQ, 'method', 'sequence=cpmg', 'power=100W', 'p90=50us', 'p180=100us', 'delay=0.5s', 'echo=2ms', 'points=200', 'scans=1')
        self.cl('run', MQ, 'measure', '--wait')
        early = self.run_('call', MQ, 'relaxation.fit')['result']['amplitude']
        self.cl('run', MQ, 'method', 'sequence=cpmg', 'power=100W', 'p90=50us', 'p180=100us', 'delay=30s', 'echo=2ms', 'points=200', 'scans=1')
        self.cl('run', MQ, 'measure', '--wait')
        late = self.run_('call', MQ, 'relaxation.fit')['result']['amplitude']
        self.assertLess(early, 0.99 * late)
        self.assertAlmostEqual(a_oil / late, (3e-4 * 0.118394) / (5e-4 * 0.111907), delta=0.01)   # signal per proton: oil 0.3 g vs water 0.5 g
        # the tube comes out during a scan: refused; afterwards the cover goes back on
        self.cl('run', MQ, 'measure')
        self.cl('robot', 'pick', 'mq_tube_2', ok=False, code='BUSY')
        self.cl('run', MQ, 'wait')
        self.cl('robot', 'pick', 'mq_tube_2')
        self.cl('robot', 'place', 'spec_drawer:F16')
        self.cl('robot', 'pick', 'mq20_dust_cover')
        self.cl('robot', 'place', MQ + ':dust_cover')
        self.assertTrue(self.w.bridges[MQ].cover_on())
        self.cl('run', MQ, 'measure', ok=False)                 # no tube in the orifice: the runtime's own refusal


if __name__ == '__main__':
    unittest.main()
