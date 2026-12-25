"""The solid and thermal analysis bridges (world/bridges_thermal.py) - DSC 2500 (autosampler tray pans,
van 't Hoff melt), HX204 (pan, drying follows the runtime), vario EL (capsules filled in the carousel, burnt after a sequence) - and
the consumables tray.

    cd chemlab/tests_world && python -m unittest test_bridge_thermal      (about 1 min)
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import bridges_thermal as BT                     # noqa: E402
from chemlab.world import layout as L                               # noqa: E402
from chemlab.world import substances as S                           # noqa: E402

DSC, HX, EL, XPR = 'ta_dsc2500', 'mt_hx204', 'elementar_varioel', 'mt_xpr204e'
EL_PER_ELEMENT_S = BT.EL_ANALYSIS_PER_ELEMENT_S
VIAL20 = 'labware.agilent_hs_vial_20ml'
WATCH = 'labware.duran_watch_glass_60mm'


def make_lab(iids):
    cfg = single(list(iids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_wbB_'), cfg, sandbox=False)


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

    def new(self, cid, type_id, where, masses=None, cap='off'):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)


class Models(unittest.TestCase):
    def test_formula_and_fractions(self):
        self.assertEqual(BT.formula_atoms('aspirin'), {'C': 9, 'H': 8, 'O': 4})            # CH3COOC6H4COOH
        f = BT.element_fractions({'acetanilide': 1.0})
        self.assertAlmostEqual(100 * f['C'], 71.09, places=1)
        self.assertAlmostEqual(100 * f['H'], 6.71, places=1)
        self.assertAlmostEqual(100 * f['N'], 10.36, places=1)
        wet = BT.element_fractions({'acetanilide': 0.95, 'water': 0.05})               # water carries H only
        self.assertAlmostEqual(wet['C'], 0.95 * f['C'], places=6)
        self.assertGreater(wet['H'], 0.95 * f['H'])

    def test_van_t_hoff_melt(self):
        pure = BT.dsc_melt_model({'aspirin': 5e-6})
        self.assertAlmostEqual(pure['T_end_K'], pure['T0_K'], places=6)
        self.assertEqual(pure['width_K'], BT.PURE_WIDTH_K)
        n = 5e-6 / S.molar_mass('aspirin')
        x = 0.04
        imp = BT.dsc_melt_model({'aspirin': 5e-6, 'salicylic_acid': n * x / (1 - x) * S.molar_mass('salicylic_acid')})
        dT = S.R_J_MOL_K * imp['T0_K'] ** 2 * x / imp['dHf_J_mol']
        self.assertAlmostEqual(imp['T0_K'] - imp['T_end_K'], dT, places=6)                 # ~1.9 K for 4 mol % in aspirin
        self.assertAlmostEqual(imp['width_K'], 2 * dT, places=6)
        salt = BT.dsc_melt_model({'aspirin': 4.5e-6, 'sodium_chloride': 0.5e-6})        # insoluble in the melt: dilution only
        self.assertAlmostEqual(salt['T_end_K'], salt['T0_K'], places=6)
        self.assertAlmostEqual(salt['h_eff_J_kg'], 0.9 * salt['dHf_J_kg'], places=3)
        self.assertIsNone(BT.dsc_melt_model({'sodium_chloride': 1e-6}))


class DSCBridge(Base):
    IIDS = (DSC,)

    def test_tray_cell_and_melt(self):
        w, b = self.w, self.w.bridges[DSC]
        self.assertTrue(all(('dsc_pan_%d' % k) in w.containers for k in range(1, 5)))
        self.assertEqual(w.containers['dsc_pan_1'].location, {'place': BT.TRAY, 'position': 'T1'})
        self.new('src', VIAL20, 'analysis_pad:P1', {'aspirin': 0.4e-3, 'salicylic_acid': 0.012e-3})
        self.new('beaker', WATCH, 'analysis_pad:P3')
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'beaker')
        r = self.cl('robot', 'place', '%s:tray_2' % DSC, ok=False)
        self.assertIn('DOES_NOT_FIT', r.out + r.err)
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'pick', 'dsc_pan_1')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'uncap', 'dsc_pan_1')
        self.cl('robot', 'scrape', '--from', 'src', '--to', 'dsc_pan_1', '--mass', '5mg')
        self.cl('robot', 'pick', 'dsc_pan_1')
        r = self.cl('robot', 'place', '%s:tray_2' % DSC, ok=False)                       # lid not on
        self.assertIn('PAN_OPEN', r.out + r.err)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'recap', 'dsc_pan_1')
        self.cl('robot', 'pick', 'dsc_pan_1')
        for slot, code in (('cell', 'AUTOSAMPLER_ONLY'), ('tray_1', 'TRAY_POSITION_OCCUPIED')):     # tray 1: the lab's indium pan
            r = self.cl('robot', 'place', '%s:%s' % (DSC, slot), ok=False)
            self.assertIn(code, r.out + r.err)
        self.cl('robot', 'place', '%s:tray_2' % DSC)
        self.assertTrue(b.host.tray[1] is not None)
        self.cl('call', DSC, 'lid.set', '--opened', 'true')
        self.cl('call', DSC, 'autosampler.load', '--position', '2')
        self.cl('wait', '30s')
        pan = w.containers['dsc_pan_1']
        self.assertEqual(pan.location.get('slot'), 'cell')
        r = self.cl('robot', 'pick', 'dsc_pan_1', ok=False)
        self.assertIn('IN_CELL', r.out + r.err)
        m = b.models['dsc_pan_1']
        self.assertAlmostEqual(b.host.reference['values']['melting_temperature_k'], m['tm_K'], places=6)
        self.assertLess(m['T_end_K'], m['T0_K'] - 0.5)                                    # ~3 mol % salicylic acid
        self.assertAlmostEqual(b.host.reference['values']['fusion_enthalpy_j_kg'], m['h_eff_J_kg'], places=3)
        self.cl('call', DSC, 'autosampler.unload', '--position', '5')                      # back to another free position
        self.cl('wait', '30s')
        self.assertEqual(pan.location, {'instrument': DSC, 'slot': 'tray_5'})
        self.assertIsNone(b.in_cell)
        self.cl('robot', 'pick', 'dsc_pan_1')
        self.assertIsNone(b.host.tray[4])                                                  # tray.remove followed the pick


class HX204Bridge(Base):
    IIDS = (HX,)

    def test_pan_fill_and_drying(self):
        w, b = self.w, self.w.bridges[HX]
        self.new('cake', WATCH, 'analysis_pad:P1', {'benzoic_acid': 3.0e-3, 'water': 0.9e-3})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'hx_pan_1')
        # the pan lies in the sample pan handler and goes into / out of the chamber with it (reference manual PDF p.32, p.33)
        self.assertEqual(w.containers['hx_pan_handler'].location, {'instrument': HX, 'slot': 'rest'})
        self.cl('run', HX, 'open')
        r = self.cl('robot', 'place', '%s:pan' % HX, ok=False)                              # the handler is not in the chamber
        self.assertIn('NO_HANDLER', r.out + r.err)
        r = self.cl('robot', 'place', '%s:handler' % HX, ok=False)                          # a pan is not the handler
        self.assertIn('DOES_NOT_FIT', r.out + r.err)
        self.cl('run', HX, 'close')
        self.cl('robot', 'place', 'hx_pan_handler')                                         # the empty pan into the handler
        self.assertEqual(w.containers['hx_pan_1'].location, {'on': 'hx_pan_handler'})
        self.cl('robot', 'pick', 'hx_pan_handler')                                          # carried with the pan lying in it
        self.assertEqual(w.containers['hx_pan_1'].location, {'on': 'hx_pan_handler'})
        r = self.cl('robot', 'place', '%s:handler' % HX, ok=False)                          # chamber closed (default lab)
        self.assertIn('CHAMBER_CLOSED', r.out + r.err)
        self.cl('run', HX, 'open')
        r = self.cl('robot', 'place', '%s:handler' % HX)
        self.assertEqual(w.containers['hx_pan_1'].location, {'instrument': HX, 'slot': 'pan'})
        self.assertIn('previous user', r.out)                                               # the default lab's dried sample goes
        self.assertTrue(any(n.get('cleared_previous_sample') == 'succeeded' for n in b.notes))
        self.cl('robot', 'scrape', '--from', 'cake', '--to', 'hx_pan_1')
        pan = w.containers['hx_pan_1']
        water0, solid0 = pan.mass('water'), pan.mass('benzoic_acid')
        self.assertGreater(water0, 0.5e-3)
        self.assertAlmostEqual(b.host.remaining['water'], water0, places=12)
        self.cl('run', HX, 'set-temp', '105C')
        self.cl('run', HX, 'method', 'mode=standard', 'time=30min', 'basis=wet')
        self.cl('run', HX, 'close')
        r = self.cl('robot', 'pick', 'hx_pan_handler', ok=False)
        self.assertIn('CHAMBER_CLOSED', r.out + r.err)
        self.cl('run', HX, 'measure', '--wait', '--max', '40min')
        self.assertLess(pan.mass('water'), 0.05 * water0)                                   # dried in the runtime, followed by the ledger
        self.assertAlmostEqual(pan.mass('water'), b.host.remaining['water'], places=12)
        self.assertAlmostEqual(pan.mass('benzoic_acid'), solid0, places=12)                  # the dry residue stays
        end = [n for n in b.notes if 'run_end' in n]
        self.assertTrue(end and end[-1]['pan'] == 'hx_pan_1' and end[-1]['phase'] == 'succeeded')
        lf = end[-1]['loss_fraction']
        self.assertAlmostEqual(lf, (water0 - pan.mass('water')) / (water0 + pan.mass('benzoic_acid')), delta=2e-4)
        self.cl('run', HX, 'open')
        solid1 = pan.mass('benzoic_acid')
        self.cl('robot', 'pick', 'hx_pan_handler')                                          # the pan comes out with the handler
        self.assertEqual(pan.location, {'on': 'hx_pan_handler'})
        self.assertFalse(b.holding('pan'))
        self.cl('robot', 'place', '%s:rest' % HX)
        self.cl('robot', 'pick', 'hx_pan_1')                                                # off the handler beside the drying unit
        self.cl('robot', 'place', 'thermal_tray:T9')
        self.assertAlmostEqual(pan.mass('benzoic_acid'), solid1, delta=1e-8)                    # (the warm solid's own slow loss)
        self.cl('robot', 'pick', 'hx_pan_2')                                                # a pan laid in the handler seated in the chamber
        self.cl('robot', 'pick', 'hx_pan_handler', ok=False)                                # (the gripper is full)
        self.cl('robot', 'place', 'thermal_tray:T10')
        self.cl('robot', 'pick', 'hx_pan_handler')
        self.cl('robot', 'place', '%s:handler' % HX)
        self.cl('robot', 'pick', 'hx_pan_2')
        self.cl('robot', 'place', 'hx_pan_handler')
        self.assertEqual(w.containers['hx_pan_2'].location, {'instrument': HX, 'slot': 'pan'})


class VarioELBridge(Base):
    IIDS = (EL,)

    def test_capsule_folded_then_loaded_and_burnt(self):
        # the tin capsule has a 'folded' closure; it is filled on a pad, folded with `robot recap`, then loaded
        w, b = self.w, self.w.bridges[EL]
        self.new('prod', VIAL20, 'analysis_pad:P1', {'acetanilide': 0.3e-3})
        self.assertEqual(w.containers['tin_capsule_1'].cap, 'off')                            # stocked open
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'tin_capsule_1')
        r = self.cl('robot', 'place', '%s:slot_7' % EL, ok=False)
        self.assertIn('EMPTY_CAPSULE', r.out + r.err)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'scrape', '--from', 'prod', '--to', 'tin_capsule_1', '--mass', '1.2mg')
        self.cl('robot', 'pick', 'tin_capsule_1')
        r = self.cl('robot', 'place', '%s:slot_7' % EL, ok=False)
        self.assertIn('CAPSULE_OPEN', r.out + r.err)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'recap', 'tin_capsule_1')                                           # fold it
        cap = w.containers['tin_capsule_1']
        self.assertEqual((cap.closure, cap.cap), ('folded', 'on'))
        self.cl('robot', 'pick', 'tin_capsule_1')
        r = self.cl('robot', 'place', '%s:slot_1' % EL, ok=False)                           # a sulfanilic acid standard is there
        self.assertIn('SLOT_OCCUPIED', r.out + r.err)
        self.cl('robot', 'place', '%s:slot_7' % EL)
        reg = [n for n in b.notes if n.get('registered')]
        self.assertEqual(reg[-1]['slot'], 7)
        self.assertIn(7, b.host.samples)
        self.assertNotIn(reg[-1]['template'], [k for k in b.host.templates if not k.startswith('world_')])
        r = self.cl('call', EL, 'template.read', '--substance_id', reg[-1]['template'], ok=False)   # the composition stays private
        self.assertIn('UNKNOWN_REFERENCE', r.out + r.err)
        r = self.cl('robot', 'scrape', '--from', 'prod', '--to', 'tin_capsule_1', '--mass', '1mg', ok=False)
        self.assertTrue('NO_ACCESS' in r.out + r.err or 'CAPPED' in r.out + r.err, r.out + r.err)   # folded shut
        t0 = self.lab.backend.now()
        self.cl('run', EL, 'measure', '--slots', '1,2,3', '--wait')
        self.assertGreater(self.lab.backend.now() - t0, 3 * 4 * EL_PER_ELEMENT_S - 1)       # ~14 min per CHNS sample (set_analysis_time)
        for e in ('C', 'H', 'N'):
            self.cl('run', EL, 'calibrate', e, '--from', '1,2,3', '--reference', 'oem_sulfanilic_acid')
        self.cl('run', EL, 'measure', '--slots', '7', '--wait')
        self.assertEqual(cap.location, {'instrument': EL, 'slot': 'ash'})
        self.assertFalse(cap.masses)
        r = self.cl('robot', 'pick', 'tin_capsule_1', ok=False)
        self.assertIn('BURNT', r.out + r.err)
        a = [x for x in b.host.completed_assays if x.get('slot_index') == 7][-1]
        want = BT.element_fractions({'acetanilide': 0.3e-3})
        for e in ('C', 'H', 'N'):
            self.assertAlmostEqual(a['fractions'][e], want[e], delta=0.004)                  # sulfanilic acid reported values: ~0.1 %


class Layout(unittest.TestCase):
    def test_tray_not_cabinet(self):
        self.assertIn(BT.TRAY, L.EXTRA_PLACES)
        self.assertEqual(L.EXTRA_PLACES[BT.TRAY]['station'], 'analysis')
        used = {p for _, _, ps in BT.TRAY_STOCK.values() for p in ps}
        self.assertTrue(used <= set(L.EXTRA_PLACES[BT.TRAY]['positions']))
        self.assertFalse([g for g in L.GLASSWARE if g[0] in ('dsc_pan', 'tin_capsule', 'hx_pan')])
        for iid in (DSC, HX, EL):
            self.assertEqual(L.station_of_instrument(iid), 'analysis')


if __name__ == '__main__':
    unittest.main()
