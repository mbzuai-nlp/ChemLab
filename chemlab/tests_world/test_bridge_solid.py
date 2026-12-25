"""The solid-analysis bridges (world/bridges_solid.py) - TGA 5500 (world-driven sample: ledger mass
loss pushed to the runtime), Nabertherm L9 (crucibles: door / program / hot / organic-load rules, ashing and decomposition),
MiniFlex 600 (holder phases from the ledger) - and the solid tray.

    cd chemlab && python -m pytest -q tests_world/test_bridge_solid.py      (about 1 min)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import bridges_solid as BS                       # noqa: E402
from chemlab.world import layout as L                               # noqa: E402
from chemlab.world import substances as S                           # noqa: E402

TGA, L9, XRD, XPR = 'ta_tga5500', 'nabertherm_l9', 'rigaku_miniflex600_external_cooling', 'mt_xpr204e'
VIAL20 = 'labware.agilent_hs_vial_20ml'


def make_lab(iids):
    cfg = single(list(iids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_wbD_'), cfg, sandbox=False)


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

    def refused(self, code, *a):
        r = self.cl(*a, ok=False)
        self.assertIn(code, r.out + r.err)

    def new(self, cid, type_id, where, masses=None, cap='off'):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)


class Models(unittest.TestCase):
    def test_solid_templates_and_burnable(self):
        ids = {t['reaction_id'] for t in BS.solid_templates()}
        self.assertTrue({'calcium_oxalate_monohydrate_dehydration', 'calcination_calcium_carbonate'} <= ids)
        self.assertTrue(BS.burnable('aspirin'))
        self.assertFalse(BS.burnable('calcium_oxalate_monohydrate'))           # a metal salt: its own templates
        self.assertFalse(BS.burnable('sodium_bicarbonate'))
        self.assertEqual(BS.burn_rate(500.0), 0.0)
        self.assertAlmostEqual(BS.burn_rate(873.15), BS.BURN_K_MAX)

    def test_xrd_phase_map(self):
        lib = BS._xrd_library()
        for sid, ph in BS.XRD_PHASES.items():
            self.assertIn(ph, lib, ph)
            self.assertIn(sid, S.table(), sid)
        self.assertEqual(BS.xrd_phases({'calcium_carbonate': 0.9, 'silica': 0.05, 'aspirin': 0.05}),
                         [{'phase_id': 'calcite', 'weight_fraction': 0.9}, {'phase_id': 'quartz', 'weight_fraction': 0.05}])

    def test_tray_not_cabinet(self):
        self.assertEqual(L.EXTRA_PLACES[BS.SOLID_TRAY]['station'], 'analysis')
        used = {p for _, _, ps in BS.SOLID_STOCK.values() for p in ps}
        self.assertTrue(used <= set(L.EXTRA_PLACES[BS.SOLID_TRAY]['positions']))
        self.assertFalse([g for g in L.GLASSWARE if g[0] in ('tga_pan', 'crucible', 'xrd_holder')])


class TGABridge(Base):
    IIDS = (TGA,)

    def test_world_driven_mass_loss(self):
        w, b = self.w, self.w.bridges[TGA]
        self.new('lot', VIAL20, 'analysis_pad:P1', {'calcium_oxalate_monohydrate': 1e-3})
        self.new('cu', VIAL20, 'analysis_pad:P2', {'copper': 1e-3})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'tga_pan_1')
        self.refused('EMPTY_PAN', 'robot', 'place', '%s:tray_2' % TGA)
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'scrape', '--from', 'cu', '--to', 'tga_pan_1', '--mass', '10mg')
        self.cl('robot', 'pick', 'tga_pan_1')
        self.refused('METAL_IN_PLATINUM', 'robot', 'place', '%s:tray_2' % TGA)          # WWU TGA SOP p.2
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'pick', 'tga_pan_2')
        self.cl('robot', 'place', 'analysis_pad:P4')
        self.cl('robot', 'scrape', '--from', 'lot', '--to', 'tga_pan_2', '--mass', '10mg')
        self.cl('robot', 'pick', 'tga_pan_2')
        self.refused('TRAY_POSITION_OCCUPIED', 'robot', 'place', '%s:tray_1' % TGA)     # the lab's reference pan
        self.refused('AUTOSAMPLER_ONLY', 'robot', 'place', '%s:balance' % TGA)
        self.cl('robot', 'place', '%s:tray_2' % TGA)
        pan = w.containers['tga_pan_2']
        m0 = pan.contents_kg()
        self.cl('run', TGA, 'zero')
        self.cl('call', TGA, 'autosampler.load', '--position', '2')
        self.cl('wait', '60')
        self.assertEqual(pan.location, {'instrument': TGA, 'slot': 'balance'})
        self.cl('run', TGA, 'gas', 'N2', '25mL/min', '--balance', '10mL/min')
        self.cl('run', TGA, 'close')
        self.cl('run', TGA, 'set-temp', '300C', '--rate', '20K/min')
        self.cl('wait', '30min')
        lost = 1 - pan.contents_kg() / m0                                                  # CaC2O4.H2O -> CaC2O4: 12.3 %
        self.assertAlmostEqual(lost, S.molar_mass('water') / S.molar_mass('calcium_oxalate_monohydrate'), delta=0.003)
        self.assertAlmostEqual(b.host._mass(), pan.contents_kg(), delta=2e-9)              # the balance follows the ledger


class L9Bridge(Base):
    IIDS = (L9,)

    def test_rules_and_ashing(self):
        w = self.w
        self.new('batch', VIAL20, 'analysis_pad:P1', {'aspirin': 2e-3, 'sodium_chloride': 0.02e-3})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'crucible_1')
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'scrape', '--from', 'batch', '--to', 'crucible_1')                # all of it: 2 g of organic matter
        self.cl('robot', 'pick', 'crucible_1')
        self.refused('DOOR_CLOSED', 'robot', 'place', '%s:hearth_1' % L9)
        self.cl('run', L9, 'door', 'open')
        self.refused('ORGANIC_LOAD', 'robot', 'place', '%s:hearth_1' % L9)                # manual p.25: 1 g per charge here
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'pick', 'crucible_2')
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'scrape', '--from', 'crucible_1', '--to', 'crucible_2', '--mass', '0.3g')
        self.cl('robot', 'pick', 'crucible_2')
        self.cl('robot', 'place', '%s:hearth_1' % L9)
        c = w.containers['crucible_2']
        salt = c.mass('sodium_chloride')
        self.cl('run', L9, 'door', 'close')
        self.cl('run', L9, 'set-temp', '600C')
        self.cl('run', L9, 'wait-temp', '--max', '3h')
        self.refused('DOOR_CLOSED', 'robot', 'pick', 'crucible_2')
        self.cl('wait', '1h')
        self.cl('run', L9, 'door', 'open')
        self.refused('FURNACE_HOT', 'robot', 'pick', 'crucible_2')                         # manual p.51 / p.58
        self.cl('run', L9, 'set-temp', '25C')
        self.cl('run', L9, 'wait-temp', '--to', '150C', '--max', '4h')
        self.cl('robot', 'pick', 'crucible_2')
        self.assertLess(c.mass('aspirin'), 1e-3 * 0.3e-3)                                    # < 0.1 % left after 1 h at 600 C
        self.assertAlmostEqual(c.mass('sodium_chloride'), salt, places=12)


class XRDBridge(Base):
    IIDS = (XRD,)

    def test_holder_phases(self):
        w, b = self.w, self.w.bridges[XRD]
        self.new('prod', VIAL20, 'analysis_pad:P1', {'calcium_carbonate': 0.9e-3, 'calcium_oxide': 0.1e-3})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'xrd_holder_1')
        self.refused('EMPTY_HOLDER', 'robot', 'place', '%s:sample' % XRD)
        self.cl('robot', 'place', 'analysis_pad:P2')
        self.cl('robot', 'scrape', '--from', 'prod', '--to', 'xrd_holder_1', '--mass', '60mg')
        self.cl('robot', 'pick', 'xrd_holder_1')
        self.refused('DOOR_CLOSED', 'robot', 'place', '%s:sample' % XRD)
        self.cl('call', XRD, 'access.set_door_angle', '--angle_rad', '1.2')
        self.cl('robot', 'place', '%s:sample' % XRD)
        self.cl('call', XRD, 'access.set_door_angle', '--angle_rad', '0')
        self.cl('run', XRD, 'source', 'on', '--kv', '40kV', '--ma', '15mA', '--wait')
        self.cl('run', XRD, 'scan', 'from=28', 'to=38', 'step=0.02', 'time=0.2s', 'slit=standard', '--wait')
        s = b.scans()[-1]
        self.assertEqual((s['holder'], s['status']), ('xrd_holder_1', 'completed'))
        self.assertEqual([p['phase_id'] for p in s['phases']], ['calcite', 'lime'])
        meta = b.host.template_sample_truth(b.inst.host.instance_id)
        self.assertEqual({p['phase_id'] for p in meta['phases']}, {'calcite', 'lime'})


if __name__ == '__main__':
    unittest.main()
