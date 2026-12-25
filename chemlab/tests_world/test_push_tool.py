"""`chemlab robot push` and the tube furnace's tube_mouth slot.

    cd chemlab && python -m pytest -q tests_world/test_push_tool.py      (about 1 min)

The flag is read when chemlab.world.bridges_push is imported: this file sets it first, so run it in its own process."""
import os
import sys
import tempfile
import unittest

os.environ['EB_PUSH_TOOL'] = '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import bridges_push as BP                        # noqa: E402
from chemlab.world import bridges_react as BR                       # noqa: E402

TF1, MFC = 'carbolite_tf1_12_60_300', 'alicat_mc_1slpm_rev6'


class PushTool(unittest.TestCase):
    def setUp(self):
        self.assertTrue(BP.PUSH_TOOL)
        cfg = single([TF1, MFC], load_config())
        cfg['inventory'] = 'inventory_default.json'
        cfg['world'] = {'seed': 1}
        self.lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_push_'), cfg, sandbox=False)
        self.w = self.lab.backend.world

    def tearDown(self):
        self.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        self.assertEqual(r.exit_code == 0, ok, (a, r.out[-1500:], r.err[-500:]))
        return r

    def refused(self, code, *a):
        r = self.cl(*a, ok=False)
        self.assertIn(code, r.out + r.err)

    def test_push_and_draw_back(self):
        w, b = self.w, self.w.bridges[TF1]
        self.assertIn('tube_mouth', b.slots)
        self.assertEqual(w.containers[BR.TF1_HOOK_ID].location, {'place': BR.TF1_HOOK_REST, 'position': 'H1'})
        b1 = w.containers['boat_1']
        b1.add('copper_oxide', 60e-6)
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', TF1, 'power', 'off')
        self.refused('NOTHING_HELD', 'robot', 'push', 'boat_1', TF1 + ':tube')
        self.cl('robot', 'pick', 'boat_1')
        self.refused('HELD', 'robot', 'push', 'boat_1', TF1 + ':tube')
        self.refused('TUBE_CLOSED', 'robot', 'place', TF1 + ':tube_mouth')
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0.12')
        self.cl('robot', 'place', TF1 + ':tube_mouth')
        self.assertFalse([n for n in b.notes if 'charged' in n])                       # the mouth is not the heated length
        self.refused('NOTHING_HELD', 'robot', 'push', 'boat_1', TF1 + ':tube')
        self.cl('robot', 'pick', 'boat_2')
        self.refused('NOT_A_ROD', 'robot', 'push', 'boat_1', TF1 + ':tube')
        self.cl('robot', 'place', 'furnace_tray:F2')
        self.cl('robot', 'pick', BR.TF1_HOOK_ID)
        self.refused('NOT_IN_INSTRUMENT', 'robot', 'push', 'boat_2', TF1 + ':tube')
        self.refused('ALREADY_THERE', 'robot', 'push', 'boat_1', TF1 + ':tube_mouth')
        t0 = self.lab.backend.now()
        r = self.cl('robot', 'push', 'boat_1', TF1 + ':tube')
        self.assertIn('pushed boat_1', r.out)
        self.assertAlmostEqual(self.lab.backend.now() - t0, BP.PUSH_S, places=3)
        self.assertEqual(b1.location, {'instrument': TF1, 'slot': 'tube'})
        self.assertEqual(w.robot.holding, BR.TF1_HOOK_ID)                               # the rod stays in the gripper
        self.assertEqual(len([n for n in b.notes if 'charged' in n]), 1)
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0')
        self.refused('TUBE_CLOSED', 'robot', 'push', 'boat_1', TF1 + ':tube_mouth')
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0.12')
        r = self.cl('robot', 'push', 'boat_1', TF1 + ':tube_mouth')
        self.assertIn('drew boat_1', r.out)
        self.assertEqual(b1.location, {'instrument': TF1, 'slot': 'tube_mouth'})
        self.assertEqual(len([n for n in b.notes if 'discharged' in n]), 1)
        self.cl('robot', 'place', BR.TF1_HOOK_REST + ':H1')
        self.cl('robot', 'pick', 'boat_1')

    def test_rod_facts(self):
        w, b = self.w, self.w.bridges[TF1]
        g = b.push_guide(w.containers['boat_1'], 'tube_mouth', 'tube')
        self.assertAlmostEqual(g['reach_m'], 0.375 - 0.0435 + 0.010, places=4)
        self.assertFalse(g['toward_opening'])
        self.assertTrue(b.push_guide(w.containers['boat_1'], 'tube', 'tube_mouth')['toward_opening'])
        self.assertIsNone(b.push_guide(w.containers['boat_1'], 'tube', 'tube'))
        spec = BP.tool_spec(w, BR.TF1_HOOK_ID)
        self.assertEqual((spec['length_m'], spec['hook']), (0.670, True))
        self.assertGreaterEqual(spec['length_m'] - BP.HAND_HOLD_M, g['reach_m'])


if __name__ == '__main__':
    unittest.main()
