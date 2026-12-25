"""`chemlab robot grip / set / release` and the SpeedExtractor E-916's cell gripper.

    cd chemlab && python -m pytest -q tests_world/test_cell_gripper.py

The flag is read when chemlab.world.bridges_cellgrip is imported: this file sets it first, so run it in its own process."""
import os
import sys
import tempfile
import unittest

os.environ['EB_E916_GRIPPER'] = '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import bridges_cellgrip as CG                    # noqa: E402
from chemlab.world import bridges_sep as BS                         # noqa: E402

X = BS.PSE_IID
METHOD = 'temp=100C pressure=100bar cycles=2 hold=5min discharge=1min solvents=1,0,0,0 flush=0s nitrogen=2min vial=60 cell=20mL'.split()


class CellGripper(unittest.TestCase):
    def setUp(self):
        self.assertTrue(CG.GRIPPER)
        cfg = single([X], load_config())
        cfg['inventory'] = 'inventory_default.json'
        cfg['world'] = {'seed': 1, X: {'lab_sample': False}}
        self.lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_cellgrip_'), cfg, sandbox=False)
        self.w = self.lab.backend.world
        self.w.new_container('cell_a', 'labware.buchi_e916_cell_20ml', {'place': 'hood_pad', 'position': 'P1'}, label='cell', cap='on')
        self.w.new_container('jar_a', 'labware.nalgene_wm_hdpe_250ml', {'place': 'hood_pad', 'position': 'P2'}, label='jar', cap='on')

    def tearDown(self):
        self.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        self.assertEqual(r.exit_code == 0, ok, (a, r.out[-1500:], r.err[-500:]))
        return r

    def refused(self, code, *a):
        r = self.cl(*a, ok=False)
        self.assertIn(code, r.out + r.err)

    def test_in_and_out_with_the_gripper(self):
        w = self.w
        tool, pad, rest = BS.PSE_TOOL_ID, BS.PSE_PAD + ':C1', BS.PSE_REST + ':G1'
        self.assertEqual(w.containers[tool].location, {'place': BS.PSE_REST, 'position': 'G1'})
        cell = w.containers['cell_a']
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', X, 'method', *METHOD)
        self.cl('run', X, 'set-temp', '100C')
        self.cl('run', X, 'open', 'shield')
        self.cl('run', X, 'open', 'drawer')
        self.refused('NOTHING_HELD', 'robot', 'grip', 'cell_a')
        self.cl('robot', 'pick', 'cell_a')
        self.refused('NO_HOLD', 'robot', 'place', X + ':cell_1')                   # the bare hand has no hold on a cell in the block
        self.refused('HELD', 'robot', 'grip', 'cell_a')
        self.cl('robot', 'place', pad)
        self.cl('robot', 'pick', 'jar_a')
        self.refused('NOT_A_GRIP_TOOL', 'robot', 'grip', 'cell_a')
        self.cl('robot', 'place', 'hood_pad:P2')
        self.cl('robot', 'pick', tool)
        self.refused('DOES_NOT_FIT', 'robot', 'grip', 'jar_a')
        self.refused('NOTHING_GRIPPED', 'robot', 'set', X + ':cell_1')
        self.refused('NOTHING_GRIPPED', 'robot', 'release')
        t0 = self.lab.backend.now()
        self.cl('robot', 'grip', 'cell_a')
        self.assertAlmostEqual(self.lab.backend.now() - t0, CG.GRIP_S, places=3)
        self.assertEqual(cell.location, {'place': BS.PSE_PAD, 'position': 'C1'})   # it still stands where it stood
        self.refused('TOOL_FULL', 'robot', 'grip', 'cell_a')
        self.refused('TOOL_ON_OBJECT', 'robot', 'goto', 'bench')
        self.refused('TOOL_ON_OBJECT', 'robot', 'place', rest)
        self.cl('robot', 'release')
        self.assertEqual(cell.location, {'place': BS.PSE_PAD, 'position': 'C1'})
        self.cl('robot', 'grip', 'cell_a')
        r = self.cl('robot', 'set', X + ':cell_1')
        self.assertIn('set cell_a', r.out)
        self.assertEqual(cell.location, {'instrument': X, 'slot': 'cell_1'})
        self.assertEqual(w.robot.holding, tool)                                     # the tool stays in the hand, off the cell
        self.assertFalse(w.containers[tool].info.get('gripped'))
        self.cl('robot', 'place', rest)
        self.refused('NO_HOLD', 'robot', 'pick', 'cell_a')                          # nor does the bare hand take it out
        self.cl('run', X, 'close', 'drawer')
        self.cl('robot', 'pick', tool)
        self.refused('BLOCK_CLOSED', 'robot', 'grip', 'cell_a')
        self.cl('run', X, 'open', 'drawer')
        self.cl('robot', 'grip', 'cell_a')
        self.refused('OCCUPIED', 'robot', 'set', 'hood_pad:P2')
        self.cl('robot', 'set', pad)
        self.assertEqual(cell.location, {'place': BS.PSE_PAD, 'position': 'C1'})
        self.cl('robot', 'place', rest)
        self.cl('robot', 'pick', 'cell_a')
        self.cl('robot', 'place', 'hood_pad:P1')


if __name__ == '__main__':
    unittest.main()
