"""Every world/bridges_*.py module imports (load_plugins skips a broken module instead of failing every lab)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.world import bridges as B                    # noqa: E402


class PluginsLoad(unittest.TestCase):
    def test_no_skipped_bridge_module(self):
        B.load_plugins()
        self.assertEqual(B.PLUGIN_ERRORS, {})


if __name__ == '__main__':
    unittest.main()
