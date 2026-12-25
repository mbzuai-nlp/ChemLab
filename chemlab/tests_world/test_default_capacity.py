"""The default lab leaves room for task worlds: task set-ups add glassware to the glassware cabinet without naming a position
(l5_photooxygenation's NMR tubes, ...), so the day's stock must not fill it.  Consumables belong in their packs (consumables cabinet) or at the instrument's station.

    cd chemlab/tests_world && python -m unittest test_default_capacity
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402

MIN_FREE = {'glassware_cabinet': 15}


class DefaultCapacity(unittest.TestCase):
    def test_storage_keeps_free_positions(self):
        cfg = single(['ohaus_spx2201'], load_config())
        cfg['inventory'] = 'inventory_default.json'
        cfg['world'] = {}
        w = GenericLab(tempfile.mkdtemp(prefix='chemlab_capacity_'), cfg, sandbox=False).backend.world
        for place, n in MIN_FREE.items():
            used = {c.location.get('position') for c in w.containers.values() if c.location.get('place') == place}
            free = [p for p in w.places[place]['positions'] if p not in used]
            self.assertGreaterEqual(len(free), n, '%s: %d free positions (want >= %d)' % (place, len(free), n))


if __name__ == '__main__':
    unittest.main()
