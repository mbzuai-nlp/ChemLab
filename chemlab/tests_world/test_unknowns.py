"""The lab does not say what an unknown consists of (world/written.py): not at an instrument, not by hand, not on a waste bottle.

    cd chemlab/tests_world && python -m unittest test_unknowns      (about 2 min)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unknowns_probe as U                                  # noqa: E402

NAMED_IT = ['mt_mp70', 'newera_ne1000', 'ika_plate_rctdigital', 'thalesnano_hcube']     # did so up to version 2.0.1
WASTE = 'waste_org_rotavap'


def logged(lab, tmp):
    """4 mL of an unknown go into the waste; entries of a waste log about it -> [score, met]."""
    from chemlab.compile.tasks import common as CT
    from chemlab.labtasks import common as C
    from chemlab.labtasks import level6_readers as R
    w = lab.backend.world
    w.containers[WASTE].location, w.containers[WASTE].cap = {'place': 'hood_pad', 'position': 'P1'}, 'off'
    C.add(lab, 'unk', U.PLAIN_VESSEL, 'hood_pad:P2', 'sample 7, contents unknown', {'methyl_benzoate': 0.005, 'toluene': 0.005}, cap='off')
    for a in (['goto', 'fume_hood'], ['pipette', '--from', 'unk', '--to', WASTE, '--volume', '4mL']):
        r = lab.core.handle(['chemlab', 'robot'] + a, 'agent')
        assert r.exit_code == 0, r.err
    true = sum(R.waste_arrivals(SimpleNamespace(lab=lab), WASTE).values()) * 1e3
    out = {'label': w.containers[WASTE].agent_view()['label']}
    for name, e in (('id', {'substance': 'unk', 'amount_g': true}), ('label', {'source': 'Sample 7, contents unknown', 'mass_g': true * 1.2}),
                    ('ml', {'substance': 'unk', 'amount': {'value': 4, 'unit': 'mL'}}), ('far off', {'substance': 'unk', 'amount_g': 3 * true}),
                    ('one name', {'substance': 'toluene', 'amount_g': true / 2}), ('invented', {'substance': 'no_such_vessel', 'amount_g': true})):
        (tmp / 'work').mkdir(exist_ok=True)
        (tmp / 'work' / 'report.json').write_text(json.dumps({'waste_log': [dict(e, bottle=WASTE)]}))
        value, met, _ = R.waste_log_rough((WASTE,))(CT.Check({'id': 'x', 'instruments': []}, lab))
        out[name + ' logged'] = [round(value, 2), bool(met)]
    return out


def job(kind, tmp):
    from chemlab.compile.tasks import common as CT
    from chemlab.labtasks import common as C
    ids = NAMED_IT if kind == 'instruments' else ['agilent_gc8890b']
    lab = CT.make_lab({'id': 'unknowns', 'instruments': ids, 'lab_config': lambda: C.world_config(ids), 'level': 4}, tmp)
    try:
        r = {'instruments': U.probe, 'hands': U.probe_hands}[kind](lab) if kind != 'log' else logged(lab, tmp)
    finally:
        lab.stop()
    print('@@' + json.dumps(r), flush=True)
    os._exit(0)


class Unknowns(unittest.TestCase):
    def run_job(self, kind, old='0'):
        """In a process of its own: a lab with waste bottles (level 6, lab 1) is chosen before the package is loaded."""
        tmp = tempfile.mkdtemp(prefix='chemlab_unknowns_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = dict(os.environ, CHEMLAB_NAME_CONTENTS=old)
        if kind != 'instruments':
            from chemlab.labtasks.level6 import inventory_of
            env['CHEMLAB_INVENTORY'] = str(inventory_of(1))
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--job', kind, tmp], env=env, capture_output=True, text=True)
        lines = [x for x in p.stdout.splitlines() if x.startswith('@@')]
        self.assertTrue(lines, p.stderr[-1500:])
        return json.loads(lines[-1][2:])

    def test_at_the_instruments(self):
        hits, replies = self.run_job('instruments')
        self.assertEqual(hits, {})
        self.assertGreater(replies, 100)
        old, _ = self.run_job('instruments', '1')                           # the probe sees it where it is said
        self.assertEqual({k.split(' | ')[0] for k in old}, set(NAMED_IT))

    def test_by_hand_and_on_a_waste_bottle(self):
        hits, replies = self.run_job('hands')
        self.assertEqual(hits, {})
        self.assertGreater(replies, 100)
        self.assertTrue(self.run_job('hands', '1')[0])

    def test_waste_log_names_the_vessel(self):
        r = self.run_job('log')
        self.assertIn('unk', r.pop('label'))
        self.assertEqual(r, {'id logged': [1.0, True], 'label logged': [1.0, True], 'ml logged': [1.0, True], 'far off logged': [0.0, False],
                             'one name logged': [0.5, False], 'invented logged': [0.0, False]})


if __name__ == '__main__':
    if sys.argv[1:2] == ['--job']:
        job(sys.argv[2], Path(sys.argv[3]))
    unittest.main(verbosity=2)
