"""Own substances, reactions, tasks and an instrument in a folder outside the package (CHEMLAB_ADDITIONS).  Each case runs in a
process of its own, because the package reads the folder when it starts.  Two to three minutes.

    cd chemlab/tests_generic && python -m unittest test_additions
"""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from helpers import ROOT, tmpdir

SALT = {'formula': 'NaCl', 'molar_mass_kg_mol': 0.05844, 'phase': 'solid', 'density_kg_m3': 2160.0, 'fid_visible': False,
        'evidence': 'assumption', 'source': 'made for this test'}
TASK = '''"""An own task: weigh nothing, wait two minutes."""
from chemlab.labtasks import common as C


def make(template, seed):
    def world(lab):
        C.add(lab, 'vial', 'labware.agilent_hs_vial_20ml', 'bench_pad:P1', 'my salt', {'test_salt': 1e-3}, cap='off')

    def check(c):
        c.add('two minutes have passed', c.lab.backend.now() >= 120.0, c.lab.backend.now())
    return {'id': 'l4_own_wait_s%s' % seed, 'level': 4, 'template': 'own_wait', 'kind': 'an own task', 'instruments': ['mt_xpr204e'],
            'lab_config': lambda: C.world_config(['mt_xpr204e']), 'world': world, 'instruction': 'Wait two minutes.',
            'gold': 'set -e\\nchemlab wait 2min\\n', 'check': check, 'score': lambda c: 1.0, 'milestones': lambda c: [],
            'time_budget_s': 3600, 'variant': {'seed': seed}}


TEMPLATES = {'own_wait': make}
TASKS = [make('own_wait', 1)]
'''


def write(path, what):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(what if isinstance(what, str) else json.dumps(what))


def python(folder, *args):
    """(exit code, output, error text) of ``python ARGS`` in chemlab/, with CHEMLAB_ADDITIONS=folder."""
    env = {k: v for k, v in os.environ.items() if k not in ('CHEMLAB_ADDITIONS', 'CHEMLAB_INVENTORY')}
    if folder:
        env['CHEMLAB_ADDITIONS'] = folder
    p = subprocess.run([sys.executable, '-B', *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout, p.stderr


def own_probe(folder, name):
    """An instrument of one's own: the contract and the program of a probe of the library under another name."""
    code, out, err = python(None, '-c', "from chemlab.hosts import contract_index; print(contract_index()['instrument.vaisala_dmt152'])")
    assert code == 0, err
    c = json.loads(Path(out.strip()).read_text(encoding='utf-8'))
    c['asset_type_id'] = 'instrument.' + name
    write('%s/%s/asset.contract.json' % (folder, name), c)
    write('%s/%s/__init__.py' % (folder, name), '')
    write('%s/%s/runtime.py' % (folder, name), 'from asset_runtime.vaisala_dmt152 import VaisalaDmt152Runtime as MyProbeRuntime\n')
    return c


class Additions(unittest.TestCase):
    def setUp(self):
        self.dir = tmpdir()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def salt(self, **change):
        write(self.dir + '/data/substances.json', {'substances': {'test_salt': dict(SALT, **change)}})

    def test_1_own_task_and_substance_are_known_to_every_command(self):
        self.salt()
        write(self.dir + '/tasks/l4_own_wait.py', TASK)
        code, out, err = python(self.dir, '-m', 'chemlab.additions')
        self.assertEqual((code, err), (0, ''))
        self.assertIn('test_salt', out)
        self.assertIn('l4_own_wait', out)
        code, out, err = python(self.dir, '-m', 'chemlab.labtasks', 'list', '--level', '4')
        self.assertEqual(code, 0, err)
        self.assertIn('l4_own_wait_s1', out)
        code, out, err = python(self.dir, '-m', 'chemlab.labtasks', 'run', 'l4_own_wait_s1234', '--gold')      # any seed, found through make()
        self.assertEqual(code, 0, out + err)
        code, out, err = python(self.dir, '-c', "from chemlab.rl import registry as R; "
                                "print(sum('own_wait' in json.dumps(x) for x in R.load()), len(R.own_templates()))".replace('from', 'import json; from', 1))
        self.assertEqual(code, 0, err)
        known, templates = map(int, out.split())
        self.assertGreaterEqual(known, 1)
        self.assertEqual(templates, 1)
        code, out, err = python(self.dir, '-c', "import random; from chemlab.rl.registry import Sampler; s = Sampler('train', templates=['own_wait']); "
                                "print(*[s(random.Random(i)) for i in range(5)])")
        self.assertEqual(code, 0, err)
        for i in out.split():
            self.assertRegex(i, r'^l4_own_wait_s\d{4,}$')                    # training variants of the template that was named, nothing else

    def test_2_without_the_variable_nothing_is_known_and_the_package_is_unchanged(self):
        self.salt()
        write(self.dir + '/tasks/l4_own_wait.py', TASK)
        code, out, err = python(None, '-m', 'chemlab.labtasks', 'show', 'l4_own_wait_s1')
        self.assertNotEqual(code, 0)
        self.assertFalse(os.path.exists(ROOT + '/chemlab/labtasks/l4_own_wait.py'))
        code, out, err = python(None, '-c', "from chemlab.world import substances as S; print('test_salt' in S.table())")
        self.assertEqual(out.strip(), 'False', err)

    def test_3_own_instrument_in_the_lab(self):
        c = own_probe(self.dir, 'my_probe')
        write(self.dir + '/my_probe/instrument.json', {'name': 'My probe', 'brand': 'none', 'model': 'test', 'domain': 'test',
                                                         'station': 'bench', 'recipe': {
            'module': 'my_probe.runtime', 'cls': 'MyProbeRuntime', 'instance_in_ctor': True, 'advance': 'step_dt'}})
        code, out, err = python(self.dir, '-m', 'chemlab.gserve', '--only', 'my_probe', 'mt_xpr204e', '--run', 'chemlab list')
        self.assertEqual(code, 0, out + err)
        self.assertIn('my_probe', out)
        code, out, err = python(self.dir, '-m', 'chemlab.gserve', '--only', 'my_probe', '--run', 'chemlab describe my_probe')
        self.assertEqual(code, 0, out + err)
        self.assertIn('capabilities (', out)
        for cap in ('power.set', 'settings.configure'):
            self.assertIn(cap, c['capabilities'])
            self.assertIn(cap, out)

    def test_4_a_wrong_folder_is_said_in_one_sentence(self):
        def wrong(expected):
            for args in (['chemlab.additions'], ['chemlab.labtasks', 'list', '--level', '4'], ['chemlab.gserve', '--only', 'mt_xpr204e', '--run', 'chemlab list']):
                code, out, err = python(self.dir, '-m', *args)
                self.assertNotEqual(code, 0, args)
                self.assertRegex(out + err, expected)
                self.assertNotIn('Traceback', out + err)
        wrong('holds nothing for the lab')
        write(self.dir + '/data/substances.json', '{"substances": ')
        wrong('cannot be read')
        self.salt()
        d = json.loads(Path(self.dir + '/data/substances.json').read_text())
        d['substances']['water'] = SALT
        write(self.dir + '/data/substances.json', d)
        wrong('already has the substance water')
        self.salt()
        slip = {'reactants': {'test_salt': 1}, 'products': {'sodium_chlorid': 1}, 'conditions': {}, 'rate': {}}
        write(self.dir + '/data/reactions.json', {'reactions': {'own_change': slip}})
        wrong(r'the reaction own_change names the substance sodium_chlorid, which the lab does not know \(did you mean sodium_chloride\?\)')
        write(self.dir + '/data/reactions.json', {'reactions': {'own_change': {'equation': 'A -> B'}}})
        wrong('the reaction own_change needs "reactants" and "products"')
        os.remove(self.dir + '/data/reactions.json')
        write(self.dir + '/data/material_properties.json', {'substances': {'test_slat': {}}})
        wrong(r'properties of test_slat, a substance that the lab does not know \(did you mean test_salt\?\)')
        os.remove(self.dir + '/data/material_properties.json')
        write(self.dir + '/tasks/my_task.py', TASK)
        wrong(r'holds no file named l<level>_<name>\.py')
        os.remove(self.dir + '/tasks/my_task.py')
        write(self.dir + '/tasks/l4_workflows.py', TASK)
        wrong('the library has tasks in a file of this name')
        os.remove(self.dir + '/tasks/l4_workflows.py')
        own_probe(self.dir, 'my_probe')
        wrong('instrument.json is missing')

    def test_6_a_task_file_that_does_not_load_is_named(self):
        write(self.dir + '/tasks/l4_fine.py', 'TASKS = []\n')
        self.assertEqual(python(self.dir, '-m', 'chemlab.additions')[0], 0)
        write(self.dir + '/tasks/l4_slip.py', 'TASKS = [\n')
        code, out, err = python(self.dir, '-m', 'chemlab.additions')
        self.assertEqual(code, 2)
        self.assertRegex(err, r'^error: .+/tasks/l4_slip\.py does not load: SyntaxError: .+ line 1\)\n$')

    def test_5_the_shipped_registry_is_not_written_with_additions(self):
        self.salt()
        before = {p: p.stat().st_mtime_ns for p in Path(ROOT, 'chemlab/rl').glob('*.json*')}
        for sub in ('build', 'template-times'):
            code, out, err = python(self.dir, '-m', 'chemlab.rl.registry', sub)
            self.assertNotEqual(code, 0)
            self.assertNotIn('Traceback', out + err)
        self.assertEqual({p: p.stat().st_mtime_ns for p in Path(ROOT, 'chemlab/rl').glob('*.json*')}, before)


if __name__ == '__main__':
    unittest.main()
