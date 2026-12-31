"""What somebody meets in the first hour: downloading, a missing folder, mistyped commands, level 6, several tries of a model, the
environment server's defaults.  Two to three minutes.

    cd chemlab/tests_generic && python -m unittest test_first_steps
"""
import contextlib
import fnmatch
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from helpers import ROOT, run, tmpdir

from chemlab import hosts
from chemlab.contract_text import argument_problems
from chemlab.glab import GenericLab, single

REPO = Path(ROOT).parent


def python(*args, **env):
    e = {k: v for k, v in os.environ.items() if k not in ('CHEMLAB_ADDITIONS', 'CHEMLAB_INVENTORY')}
    e.update(env)
    p = subprocess.run([sys.executable, '-B', *args], cwd=ROOT, env=e, capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout, p.stderr


class Download(unittest.TestCase):
    def test_requirements_name_what_the_download_needs(self):
        self.assertRegex((Path(ROOT) / 'requirements.txt').read_text(), r'(?m)^huggingface_hub')

    def test_data_only_leaves_the_3d_files_out(self):
        spec = importlib.util.spec_from_file_location('download_assets', REPO / 'tools' / 'download_assets.py')
        m = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(m)
        except ImportError as exc:
            self.skipTest(str(exc))
        for name in ('model.urdf', 'model.glb', 'model.blend', 'meshes/visual/body.obj'):
            self.assertTrue(any(fnmatch.fnmatch('assets/x/y/' + name, p) for p in m.HEAVY), name)
        for name in ('asset.contract.json', 'templates.json'):
            self.assertFalse(any(fnmatch.fnmatch('assets/x/y/' + name, p) for p in m.HEAVY), name)


class NoData(unittest.TestCase):
    def setUp(self):
        self.root = Path(tmpdir())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.enterContext(mock.patch.object(hosts, 'CHEMSIM_ROOT', self.root))
        self.enterContext(mock.patch.object(hosts, '_SAID', []))

    def test_missing_data_are_said_once_with_the_command_that_fetches_them(self):
        self.assertIn('tools/download_assets.py --data-only', hosts.data_problem())
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            for i in range(38):
                hosts.say_skipped('skipped module %d' % i)
        self.assertEqual(len(err.getvalue().splitlines()), 1)
        self.assertNotIn('skipped module', err.getvalue())

    def test_a_link_out_of_the_package_is_named(self):
        other = Path(tmpdir())
        self.addCleanup(shutil.rmtree, other, True)
        (other / 'initial_state.json').write_text('{}')
        (self.root / 'assets').symlink_to(other)
        self.assertIn('is a link to', hosts.data_problem())

    def test_with_data_a_broken_module_is_named(self):
        (self.root / 'assets').mkdir()
        (self.root / 'assets' / 'initial_state.json').write_text('{}')
        self.assertIsNone(hosts.data_problem())
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            hosts.say_skipped('skipped module x')
        self.assertEqual(err.getvalue(), 'skipped module x\n')


class Arguments(unittest.TestCase):
    SCHEMA = {'type': 'object', 'properties': {'temperature_k': {'type': 'number', 'minimum': 273.15, 'maximum': 583.15, 'x-unit': 'K'}},
              'required': ['temperature_k'], 'additionalProperties': False}

    def test_problems(self):
        self.assertEqual(argument_problems(self.SCHEMA, {'temperature_k': 300.0}), [])
        for args, wrong in (({'temperature_K': 300.0}, 'temperature_K'), ({}, 'temperature_k'), ({'temperature_k': 900.0}, '900')):
            p = argument_problems(self.SCHEMA, args)
            self.assertTrue(p, args)
            self.assertIn(wrong, ' '.join(x[0] for x in p))
            self.assertIn('temperature_k', ' '.join(x[1] or '' for x in p), args)

    def test_a_refused_call_names_the_argument_and_the_way_out(self):
        d = tmpdir()
        lab = GenericLab(d + '/lab', single(['ika_plate_rctdigital']))
        try:
            for value, word in (('--temperature_K 353.15', '--temperature_K'), ('--temperature_k 900', '900')):
                r = run(lab, 'call ika_plate_rctdigital heating.set_temperature %s' % value)
                self.assertNotEqual(r.exit_code, 0)
                head = r.err.splitlines()[0]
                self.assertIn(word, head)
                self.assertIn('\nfix: ', r.err)
                self.assertNotRegex(head, '[\u4e00-\u9fff]')
        finally:
            lab.stop()
            shutil.rmtree(d, ignore_errors=True)


class Commands(unittest.TestCase):
    def test_gserve_names_an_unknown_instrument(self):
        code, out, err = python('-m', 'chemlab.gserve', '--only', 'mt_xpr204e', 'nosuch', '--run', 'chemlab list')
        self.assertEqual(code, 2)
        self.assertIn('nosuch', err)
        self.assertNotIn('Traceback', err)

    def test_gserve_into_head(self):
        p = subprocess.run('%s -B -m chemlab.gserve --only mt_xpr204e --run "chemlab describe mt_xpr204e" | head -1' % sys.executable, shell=True, cwd=ROOT,
                           capture_output=True, text=True, timeout=600)
        self.assertNotIn('Traceback', p.stderr)
        self.assertEqual(len(p.stdout.splitlines()), 1)

    def test_level_6_is_listed_and_started_without_a_switch(self):
        code, out, err = python('-m', 'chemlab.labtasks', 'list', '--level', '6')
        self.assertEqual(code, 0, err)
        ids = [l.split()[0] for l in out.splitlines()]
        self.assertEqual({re.match(r'l6_lab(\d)', i).group(1) for i in ids}, set('12345'))
        d = tmpdir()
        self.addCleanup(shutil.rmtree, d, True)
        try:
            code, out, err = python('-m', 'chemlab.labtasks', 'session', 'start', 'l6_lab1_gc_monitored_ester', '--dir', d + '/s')
            self.assertEqual(code, 0, out + err)
            p = subprocess.run([sys.executable, '-B', '-m', 'chemlab.labtasks', 'session', 'cmd', '--dir', d + '/s', '--',
                                'chemlab robot pick nosuch; chemlab wait 30; chemlab robot pick nosuch2; chemlab wait 40'], cwd=ROOT, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
            t = p.stdout                                        # errors stand where they happened, not after everything else
            places = [t.index(x) for x in ("'nosuch'", '(waited 30 s)', "'nosuch2'", '(waited 40 s)', '[exit 0')]
            self.assertEqual(places, sorted(places), t)
            for cmd, word in (('chemlab robot goto storage && chemlab robot pick acetic_acid_100ml', 'DOOR_SHUT'),       # facts, no way out named
                              ('chemlab robot open-door acids_cabinet && chemlab robot pick acetic_acid_100ml && chemlab robot close-door acids_cabinet',
                               'GRIPPER_FULL')):
                code, out, err = python('-m', 'chemlab.labtasks', 'session', 'cmd', '--dir', d + '/s', '--', cmd)
                self.assertIn(word, err)
                self.assertNotIn('fix:', err)
        finally:
            python('-m', 'chemlab.labtasks', 'session', 'stop', '--dir', d + '/s')

    def test_a_kind_of_task_kept_for_the_tests_says_so(self):
        for args in (['show', 'l4_centrifuge_clarify_s1000'], ['run', 'l4_centrifuge_clarify_s1000', '--gold']):
            code, out, err = python('-m', 'chemlab.labtasks', *args)
            self.assertEqual(code, 2)
            self.assertIn('kept for the tests', err)
            self.assertIn('\nfix: take a fixed one: l4_centrifuge_clarify_1', err)
            self.assertNotIn('Traceback', err)

    def test_the_help_names_session(self):
        code, out, err = python('-m', 'chemlab.labtasks', '--help')
        self.assertEqual(code, 0)
        self.assertRegex(out, r'(?m)^ +session +\w')

    def test_an_unknown_task_asks_for_the_folder_of_additions(self):
        code, out, err = python('-m', 'chemlab.labtasks', 'show', 'l4_two_bottles_s1')
        self.assertEqual(code, 2)
        self.assertIn('is CHEMLAB_ADDITIONS set in this terminal?', err)

    def test_a_script_that_breaks_off_says_why(self):
        d = tmpdir()
        self.addCleanup(shutil.rmtree, d, True)
        Path(d + '/a.sh').write_text('set -e\necho "{}" | jq ".gross * 1000 | keys"\necho never\n')
        code, out, err = python('-m', 'chemlab.labtasks', 'run', 'l1_ta_dsc2500__close-lid', '--solution', d + '/a.sh', '--out', d + '/r')
        self.assertEqual(code, 1, out + err)
        self.assertRegex(out, r'(?m)^the script ended with exit code 5; its last error line: jq: error .+$')
        self.assertIn('\neverything it printed: %s/r/transcript.json\n' % d, out)
        code, out, err = python('-m', 'chemlab.labtasks', 'run', 'l1_ta_dsc2500__close-lid', '--noact', '--out', d + '/r')
        self.assertNotIn('the script', out)
        Path(d + '/a.sh').write_text('set -e\nchemlab robot pick nosuch\necho never\n')          # a refusal of the lab: the error, not the lines after it
        code, out, err = python('-m', 'chemlab.labtasks', 'run', 'l4_identify_solid_1', '--solution', d + '/a.sh', '--out', d + '/r')
        self.assertRegex(out, r"(?m)^the script ended with exit code \d; its last error line: error\[.+'?nosuch")

    def test_a_wrong_vessel_type_is_one_sentence(self):
        d = tmpdir()
        self.addCleanup(shutil.rmtree, d, True)
        example = REPO / 'docs' / 'handbook' / 'examples' / 'my_lab'
        if not example.is_dir():
            self.skipTest('%s is not here' % example)
        shutil.copytree(example, d + '/my_lab')
        f = Path(d + '/my_lab/tasks/l4_two_bottles.py')
        f.write_text(f.read_text(encoding='utf-8').replace("'labware.agilent_hs_vial_20ml'", "'labware.agilent_hs_vial_20'"), encoding='utf-8')
        code, out, err = python('-m', 'chemlab.labtasks', 'run', 'l4_two_bottles_s1', '--noact', '--out', d + '/r', CHEMLAB_ADDITIONS=d + '/my_lab')
        self.assertEqual(code, 2, out + err)
        self.assertRegex(err, r"^error: the task .+'labware.agilent_hs_vial_20' \(did you mean labware.agilent_hs_vial_20ml\?\).+\(l4_two_bottles.py, line \d+\)\n$")

    def test_session_start_says_how_to_hand_in_there(self):
        from chemlab.labtasks import session
        from chemlab.rl.episode import TOOLS_HINT
        for kind, (said, _) in zip(('bash', 'bash_fresh'), session.SUBMIT):
            t = session.hand_in(TOOLS_HINT[kind], 'my dir')
            self.assertIn(said, TOOLS_HINT[kind])
            self.assertNotIn('submit', t)
            self.assertTrue(t.endswith("hand in with `python -m chemlab.labtasks session check --dir 'my dir'`; the task is then checked."), t)

    def test_the_version_and_the_full_weight_in_grams(self):
        import chemlab
        d = tmpdir()
        lab = GenericLab(d + '/lab', single(['mt_xpr204e']))
        try:
            self.assertEqual(run(lab, '--version').out, 'ChemLab %s\n' % chemlab.__version__)
            r = json.loads(run(lab, 'run mt_xpr204e weigh --stable --json').out)
            self.assertAlmostEqual(r['gross_g'], r['gross_kg'] * 1e3)
            self.assertIn('net_g', r)
        finally:
            lab.stop()
            shutil.rmtree(d, ignore_errors=True)

    def test_volume_rest_is_named_where_the_lab_takes_it(self):
        from types import SimpleNamespace
        from chemlab.generic import ROBOT_HELP, robot_help
        from chemlab.labtasks import common as C
        from chemlab.world.world import WorldError
        self.assertNotIn('|rest', robot_help())
        self.assertIn(ROBOT_HELP.partition('\n\nfiltration:')[0], robot_help())
        room = robot_help(SimpleNamespace(lab_stations=object()))
        self.assertIn('--volume 2.5mL|rest [--layer', room)
        self.assertIn('rest = what is there, at most 10 mL\n', room)
        d = tmpdir()
        lab = GenericLab(d + '/lab', C.world_config(['mt_xpr204e'])).start()
        try:
            w = lab.backend.world
            for cid, pos, ml in (('some', 'P1', 3.0), ('drop', 'P2', 0.05), ('empty', 'P3', 0.0)):
                w.new_container(cid, 'labutopia.beaker_50ml', w.parse_location('bench_pad:%s' % pos), masses={'water': ml * 1e-3} if ml else {})
            w.robot.goto('bench')
            room = SimpleNamespace(doors=())
            for stations, frm, fix in ((None, 'some', None), (room, 'some', 'draw what is there: --volume rest'), (room, 'drop', None)):
                with mock.patch.object(w, 'lab_stations', stations), self.assertRaises(WorldError) as got:
                    w.robot.pipette(frm, 'empty', '5mL')
                self.assertEqual((got.exception.code, got.exception.fix), ('NOT_ENOUGH_LIQUID', fix), frm)
        finally:
            lab.stop()
            shutil.rmtree(d, ignore_errors=True)

    def test_the_safety_card_names_no_program_files(self):
        from chemlab.labtasks import common as C
        d = tmpdir()
        lab = GenericLab(d + '/lab', C.world_config(['mt_xpr204e']))
        try:
            r = run(lab, 'safety')
            self.assertEqual(r.exit_code, 0)
            self.assertNotRegex(r.out, r'\w\.py\b')
        finally:
            lab.stop()
            shutil.rmtree(d, ignore_errors=True)


class Model(http.server.BaseHTTPRequestHandler):
    """A model that hands in at once."""
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        b = json.dumps({'choices': [{'message': {'role': 'assistant', 'content': 'submit'}, 'finish_reason': 'stop'}], 'usage': {}}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


class Tries(unittest.TestCase):
    def test_every_task_is_played_k_times_and_none_twice(self):
        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Model)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        d = tmpdir()
        self.addCleanup(shutil.rmtree, d, True)
        cmd = ['-m', 'chemlab.rl.play', '--url', 'http://127.0.0.1:%d/v1' % srv.server_port, '--model', 'none', '--task', 'l1_ta_dsc2500__close-lid',
               '--tries', '2', '--out', d + '/o.jsonl', '--talks', d + '/talks', '--workers', '2']
        for _ in range(2):                                      # the second call finds both tries done
            code, out, err = python(*cmd)
            self.assertEqual(code, 0, out + err)
            rows = [json.loads(l) for l in Path(d + '/o.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(sorted(r['try'] for r in rows), [1, 2], rows)
            self.assertEqual({r['version'] for r in rows}, {__import__('chemlab').__version__})
            self.assertEqual(len(os.listdir(d + '/talks')), 2)
        self.assertIn('at least one try', out)

    def test_without_levels_only_level_2_and_3_and_the_first_line_says_so(self):
        import argparse
        from chemlab.rl import play
        from chemlab.rl.registry import load
        reg, _ = load()
        for levels, split, want in ((None, list(play.CLEAN), {2, 3}), ('2,3,4,5', list(play.CLEAN), {2, 3, 4, 5}), (None, ['test_l5'], {5}), (None, ['train'], {2, 3})):
            ids = play.choose(argparse.Namespace(task=None, levels=levels, split=split, n=40, seed=0))
            self.assertEqual({play.level_of(i, reg) for i in ids}, want, (levels, split))
        code, out, err = python('-m', 'chemlab.rl.play', '--url', 'http://127.0.0.1:%d/v1' % free_port(), '--model', 'none', '--out', '/nonexistent/x')
        self.assertRegex(out.splitlines()[0], r'^20 tasks \(L2: \d+, L3: \d+\), .+; only L2 and L3: for all levels add --levels 2,3,4,5$')
        self.assertIn('nothing was played', err)


class Server(unittest.TestCase):
    def test_the_environment_server_takes_the_limits_of_each_level(self):
        port = free_port()
        d = tmpdir()
        self.addCleanup(shutil.rmtree, d, True)
        with open(d + '/log', 'w') as log:
            p = subprocess.Popen([sys.executable, '-B', 'training/env_server.py', '--port', str(port), '--n', '2', '--log', d + '/e.jsonl'], cwd=ROOT,
                                 stdout=log, stderr=log)
        try:
            for task, turns in (('l1_ta_dsc2500__close-lid', 10), ('l4_crystal_identity_s197', 850)):
                r = post(port, '/reset', {'task_id': task, 'tag': 'test'}, p, d + '/log')
                self.assertEqual(r['info']['max_turns'], turns, r['info'])
            r = post(port, '/sample', {'split': 'train', 'levels': [4], 'n': 3, 'templates': ['identify_solid']}, p, d + '/log')
            self.assertEqual({i.rsplit('_s', 1)[0] for i in re.findall(r'l4_\w+', json.dumps(r))}, {'l4_identify_solid'}, r)
        finally:
            p.terminate()
            p.wait(60)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def post(port, path, obj, server, log, wait_s=300):
    """The server's answer; waits until it listens."""
    req = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), data=json.dumps(obj).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            raise AssertionError('%s: %s' % (exc, exc.read()[-500:])) from None
        except OSError:
            if server.poll() is not None or time.time() - t0 > wait_s:
                raise AssertionError('the server did not start: %s' % Path(log).read_text()[-800:]) from None
            time.sleep(0.5)


if __name__ == '__main__':
    unittest.main()
