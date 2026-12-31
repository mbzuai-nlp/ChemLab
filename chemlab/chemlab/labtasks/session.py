"""Interactive task sessions: one task lab kept alive between calls, driven turn by turn (by a person, a script or an agent).

    python -m chemlab.labtasks.session start TASK_ID --dir D [--no-sandbox] [--world-seed N] [--shell fresh] [--json]
    python -m chemlab.labtasks.session cmd --dir D [--json] [--timeout S] -- 'chemlab robot goto storage'
    python -m chemlab.labtasks.session cmd --dir D -- 'W=$(chemlab run mt_xpr204e weigh --stable --json | jq .net_kg)'
    python -m chemlab.labtasks.session cmd --dir D -- 'echo "$W"'                    (the shell stays open: W is still there)
    python -m chemlab.labtasks.session cmd --dir D --argv -- list --inventory        (one chemlab command, no shell)
    python -m chemlab.labtasks.session cmd --dir D --write report.json < report.json  (a file into the work dir)
    python -m chemlab.labtasks.session cmd --dir D --read report.json
    python -m chemlab.labtasks.session status --dir D [--json]
    python -m chemlab.labtasks.session check --dir D [--peek [--masked]] [--json]   (the checker; ends the session unless --peek)
    python -m chemlab.labtasks.session stop --dir D

``start`` launches a small server process that owns the lab (the task's instruments of the default lab, the task world, the
material world) and answers on the unix socket D/ctl.sock; it prints the instruction and the first observation and returns once
the lab is ready.  ``cmd`` types one command into the session's terminal - one bash in the agent sandbox that stays open for
the whole session (rl/shell.py: variables, functions and the current directory carry over from one cmd to the next; as the
golds are written: chemlab, jq, pipes, files in the work dir) - and prints its stdout and stderr, then
``[exit N | lab time h:mm:ss of h:mm:ss]`` on stderr; the exit code is the command's.  ``start --shell fresh`` gives the old
behaviour (a new bash per cmd: files persist, variables do not).
``check`` runs the task's checker on the lab's truth (pass, checks, score, the reward of rl/reward.py) and stops the server.
``check --peek --masked`` is the provisional look a training loop may show the agent: only the milestone progress read from the
world (L4/L5), the safety-event counts and the lab time - no checks, no score, no reward, so the report values cannot be probed.
The server stops by itself after --idle-timeout seconds without a call (default 4 h).

Files in D: session.json (task, pid, state), intro.txt, turns.jsonl (every call: action, exit, stdout, stderr, lab time),
daemon.log, run/ (the lab: core_log.jsonl, work/ = the agent's work dir; check.json and transcript.json after check).

Python:
    from chemlab.labtasks.session import Session
    s = Session.start('l5_aspirin', D)          # s.intro
    t = s.cmd('chemlab list --inventory')        # {'exit', 'stdout', 'stderr', 'observation', 'lab_time_s', ...}
    res = s.check()                              # {'passed', 'score', 'checks', 'reward', 'reward_parts', ...}
"""
import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

CHEMLAB_ROOT = Path(__file__).resolve().parents[2]
CTL = 'ctl.sock'
DEFAULT_IDLE_S = 4 * 3600
SUBMIT = ((' When you are done, submit (the `submit` tool, or the word submit alone); the task is then checked.', ''),
          (', `submit` (you are done; the task is then checked).', '.'))     # how rl/episode.py says it (TOOLS_HINT), one for each kind of shell
_DETACHED = []


# ---------------------------------------------------------------------------------------------- socket helpers
def _with_dir_fd(d, fn):
    """Call fn('/proc/self/fd/N/ctl.sock') with N an O_PATH handle of directory d: unix socket paths are limited to 108 bytes."""
    dfd = os.open(str(d), os.O_PATH | os.O_DIRECTORY)
    try:
        return fn('/proc/self/fd/%d/%s' % (dfd, CTL))
    finally:
        os.close(dfd)


def _recv_all(conn):
    chunks = []
    while True:
        b = conn.recv(1 << 16)
        if not b:
            break
        chunks.append(b)
    return b''.join(chunks)


def _send_json(conn, obj):
    conn.sendall(json.dumps(obj, ensure_ascii=False).encode('utf-8') + b'\n')


def request(d, req, timeout=None):
    """Send one request to the session server in directory d; returns its reply (dict)."""
    d = Path(d).resolve()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        _with_dir_fd(d, s.connect)
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        s.close()
        raise SessionError('no session is running in %s (%s); see %s' % (d, exc.__class__.__name__, d / 'daemon.log')) from None
    with s:
        try:
            _send_json(s, req)
            s.shutdown(socket.SHUT_WR)
            data = _recv_all(s)
        except (ConnectionResetError, BrokenPipeError):                     # it ended while we were asking
            data = b''
    if not data:
        raise SessionError('the session server closed the connection without a reply; see %s' % (d / 'daemon.log'))
    rep = json.loads(data.decode('utf-8'))
    if not rep.get('ok', False) and rep.get('error'):
        raise SessionError(rep['error'])
    return rep


class SessionError(RuntimeError):
    pass


def _write_json(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, p)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True
    try:                                                                    # a zombie child of ours is not alive
        st = Path('/proc/%d/stat' % pid).read_text().split(')')[-1].split()
        return st[0] != 'Z'
    except OSError:
        return True


def masked_peek(res, parts):
    """What a training-mode peek shows: progress from the world's truth and the safety-event counts, nothing of the checks."""
    return {'final': False, 'masked': True, 'progress': res.get('progress'), 'progress_start': res.get('progress_start'),
            'milestones': [{'name': m['name'], 'met': m['met'] and m['open']} for m in res.get('milestones') or []],
            'severe_events': parts.get('severe', 0), 'minor_events': parts.get('minor', 0), 'lab_time_s': res.get('lab_time_s'),
            'budget_s': res.get('budget_s'), 'turns': res.get('turns'), 'invalid': res.get('invalid')}


# ---------------------------------------------------------------------------------------------- the server (owns the lab)
def serve(task_id, d, *, sandbox=True, world_seed=None, idle_s=DEFAULT_IDLE_S, intro=('list',), max_obs_chars=0, mode='bash',
          shell='persistent'):
    from ..rl.env import budget_for
    from ..rl.episode import Episode
    from ..rl.reward import RewardConfig, compute
    from ..rl.tasks import KeptForTests, resolve
    d = Path(d).resolve()
    meta_p = d / 'session.json'
    meta = {'task': task_id, 'pid': os.getpid(), 'state': 'starting', 'sandbox': bool(sandbox), 'world_seed': world_seed, 'shell': shell,
            'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'dir': str(d), 'run_dir': str(d / 'run')}
    _write_json(meta_p, meta)
    ep = None
    try:
        task = resolve(task_id)
        ep = Episode(task, d / 'run', sandbox=sandbox, world_seed=world_seed, intro=intro, max_obs_chars=max_obs_chars, mode=mode,
                     budget_s=budget_for(task), shell=shell)
        intro_text = ep.start()
        (d / 'intro.txt').write_text(intro_text)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if (d / CTL).exists():
            (d / CTL).unlink()
        _with_dir_fd(d, sock.bind)
        os.chmod(str(d / CTL), 0o600)
        sock.listen(8)
        sock.settimeout(1.0)
        meta.update({'state': 'ready', 'level': task['level'], 'instruments': task['instruments'], 'budget_s': ep.budget_s,
                     'load_wall_s': round(ep.load_wall_s, 3), 'lab_start_clock_s': ep.t0_lab})
        _write_json(meta_p, meta)
    except Exception as exc:                                                 # noqa: BLE001 - report the failure to `start`
        meta.update({'state': 'failed', 'error': str(exc) if isinstance(exc, KeptForTests) else '%s: %s' % (type(exc).__name__, exc)})
        _write_json(meta_p, meta)
        traceback.print_exc()
        if ep is not None:
            ep.close()
        return 1
    turns_f = open(d / 'turns.jsonl', 'a', encoding='utf-8')
    last = time.monotonic()
    stop = False
    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        while not stop:
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                if time.monotonic() - last > idle_s:
                    print('idle for %.0f s: stopping' % idle_s, flush=True)
                    break
                continue
            last = time.monotonic()
            with conn:
                conn.settimeout(None)
                try:
                    req = json.loads(_recv_all(conn).decode('utf-8') or '{}')
                    op = req.get('op')
                    if ep.result is not None and op not in ('status', 'stop'):
                        raise SessionError('the session was checked and is over; start a new one')
                    if op == 'act':
                        turn = ep.act(req['action'])
                        turns_f.write(json.dumps(turn, ensure_ascii=False) + '\n')
                        turns_f.flush()
                        rep = {'ok': True, 'turn': turn}
                        if req['action'].get('tool') == 'bash' and hasattr(ep.shell, 'last_pieces'):
                            pieces = ep.shell.last_pieces()
                            if [''.join(t for n, t in pieces if n == k) for k in (1, 2)] == [turn['stdout'], turn['stderr']]:
                                rep['pieces'] = pieces                      # (else: shortened or masked; then stdout first)
                    elif op == 'status':
                        rep = {'ok': True, 'status': {'task': task_id, 'level': task['level'], 'turns': len(ep.turns),
                                                       'lab_time_s': round(ep.lab_time(), 3), 'budget_s': ep.budget_s,
                                                       'clock_s': ep.lab.backend.now(), 'requests': len(ep.agent_entries()),
                                                       'invalid': ep.invalid_count(), 'checked': ep.result is not None,
                                                       'sandbox': ep.sandbox, 'shell': ep.shell_kind,
                                                       'shell_alive': bool(ep.shell and ep.shell.alive()),
                                                       'run_dir': str(ep.run_dir), 'work_dir': str(ep.lab.work)}}
                    elif op == 'check':
                        final = not req.get('peek')
                        res = ep.judge(final=final)
                        from ..rl.registry import ref_lab_time
                        r, parts = compute(res, RewardConfig(**(req.get('reward') or {})), ref_lab_time(task_id), task['level'])
                        res = dict(res, reward=r, reward_parts=parts, final=final)
                        if not final and req.get('masked'):
                            res = masked_peek(res, parts)
                        rep = {'ok': True, 'result': res}
                        if final:
                            meta.update({'state': 'checked', 'passed': res['passed'], 'score': res.get('score'), 'reward': r})
                            _write_json(meta_p, meta)
                            stop = True
                    elif op == 'stop':
                        rep = {'ok': True}
                        stop = True
                    else:
                        raise SessionError('unknown op %r' % op)
                except SessionError as exc:
                    rep = {'ok': False, 'error': str(exc)}
                except Exception as exc:                                     # noqa: BLE001 - the server keeps running
                    traceback.print_exc()
                    rep = {'ok': False, 'error': 'session server error: %s: %s' % (type(exc).__name__, exc)}
                try:
                    _send_json(conn, rep)
                except OSError:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        turns_f.close()
        ep.close()
        sock.close()
        try:
            (d / CTL).unlink()
        except OSError:
            pass
        if meta.get('state') not in ('checked',):
            meta['state'] = 'stopped'
        meta['stopped'] = time.strftime('%Y-%m-%d %H:%M:%S')
        _write_json(meta_p, meta)
    return 0


# ---------------------------------------------------------------------------------------------- the client
class Session:
    def __init__(self, d):
        self.dir, self.pieces = Path(d).resolve(), None
        self.intro = (self.dir / 'intro.txt').read_text() if (self.dir / 'intro.txt').exists() else ''

    def meta(self):
        try:
            return json.loads((self.dir / 'session.json').read_text())
        except (OSError, ValueError):
            return {}

    @classmethod
    def start(cls, task_id, d, *, sandbox=True, world_seed=None, idle_s=DEFAULT_IDLE_S, timeout_s=900, intro='list', python=None,
              shell='persistent'):
        d = Path(d).resolve()
        d.mkdir(parents=True, exist_ok=True)
        old = cls(d).meta()
        if old.get('state') in ('starting', 'ready') and _alive(old.get('pid')):
            raise SessionError('a session (%s, pid %s) is already running in %s: stop it first' % (old.get('task'), old.get('pid'), d))
        for name in ('session.json', 'intro.txt', 'turns.jsonl'):
            if (d / name).exists():
                (d / name).unlink()
        argv = [python or sys.executable, '-m', 'chemlab.labtasks.session', '_serve', task_id, '--dir', str(d), '--idle-timeout',
                str(idle_s), '--intro', intro or '']
        if not sandbox:
            argv.append('--no-sandbox')
        if world_seed is not None:
            argv += ['--world-seed', str(world_seed)]
        if shell != 'persistent':
            argv += ['--shell', shell]
        env = dict(os.environ)
        from . import level6 as L6
        from .. import additions, hosts
        why = hosts.data_problem() or additions.problem()
        if why:
            raise SessionError(why)
        try:
            L6.ensure_switch(task_id, env=env)                              # level 6: the server gets the task's own lab
        except L6.SwitchError as exc:
            raise SessionError(str(exc))
        env['PYTHONPATH'] = str(CHEMLAB_ROOT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            env.setdefault(k, '1')                                          # one lab needs no BLAS thread pool
        with open(d / 'daemon.log', 'ab') as log:
            p = subprocess.Popen(argv, cwd=str(CHEMLAB_ROOT), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 start_new_session=True)
        t0 = time.monotonic()
        while True:
            m = cls(d).meta()
            if m.get('pid') == p.pid and m.get('state') == 'ready':
                _DETACHED.append(p)                                         # the server outlives this call: keep its Popen
                return cls(d)
            if m.get('pid') == p.pid and m.get('state') == 'failed':
                p.wait(timeout=30)
                raise SessionError('the session did not start: %s (see %s)' % (m.get('error'), d / 'daemon.log'))
            if p.poll() is not None:
                raise SessionError('the session server exited (code %s) before the lab was ready; see %s' % (p.returncode, d / 'daemon.log'))
            if time.monotonic() - t0 > timeout_s:
                p.terminate()
                raise SessionError('the lab was not ready after %d s; see %s' % (timeout_s, d / 'daemon.log'))
            time.sleep(0.1)

    def act(self, action, timeout=None):
        rep = request(self.dir, {'op': 'act', 'action': action}, timeout=timeout)
        self.pieces = rep.get('pieces')                                     # what it printed, in the order it came
        return rep['turn']

    def cmd(self, command, timeout_s=600):
        """One command typed into the session's terminal (a persistent bash in the agent sandbox; --no-sandbox sessions: a plain
        bash in the work dir; --shell fresh: a new bash per command)."""
        return self.act({'tool': 'bash', 'command': command, 'timeout_s': timeout_s})

    def chemlab(self, *argv):
        """One chemlab command, in-process (no shell)."""
        return self.act({'tool': 'chemlab', 'argv': [str(a) for a in argv]})

    def write_file(self, path, content):
        return self.act({'tool': 'write_file', 'path': path, 'content': content})

    def read_file(self, path):
        return self.act({'tool': 'read_file', 'path': path})

    def status(self):
        return request(self.dir, {'op': 'status'}, timeout=60)['status']

    def check(self, peek=False, reward=None, masked=False):
        return request(self.dir, {'op': 'check', 'peek': bool(peek), 'reward': reward or {}, 'masked': bool(masked)})['result']

    def stop(self):
        try:
            request(self.dir, {'op': 'stop'}, timeout=60)
        except SessionError:
            m = self.meta()
            if m.get('pid') and _alive(m['pid']) and m.get('state') in ('starting', 'ready'):
                os.kill(m['pid'], signal.SIGTERM)


# ---------------------------------------------------------------------------------------------- CLI
def _print_turn(t, as_json, pieces=None):
    if as_json:
        print(json.dumps(t, ensure_ascii=False, indent=1))
        return
    for n, text in pieces or [(1, t.get('stdout')), (2, t.get('stderr'))]:
        if text:
            f = sys.stdout if n == 1 else sys.stderr
            f.write(text if text.endswith('\n') else text + '\n')
            f.flush()
    sys.stderr.write(t['observation'].rsplit('\n', 1)[-1] + '\n')


def _print_result(res, as_json):
    if as_json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    if res.get('masked'):
        for m in res.get('milestones') or []:
            print('%s %s' % ('DONE' if m['met'] else '....', m['name']))
        print('provisional look (masked): progress %s (from %s); safety events: %d severe, %d minor; lab time %.0f s of %.0f s' % (
            res.get('progress'), res.get('progress_start'), res['severe_events'], res['minor_events'], res['lab_time_s'], res['budget_s']))
        return
    for x in res.get('checks') or []:
        print('%s %s  %s' % ('PASS' if x['ok'] else 'FAIL', x['check'], x['detail'][:160]))
    print('%s: passed %s; score %s; reward %.4f (%s); %d turns, %d requests (%d refused), lab time %.0f s of %.0f s%s' % (
        'check' if res.get('final') else 'provisional check (peek)', res['passed'], res.get('score'), res['reward'],
        ', '.join('%s %s' % (k, res['reward_parts'][k]) for k in ('passed', 'partial', 'time_penalty', 'invalid_penalty', 'safety')),
        res['turns'], res['requests'], res['refused'], res['lab_time_s'], res['budget_s'],
        ('; safety events: %s' % res['safety_events'][:2]) if res.get('safety_events') else ''))


def hand_in(intro, d):
    """The first observation for somebody at the session's command line: there a lab is handed in with ``session check``, not with the
    word submit.  Only what ``start`` prints; Session.intro, the training server and the exams keep the text of rl/episode.py."""
    for said, end in SUBMIT:
        intro = intro.replace(said, '%s When you are done, hand in with `python -m chemlab.labtasks session check --dir %s`; the task is '
                                    'then checked.' % (end, shlex.quote(str(d))), 1)
    return intro


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m chemlab.labtasks.session', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('start', help='start a task lab in DIR and print the first observation')
    p.add_argument('task')
    p.add_argument('--dir', required=True)
    p.add_argument('--no-sandbox', action='store_true', help='run bash lines without the agent sandbox (trusted local use only)')
    p.add_argument('--world-seed', type=int)
    p.add_argument('--idle-timeout', type=float, default=DEFAULT_IDLE_S)
    p.add_argument('--intro', default='list', help='chemlab command(s) whose output the first observation shows (";"-separated, "" = none)')
    p.add_argument('--shell', default='persistent', choices=('persistent', 'fresh'),
                   help='persistent (default): one bash for the whole session; fresh: a new bash per cmd')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('cmd', help='one command in the session terminal (or --argv: one chemlab command; --write/--read: a work file)')
    p.add_argument('--dir', required=True)
    p.add_argument('--json', action='store_true')
    p.add_argument('--timeout', type=float, default=600, help='wall seconds for the command (then it is stopped; the shell stays)')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--argv', action='store_true', help='the words are the arguments of one chemlab command (no shell)')
    g.add_argument('--write', metavar='FILE', help='write stdin into FILE in the work dir')
    g.add_argument('--read', metavar='FILE', help='print FILE of the work dir')
    p.add_argument('words', nargs='*')
    for name in ('status', 'stop'):
        p = sub.add_parser(name)
        p.add_argument('--dir', required=True)
        p.add_argument('--json', action='store_true')
    p = sub.add_parser('check', help="run the task's checker (ends the session unless --peek)")
    p.add_argument('--dir', required=True)
    p.add_argument('--peek', action='store_true', help='a provisional check; the lab keeps running')
    p.add_argument('--masked', action='store_true', help='with --peek: only the milestone progress and safety counts (training)')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('_serve')
    p.add_argument('task')
    p.add_argument('--dir', required=True)
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--world-seed', type=int)
    p.add_argument('--idle-timeout', type=float, default=DEFAULT_IDLE_S)
    p.add_argument('--intro', default='list')
    p.add_argument('--shell', default='persistent', choices=('persistent', 'fresh'))
    a = ap.parse_args(argv)
    try:
        if a.cmd == '_serve':
            intro = tuple(x.strip() for x in a.intro.split(';') if x.strip())
            return serve(a.task, a.dir, sandbox=not a.no_sandbox, world_seed=a.world_seed, idle_s=a.idle_timeout, intro=intro,
                         shell=a.shell)
        if a.cmd == 'start':
            s = Session.start(a.task, a.dir, sandbox=not a.no_sandbox, world_seed=a.world_seed, idle_s=a.idle_timeout, intro=a.intro,
                              shell=a.shell)
            if a.json:
                print(json.dumps({'meta': s.meta(), 'intro': s.intro}, ensure_ascii=False, indent=1))
            else:
                print(hand_in(s.intro, a.dir), end='', flush=True)
                m = s.meta()
                print('[session ready: %s, lab loaded in %.1f s, server pid %s; next: python -m chemlab.labtasks.session cmd --dir %s -- '
                      "'chemlab ...'; to hand in: the same with check in place of cmd ...]" % (m.get('task'), m.get('load_wall_s') or 0, m.get('pid'), s.dir), file=sys.stderr)
            return 0
        s = Session(a.dir)
        if a.cmd == 'cmd':
            if a.write:
                t = s.write_file(a.write, sys.stdin.read())
            elif a.read:
                t = s.read_file(a.read)
            elif a.argv:
                if not a.words:
                    ap.error('cmd --argv needs the chemlab arguments')
                t = s.act({'tool': 'chemlab', 'argv': a.words})
            else:
                if not a.words:
                    ap.error('cmd needs a command line')
                line = a.words[0] if len(a.words) == 1 else ' '.join(a.words)
                t = s.act({'tool': 'bash', 'command': line, 'timeout_s': a.timeout})
            _print_turn(t, a.json, s.pieces)
            return t['exit'] if isinstance(t['exit'], int) and 0 <= t['exit'] < 256 else 1
        if a.cmd == 'status':
            m = s.meta()
            if m.get('state') not in ('starting', 'ready') or not _alive(m.get('pid')):
                print(json.dumps(dict(m, running=False), ensure_ascii=False, indent=None if not a.json else 1))
                return 0
            st = dict(s.status(), running=True)
            print(json.dumps(st, ensure_ascii=False, indent=None if not a.json else 1))
            return 0
        if a.cmd == 'check':
            if a.masked and not a.peek:
                ap.error('--masked goes with --peek')
            res = s.check(peek=a.peek, masked=a.masked)
            _print_result(res, a.json)
            return 0 if res.get('passed') or res.get('masked') else 1
        if a.cmd == 'stop':
            s.stop()
            print('stopped')
            return 0
    except SessionError as exc:
        print('session: %s' % exc, file=sys.stderr)
        return 5
    return 2


if __name__ == '__main__':
    sys.exit(main())
