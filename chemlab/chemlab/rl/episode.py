"""One task lab, turn by turn: the core of the session (labtasks/session.py), ChemLabEnv (env.py) and the expert recorder.

An Episode builds the task's lab exactly as ``run_task`` does (its instruments of the default lab + the task world, the material
world when the task has one), then takes one action per turn:

* ``bash``       - a command typed into the agent's terminal: by default one persistent bash per episode in the agent sandbox
                   (rl/shell.py; Landlock + seccomp; variables, functions and the directory carry over; jq, pipes, files in the
                   work dir), as the golds are written; ``shell='fresh'``: a new ``bash -c`` per command (the old way);
* ``chemlab``    - argv of one chemlab command (tool mode), handled in-process by the same core the sandboxed client reaches
                   through the socket (no shell: nothing else is reachable, so this needs no sandbox);
* ``write_file`` / ``read_file`` - a text file in the agent's work dir (report.json, reading.txt ...), confined to it;
* ``submit``     - the agent is done (the caller ends the episode and judges it).

Lab time is the simulated clock (``chemlab wait``, long actions and robot moves advance it; thinking does not), counted from the
moment the task world is ready.  Once the lab-time budget is used up, chemlab refuses the agent's further requests (exit 3,
nothing is sent; ``budget_guard=False`` turns this off) and the persistent shell's running command is stopped as by Ctrl-C, so a
loop cannot run the lab past the budget within one turn; ChemLabEnv then ends the episode.  Polling is refused the same way: the
same request more than POLL_REPEAT_LIMIT times in one turn while the lab clock stands still (reads take no lab time, so a loop
that waits for an instrument without ``chemlab wait`` would spin until the wall-clock timeout) gets exit 2 and the command is
stopped (``poll_guard=False`` turns this off).  ``judge()`` runs the task's checker (compile/tasks/common.judge): pass, checks,
score, and for world tasks with milestones the progress (phi at the end, and ``progress_start`` where the agent took over).
Safety events count from the start (the task world's own set-up is not the agent's).
"""
import json
import os
import re
import shlex
import time
from pathlib import Path

from ..compile.tasks.common import judge as _judge, lab_config
from ..glab import GenericLab
from .. import reply_style as _RS

# lab seconds an episode may use when the task names no time_budget_s (the L2/L3 class tasks).  Assumption, checked against the
# golds: the longest L2/L3 gold uses a small fraction of it (rl/data/trajectories/stats.json).
DEFAULT_BUDGET_S = {1: 600.0, 2: 4 * 3600.0, 3: 4 * 3600.0, 4: 8 * 3600.0, 5: 8 * 3600.0}
MAX_FILE_BYTES = 1 << 20
DEFAULT_MAX_OBS_CHARS = 16000        # an observation longer than this keeps its head and tail (ChemLabEnv, expert trajectories)
TOOLS_HINT = {
    'bash': ('You work in a terminal: a bash shell in your sandbox that stays open for the whole task (variables, functions and the '
             'current directory carry over). Each turn, send one command (several lines are fine); you get its output, exit code '
             'and the lab time. The `chemlab` command reaches the lab (start with chemlab help); jq, grep, sed, awk, bc and the usual '
             'text tools are there; no network. Your home directory is the work directory. When you are done, submit (the `submit` '
             'tool, or the word submit alone); the task is then checked.'),
    'bash_fresh': ('Tools: `bash` (one bash command per turn in your sandbox, each in a new shell: files in your work directory '
                   'persist, shell variables do not; the `chemlab` command, jq and the usual tools), `submit` (you are done; the '
                   'task is then checked).'),
    'tools': ('Tools: `chemlab` (one chemlab command per turn, e.g. chemlab help, chemlab describe INST, chemlab robot ...), '
              '`write_file` (a text file in your work directory, e.g. a report), `read_file` (a file in your work directory), '
              '`submit` (you are done; the task is then checked).'),
}
SHELLS = ('persistent', 'fresh')
HISTORY_FILE = 'history.jsonl'      # run_dir/history.jsonl, one JSON object per turn: turn, tool, command, exit, lab_time_s,
                                     # dt_lab_s, reply (the raw stdout + stderr, before clipping)
POLL_REPEAT_LIMIT = 30               # identical requests in one turn with the lab clock standing still = polling (assumption: no gold
                                     # repeats one request more than a few times between clock moves; the 10-28 expert sweep)


def fmt_hms(s):
    s = int(round(max(0.0, float(s))))
    return '%d:%02d:%02d' % (s // 3600, s % 3600 // 60, s % 60)


def budget_of(task):
    b = task.get('time_budget_s')
    return float(b) if isinstance(b, (int, float)) and b > 0 else DEFAULT_BUDGET_S.get(task.get('level'), 4 * 3600.0)


def clip_text(text, limit):
    """text, or its head and tail with a note in the middle when it is longer than ``limit`` characters (limit <= 0: no clip)."""
    if not limit or limit <= 0 or len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return '%s\n...[%d characters cut; ask for less, e.g. a slot name or --last N]...\n%s' % (text[:head], len(text) - limit, text[-tail:])


_SHELL_OPS = re.compile(r'\|\||&&|[|;&\n<>`]|\$\(')


def _clip_options(action):
    """Compact replies: the options of the chemlab command behind a clipped reply that narrow it or keep it whole (facts of the
    interface, from generic.py), or '' when the reply is not one chemlab command's."""
    tool = action.get('tool') if isinstance(action, dict) else None
    if tool == 'chemlab':
        argv = [str(a) for a in (action.get('argv') or [])]
        argv = argv[1:] if argv[:1] == ['chemlab'] else argv
        piped = False
    elif tool == 'bash':
        cmd = str(action.get('command') or '')
        segs = [x.strip() for x in _SHELL_OPS.split(cmd) if x.strip()]
        mine = [x for x in segs if x.split()[:1] == ['chemlab']]
        if len(mine) != 1:
            return ''
        try:
            argv = shlex.split(mine[0])[1:]
        except ValueError:
            return ''
        piped = len(segs) > 1
    else:
        return ''
    words = [a for a in argv if not a.startswith('-')]
    sub = words[0] if words else None
    helpish = sub in (None, 'help') and len(words) <= 1 or '--help' in argv or '-h' in argv or (sub == 'robot' and len(words) == 1)
    opts = []
    inst = words[1] if len(words) > 1 else 'INST'
    if helpish:
        if sub == 'robot' or (len(words) > 1 and words[0] == 'robot'):
            opts.append('chemlab robot --help has no sections')
    elif sub == 'describe' and len(words) == 2:
        opts.append('chemlab describe %s takes one section: verbs, caps, state, or a name PREFIX (the names starting with it); '
                    'chemlab help %s NAME shows one verb or capability' % (inst, inst))
    elif sub == 'help' and len(words) == 2:
        opts.append('chemlab help %s NAME shows one verb or capability; chemlab describe %s verbs|caps|state|PREFIX one section' % (inst, inst))
    elif sub == 'list' and '--inventory' in argv or sub == 'list' and '--shelf' in argv:
        opts.append('chemlab list --inventory takes one STATION, PLACE or INST (only what is there)')
    elif sub == 'list':
        opts.append('chemlab list takes --domain D')
    elif sub == 'log':
        opts.append('chemlab log takes --last N (default 20) and --full')
    elif sub == 'read' and len(words) == 2:
        opts.append('chemlab read %s SLOT ... reads only those slots' % inst)
    if not helpish:
        opts.append('--save-to FILE writes the whole reply as JSON into your work dir')
    if not opts:
        return ''
    return ('`chemlab %s` in this command: ' % sub if piped else '') + '; '.join(opts)


def clip_text_compact(text, limit, action=None):
    """Compact replies (chemlab/reply_style.py): as clip_text, but the note (inside the limit) states the full length, what is
    shown and only the options of that command."""
    if not limit or limit <= 0 or len(text) <= limit:
        return text
    opts = _clip_options(action or {})
    note_len = len('\n...[reply clipped: %d characters in all; shown: the first %d and the last %d%s]...\n' % (
        len(text), limit, limit, ('; ' + opts) if opts else ''))          # an upper bound: the numbers shown are <= limit
    keep = max(200, limit - note_len)
    head = int(keep * 0.7)
    tail = keep - head
    return '%s\n...[reply clipped: %d characters in all; shown: the first %d and the last %d%s]...\n%s' % (
        text[:head], len(text), head, tail, ('; ' + opts) if opts else '', text[-tail:])


class Episode:
    """One task lab.  ``Episode(task, run_dir).start()`` -> intro text; ``act({'tool': ..., ...})`` -> turn dict; ``judge()``."""

    def __init__(self, task, run_dir, *, sandbox=True, world_seed=None, intro=('list',), max_obs_chars=DEFAULT_MAX_OBS_CHARS, budget_s=None,
                 mode='bash', cmd_timeout_s=600, shell='persistent', budget_guard=True, poll_guard=True):
        if shell not in SHELLS:
            raise ValueError('shell must be one of %s' % ', '.join(SHELLS))
        self.task = task
        self.run_dir = Path(run_dir).resolve()
        self.sandbox = bool(sandbox)
        self.world_seed = world_seed
        self.intro_cmds = tuple(intro or ())
        self.max_obs_chars = max_obs_chars
        self.budget_s = float(budget_s) if budget_s else budget_of(task)
        self.mode = mode
        self.cmd_timeout_s = cmd_timeout_s
        self.shell_kind = shell
        self.budget_guard = bool(budget_guard)
        self.budget_refusals = 0
        self.poll_guard = bool(poll_guard)
        self.poll_refusals = 0
        self._poll = [None, {}, False]      # [lab clock, {argv: count} at that clock in this turn, interrupted in this turn]
        self.n_events0 = 0
        self.progress_start = None
        self.score_start = None
        self.prefix_turns = 0
        self.shell = None                   # the persistent shell (rl/shell.py), started with the first bash command
        self.lab = None
        self.turns = []
        self.t0_lab = 0.0
        self.t0_wall = None
        self.load_wall_s = None
        self.n_log0 = 0
        self.invalid_actions = 0
        self.submitted = False
        self.result = None
        self.intro = ''
        self.history = []                   # one record per turn (HISTORY_FILE; `chemlab history` reads it from the core)

    # ------------------------------------------------------------------ life cycle
    def config(self):
        cfg = lab_config(self.task)
        if self.world_seed is not None and isinstance(cfg.get('world'), dict):
            cfg['world']['seed'] = int(self.world_seed)
        return cfg

    def start(self):
        import shutil
        if self.run_dir.exists():
            if any(self.run_dir.iterdir()) and not ((self.run_dir / 'work').is_dir() or (self.run_dir / 'core_log.jsonl').exists()):
                raise FileExistsError('%s exists and is not an old run directory; give an empty or new directory' % self.run_dir)
            shutil.rmtree(self.run_dir)
        self.run_dir.mkdir(parents=True)
        self.t0_wall = time.monotonic()
        quiet = not self.sandbox
        if quiet:                                                           # the no-sandbox warning is for shell users; tool mode has no shell
            import contextlib
            import io
            with contextlib.redirect_stderr(io.StringIO()):
                self.lab = GenericLab(self.run_dir, self.config(), callers=tuple(self.task.get('callers', ('agent',))),
                                      sandbox=self.sandbox).start()
        else:
            self.lab = GenericLab(self.run_dir, self.config(), callers=tuple(self.task.get('callers', ('agent',))),
                                  sandbox=self.sandbox).start()
        if self.task.get('world'):
            self.task['world'](self.lab)
        self.lab.backend.wait_expected_events = tuple(self.task.get('expected_events') or ())   # waitwatch.py: these end no wait
        self.t0_lab = self.lab.backend.now()
        self.load_wall_s = time.monotonic() - self.t0_wall
        head = ('TASK %s (ladder level %d: %s; task tier %d)' % (self.task['id'], self.task['ladder_level'], self.task.get('mode', ''), self.task['level'])
                if self.task.get('ladder_level') else 'TASK %s (level %d)' % (self.task['id'], self.task['level']))   # sensory-ladder panel tasks
        parts = [head, '', self.task['instruction'].strip(), '',
                 'Lab-time budget: %s (h:mm:ss); the clock moves only with your commands (waits, long actions, robot moves). '
                 'Your work directory is where report files go.' % fmt_hms(self.budget_s),
                 TOOLS_HINT['bash_fresh' if self.mode == 'bash' and self.shell_kind == 'fresh' else self.mode]]
        for c in self.intro_cmds:                                           # what the agent's socket answers (a task may wrap the core)
            r = self.lab.server.core.handle(['chemlab'] + shlex.split(c), 'agent')
            parts += ['', '$ chemlab %s' % c, (r.out + r.err).rstrip()]
        self.intro = '\n'.join(parts) + '\n'
        self.n_log0 = len(self.lab.core.log.entries)
        self.lab.core.history = self.history        # `chemlab history` (generic.py) answers from this episode's record
        world = self.lab.backend.world
        self.n_events0 = len(world.events) if world is not None else 0
        if self.budget_guard or self.poll_guard:
            self._guard_budget()
        self.mark_start()
        return self.intro

    def mark_start(self, prefix_turns=0):
        """Where the agent takes over: the progress and the score there (None when the task has no milestones / score), and how
        many turns before it were an expert's (a curriculum start, env.reset(start_frac=...))."""
        self.prefix_turns = int(prefix_turns)
        if self.prefix_turns and self.lab.backend.world is not None:
            self.n_events0 = len(self.lab.backend.world.events)  # the expert's steps are not the agent's: its events do not count
        self.progress_start = self.progress_now()
        self.score_start = self.score_now()

    def progress_now(self):
        """phi of the task's milestones on the lab as it stands (None when the task has none)."""
        if not self.task.get('milestones'):
            return None
        from ..compile.tasks.common import Check, progress
        try:
            return progress(self.task['milestones'](Check(self.task, self.lab)))[0]
        except Exception:                                                   # noqa: BLE001 - the end-of-episode judge reports it
            return 0.0

    def score_now(self):
        """The task's score (world tasks: read from the world's truth) on the lab as it stands (None when the task has none)."""
        if not self.task.get('score'):
            return None
        from ..compile.tasks.common import Check
        try:
            return max(0.0, min(1.0, float(self.task['score'](Check(self.task, self.lab)))))
        except Exception:                                                   # noqa: BLE001
            return 0.0

    def events(self):
        """The world's safety and spill events since the start (not the task world's set-up)."""
        world = self.lab.backend.world if self.lab is not None else None
        return [e for e in (world.events[self.n_events0:] if world is not None else []) if e.get('kind') in ('safety', 'spill')]

    def severe_events(self):
        """Severe safety events since the start (world/safety.py), the task's expected_events left out."""
        from ..world import safety as SAFETY
        return [e for e, sev in SAFETY.counted(self.events(), self.task.get('expected_events') or ()) if sev == 'severe']

    def _guard_budget(self):
        """Wrap the core the agent reaches: after the lab-time budget, refuse; refuse polling (see the module doc)."""
        from ..core import Reply
        core = self.lab.server.core
        orig = core.handle

        def handle(argv, caller):
            if caller == 'agent' and self.budget_guard and self.lab_time() >= self.budget_s:
                self.budget_refusals += 1
                if self.budget_refusals == 1 and self.shell is not None:
                    self.shell.interrupt()
                return Reply(3, '', 'chemlab: the lab-time budget of this task (%s) is used up; nothing was sent. Submit.\n'
                             % fmt_hms(self.budget_s))
            if caller == 'agent' and self.poll_guard:
                now = self.lab.backend.now()
                if now != self._poll[0]:
                    self._poll[0], self._poll[1] = now, {}
                key = tuple(str(a) for a in argv)
                n = self._poll[1][key] = self._poll[1].get(key, 0) + 1
                if n > POLL_REPEAT_LIMIT:
                    self.poll_refusals += 1
                    if not self._poll[2] and self.shell is not None:
                        self._poll[2] = True
                        self.shell.interrupt()
                    return Reply(2, '', 'chemlab: the same request %d times while the lab clock stood still: reading does not let lab '
                                 'time pass, so polling waits forever. Wait between reads (chemlab wait 30s, or the verb\'s --wait); '
                                 'nothing was sent and the command was stopped.\n' % POLL_REPEAT_LIMIT)
            return orig(argv, caller)
        core.handle = handle

    def close(self):
        if self.shell is not None:
            self.shell.close()
            self.shell = None
        if self.lab is not None:
            try:
                self.lab.stop()
            except Exception:                                               # noqa: BLE001
                pass

    # ------------------------------------------------------------------ clock and counters
    def lab_time(self):
        return self.lab.backend.now() - self.t0_lab

    def out_of_time(self):
        return self.lab_time() >= self.budget_s

    def agent_entries(self):
        return self.lab.core.log.entries[self.n_log0:]

    def invalid_count(self):
        """Actions that were not valid tool calls + chemlab requests refused as bad usage (exit 2: nothing was sent) + polling
        the poll guard refused."""
        return self.invalid_actions + sum(1 for e in self.agent_entries() if e.get('exit') == 2) + self.poll_refusals

    def footer(self, code):
        return '[exit %s | lab time %s of %s]' % (code, fmt_hms(self.lab_time()), fmt_hms(self.budget_s))

    # ------------------------------------------------------------------ files in the work dir
    def work_path(self, rel):
        if not isinstance(rel, str) or not rel.strip() or '\x00' in rel:
            raise ValueError('give a file name in your work directory, e.g. report.json')
        work = self.lab.work.resolve()
        p = (work / rel.strip())
        rp = p.resolve()
        try:
            rp.relative_to(work)
        except ValueError:
            raise ValueError('%r is outside your work directory; use a plain file name such as report.json' % rel) from None
        if rp == work:
            raise ValueError('give a file name, not the directory')
        return rp

    def write_file(self, rel, content):
        p = self.work_path(rel)
        data = (content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)).encode('utf-8')
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('file too large (%d bytes, at most %d)' % (len(data), MAX_FILE_BYTES))
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        return len(data)

    def read_file(self, rel):
        p = self.work_path(rel)
        if not p.is_file():
            raise ValueError('no file %r in your work directory (files: %s)' % (rel, ', '.join(sorted(
                str(x.relative_to(self.lab.work)) for x in self.lab.work.rglob('*') if x.is_file())[:30]) or 'none'))
        b = p.read_bytes()
        if b'\x00' in b[:4096]:
            return '[binary file, %d bytes: %s]' % (len(b), p.name)
        return b.decode('utf-8', 'replace')

    # ------------------------------------------------------------------ one turn
    def act(self, action):
        """Do one action ({'tool': 'chemlab', 'argv': [...]} | {'tool': 'bash', 'command': str} | {'tool': 'write_file', 'path',
        'content'} | {'tool': 'read_file', 'path'} | {'tool': 'submit'} | {'tool': 'invalid', 'error': str}); returns the turn:
        {'turn', 'tool', 'action', 'exit', 'observation', 'stdout', 'stderr', 'lab_time_s', 'dt_lab_s', 'wall_s', 'invalid',
        'requests'}."""
        tool = action.get('tool')
        t_lab, t_wall, n_log, n_ref = self.lab_time(), time.monotonic(), len(self.lab.core.log.entries), self.budget_refusals
        n_poll = self.poll_refusals
        self._poll = [None, {}, False]
        out = err = ''
        code = 0
        invalid = False
        if tool == 'chemlab':
            argv = [str(a) for a in (action.get('argv') or [])]
            if argv[:1] == ['chemlab']:
                argv = argv[1:]
            r = self.lab.server.core.handle(['chemlab'] + argv, 'agent')      # what the socket reaches (a task may wrap it)
            out, err, code = r.out, r.err, r.exit_code
            self.lab.transcript.append({'caller': 'agent', 'command': shlex.join(['chemlab'] + argv), 'exit': code, 'stdout': out,
                                        'stderr': err, 'wall_s': round(time.monotonic() - t_wall, 3), 'timed_out': False,
                                        'sim_time_s': self.lab.backend.now(), 'tool': 'chemlab'})
        elif tool == 'bash':
            limit = action.get('timeout_s') or self.cmd_timeout_s
            if self.shell_kind == 'persistent':
                if self.shell is None:
                    from .shell import PersistentShell
                    self.shell = PersistentShell(self.lab)
                r = self.shell.run(str(action.get('command') or ''), timeout=limit)
            else:
                r = self.lab.sh(str(action.get('command') or ''), timeout=limit)
            out, err, code = r.out, r.err, r.exit_code
            notes = []
            if r.timed_out:
                notes.append('timed out after %s s wall time: the command was stopped' % limit)
            if getattr(r, 'restarted', ''):
                notes.append(r.restarted + ': variables, functions and the directory are reset')
            if self.budget_refusals > n_ref:
                notes.append('the lab-time budget is used up: chemlab refused %d request(s)%s' % (
                    self.budget_refusals - n_ref, '; the command was stopped' if self.shell_kind == 'persistent' else ''))
            if notes:
                err += ('' if not err or err.endswith('\n') else '\n') + ''.join('[%s]\n' % n for n in notes)
        elif tool == 'write_file':
            try:
                n = self.write_file(action.get('path'), action.get('content', ''))
                out = 'wrote %d bytes to %s\n' % (n, action.get('path'))
            except (ValueError, OSError) as exc:
                err, code, invalid = 'error: %s\n' % exc, 2, True
            self.lab.transcript.append({'caller': 'agent', 'command': 'write_file %s' % action.get('path'), 'exit': code, 'stdout': out,
                                        'stderr': err, 'content': action.get('content', ''), 'sim_time_s': self.lab.backend.now(),
                                        'tool': 'write_file'})
        elif tool == 'read_file':
            try:
                out = self.read_file(action.get('path'))
            except (ValueError, OSError) as exc:
                err, code, invalid = 'error: %s\n' % exc, 2, True
        elif tool == 'submit':
            self.submitted = True
            out = 'submitted; the task is checked now.\n'
        else:
            err, code, invalid = 'error: %s\n' % (action.get('error') or 'not a tool call'), 2, True
        if invalid:
            self.invalid_actions += 1
        new = self.lab.core.log.entries[n_log:]
        body = out
        if err:
            body += ('' if not body or body.endswith('\n') else '\n') + err
        if _RS.compact():
            obs = clip_text_compact(body.rstrip('\n'), self.max_obs_chars, action) + ('\n' if body.strip() else '') + self.footer(code)
        else:
            obs = clip_text(body.rstrip('\n'), self.max_obs_chars) + ('\n' if body.strip() else '') + self.footer(code)
        turn = {'turn': len(self.turns) + 1, 'tool': tool, 'action': {k: v for k, v in action.items() if k != 'tool'},
                'exit': code, 'observation': obs, 'stdout': out, 'stderr': err, 'lab_time_s': round(self.lab_time(), 3),
                'dt_lab_s': round(self.lab_time() - t_lab, 3), 'wall_s': round(time.monotonic() - t_wall, 4),
                'invalid': invalid or any(e.get('exit') == 2 for e in new) or self.poll_refusals > n_poll, 'requests': len(new)}
        self.turns.append(turn)
        self._record(action, turn, body)
        return turn

    def _record(self, action, turn, reply):
        """The turn into the episode's history (``self.history``, read by `chemlab history`) and one JSON line of HISTORY_FILE in
        run_dir (outside the agent's work dir: the agent cannot change it, and the work dir's files stay the agent's own)."""
        tool = turn['tool']
        if tool == 'chemlab':
            argv = [str(a) for a in (action.get('argv') or [])]
            command = shlex.join(['chemlab'] + (argv[1:] if argv[:1] == ['chemlab'] else argv))
        elif tool == 'bash':
            command = str(action.get('command') or '')
        elif tool in ('write_file', 'read_file'):
            command = '%s %s' % (tool, action.get('path'))
        elif tool == 'submit':
            command = 'submit'
        else:
            command = 'invalid: %s' % (action.get('error') or 'not a tool call')
        rec = {'turn': turn['turn'], 'tool': tool, 'command': command, 'exit': turn['exit'], 'lab_time_s': turn['lab_time_s'],
               'dt_lab_s': turn['dt_lab_s'], 'reply': reply}
        self.history.append(rec)
        try:
            with open(self.run_dir / HISTORY_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        except OSError:                                                     # noqa: PERF203 - the in-memory record is the source
            pass

    # ------------------------------------------------------------------ the checker
    def judge(self, final=True):
        """Run the task's checker.  final=True: the task's ``after`` hook, the lab stopped, results in run_dir (check.json,
        transcript.json, core_log.jsonl).  final=False: a provisional look (peek/) that leaves the lab running."""
        if final:
            if self.result is not None:
                return self.result
            if self.task.get('after'):
                self.task['after'](self.lab)
            self.close()
            out = self.run_dir
        else:
            out = self.run_dir / 'peek'
            out.mkdir(exist_ok=True)
        script = '\n'.join(x.get('command', '') for x in self.lab.transcript)
        res = _judge(self.task, self.lab, out, self.t0_wall, None, script)
        res['safety_events'] = self.events()
        res['expected_events'] = list(self.task.get('expected_events') or [])
        res['level'] = self.task.get('level')
        res['progress_start'] = self.progress_start
        res['score_start'] = self.score_start
        res['prefix_turns'] = self.prefix_turns
        res['lab_time_s'] = round(self.lab_time(), 3)
        res['budget_s'] = self.budget_s
        res['turns'] = len(self.turns)
        res['invalid'] = self.invalid_count()
        res['submitted'] = self.submitted
        if final:
            self.result = res
        return res
