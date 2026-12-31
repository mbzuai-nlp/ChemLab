"""The agent's terminal: one persistent bash per episode, inside the agent sandbox.

    sh = PersistentShell(lab)                    # lab: a GenericLab (its sandbox, work dir, chemlab client and socket)
    r = sh.run('X=$(chemlab read mt_xpr204e weight --json | jq .value)')
    r = sh.run('echo "$X"; cd sub; pwd')         # X and the directory are still there
    r.exit_code, r.out, r.err, r.timed_out, r.restarted
    sh.close()

A real terminal agent types into one shell that stays open: variables, functions, the current directory and `set` options
persist from one command to the next.  This module gives every episode such a shell (the old way, a fresh ``bash -c`` per
command, stays available as ``Episode(shell='fresh')``).

How it works.  One bash is started in the sandbox (sandbox.py: Landlock + seccomp, the same launcher as a fresh command) with a
fixed one-line driver as its ``-c`` script.  The driver reads one command at a time from a pipe (NUL-terminated, so a command
may span lines) and runs it with ``eval`` at the top level of the shell::

    while :; do while :; do <report the previous command>; read -r -d '' CMD || exit 0
        if __chemlab_set_rc <previous exit code>; eval -- "$CMD" </dev/null 9>&-; then RC=0; else RC=$?; fi; done; done

* the command runs at the top level of the shell, so ``declare``, functions, ``cd``, ``set``, ``export`` and ``trap`` act on
  the shell itself; ``$?`` at the start of a command is the previous command's exit code, as in a terminal;
* an incomplete or wrong command (an unclosed quote, ``if`` without ``fi``) is a syntax error of ``eval`` (exit 2), never a
  shell waiting for more input; error messages read as in a fresh ``bash -c`` ("bash: line 1: ...");
* the command's stdin is /dev/null (it cannot read the command channel); stdout and stderr go to two pipes the host reads;
  the end of the command (sequence number and exit code) comes on a third pipe (fd 9 above stands for its number), closed for
  the command itself, so nothing the command prints can be mistaken for the end;
* ``break`` / ``continue`` (``break N``) typed at the top level only end loops of the driver, which starts again and reports
  the command;
* ``set -e`` cannot end the shell: the command runs as an ``if`` condition, where bash ignores errexit; every command reports
  its exit code instead.  ``exit``, ``exec PROGRAM`` and fatal expansion errors (``set -u`` with an unset variable,
  ``${X?}``) do end the shell, as they would end a real one: the reply says so, and the next command gets a new shell (in the
  work directory, nothing defined);
* a command that runs longer than its wall-time limit is stopped as Ctrl-C stops a command line in a terminal: the host sends
  the shell SIGUSR1 (the driver's trap leaves every loop with ``break 99`` and the driver starts again, so the rest of the
  command is skipped) and kills the programs the command started; variables and the directory stay (the reply says "timed
  out", exit code 130).  Only when the shell does not come back (the command replaced the trap) is it killed, and the next
  command gets a new one;
* memory is limited as sandbox.py says: a program that asks for too much is refused by the kernel and reports it itself, and
  the shell goes on.  When bash itself asks for too much (``x=$(yes)``), it ends as after ``exit``;
* output is kept up to ``max_bytes`` per stream (the head, and the last ``tail_bytes``); the episode clips what the agent sees
  much earlier (episode.DEFAULT_MAX_OBS_CHARS).

Determinism: the shell adds no randomness of its own (no prompt, no job-control messages, no history).  Output of background
jobs (``cmd &``) lands in whichever later command is reading when it arrives, as in a terminal; that is timing-dependent.
"""
import os
import selectors
import signal
import subprocess
import time

from ..lab import ShellResult
from ..sandbox import LOOK_S, descendants, police                    # the memory limits: see the doc of sandbox.py

# The driver: one line, so a command's own line numbers read as in `bash -c` ("bash: line 1: ...").  FD is the status pipe.
# It keeps its own text in __chemlab_d and re-enters it after `break 99`: the timeout trap (SIGUSR1) breaks out of every loop -
# the command's and the driver's - and the driver starts again at the top level, so the shell and its state survive.
DRIVER_BODY = ('trap \'__chemlab_rc=130; __chemlab_last=130; break 99\' USR1; '
               'while :; do while :; do '
               'if [[ -n $__chemlab_p ]]; then builtin printf \'%s %d\\n\' "$__chemlab_p" "$__chemlab_rc" >&FD; __chemlab_p=; fi; '
               'IFS= builtin read -r -d \'\' __chemlab_c || builtin exit 0; '
               '__chemlab_p=${__chemlab_c%%$\'\\n\'*}; __chemlab_c=${__chemlab_c#*$\'\\n\'}; __chemlab_rc=0; '
               'if __chemlab_set_rc "$__chemlab_last"; eval -- "$__chemlab_c" </dev/null FD>&-; then __chemlab_rc=0; '
               'else __chemlab_rc=$?; fi; __chemlab_last=$__chemlab_rc; '
               'done; done; eval -- "$__chemlab_d"')


def driver(fd):
    import shlex
    body = DRIVER_BODY.replace('FD', str(int(fd)))
    return ('__chemlab_set_rc() { builtin return "$1"; }; __chemlab_p=; __chemlab_rc=0; __chemlab_last=0; __chemlab_d=%s; '
            'eval -- "$__chemlab_d"' % shlex.quote(body))


DEFAULT_MAX_BYTES = 8 << 20
DEFAULT_TAIL_BYTES = 1 << 20
GRACE_S = 3.0                       # after a timeout: how long the shell gets to report the killed command before it is replaced
CATCHUP_MAX_S = 600.0               # at most this much simulation catch-up (hosts.CatchUp) is added to one command's
                                    # wall limit - the catch-up of a long lab wait is not the command's own time, but a command
                                    # must still end


class _Buf:
    """Bytes of one stream: the first max_bytes and the last tail_bytes (the middle is counted, not kept)."""

    def __init__(self, max_bytes, tail_bytes):
        self.max, self.tail_max = max_bytes, tail_bytes
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = 0

    def add(self, b):
        room = self.max - len(self.head)
        if room > 0:
            self.head += b[:room]
            b = b[room:]
        if b:
            self.tail += b
            if len(self.tail) > self.tail_max:
                cut = len(self.tail) - self.tail_max
                self.dropped += cut
                del self.tail[:cut]

    def text(self):
        if not self.tail and not self.dropped:
            return self.head.decode('utf-8', 'replace')
        mid = '\n[... %d bytes of output not kept ...]\n' % self.dropped if self.dropped else ''
        return self.head.decode('utf-8', 'replace') + mid + self.tail.decode('utf-8', 'replace')


def _kill_all(pids):
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class PersistentShell:
    """One bash for the whole episode (see the module doc).  ``run(command)`` -> ShellResult with three extra attributes:
    ``restarted`` (a note when the shell ended or was replaced during this command, else ''), ``new_shell`` (this command was
    the first of a replacement shell) and ``shell_pid``."""

    def __init__(self, lab, caller='agent', *, max_bytes=DEFAULT_MAX_BYTES, tail_bytes=DEFAULT_TAIL_BYTES, record=True):
        self.lab = lab
        self.caller = caller
        self.max_bytes, self.tail_bytes = max_bytes, tail_bytes
        self.record = record                # append every command to lab.transcript, as GenericLab.sh does
        self.proc = None
        self.status_r = None
        self.status_fd = None
        self.seq = 0
        self.starts = 0
        self.commands = 0
        self._pending = b''
        self._order = []

    # ------------------------------------------------------------------ life cycle
    def _spawn(self):
        r, w = os.pipe()
        try:
            self.proc = subprocess.Popen(self.lab.shell_argv(driver(w)), env=self.lab.env(self.caller), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=(w,), start_new_session=True,
                                         cwd=str(self.lab.work))
        except Exception:
            os.close(r)
            raise
        finally:
            os.close(w)
        self.status_r, self.status_fd = r, w            # pass_fds keeps the number: the shell writes the status to fd w
        for f in (self.proc.stdout.fileno(), self.proc.stderr.fileno(), self.status_r, self.proc.stdin.fileno()):
            os.set_blocking(f, False)
        self.starts += 1
        self._pending = b''

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _kill(self):
        if self.proc is None:
            return
        pids = descendants(self.proc.pid)
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)                        # our own child's process group (background jobs too)
        except (ProcessLookupError, PermissionError):
            pass
        _kill_all(pids)                                                     # anything that left the group
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                f.close()
            except OSError:
                pass
        if self.status_r is not None:
            try:
                os.close(self.status_r)
            except OSError:
                pass
        self.proc, self.status_r = None, None

    def close(self):
        self._kill()

    def interrupt(self):
        """Stop the running command as Ctrl-C would (the driver's trap; the shell and its state stay).  Safe from another
        thread: the trap runs once the program the shell waits for has finished (e.g. a chemlab client that got its reply)."""
        if self.alive():
            try:
                os.kill(self.proc.pid, signal.SIGUSR1)
            except ProcessLookupError:
                pass

    # ------------------------------------------------------------------ one command
    def _exchange(self, data, tag, timeout):
        """Send data, collect stdout/stderr until the status line of ``tag``.  Returns {'rc', 'out', 'err', 'timed_out', 'note'}."""
        p = self.proc
        out, err = _Buf(self.max_bytes, self.tail_bytes), _Buf(self.max_bytes, self.tail_bytes)
        order = self._order = []                                            # [stream (1 or 2), bytes]: as they arrived, for last_pieces()

        def keep(buf, b):
            buf.add(b)
            n = 1 if buf is out else 2
            if order and order[-1][0] == n:
                order[-1][1] += b
            else:
                order.append([n, bytearray(b)])
        sel = selectors.DefaultSelector()
        sel.register(p.stdout.fileno(), selectors.EVENT_READ, out)
        sel.register(p.stderr.fileno(), selectors.EVENT_READ, err)
        sel.register(self.status_r, selectors.EVENT_READ, 'status')
        todo = memoryview(data)
        sel.register(p.stdin.fileno(), selectors.EVENT_WRITE, 'stdin')
        deadline = time.monotonic() + timeout if timeout else None
        cu = getattr(getattr(self.lab, 'backend', None), 'catchup', None)
        cu0 = cu.total() if cu is not None else 0.0
        rc, timed_out, note, killed_at = None, False, '', None
        look = time.monotonic() + LOOK_S
        try:
            while rc is None:
                now = time.monotonic()
                if now >= look:                                             # the limits for the shell's programs together
                    police(p.pid)
                    look = now + LOOK_S
                if deadline is not None and cu is not None and killed_at is None:
                    # the wall time the lab spent catching its simulation up during this command does not count
                    eff = deadline + min(CATCHUP_MAX_S, cu.total() - cu0)
                else:
                    eff = deadline
                if eff is not None and now >= eff and killed_at is None:
                    timed_out, killed_at = True, now                       # like Ctrl-C: stop the whole command, keep the shell
                    try:
                        os.kill(p.pid, signal.SIGUSR1)                      # the driver's trap ends the command (break 99) ...
                    except ProcessLookupError:
                        pass
                    _kill_all(descendants(p.pid))                          # ... once the program it waits for is gone
                if killed_at is not None and now - killed_at > GRACE_S:
                    note = 'the shell did not come back after the timeout and was replaced by a new one'
                    break
                end = eff if killed_at is None else killed_at + GRACE_S
                wait = 0.05 if end is None else max(0.0, min(0.05, end - now))
                for key, _ in sel.select(wait):
                    if key.data == 'stdin':
                        try:
                            n = os.write(key.fd, todo[:65536])
                            todo = todo[n:]
                        except BlockingIOError:
                            continue
                        except OSError:                                     # the shell is gone; poll() below says so
                            todo = todo[:0]
                        if not todo:
                            sel.unregister(key.fd)
                        continue
                    try:
                        b = os.read(key.fd, 1 << 16)
                    except BlockingIOError:
                        continue
                    if not b:
                        sel.unregister(key.fd)
                        continue
                    if key.data == 'status':
                        self._pending += b
                        while b'\n' in self._pending:
                            line, _, self._pending = self._pending.partition(b'\n')
                            parts = line.decode('ascii', 'replace').split()
                            if len(parts) == 2 and parts[0] == tag:
                                try:
                                    rc = int(parts[1])
                                except ValueError:
                                    rc = 1
                    else:
                        keep(key.data, b)
                if rc is None and p.poll() is not None:                     # the shell ended (exit, exec, a fatal error)
                    note = 'the shell ended (exit code %s); the next command starts a new shell' % p.returncode
                    rc = p.returncode
                    break
            if p.poll() is None:
                police(p.pid)                                               # programs the command left running in the background
            for fd, buf in ((p.stdout.fileno(), out), (p.stderr.fileno(), err)):   # what was written before the status line
                while True:
                    try:
                        b = os.read(fd, 1 << 16)
                    except OSError:
                        break
                    if not b:
                        break
                    keep(buf, b)
        finally:
            sel.close()
        if rc is None:
            rc = -9
        return {'rc': rc, 'out': out.text(), 'err': err.text(), 'timed_out': timed_out, 'note': note}

    def last_pieces(self):
        """What the last command printed, in the order it came: [[1 or 2 (stdout or stderr), text], ...].  The agent's observation is
        stdout, then stderr, whatever the order; a person reading along wants an error where it happened (labtasks session cmd).  Two lines written within the
        same millisecond may change places."""
        return [[n, b.decode('utf-8', 'replace')] for n, b in self._order]

    def run(self, command, timeout=600):
        """Run one command (any bash text: one line or several) in the shell; returns a ShellResult (+ restarted, new_shell,
        shell_pid).  timeout: wall seconds (None: no limit)."""
        t0 = time.monotonic()
        fresh = False
        if '\x00' in command:
            r = ShellResult(command, 2, '', 'bash: the command contains a NUL byte\n', 0.0)
        else:
            if not self.alive():
                if self.proc is not None:
                    self._kill()
                self._spawn()
                fresh = self.starts > 1
            self.seq += 1
            tag = str(self.seq)
            res = self._exchange(('%s\n%s\0' % (tag, command)).encode('utf-8', 'surrogateescape'), tag, timeout)
            r = ShellResult(command, res['rc'], res['out'], res['err'], time.monotonic() - t0, res['timed_out'])
            r.restarted = res['note']
            if res['note']:
                self._kill()                                                # the next command starts a new shell
        r.restarted = getattr(r, 'restarted', '')
        r.new_shell, r.shell_pid = fresh, (self.proc.pid if self.proc is not None else None)
        self.commands += 1
        if self.record:
            self.lab.transcript.append({'caller': self.caller, 'command': command, 'exit': r.exit_code, 'stdout': r.out, 'stderr': r.err,
                                        'wall_s': round(r.wall_s, 3), 'timed_out': r.timed_out, 'sim_time_s': self.lab.backend.now(),
                                        'shell': 'persistent', 'shell_note': r.restarted})
        return r
