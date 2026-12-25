"""The lab-task driver's terminal guards (12-20 round 2, item E).  Driver budget only - nothing here is a lab rule.

1. CommandWatch: the wall limit of one terminal command, derived from the work it contains.  robot_harness gives every command a
   fixed 600 s (chemlab's persistent shell kills it then); in the room one command (a loop over three bottles = 15 robot verbs) runs
   far longer, and that is the robot's own, already capped, work (each verb is bounded by the host: 60 primitives, 900 s of
   primitive time, the turn cap).  So the shell's own limit is lifted and the driver counts: the command's time OUTSIDE robot verbs
   may be at most `base_s` (default 600 s, the harness value), each robot verb at most `verb_cap_s` (default 3600 s, generous).
   Over that the command is stopped as chemlab's own timeout does (the shell's Ctrl-C: SIGUSR1 + the programs it waits for killed).

2. ShellKeeper: a killed command must never leave the shell broken.  chemlab's timeout trap (`break 99`) fails when the kill lands
   inside a shell function (`break: only meaningful in a loop`), the shell does not come back, chemlab replaces it and every
   function / variable of the session is gone (every later `r robot ...` -> exit 127).  The keeper reads the shell's state
   (functions, variables, directory: bash's own `declare -f`, `declare -p`, `$PWD`) before each command - not recorded in the
   transcript, `$?` kept - and, when the command ended with the shell replaced, puts that state into the new shell.  The command's
   own effects up to the kill (variables it set) are lost, as with a terminal that crashed; the session's definitions are not."""
from __future__ import annotations

import os
import signal
import threading
import time

GRACE_S = 3.0                       # as chemlab's shell: how long the Ctrl-C gets before the shell is ended

SKIP_VARS = ("BASH", "BASHOPTS", "BASHPID", "BASH_ALIASES", "BASH_ARGC", "BASH_ARGV", "BASH_ARGV0", "BASH_CMDS", "BASH_COMMAND",
             "BASH_LINENO", "BASH_LOADABLES_PATH", "BASH_SOURCE", "BASH_SUBSHELL", "BASH_VERSINFO", "BASH_VERSION", "COLUMNS",
             "COMP_WORDBREAKS", "DIRSTACK", "EPOCHREALTIME", "EPOCHSECONDS", "EUID", "FUNCNAME", "GROUPS", "HISTCMD", "HOSTNAME",
             "HOSTTYPE", "IFS", "LINENO", "LINES", "MACHTYPE", "OLDPWD", "OPTERR", "OPTIND", "OSTYPE", "PIPESTATUS", "PPID", "PS4",
             "PWD", "RANDOM", "SECONDS", "SHELLOPTS", "SHLVL", "SRANDOM", "UID", "_")
# one bash command: prints the state between two markers; its own exit status = the previous command's (so `$?` is kept)
CAPTURE = ("builtin printf '%s\\n' '#__KEEP_BEGIN'; builtin declare -f; "
           "for __k_v in $(builtin compgen -v); do case \" " + " ".join(SKIP_VARS) + " \" in *\" $__k_v \"*) continue;; esac; "
           "case $__k_v in __chemlab_*|__k_v) continue;; esac; "
           "__k_d=$(builtin declare -p \"$__k_v\" 2>/dev/null) || continue; case $__k_d in 'declare -'*r*' '*) continue;; esac; "
           "builtin printf '%s\\n' \"$__k_d\"; done; unset __k_v __k_d; "
           "builtin printf 'builtin cd -- %q 2>/dev/null\\n' \"$PWD\"; builtin printf '%s\\n' '#__KEEP_END'; "
           "__chemlab_set_rc \"$__chemlab_last\"")


def _shell(session):
    return getattr(getattr(getattr(session, "env", None), "ep", None), "shell", None)


class ShellKeeper:
    def __init__(self, session, log=print):
        self.s, self.log = session, log
        self.saved = None
        self.restores = []

    def _quiet(self, sh, text):
        rec, sh.record = sh.record, False
        try:
            return sh.run(text, timeout=30)
        finally:
            sh.record = rec

    def before(self):
        """Read the live shell's state (no-op before the first command started the shell)."""
        sh = _shell(self.s)
        if sh is None or not sh.alive():
            return
        try:
            r = self._quiet(sh, CAPTURE)
        except Exception as exc:  # noqa: BLE001 - a failed read keeps the previous state
            self.log(f"shellkeep: state not read: {type(exc).__name__}: {exc}")
            return
        out = r.out or ""
        if "#__KEEP_BEGIN\n" in out and "#__KEEP_END" in out and not getattr(r, "restarted", ""):
            self.saved = out.split("#__KEEP_BEGIN\n", 1)[1].split("#__KEEP_END", 1)[0]

    def after(self, turn_rc=None) -> str:
        """After a command: if the shell was replaced during it, the saved state is put into the new shell.  -> a note ('' if none)."""
        sh = _shell(self.s)
        if sh is None or not self.saved:
            return ""
        tr = getattr(self.s.env.ep.lab, "transcript", None) or []
        last = tr[-1] if tr else {}
        if not last.get("shell_note"):
            return ""
        if sh.proc is None or not sh.alive():
            sh._spawn()
        rc = int(turn_rc) if isinstance(turn_rc, int) and 0 <= int(turn_rc) < 256 else 1
        r = self._quiet(sh, self.saved + "\n__chemlab_set_rc %d" % rc)
        ok = not getattr(r, "restarted", "")
        self.restores.append({"after_command": len(tr), "ok": ok, "chars": len(self.saved), "err": (r.err or "")[-300:]})
        return ("the driver restored the session's functions, variables and directory into the new shell" if ok
                else "the driver could not restore the shell's state")


class CommandWatch:
    """A thread that stops the running command when it is over its derived budget (module doc, 1)."""

    def __init__(self, session, executor, base_s=600.0, verb_cap_s=3600.0, poll_s=1.0):
        self.s, self.ex = session, executor
        self.base_s, self.verb_cap_s, self.poll_s = float(base_s), float(verb_cap_s), float(poll_s)
        self._stop = threading.Event()
        self._t = None
        self.t0 = None
        self.verb0 = self.pause0 = 0.0
        self.stopped = None

    def start(self):
        self.t0, self.verb0, self.stopped = time.time(), float(getattr(self.ex, "verb_wall_s", 0.0)), None
        self.pause0 = float(getattr(self.ex, "paused_s", 0.0) or 0.0)
        self._stop.clear()
        self._t = threading.Thread(target=self._loop, daemon=True, name="labtask-cmdwatch")
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=5)
        return self.stopped

    def over(self, now=None):
        """-> why the command is over its budget, or None."""
        now = time.time() if now is None else now
        since = getattr(self.ex, "verb_since", None)
        in_verb = (now - since) if since else 0.0
        verbs = float(getattr(self.ex, "verb_wall_s", 0.0)) - self.verb0 + in_verb
        p = getattr(self.ex, "paused_since", None)               # 12-22: waiting for the next round is not the command's time
        paused = float(getattr(self.ex, "paused_s", 0.0) or 0.0) - self.pause0 + ((now - p) if p else 0.0)
        outside = (now - self.t0) - verbs - paused
        if since and in_verb > self.verb_cap_s:
            return f"one robot verb ran {in_verb:.0f} s wall (cap {self.verb_cap_s:.0f} s)"
        if outside > self.base_s:
            return f"{outside:.0f} s of wall time outside robot verbs (limit {self.base_s:.0f} s)"
        return None

    def _loop(self):
        t_sig = None
        while not self._stop.wait(self.poll_s):
            sh = _shell(self.s)
            if self.stopped is None:
                why = self.over()
                if not why:
                    continue
                self.stopped, t_sig = why, time.time()
                if sh is not None and sh.alive():
                    from chemlab.rl.shell import _kill_all, descendants
                    try:
                        os.kill(sh.proc.pid, signal.SIGUSR1)       # chemlab's own timeout: the shell's Ctrl-C ...
                    except ProcessLookupError:
                        pass
                    _kill_all(descendants(sh.proc.pid))            # ... once the program it waits for is gone
            elif t_sig is not None and time.time() - t_sig > GRACE_S and sh is not None and sh.alive():
                # the trap did not end it (e.g. the kill landed inside a shell function): the shell is ended; the next command
                # gets a new one and the ShellKeeper puts the session's state back
                try:
                    os.killpg(sh.proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                t_sig = None
