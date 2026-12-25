"""``cli``: a CLI coding agent (Claude Code, Codex, ... or our own mini CLI) works the chemlab terminal itself.

How: the harness starts the episode, opens a local terminal bridge (HTTP on 127.0.0.1, this process) and gives the CLI agent a
work directory with two commands on its PATH:

    labsh 'COMMAND'     run COMMAND in the episode's persistent sandboxed chemlab shell; prints the reply (the same text the
                        react agent reads, incl. the `[exit N | lab time ...]` footer) and exits with chemlab's exit code
    labsubmit           end the task (the checker judges the lab)

Everything goes through the same profile / session / budgets / logging as the react agent; the CLI agent cannot reach the lab
any other way (its own shell is not the lab's).  The command is a template (``command:`` in agent_cfg, a list or a string run by
bash) with {prompt_file}, {prompt}, {workdir}, {base_url}, {model}; it runs with cwd = workdir, env LABSH_URL / PATH set, and
OPENAI_BASE_URL / OPENAI_API_KEY pointing at ``base_url`` (local SGLang by default).  When it exits (or after timeout_s), an
episode that was not submitted is judged as it stands (forced submit).

Built-in commands for testing without external APIs:
    command: mini        our ReactAgent as a separate CLI process over labsh (agents/mini_cli.py) against base_url
    command: stub        a scripted stub (agents/cli_stub.py): a few look-around commands, then labsubmit
Plugging a frontier CLI (needs the project's key; NOT used in acceptance), e.g.
    command: "claude -p \\"$(cat {prompt_file})\\" --allowedTools 'Bash(labsh:*)' 'Bash(labsubmit)'"
    command: "codex exec --skip-git-repo-check \\"$(cat {prompt_file})\\""
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import Agent

HERE = os.path.dirname(os.path.abspath(__file__))

LABSH = r'''#!/usr/bin/env python3
import json, os, sys, urllib.request
cmd = ' '.join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
body = json.dumps({'name': 'bash', 'arguments': {'command': cmd}}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(os.environ['LABSH_URL'] + '/call', data=body,
                                     headers={'Content-Type': 'application/json'}), timeout=3600))
sys.stdout.write(r['text'] if r['text'].endswith('\n') else r['text'] + '\n')
sys.exit(r.get('exit') if isinstance(r.get('exit'), int) else (1 if r.get('done') else 0))
'''
LABSUBMIT = r'''#!/usr/bin/env python3
import json, os, sys, urllib.request
r = json.load(urllib.request.urlopen(urllib.request.Request(os.environ['LABSH_URL'] + '/call',
              data=json.dumps({'name': 'submit', 'arguments': {}}).encode(), headers={'Content-Type': 'application/json'}), timeout=3600))
print(r['text'])
'''

CLI_PROMPT = """{system}

You are driving a lab terminal through two commands available in your shell:
  labsh 'COMMAND'   runs COMMAND in the lab's terminal (a persistent bash with the `chemlab` CLI) and prints its output
  labsubmit         submits the task when you are done (do this exactly once, at the end)
Only commands sent with labsh reach the lab. Use one labsh call per step and read its output before the next.

The lab's first screen follows.

{intro}
"""


class CLIAgent(Agent):
    name = 'cli'
    drives = True

    def __init__(self, command='stub', base_url='http://127.0.0.1:30412/v1', model='Qwen3.5-4B', timeout_s=3600, api_key_env=None,
                 mini_cfg=None):
        super().__init__()
        self.command = command
        self.base_url, self.model = base_url, model
        self.timeout_s = float(timeout_s)
        self.api_key_env = api_key_env
        self.mini_cfg = dict(mini_cfg or {})
        self.n_calls = 0

    def run(self, session, profile, system, intro):
        lock = threading.Lock()
        state = {'done': False, 'reason': None}
        agent = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get('Content-Length') or 0)
                call = json.loads(self.rfile.read(n) or b'{}')
                with lock:
                    if state['done']:
                        rep = {'text': '[the episode is over: %s]' % state['reason'], 'done': True, 'exit': 1}
                    else:
                        why = session.over_budget(agent.tokens_in + agent.tokens_out)
                        if why:
                            state.update(done=True, reason=why)
                            rep = {'text': '[the episode is over: %s]' % why, 'done': True, 'exit': 1}
                        else:
                            agent.n_calls += 1
                            out = profile.handle(call, session)
                            session.record({'call': call, 'via': 'cli', 'images': [f.path for f in out.images], **out.extra}, reply=out.text)
                            if out.done:
                                state.update(done=True, reason='submit')
                            rep = {'text': out.text, 'done': out.done, 'exit': (out.turn or {}).get('exit')}
                b = json.dumps(rep).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = 'http://127.0.0.1:%d' % srv.server_address[1]
        wd = os.path.join(session.out_dir, 'cli_work')
        bind = os.path.join(wd, '.bin')
        os.makedirs(bind, exist_ok=True)
        for name, src in (('labsh', LABSH), ('labsubmit', LABSUBMIT)):
            p = os.path.join(bind, name)
            with open(p, 'w') as f:
                f.write(src)
            os.chmod(p, 0o755)
        prompt = CLI_PROMPT.format(system=system, intro=intro)
        pf = os.path.join(wd, 'PROMPT.md')
        with open(pf, 'w') as f:
            f.write(prompt)
        env = dict(os.environ, LABSH_URL=url, PATH=bind + os.pathsep + os.environ.get('PATH', ''),
                   OPENAI_BASE_URL=self.base_url, OPENAI_API_KEY=os.environ.get(self.api_key_env, 'local') if self.api_key_env else 'local')
        cmd = self._command(pf, prompt, wd)
        t0 = time.monotonic()
        log = open(os.path.join(session.out_dir, 'cli_agent.log'), 'w')
        p = subprocess.Popen(cmd, cwd=wd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             shell=isinstance(cmd, str), executable='/bin/bash' if isinstance(cmd, str) else None)
        reason = None
        try:
            while p.poll() is None:
                if time.monotonic() - t0 > self.timeout_s:
                    reason = 'cli_timeout'
                    break
                with lock:
                    if state['done']:
                        break
                time.sleep(0.5)
        finally:
            if p.poll() is None:                       # our own process group (start_new_session), by its PID
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(10)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            srv.shutdown()
            log.close()
        self.last_extra = {'cli_returncode': p.returncode, 'cli_calls': self.n_calls}
        tok = os.path.join(wd, '.tokens.json')           # the mini CLI reports its token counts here
        if os.path.exists(tok):
            t = json.load(open(tok))
            self.tokens_in, self.tokens_out = t.get('tokens_in', 0), t.get('tokens_out', 0)
        return state['reason'] or reason or 'cli_exited'

    def _command(self, pf, prompt, wd):
        py = sys.executable
        if self.command == 'stub':
            return [py, os.path.join(HERE, 'cli_stub.py')]
        if self.command == 'mini':
            return [py, os.path.join(HERE, 'mini_cli.py'), '--prompt-file', pf, '--base-url', self.base_url, '--model', self.model,
                    '--cfg', json.dumps(self.mini_cfg)]
        fmt = dict(prompt_file=shlex.quote(pf), prompt=shlex.quote(prompt), workdir=shlex.quote(wd), base_url=self.base_url,
                   model=self.model)
        if isinstance(self.command, list):
            return [str(c).format(**fmt) for c in self.command]
        return str(self.command).format(**fmt)
