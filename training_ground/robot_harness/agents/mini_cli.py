"""A minimal CLI coding agent (separate process) for the cli backend without external APIs: the ReactAgent loop with ONE tool,
``bash``, run in this CLI's own work directory - where the lab is reachable only through ``labsh`` / ``labsubmit``.  For safety
with an unsupervised local model, only commands that start with labsh / labsubmit are run (anything else gets an error back).

    python mini_cli.py --prompt-file PROMPT.md --base-url http://127.0.0.1:30411/v1 --model Qwen3.5-4B [--cfg JSON]
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from robot_harness.agents.react import ReactAgent          # noqa: E402
from robot_harness.profiles import StepOut                  # noqa: E402

TOOLS = [{'type': 'function', 'function': {
    'name': 'bash', 'description': 'Run one command in your shell (work directory). The lab is reached only with '
    "`labsh 'COMMAND'`; finish with `labsubmit`.",
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string', 'description': 'the command'}},
                   'required': ['command']}}}]
ALLOWED = re.compile(r'^\s*(labsh|labsubmit)\b')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt-file', required=True)
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--cfg', default='{}')
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    ag = ReactAgent(base_url=a.base_url, model=a.model, **cfg)
    prompt = open(a.prompt_file).read()
    ag.start('You are a command-line coding agent. Use the bash tool, one command per turn.', prompt, TOOLS)
    out = None
    while True:
        call = ag.act(out)
        if 'stop' in call:
            print('[mini_cli stop: %s]' % call['stop'], flush=True)
            break
        cmd = (call.get('arguments') or {}).get('command') if call.get('name') == 'bash' else None
        if not cmd:
            out = StepOut('error: call the bash tool with a command')
            continue
        if not ALLOWED.match(cmd):
            out = StepOut('error: this shell only runs labsh / labsubmit commands')
            continue
        p = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=3700)
        text = (p.stdout + p.stderr)[-8000:] + '\n[exit %d]' % p.returncode
        print('$ %s\n%s' % (cmd, text[-400:]), flush=True)
        out = StepOut(text)
        if cmd.strip().startswith('labsubmit') or 'the episode is over' in text:
            break
    json.dump({'tokens_in': ag.tokens_in, 'tokens_out': ag.tokens_out, 'turns': ag.turns}, open('.tokens.json', 'w'))


if __name__ == '__main__':
    main()
