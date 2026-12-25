"""The agent's tools as a JSON schema (OpenAI / Anthropic function-call form, or neutral), and the action parser.

The agent works in a terminal (shell-first, the default):
* ``bash`` (default): ``bash`` - one command (a line, or several lines) typed into the agent's terminal, a bash shell in the
  sandbox that stays open for the whole episode (rl/shell.py: variables, functions and the current directory carry over),
  with the ``chemlab`` command, jq, pipes and files in the work directory - the way the golds are written - and ``submit``.
* ``tools`` (also accepted): ``chemlab`` (argv of one chemlab command), ``write_file``, ``read_file``, ``submit``.  No shell:
  the argv goes straight to the chemlab core, so it needs no sandbox and costs no process per step.

``parse_action`` takes what a policy emits - a plain string, our own dict, an OpenAI function/tool call or an Anthropic tool_use
block - and returns the Episode action ({'tool': ..., ...}); anything else becomes {'tool': 'invalid', 'error': ...}, which the
episode answers with a usage error (and the reward counts as an invalid command).

Plain-string protocol (for models without function calling): in bash mode the text is the command (a ```bash fenced block is
unwrapped), and ``submit`` (or ``done``) alone ends the episode.  In tool mode: ``chemlab ARGS...`` (shell-like quoting),
``write_file PATH`` followed by the content on the next lines, ``read_file PATH``, ``submit`` (or ``done``).
"""
import copy
import json
import shlex

CHEMLAB = {
    'name': 'chemlab',
    'description': ('Run one chemlab command in the lab and get its output (stdout, errors with a fix hint, the exit code and the lab '
                    'time).  argv is the list of arguments after the word chemlab, e.g. ["list"], ["describe", "mt_xpr204e"], '
                    '["run", "mt_xpr204e", "weigh", "--stable", "--json"], ["robot", "pick", "beaker_100ml_1"], ["wait", "10min"].  '
                    'Start with ["help"], ["list"] and ["list", "--inventory"].  Exit codes: 0 ok, 2 bad usage (nothing was '
                    'sent), 3 refused by the instrument or the lab, 4 unexpected, 6 unsupported by this instrument.'),
    'parameters': {'type': 'object', 'properties': {'argv': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1,
                                                             'description': 'arguments after "chemlab", one string each'}},
                   'required': ['argv'], 'additionalProperties': False},
}
WRITE_FILE = {
    'name': 'write_file',
    'description': 'Write a text file into your work directory (replaces it), e.g. report.json or reading.txt as the task asks.',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'description': 'file name in the work directory'},
                                                    'content': {'type': 'string', 'description': 'the whole file content'}},
                   'required': ['path', 'content'], 'additionalProperties': False},
}
READ_FILE = {
    'name': 'read_file',
    'description': 'Read a text file of your work directory (e.g. a full reply chemlab saved there with --save-to).',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path'], 'additionalProperties': False},
}
BASH = {
    'name': 'bash',
    'description': ('Type a command into your terminal: a bash shell in your sandbox that stays open for the whole task (variables, '
                    'functions and the current directory carry over between commands).  The chemlab command reaches the lab (start '
                    'with chemlab help, chemlab list, chemlab list --inventory, chemlab describe INST); jq, grep, sed, awk, bc and '
                    'the usual text tools are there; no network.  Your home directory is your work directory, where report files go.  '
                    'You get stdout, stderr, the exit code and the lab time.  chemlab exit codes: 0 ok, 2 bad usage (nothing was '
                    'sent), 3 refused by the instrument or the lab, 4 unexpected, 6 unsupported by this instrument.'),
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string', 'description': 'the command; several lines are fine'}},
                   'required': ['command'], 'additionalProperties': False},
}
SUBMIT = {
    'name': 'submit',
    'description': 'Say that you are done.  The episode ends and the task is checked against the lab\'s true state.',
    'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False},
}
MODES = {'bash': (BASH, SUBMIT), 'tools': (CHEMLAB, WRITE_FILE, READ_FILE, SUBMIT)}
DEFAULT_MODE = 'bash'


def tool_schema(mode=DEFAULT_MODE, fmt='openai'):
    """The tool list: fmt 'openai' (Chat Completions tools), 'anthropic' (Messages API tools) or 'neutral'."""
    out = []
    for t in MODES[mode]:
        t = copy.deepcopy(t)
        if fmt == 'openai':
            out.append({'type': 'function', 'function': {'name': t['name'], 'description': t['description'], 'parameters': t['parameters']}})
        elif fmt == 'anthropic':
            out.append({'name': t['name'], 'description': t['description'], 'input_schema': t['parameters']})
        elif fmt == 'neutral':
            out.append(t)
        else:
            raise ValueError('fmt must be openai, anthropic or neutral')
    return out


def _invalid(msg, mode):
    names = ', '.join(t['name'] for t in MODES[mode])
    return {'tool': 'invalid', 'error': '%s.  Use one of the tools: %s.' % (msg, names)}


def _from_call(name, args, mode):
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return _invalid('the arguments of %s are not valid JSON' % name, mode)
    if not isinstance(args, dict):
        return _invalid('the arguments of %s must be an object' % name, mode)
    allowed = {t['name'] for t in MODES[mode]}
    if name not in allowed:
        return _invalid('unknown tool %r' % name, mode)
    if name == 'chemlab':
        argv = args.get('argv')
        if isinstance(argv, str):                                           # tolerated: the command as one string
            try:
                argv = shlex.split(argv)
            except ValueError as exc:
                return _invalid('argv: %s' % exc, mode)
        if not isinstance(argv, list) or not argv or not all(isinstance(a, (str, int, float)) for a in argv):
            return _invalid('chemlab needs argv, a non-empty list of strings', mode)
        argv = [str(a) for a in argv]
        if argv[0] == 'chemlab':
            argv = argv[1:]
        if not argv:
            return _invalid('chemlab needs a command after "chemlab"', mode)
        return {'tool': 'chemlab', 'argv': argv}
    if name == 'bash':
        c = args.get('command')
        return {'tool': 'bash', 'command': c} if isinstance(c, str) and c.strip() else _invalid('bash needs a command', mode)
    if name == 'write_file':
        if not isinstance(args.get('path'), str) or not isinstance(args.get('content'), str):
            return _invalid('write_file needs path and content (strings)', mode)
        return {'tool': 'write_file', 'path': args['path'], 'content': args['content']}
    if name == 'read_file':
        return {'tool': 'read_file', 'path': args['path']} if isinstance(args.get('path'), str) else _invalid('read_file needs path', mode)
    return {'tool': 'submit'}


def parse_action(action, mode=DEFAULT_MODE):
    """The Episode action for what a policy emitted (see the module doc)."""
    if isinstance(action, dict):
        if 'tool' in action:
            name = action['tool']
            if name in ('chemlab', 'bash', 'write_file', 'read_file', 'submit'):
                return _from_call(name, {k: v for k, v in action.items() if k != 'tool'}, mode)
            return _invalid('unknown tool %r' % name, mode)
        if action.get('type') == 'tool_use':                               # Anthropic content block
            return _from_call(action.get('name'), action.get('input') or {}, mode)
        if isinstance(action.get('function'), dict):                        # OpenAI tool_call
            f = action['function']
            return _from_call(f.get('name'), f.get('arguments') or {}, mode)
        if 'name' in action:                                                # OpenAI function_call / neutral
            return _from_call(action['name'], action.get('arguments', action.get('input', {})), mode)
        return _invalid('not a tool call', mode)
    if not isinstance(action, str):
        return _invalid('not a tool call', mode)
    text = action.strip()
    if not text:
        return _invalid('empty action', mode)
    first, _, rest = text.partition('\n')
    word = first.split()[0] if first.split() else ''
    if text in ('submit', 'done', 'submit()', 'done()'):
        return {'tool': 'submit'}
    if word == 'write_file' and mode == 'tools':
        try:
            parts = shlex.split(first)
        except ValueError as exc:
            return _invalid('write_file: %s' % exc, mode)
        if len(parts) != 2:
            return _invalid('write the file name after write_file and the content on the next lines', mode)
        return {'tool': 'write_file', 'path': parts[1], 'content': rest}
    if word == 'read_file' and mode == 'tools':
        try:
            parts = shlex.split(first)
        except ValueError as exc:
            return _invalid('read_file: %s' % exc, mode)
        return {'tool': 'read_file', 'path': parts[1]} if len(parts) == 2 else _invalid('read_file needs one file name', mode)
    if mode == 'bash':
        return {'tool': 'bash', 'command': unfence(text)}
    if word == 'chemlab':
        if '\n' in text:
            return _invalid('one chemlab command per turn', mode)
        try:
            argv = shlex.split(text)
        except ValueError as exc:
            return _invalid('could not split the command: %s' % exc, mode)
        if len(argv) < 2:
            return _invalid('chemlab needs a command, e.g. chemlab help', mode)
        return {'tool': 'chemlab', 'argv': argv[1:]}
    return _invalid('not a chemlab command (no shell in tool mode: pipes, jq and variables are not available)', mode)


def unfence(text):
    """The command inside one Markdown code fence (```bash ... ```), else the text itself."""
    lines = text.strip().split('\n')
    if len(lines) >= 2 and lines[0].startswith('```') and lines[-1].strip() == '```' and lines[0][3:].strip() in ('', 'bash', 'sh', 'shell', 'console'):
        inner = '\n'.join(lines[1:-1])
        return inner if inner.strip() else text
    return text


def action_text(action):
    """The plain-string form of an Episode action (the inverse of parse_action for valid actions)."""
    t = action.get('tool')
    if t == 'chemlab':
        return shlex.join(['chemlab'] + list(action['argv']))
    if t == 'bash':
        return action['command']
    if t == 'write_file':
        return 'write_file %s\n%s' % (shlex.quote(action['path']), action['content'])
    if t == 'read_file':
        return 'read_file %s' % shlex.quote(action['path'])
    if t == 'submit':
        return 'submit'
    return '# invalid: %s' % action.get('error')


def action_call(action):
    """The neutral tool call {'name', 'arguments'} of an Episode action."""
    t = action.get('tool')
    args = {k: v for k, v in action.items() if k != 'tool'}
    return {'name': t, 'arguments': args}


def to_bash_action(action):
    """A tool-mode action as the equivalent bash-mode action: chemlab argv -> a quoted command line; write_file -> a here-doc
    (content ending in a newline) or printf (content without one: the file gets exactly the content); read_file -> cat."""
    t = action.get('tool')
    if t == 'chemlab':
        return {'tool': 'bash', 'command': shlex.join(['chemlab'] + list(action['argv']))}
    if t == 'write_file':
        c, path = action['content'], shlex.quote(action['path'])
        if not c:
            return {'tool': 'bash', 'command': ': > %s' % path}
        if not c.endswith('\n'):
            return {'tool': 'bash', 'command': 'printf %%s %s > %s' % (shlex.quote(c), path)}
        tag = 'CHEMLAB_EOF'
        while tag in c:
            tag += '_'
        return {'tool': 'bash', 'command': "cat > %s <<'%s'\n%s%s" % (path, tag, c, tag)}
    if t == 'read_file':
        return {'tool': 'bash', 'command': 'cat %s' % shlex.quote(action['path'])}
    return dict(action)
