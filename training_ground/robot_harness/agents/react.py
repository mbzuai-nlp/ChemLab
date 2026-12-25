"""``react``: our one-tool-per-turn loop over any OpenAI-compatible chat endpoint (SGLang local model by default).

Same prompt and tool format as text_rl/chemlab_agent_loop.py (training and eval behave the same):
* system = agents/prompts.SYSTEM_PROMPT (+ the profile's extra line), first user message = the env's first observation;
* tools = the profile's schemas (shell: the env's own bash + submit); the model's tool call is executed, its output goes back as
  a ``tool`` message;
* a reply without a tool call is sent to the env as an invalid action (usage error back, counted); 3 in a row end the episode;
* several tool calls in one reply: only the first is executed (one tool per turn), the others are dropped from the history and
  counted (``extra_calls_dropped``);
* images (shell_vision): a user message with image parts right after the tool message;
* caps: max_turns assistant turns (None = only the episode's command budget, max(600, 3 x gold)), max_tokens per turn; a
  context-length error from the server ends the episode ('context_cap');
* context management (``keep_last``, default 8): every request carries the system prompt, the task (first observation) and the
  last ``keep_last`` turns in full; older tool outputs are cut to a one-line stub (first line of the output + its
  ``[exit N | lab time ...]`` footer), older image messages are dropped, older assistant text is cut to ``stub_chars``; the
  assistant's commands are always kept, so the model sees its whole command history.  ``keep_last: null`` = no elision.
  ``messages.json`` keeps the full, unelided history.

    ReactAgent(base_url='http://127.0.0.1:30412/v1', model='Qwen3.5-4B', temperature=0.7, top_p=0.8, max_turns=None,
               max_tokens=2048, enable_thinking=False, api_key_env=None, keep_last=8, stub_chars=160)

Frontier models: point base_url at their OpenAI-compatible endpoint and give ``api_key_env`` (the name of the env var that holds
the key); nothing is sent anywhere else.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request

from . import Agent

MAX_NO_CALL_STREAK = 3


class ReactAgent(Agent):
    name = 'react'

    def __init__(self, base_url='http://127.0.0.1:30412/v1', model=None, temperature=0.7, top_p=0.8, max_turns=None, max_tokens=2048,
                 enable_thinking=False, api_key_env=None, timeout_s=600, seed=None, extra_body=None, keep_last=8, stub_chars=160):
        super().__init__()
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.temperature, self.top_p = temperature, top_p
        self.max_turns = int(max_turns) if max_turns else None
        self.max_tokens = int(max_tokens)
        self.keep_last = int(keep_last) if keep_last is not None else None
        self.stub_chars = int(stub_chars)
        self.enable_thinking = enable_thinking
        self.key = os.environ.get(api_key_env) if api_key_env else None
        self.timeout_s = timeout_s
        self.seed = seed
        self.extra_body = dict(extra_body or {})
        self.messages, self.tools = [], []
        self.budget_tokens = self._last_pt = self._last_ct = 0
        self.turns = 0
        self.no_call = 0
        self.dropped = 0
        self._pending_id = None
        self.root = None

    # ------------------------------------------------------------------ http
    def _post(self, path, body):
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(), method='POST',
                                     headers={'Content-Type': 'application/json',
                                              **({'Authorization': 'Bearer ' + self.key} if self.key else {})})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.load(r)

    def _model(self):
        if self.model:
            return self.model
        req = urllib.request.Request(self.base_url + '/models',
                                     headers={'Authorization': 'Bearer ' + self.key} if self.key else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.model = json.load(r)['data'][0]['id']
        return self.model

    # ------------------------------------------------------------------ agent protocol
    def start(self, system, intro, tools):
        self.messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': intro}]
        self.tools = tools

    def _feed(self, out):
        """The previous call's result into the history."""
        if out is None:
            return
        if self._pending_id is not None:
            self.messages.append({'role': 'tool', 'tool_call_id': self._pending_id, 'content': out.text})
        else:                                                   # the reply had no tool call: the env's usage error as user text
            self.messages.append({'role': 'user', 'content': out.text})
        self._pending_id = None
        if out.images:
            parts = [{'type': 'text', 'text': 'Camera images for your last command:'}]
            for f in out.images:
                p = f.path if os.path.isabs(f.path) else os.path.join(self.root or '.', f.path)
                try:
                    with open(p, 'rb') as fh:
                        b64 = base64.b64encode(fh.read()).decode()
                    parts.append({'type': 'image_url', 'image_url': {'url': 'data:%s;base64,%s' % (f.mime or 'image/png', b64)}})
                except OSError as exc:
                    parts.append({'type': 'text', 'text': '[image %s unreadable: %s]' % (f.path, exc)})
            self.messages.append({'role': 'user', 'content': parts})

    def act(self, out):
        self._feed(out)
        if self.max_turns and self.turns >= self.max_turns:
            return {'stop': 'agent_turn_cap'}
        if self.no_call >= MAX_NO_CALL_STREAK:
            return {'stop': 'no_tool_call_streak'}
        view = self.view()
        body = {'model': self._model(), 'messages': view, 'tools': self.tools, 'tool_choice': 'auto',
                'max_tokens': self.max_tokens, 'temperature': self.temperature, 'top_p': self.top_p,
                'chat_template_kwargs': {'enable_thinking': bool(self.enable_thinking)}, **self.extra_body}
        if self.seed is not None:
            body['seed'] = int(self.seed) + self.turns
        t0 = time.monotonic()
        try:
            r = self._post('/chat/completions', body)
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode(errors='replace')[:800]
            if exc.code == 400 and ('context' in msg.lower() or 'too long' in msg.lower() or 'maximum' in msg.lower()):
                return {'stop': 'context_cap', 'detail': msg}
            return {'stop': 'llm_error', 'detail': 'HTTP %d %s' % (exc.code, msg)}
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            return {'stop': 'llm_error', 'detail': repr(exc)[:500]}
        self.turns += 1
        u = r.get('usage') or {}
        pt, ct = int(u.get('prompt_tokens') or 0), int(u.get('completion_tokens') or 0)
        self.tokens_in += pt
        self.tokens_out += ct
        # the episode token budget counts what is new each turn (as l6_eval counts the gold: each observation read once + what it
        # writes), not the re-sent history: new input = this prompt - (last prompt + last completion), at least 0
        self.budget_tokens += max(0, pt - self._last_pt - self._last_ct) + ct
        self._last_pt, self._last_ct = pt, ct
        ch = (r.get('choices') or [{}])[0]
        msg = ch.get('message') or {}
        calls = msg.get('tool_calls') or []
        self.last_extra = {'latency_s': round(time.monotonic() - t0, 3), 'prompt_tokens': u.get('prompt_tokens'),
                           'completion_tokens': u.get('completion_tokens'), 'finish_reason': ch.get('finish_reason'),
                           'content': (msg.get('content') or '')[:2000], 'n_tool_calls': len(calls),
                           'context_msgs': len(view), 'context_chars': sum(len(str(m.get('content') or '')) for m in view)}
        if not calls:
            self.no_call += 1
            self.messages.append({'role': 'assistant', 'content': msg.get('content') or ''})
            return {'name': None, 'error': 'no tool call: call `bash` with a command, or `submit` when done'}
        self.no_call = 0
        c = calls[0]
        if len(calls) > 1:
            self.dropped += len(calls) - 1
            self.last_extra['extra_calls_dropped'] = len(calls) - 1
        self._pending_id = c.get('id') or 'call_%d' % self.turns
        self.messages.append({'role': 'assistant', 'content': msg.get('content') or '',
                              'tool_calls': [{'id': self._pending_id, 'type': 'function', 'function': c['function']}]})
        fn = c.get('function') or {}
        raw = fn.get('arguments')
        try:
            args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except json.JSONDecodeError:
            return {'name': None, 'error': 'the tool arguments are not valid JSON: %s' % str(raw)[:200]}
        return {'name': fn.get('name'), 'arguments': args}

    # ------------------------------------------------------------------ context management
    def _stub(self, text):
        lines = [ln for ln in str(text or '').splitlines() if ln.strip()]
        if not lines:
            return '[output elided]'
        first, foot = lines[0][:self.stub_chars], lines[-1] if lines[-1].startswith('[exit') else ''
        n = len(lines)
        return '[older output elided, %d lines] %s%s' % (n, first, (' ... ' + foot) if foot and n > 1 else '')

    def view(self):
        """The messages sent: system + task in full, the last keep_last turns in full, older tool outputs as stubs."""
        if self.keep_last is None:
            return self.messages
        head, rest = self.messages[:2], self.messages[2:]
        starts = [i for i, m in enumerate(rest) if m['role'] == 'assistant']
        if len(starts) <= self.keep_last:
            return self.messages
        cut = starts[-self.keep_last]
        old = []
        for m in rest[:cut]:
            if m['role'] == 'tool':
                old.append(dict(m, content=self._stub(m['content'])))
            elif m['role'] == 'user':
                if isinstance(m['content'], list):
                    continue                                  # an old image message
                old.append(dict(m, content=self._stub(m['content'])))
            elif m['role'] == 'assistant':
                c = m.get('content') or ''
                old.append(dict(m, content=c[:self.stub_chars] + ('...' if len(c) > self.stub_chars else '')))
            else:
                old.append(m)
        return head + old + rest[cut:]

    def transcript(self):
        return self.messages
