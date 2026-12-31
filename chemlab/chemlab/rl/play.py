"""How well does a model work in the lab?  Any model behind an OpenAI-compatible address (vLLM, SGLang, a hosted service) does tasks.

    python -m chemlab.rl.play --url http://localhost:8000/v1 --model NAME                          # 20 clean tasks of level 2 and 3
    python -m chemlab.rl.play --url URL --model NAME --levels 2,3,4,5                              # whole experiments too, up to 950 turns each
    python -m chemlab.rl.play --url URL --model NAME --split test_heldout_class test_l5 --levels 4,5 --n 0 --workers 16
    python -m chemlab.rl.play --url URL --model NAME --task l1_agilent_gc8890b__open-lid l4_identify_solid_1

The model gets the task and two tools, ``bash`` (its terminal in the lab) and ``submit``, one call a turn.  A key, when the address needs one,
is read from the environment variable OPENAI_API_KEY (another name: --key-env).  --out FILE gets one JSON line per task; tasks that this
model has finished there are not played again, tasks that broke off are.  Every line names the version of ChemLab that played it.  --tries K plays every task K times.  At the end a table: solved n of N by level.  Solved = every
check of the task's own checker passed; score (0 to 1) also counts partial results, and at L5 it is the yield times the purity.

With --split train the tasks are drawn as training draws them: at L1 from its list, at L2 to L4 as new variants of the templates."""
import argparse
import collections
import concurrent.futures as cf
import copy
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

SYSTEM = ('You are a laboratory agent working at a terminal connected to a simulated chemistry lab.  Each turn, call exactly one tool: '
          '`bash` with one shell command (several lines are fine), or `submit` when the task is done.  Use `chemlab help`, `chemlab list`, '
          '`chemlab describe ID` and `chemlab help ID CAP` to learn the instruments before acting; read error messages and fix the '
          'command.  Write any report files the task asks for into the work directory before you submit.  Lab time moves only with '
          'chemlab commands (e.g. `chemlab wait`).  Be concise.')
NO_CALL = 'Nothing was run: call the tool `bash` with a command, or `submit` when the task is done.'
CLEAN = ('test_heldout_class', 'test_heldout_maker', 'test_l5')
FIRST = {2, 3}                                                                    # the levels without --levels: at most 120 turns a task


def ask(a, messages, tools, tries=5):
    body = {'model': a.model, 'messages': messages, 'temperature': a.temperature, 'max_tokens': a.max_tokens}
    if tools:
        body['tools'] = tools
    head = {'Content-Type': 'application/json'}
    if os.environ.get(a.key_env):
        head['Authorization'] = 'Bearer ' + os.environ[a.key_env]
    req = urllib.request.Request(a.url.rstrip('/') + '/chat/completions', json.dumps(body).encode(), head)
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as r:
                d = json.load(r)
            c = d['choices'][0]
            return dict(c['message'], cut=c.get('finish_reason') == 'length'), d.get('usage') or {}
        except urllib.error.HTTPError as exc:
            text = exc.read().decode('utf-8', 'replace')[:400]
            if exc.code not in (408, 409, 429) and exc.code < 500:
                raise RuntimeError('the model server refused the request (%d): %s' % (exc.code, text))
            err = '%d: %s' % (exc.code, text)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            err = str(exc)
        if i + 1 < tries:
            time.sleep(2 ** i)
    raise RuntimeError('the model server at %s does not answer: %s' % (a.url, err))


def call_in_text(text):
    """The tool call that stands in the answer as text, because the model server runs without a tool-call parser: <tool_call> with
    <function=bash><parameter=command>..</parameter></function> or with {"name": "bash", "arguments": {..}} in it.  None: there is none."""
    m = re.search(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S)
    if not m:
        return None
    body = m.group(1)
    f = re.match(r'<function=([\w.-]+)>(.*?)(?:</function>|$)', body, re.S)
    if f:
        return {'name': f.group(1), 'arguments': {k: v.strip('\n') for k, v in re.findall(r'<parameter=([\w.-]+)>(.*?)</parameter>', f.group(2), re.S)}}
    try:
        d = json.loads(body)
        args = d.get('arguments') or {}
        return {'name': d['name'], 'arguments': json.loads(args) if isinstance(args, str) else args}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


TOO_LONG = re.compile(r'\((400|413)\).*(context|too long|token count)', re.S | re.I)          # how vLLM, SGLang and OpenAI say it


def size(m):
    return len(m.get('content') or '') + sum(len(c['function']['arguments'] or '') for c in m.get('tool_calls') or [])


def shorten(messages, limit):
    """When the talk is longer than limit characters: old replies are cut to their first line, then old commands to their beginning, then the
    oldest turns are left out; if that is not enough, the replies of the last six turns are cut too, all but the newest.  The task stays.
    Returns the length."""
    n = sum(map(size, messages))

    def cut(some, n):
        for m in some:
            if n > limit and m['role'] != 'assistant' and len(m['content']) > 200:
                n -= size(m)
                m['content'] = m['content'].split('\n', 1)[0][:160] + '\n[the rest of this old reply was left out]'
                n += size(m)
        return n

    n = cut(messages[2:-12], n)
    for m in messages[2:-12]:
        for c in m.get('tool_calls') or []:
            f = c['function']
            if n > limit and len(f['arguments'] or '') > 400:
                n -= len(f['arguments'])
                f['arguments'] = json.dumps({'command': f['arguments'][:300] + ' [the rest of this old command was left out]'})
                n += len(f['arguments'])
    note = '\n\n[The oldest turns of this talk were left out.]'
    while n > limit and len(messages) > 14:                                       # a turn is an answer and its reply
        n -= size(messages[2]) + size(messages[3])
        del messages[2:4]
        if not messages[1]['content'].endswith(note):
            messages[1]['content'] += note
    return cut(messages[2:-1], n)


def try_server(a):
    """One short question before the labs start, so that a wrong address or name shows at once."""
    try:
        ask(a, [{'role': 'user', 'content': 'Say yes.'}], None, tries=1)
    except Exception as exc:                                                    # noqa: BLE001
        sys.exit('error: %s\nfix: check --url (it ends in /v1), --model and the key in %s; nothing was played' % (exc, a.key_env))


def play(a, task_id, k=1):
    from .. import __version__
    from .env import ChemLabEnv
    t0, used = time.time(), collections.Counter()
    out = {'task_id': task_id, 'try': k, 'model': a.model, 'version': __version__, 'passed': False, 'score': 0.0, 'reward': 0.0, 'turns': 0}
    env, messages = ChemLabEnv(max_turns=a.max_turns or None), []
    try:
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': env.reset(task_id)}]
        done, idle, sent, room = False, 0, 0, a.context_chars
        while not done:
            while True:
                view = copy.deepcopy(messages)                                       # the talk itself stays whole (--talks)
                n = shorten(view, room)
                try:
                    m, u = ask(a, view, env.tools('openai'))
                    break
                except RuntimeError as exc:                                          # the talk is longer than the model's window: shorten it more
                    if not TOO_LONG.search(str(exc)) or n > room or room < 8000:
                        raise
                    room = int(0.8 * min(n, room))
            used.update({k: v for k, v in u.items() if isinstance(v, int)})
            calls = m.get('tool_calls') or []
            text = m.get('content') or ''
            if not calls and (c := call_in_text(text)):                           # a server without a tool-call parser: the call is in the text
                calls = [{'id': 'call_%d' % out['turns'], 'type': 'function', 'function': {'name': c['name'], 'arguments': json.dumps(c['arguments'])}}]
                text = text.split('<tool_call>', 1)[0].strip()
            if calls:
                action = calls[0]
                messages.append({'role': 'assistant', 'content': text, 'tool_calls': calls[:1]})
            elif '```' in text or text.strip() in ('submit', 'done'):         # a model without tool calls: a fenced block is the command
                action = text.strip() if '```' not in text else '```' + text.split('```', 2)[1] + '```'
                messages.append({'role': 'assistant', 'content': text})
            else:
                idle += 1
                messages += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': NO_CALL}]
                if idle < 5:
                    continue
                if not sent:
                    raise RuntimeError('the model never sent a command: five answers without a call of a tool%s.  Its last answer: %r.  Is the model '
                                       'server started with its tool-call parser?' % (', the last one cut at --max-tokens' if m['cut'] else '', text[-160:]))
                action = 'submit'
                out['stopped'] = 'five answers without a command%s: handed in for the model' % (', the last one cut at --max-tokens' if m['cut'] else '')
            obs, reward, done, info = env.step(action)
            out['turns'], sent, idle = out['turns'] + 1, sent + 1, 0
            messages.append({'role': 'tool', 'tool_call_id': calls[0].get('id', '0'), 'content': obs} if calls else {'role': 'user', 'content': obs})
        res = info['result']
        out.update(passed=bool(res.get('passed')), score=float(res.get('score') or 0.0), reward=round(reward, 4), end=info['done_reason'])
        out['failed'] = ['%s  (%s)' % (c['check'], str(c.get('detail'))[:200]) for c in res.get('checks') or [] if not c.get('ok')]
    except Exception as exc:                                                    # noqa: BLE001 - one broken task must not stop the others
        out['error'] = '%s: %s' % (type(exc).__name__, str(exc)[:300])
    finally:
        env.close()
    if a.talks:
        os.makedirs(a.talks, exist_ok=True)
        with open(os.path.join(a.talks, re.sub(r'[^\w.-]', '_', '%s__%s' % (a.model, task_id)) + ('__try%d' % k if k > 1 else '') + '.json'), 'w', encoding='utf-8') as f:
            json.dump(messages, f, ensure_ascii=False, indent=1)
    out.update(wall_s=round(time.time() - t0, 1), tokens=dict(used))
    return out


def choose(a):
    from .registry import load
    reg, _ = load()
    if a.task:
        return a.task
    lv = {int(x) for x in a.levels.split(',')} if a.levels else FIRST
    if a.split == ['train']:
        from .registry import Sampler
        if not a.n:
            sys.exit('error: training tasks are drawn without end: give --n')
        draw, rng, out = Sampler('train', levels=tuple(sorted(lv & {1, 2, 3, 4}))), random.Random(a.seed), []
        for _ in range(a.n * 20):
            i = draw(rng)
            out += [i] if i not in out else []
            if len(out) == a.n:
                break
        return out
    if 'train' in a.split:
        sys.exit('error: ask for the split train alone')
    ids = sorted(i for i, r in reg.items() if r['split'] in a.split and r['level'] in lv)
    if not (ids or a.levels):                                                     # a split without these levels (test_l5): all of it
        ids = sorted(i for i, r in reg.items() if r['split'] in a.split)
    random.Random(a.seed).shuffle(ids)
    return ids[:a.n] if a.n else ids


def level_of(task_id, reg):
    return (reg.get(task_id) or {}).get('level') or (int(task_id[1]) if task_id[1:2].isdigit() else 0)


def table(rows, reg):
    by = collections.defaultdict(list)
    for r in rows:
        x = reg.get(r['task_id']) or {}
        by['L%s' % level_of(r['task_id'], reg), x.get('split') or 'new variant'].append(r)
    print('\n%-6s %-20s %10s %8s %8s %12s' % ('level', 'split', 'solved', 'score', 'turns', 'min a task'))
    for (l, s), v in sorted(by.items()):
        print('%-6s %-20s %4d of %3d %8.2f %8.0f %12.1f' % (l, s, sum(r['passed'] for r in v), len(v), sum(r['score'] for r in v) / len(v),
                                                        sum(r['turns'] for r in v) / len(v), sum(r['wall_s'] for r in v) / len(v) / 60))
    best = collections.defaultdict(bool)
    for r in rows:
        best[r['task_id']] |= r['passed']
    if len(best) < len(rows):
        print('%d of %d tasks were solved in at least one try' % (sum(best.values()), len(best)))
    bad = [r for r in rows if r.get('error')]
    if bad:
        print('%d tasks ended with an error and count as not solved; the first: %s: %s' % (len(bad), bad[0]['task_id'], bad[0]['error']))


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m chemlab.rl.play', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--url', required=True, help='e.g. http://localhost:8000/v1')
    p.add_argument('--model', required=True)
    p.add_argument('--key-env', default='OPENAI_API_KEY')
    p.add_argument('--task', nargs='*', help='these task ids')
    p.add_argument('--split', nargs='*', default=list(CLEAN), help='default: %s' % ' '.join(CLEAN))
    p.add_argument('--levels', help='default: 2,3; all clean tasks: 2,3,4,5 (a whole experiment is up to 950 turns)')
    p.add_argument('--n', type=int, default=20, help='so many tasks drawn from them (0: all)')
    p.add_argument('--tries', type=int, default=1, help='play every task so many times')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=8, help='labs at the same time, about one processor each')
    p.add_argument('--out', default='build/play.jsonl')
    p.add_argument('--talks', default='', help='a folder: the whole talk of every task is written there, one JSON file each')
    p.add_argument('--max-turns', type=int, default=0, help='default by level: L1 10, L2 120, L3 80, L4 850, L5 950')
    p.add_argument('--max-tokens', type=int, default=8192, help='per turn, thinking included')
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--context-chars', type=int, default=160000, help='longer talks are shortened from the old end (about 3 characters a token); shorter by itself when the server says that a talk is too long')
    p.add_argument('--timeout', type=int, default=600)
    a = p.parse_args(argv)
    from .. import additions, hosts
    from .registry import load
    why = hosts.data_problem() or additions.problem()
    if why:
        sys.exit('error: %s' % why)
    ids = choose(a)
    rows = []
    if os.path.exists(a.out):
        rows = [r for r in map(json.loads, open(a.out, encoding='utf-8')) if r['task_id'] in set(ids) and r.get('model') == a.model and not r.get('error')]
        rows = list({(r['task_id'], r.get('try', 1)): r for r in rows if r.get('try', 1) <= a.tries}.values())
    had = {(r['task_id'], r.get('try', 1)) for r in rows}
    left = [(i, k) for k in range(1, a.tries + 1) for i in ids if (i, k) not in had]
    reg = load()[0]
    n = collections.Counter(level_of(i, reg) for i in ids)
    rest = '' if a.task or a.levels or set(n) - FIRST else '; only L2 and L3: for all levels add --levels %s' % ('1,2,3,4' if a.split == ['train'] else '2,3,4,5')
    print('%d tasks (%s)%s, %d of them done already in %s%s' % (len(ids), ', '.join('L%s: %d' % x for x in sorted(n.items())),
                                                           ', %d tries each: %d' % (a.tries, a.tries * len(ids)) if a.tries > 1 else '', len(rows), a.out, rest), flush=True)
    if left:
        try_server(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'a', encoding='utf-8') as f, cf.ProcessPoolExecutor(min(a.workers, max(1, len(left))), mp_context=mp.get_context('spawn')) as ex:
        jobs = [ex.submit(play, a, i, k) for i, k in left]
        for j in cf.as_completed(jobs):
            r = j.result()
            r['level'] = level_of(r['task_id'], reg)
            rows.append(r)
            f.write(json.dumps(r) + '\n')
            f.flush()
            print('%-44s %-10s score %.2f  %3d turns  %5.0f s  %s' % (r['task_id'][:44 if a.tries == 1 else 38] + ('' if a.tries == 1 else ' try %d' % r['try']), 'solved' if r['passed'] else 'not solved', r['score'],
                                                                     r['turns'], r['wall_s'], (r.get('error') or r.get('stopped') or ('' if r['passed'] else (r.get('failed') or [r.get('end')])[0]))[:160]), flush=True)
    if rows:
        table(rows, reg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
