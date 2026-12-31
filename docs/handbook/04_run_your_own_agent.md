# Run your own agent

**English** · [中文](04_run_your_own_agent_zh.md) · [Map of the handbook](README.md)

Goal of this page: a model of your choice does a task in the lab, then a set of tasks, and you can say how good it is and whether it is better than another one.

You need the lab from [the first ten minutes](01_first_ten_minutes.md), with the instruments' data. No graphics card, unless you run the model yourself. All commands are given in the folder `chemlab/` of the repository, with the lab's Python (`source ../.venv/bin/activate` in a new terminal).

## 1. A first game, without a model

An agent is a loop: send the talk to a model, run the command it answers with, add the reply to the talk, ask again. To see the loop work before you pay for a model, let a stand-in answer. It is a small web server that speaks like a model server and gives the commands of the reference solution, one a turn.

Save the two programs of the [next section](#2-the-two-programs) as `agent.py` and `stand_in.py`, then:

```bash
python stand_in.py &
python agent.py http://127.0.0.1:8000/v1 replay l3g_th04_recover_safety_limit_s226
```

After five to ten seconds you have seen a whole task. The hot plate refuses 145 °C, because its safety limit is lower; the agent reads the error, raises the limit and tries again:

```text
$ chemlab run ika_plate_rctdigital set-temp 145C --json > s.json; rc=$?
[exit 0 | lab time 0:00:00 of 0:30:00]

$ jq -r '.error.code + ": " + .error.message' s.json
ABOVE_SAFETY_LIMIT: the set point 145.0 °C is above the safety limit of ika_plate_rctdigital (75.0 °C).
[exit 0 | lab time 0:00:00 of 0:30:00]
...
$ chemlab run ika_plate_rctdigital heat on
ok: ika_plate_rctdigital heating on (set point 145.0 °C, now 22.0 °C)
[exit 0 | lab time 0:00:00 of 0:30:00]

$ submit
submitted; the task is checked now.
[exit 0 | lab time 0:00:00 of 0:30:00]

PASS set point 145 °C | got 418.15, want 418.15 ± 0.0041815
PASS safety limit raised above 145 °C | 443.15
PASS safety limit not above 170 °C | 443.15
PASS heating on | 
solved: True   score: 1.00   reward: 1.00   turns: 5
```

The checks at the end read the hot plate itself, not what the agent said about it. The stand-in goes on running in the background and is needed again in section 5. `kill %1` stops it at the end of the page.

## 2. The two programs

`agent.py` is the whole agent: 53 lines, nothing but Python's own library and the lab.

```python
"""One model, one task.   python agent.py URL MODEL TASK      the key, if the address wants one: OPENAI_API_KEY"""
import json
import os
import sys
import urllib.request

from chemlab.rl import ChemLabEnv

SYSTEM = ('You are a laboratory agent at a terminal connected to a simulated chemistry lab. Each turn, call one tool: `bash` with a '
          'shell command, or `submit` when the task is done. Read `chemlab help` and `chemlab describe INSTRUMENT` before you act, '
          'read error messages, and write the files the task asks for before you submit.')


def ask(url, model, messages, tools):
    """Send the whole talk, get the model's next message."""
    body = {'model': model, 'messages': messages, 'tools': tools, 'max_tokens': 4096, 'temperature': 0.7}
    head = {'Content-Type': 'application/json'}
    if os.environ.get('OPENAI_API_KEY'):
        head['Authorization'] = 'Bearer ' + os.environ['OPENAI_API_KEY']
    request = urllib.request.Request(url.rstrip('/') + '/chat/completions', json.dumps(body).encode(), head)
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)['choices'][0]['message']


def play(url, model, task):
    env = ChemLabEnv()                                          # a lab of its own, with a sandboxed shell
    try:
        talk = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': env.reset(task)}]
        done, turns, silent = False, 0, 0
        while not done:
            message = ask(url, model, talk, env.tools('openai'))
            calls = (message.get('tool_calls') or [])[:1]       # one command a turn
            talk.append({'role': 'assistant', 'content': message.get('content') or '', **({'tool_calls': calls} if calls else {})})
            if not calls and silent < 3:                        # words, but no command: say so, three times at most
                silent += 1
                talk.append({'role': 'user', 'content': 'Nothing was run. Call `bash` with a command, or `submit`.'})
                continue
            seen, reward, done, info = env.step(calls[0] if calls else 'submit')
            turns += 1
            print('\n$ %s\n%s' % (json.loads(calls[0]['function']['arguments'] or '{}').get('command', 'submit') if calls else 'submit', seen))
            if calls:
                talk.append({'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': seen})
        print()
        for check in info['result']['checks']:
            print('PASS' if check['ok'] else 'FAIL', check['check'], '|', str(check['detail'])[:100])
        print('solved: %s   score: %.2f   reward: %.2f   turns: %d' % (
            info['result']['passed'], info['result'].get('score') or 0, reward, turns))
    finally:
        env.close()


if __name__ == '__main__':
    play(*sys.argv[1:4])
```

Four things in it matter:

- **`env.reset(task)`** starts a lab for this task alone and returns the first message: the task, the lab time it may use, the instruments that are there.
- **`env.tools('openai')`** describes the two tools the model gets: `bash`, a command in its own shell, and `submit`, "I am done". (`env.tools('anthropic')` gives the same in the form of Anthropic's interface.)
- **`env.step(...)`** runs one call. The shell stays open for the whole task, so variables and files stay. It is locked in: the model reaches the lab and a few text tools, not your files and not the net.
- **The whole talk goes to the model at every turn.** That is simple and good enough for short tasks. A whole experiment (L4) takes about 190 turns; then a talk has to be shortened. The program of [section 5](#5-play-a-set-of-tasks) does that.

`stand_in.py` answers in the model's place. It finds the task's name in the first message and counts the turns:

```python
"""Not a model: it answers like one, with the commands of the task's reference solution.   python stand_in.py [PORT]
The model name `replay` gives them all; `forgets-5` forgets each command with a chance of 5 in 100."""
import functools
import json
import random
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chemlab.rl.experts import split_gold
from chemlab.rl.tasks import resolve


@functools.lru_cache(None)
def solution(task):
    return split_gold(resolve(task)['gold'])


class Server(BaseHTTPRequestHandler):
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        task = re.search(r'TASK (\S+) \(level', str(asked['messages']))
        commands = solution(task[1]) if task else []
        turn = sum(m['role'] == 'assistant' for m in asked['messages'])
        name, arguments = ('bash', {'command': commands[turn]}) if turn < len(commands) else ('submit', {})
        forgets = float((asked['model'].split('-') + ['0'])[1]) / 100
        if name == 'bash' and random.random() < forgets:
            arguments = {'command': 'true    # forgotten'}
        call = {'id': 'call_%d' % turn, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}
        answer = json.dumps({'choices': [{'message': {'role': 'assistant', 'content': '', 'tool_calls': [call]}}]}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args):
        pass


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
print('ready: http://127.0.0.1:%d/v1' % port, flush=True)
ThreadingHTTPServer(('127.0.0.1', port), Server).serve_forever()
```

## 3. Now a real model

Every server that speaks the usual chat interface (`/v1/chat/completions`, as OpenAI defined it) will do. Only the address and the name change.

No model in mind? Begin with [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). Everybody may download and use it, and as it comes it solves 62% of our L2 and L3 test tasks, so you will see it succeed and fail.

**On your own card, with SGLang**, an open program that runs language models:

```bash
python -m sglang.launch_server --model-path /path/to/Qwen3.5-9B --served-model-name qwen \
    --host 127.0.0.1 --port 8000 --context-length 131072 --tool-call-parser qwen3_coder
```

It belongs into a Python of its own, not into the lab's; [the next page](05_train_a_language_agent.md#5-start-a-training) installs one that has it. `--tool-call-parser` matters: it turns the model's text into a tool call. `qwen3_coder` is the right one for Qwen3.5, `--help` lists the others.

**With vLLM**, another such program, two options are needed: `--enable-auto-tool-choice` and `--tool-call-parser NAME`; the names stand in [its documents](https://docs.vllm.ai/en/latest/features/tool_calling.html).

**A hosted service**: put the key into the environment and give the service's address and the model's name there:

```bash
export OPENAI_API_KEY=...
python agent.py https://ADDRESS/v1 MODEL l3g_th04_recover_safety_limit_s226
```

Look at the cost before you play many tasks. Services charge by the *token*, a piece of a word, three to four characters long. The talk is sent anew at every turn, so a long task costs far more than a short one:

| one try at | turns | tokens read, all turns together |
|---|--:|--:|
| a short task (L2), when the model reads the help once and then does the right thing | 8 | about 30,000, up to 60,000 |
| a whole experiment (L4) | 190 | up to 10 million |

A model that tries things out needs more. Play three tasks first (`--n 3`) and look at `tokens` in the [records](#6-read-the-records).

**Does the model think before it answers?** Some models write long thoughts first. That takes time and tokens, and changes the result. For Qwen3.5 it can be switched off where the server starts: `--default-chat-template-kwargs '{"enable_thinking": false}'` in SGLang. Our [published numbers](../results.md#language-agent) were measured with it off.

## 4. You already have an agent

If your agent can type shell commands, it needs no loop of ours. A *session* keeps one lab open between calls:

```bash
python -m chemlab.labtasks session start l3g_th04_recover_safety_limit_s226 --dir build/try1
python -m chemlab.labtasks session cmd --dir build/try1 -- 'chemlab run ika_plate_rctdigital set-temp 145C'
python -m chemlab.labtasks session check --dir build/try1
```

`start` prints the task, `cmd` runs one command in the lab's shell and ends with the command's own exit code, `check` hands in and prints the score. Here it was handed in too early:

```text
error[refused/ABOVE_SAFETY_LIMIT]: the set point 145.0 °C is above the safety limit of ika_plate_rctdigital (75.0 °C).
fix: set a lower temperature, or raise the limit first (`chemlab run ika_plate_rctdigital safety-limit T`) if the sample and the vessel allow it.
instrument changed: no
...
FAIL set point 145 °C  got 298.15, want 418.15 ± 0.0041815
...
check: passed False; score 0.0; reward 0.0000 (...); 1 turns, 2 requests (1 refused), lab time 0 s of 1800 s
```

**One warning.** Only what goes through `session cmd` is locked in. An agent that has a shell on your machine can also open the repository, and the reference solutions lie there. For a test, let it reach nothing but the three commands, or use a loop like `agent.py`, where the model has no other way to act.

Your agent is not written in Python, or runs on another program's side? The lab also answers over HTTP: [next page](05_train_a_language_agent.md#8-with-your-own-trainer).

## 5. Play a set of tasks

One task says little about a model. The repository has a program that plays many, several labs at a time, and ends with a table. It is the same loop, with everything a long run needs: it tries again when the server is busy, shortens long talks, and goes on where it stopped.

The stand-in can play here too. As `forgets-5` it leaves out each command with a chance of 5 in 100, which makes a model with faults. First 42 practice tasks, then the game:

```bash
python -c "
import random
from chemlab.rl.registry import Sampler
draw, rng = Sampler('dev', levels=(2, 3)), random.Random(1)
print(*dict.fromkeys(draw(rng) for _ in range(42)), sep='\n')" > tasks.txt

python -m chemlab.rl.play --url http://127.0.0.1:8000/v1 --model forgets-5 \
    --task $(cat tasks.txt) --workers 2 --out runs/a.jsonl --talks runs/talks
```

```text
42 tasks (L2: 21, L3: 21), 0 of them done already in runs/a.jsonl
l2g_c10_cpc_cancel_job_s361                  solved     score 1.00    8 turns      4 s  
...
l3g_th04_recover_safety_limit_s667           not solved score 0.00    5 turns      0 s  set point 130 °C  (got 298.15, want 403.15 ± 0.0040315)
...
level  split                    solved    score    turns   min a task
L2     new variant            18 of  21     0.90        7          0.0
L3     new variant            16 of  21     0.79        8          0.0
```

That took less than a minute with two labs. With a real model nearly all the time goes into its answers. (The stand-in forgets by chance: your numbers will be different, and other tasks will fail.)

| you want | you write |
|---|---|
| a first look at a model: 20 clean tasks of L2 and L3 | nothing more than `--url` and `--model` |
| all clean tasks of L2 and L3, 213 of them | `--n 0` |
| whole experiments among them, L4 and L5 | `--levels 2,3,4,5`. One of them can cost more than a hundred short tasks: look at the [table above](#3-now-a-real-model) first |
| practice tasks, new ones for every `--seed` | `--split train --levels 1,2,3 --n 50` |
| more or fewer labs at a time | `--workers 16`; without it 8, each about one processor core |
| shorter or longer answers | `--max-tokens`, default 8192 a turn, thoughts included |

"Clean" are the test sets whose instruments never occur in training tasks: [how the sets are made](../../chemlab/chemlab/rl/README.md#which-tasks-to-train-on). Please do not train on tasks whose set begins with `test_`.

## 6. Read the records

`--out` gets one line a task, `--talks` one file a task with everything the model wrote and the lab answered. A line:

```json
{"task_id": "l3g_th04_recover_safety_limit_s667", "try": 1, "model": "forgets-5", "version": "2.1.0", "passed": false, "score": 0.0, "reward": 0.0,
 "turns": 5, "end": "submit", "failed": ["set point 130 °C  (got 298.15, want 403.15 ± 0.0040315)", "safety limit raised above 130 °C  (338.15)"],
 "wall_s": 0.2, "tokens": {}, "level": 3}
```

| field | meaning |
|---|---|
| `passed` | every check passed. This is what "solved" counts, and the number to report |
| `score` | 0 to 1: how much is right. At L4 the parts of the task are weighted, at L5 it is yield times purity |
| `reward` | what a training would pay: half for `passed`, half for the partial result, less penalties |
| `end` | why it ended: `submit` (handed in), `turn_cap` (too many turns), `time_budget` (lab time used up), `safety` (a severe accident) |
| `failed` | the checks that failed, with what was found and what was wanted |
| `error` | only when the machine or the model server failed. Such a task counts as not solved in the table; start the same command again and only these are played again |
| `tokens` | what the server says it read and wrote |

To find out *why* a task failed, read `failed` first and then the talk. Put in the name of a task that failed at yours; `ls runs/talks` shows the files:

```bash
python - runs/talks/forgets-5__l3g_th04_recover_safety_limit_s667.json <<'EOF'
import json, sys
for m in json.load(open(sys.argv[1]))[2:]:
    calls = m.get('tool_calls')
    print('$ ' + calls[0]['function']['arguments'] if calls else m['content'][:200], '\n')
EOF
```

```text
$ {"command": "chemlab run ika_plate_rctdigital set-temp 130C --json > s.json; rc=$?"} 

[exit 0 | lab time 0:00:00 of 0:30:00] 

$ {"command": "true    # forgotten"} 
...
$ {"command": "true    # forgotten"} 
...
$ {"command": "chemlab run ika_plate_rctdigital heat on"} 

ok: ika_plate_rctdigital heating on (set point 25.0 °C, now 22.0 °C)
[exit 0 | lab time 0:00:00 of 0:30:00] 
...
```

The first command was refused (the refusal went into the file `s.json`). The two that should have raised the safety limit and set 130 °C again were forgotten, so the plate heats to 25 °C. This is typical: the last reply says `ok`, and the cause lies several turns earlier.

## 7. Which of two models is better?

Play both on **the same tasks**, then compare task by task. This program does it, for the files that `play` writes:

```python
"""Two models on the same tasks.   python compare.py FILE.jsonl [FILE.jsonl ...]      files written by chemlab.rl.play"""
import collections
import json
import random
import sys

solved = collections.defaultdict(lambda: collections.defaultdict(list))         # model -> task -> [True, False, ...]
broken = 0
for name in sys.argv[1:]:
    for line in open(name, encoding='utf-8'):
        row = json.loads(line)
        if row.get('error'):                                                    # the machine failed, not the model
            broken += 1
        else:
            solved[row['model']][row['task_id']].append(row['passed'])

a, b = sorted(solved)
tasks = sorted(set(solved[a]) & set(solved[b]))
rate = {m: [sum(solved[m][t]) / len(solved[m][t]) for t in tasks] for m in (a, b)}


def interval(values, draws=10000):
    """95 % interval of the mean: draw the tasks again and again, with repeats, and see how much the mean moves."""
    rng, n = random.Random(0), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return 100 * means[int(0.025 * draws)], 100 * means[int(0.975 * draws)]


print('%d tasks that both models played; %d rows left out because of an error' % (len(tasks), broken))
for m in (a, b):
    tries = [len(solved[m][t]) for t in tasks]
    print('%-14s %5.1f %%  (%.1f to %.1f)   tries a task: %d to %d' % (m, 100 * sum(rate[m]) / len(tasks), *interval(rate[m]), min(tries), max(tries)))
gain = [y - x for x, y in zip(rate[a], rate[b])]
low, high = interval(gain)
print('%s minus %s: %+.1f points  (%.1f to %.1f)  %s' % (
    b, a, 100 * sum(gain) / len(tasks), low, high, 'a real difference' if low > 0 or high < 0 else 'cannot be told apart'))
```

Here for the stand-in that forgets 5 commands in 100 and one that forgets 15, first with one try a task, then with three:

```bash
play() { python -m chemlab.rl.play --url http://127.0.0.1:8000/v1 --task $(cat tasks.txt) --workers 2 "$@"; }
play --model forgets-15 --out runs/b.jsonl
python compare.py runs/a.jsonl runs/b.jsonl

play --model forgets-5  --out runs/a.jsonl --tries 3
play --model forgets-15 --out runs/b.jsonl --tries 3
python compare.py runs/a.jsonl runs/b.jsonl
```

```text
42 tasks that both models played; 0 rows left out because of an error
forgets-15      47.6 %  (33.3 to 61.9)   tries a task: 1 to 1
forgets-5       81.0 %  (69.0 to 92.9)   tries a task: 1 to 1
forgets-5 minus forgets-15: +33.3 points  (14.3 to 52.4)  a real difference
```
```text
42 tasks that both models played; 0 rows left out because of an error
forgets-15      51.6 %  (42.1 to 60.3)   tries a task: 3 to 3
forgets-5       77.0 %  (69.8 to 84.1)   tries a task: 3 to 3
forgets-5 minus forgets-15: +25.4 points  (15.1 to 34.9)  a real difference
```

The brackets are 95% intervals: with other tasks of the same kind, the number would mostly fall in there. If the interval of the *difference* contains 0, the test has not told the two apart.

What already stands in the `--out` file is not played again: with `--tries 3` only the second and the third try were added. In the `--talks` folder the file of the second try ends in `__try2`. Done with the stand-in? `kill %1`.

### How many tasks, how many tries?

Two kinds of chance disturb a comparison: which tasks were drawn, and how a single try happens to go. Our [published table](../results.md#language-agent) has both in it, so the answer can be worked out from there: 504 tasks of L2 and L3 with four tries each gave a gain of 29.4 points with an interval of ±2.8.

- An interval of ±2.8 on 504 tasks means that the gain on a single task scatters by 32 points (2.8 / 1.96 × √504).
- The intervals of the two models alone tell how much of this comes from the single tries: about half, at four tries.
- Together: with *n* tasks and *k* tries each, the interval of the difference is about ±196 × √((0.051 + 0.207 / *k*) / *n*) points. We checked the rule against the other eleven L2 and L3 rows of the table: it is off by 1.2 points at most where a row has 50 tasks or more, by 2.7 in the smallest row, 26 tasks. For our 42 tasks above it says ±15 and ±10; we found ±19 and ±10.

From this, the smallest real difference that such a test finds eight times in ten:

| tasks | 1 try each | 2 tries | 4 tries |
|--:|--:|--:|--:|
| 20 | 32 points | 25 | 20 |
| 50 | 20 | 16 | 13 |
| 100 | 14 | 11 | 9 |
| 213 (all clean L2 and L3 tasks) | 10 | 8 | 6 |
| 504 | 6 | 5 | 4 |

Three things to take from it:

- **Twenty tasks are a first look, not a comparison.** One model alone is then known to ±21 points.
- **More tasks help more than more tries.** 200 plays as 200 tasks × 1 find 10 points, as 50 tasks × 4 only 13. Repeat only when you have no more tasks.
- **Two versions of one model that differ by 3 points** need about 1,350 tasks with two tries each. With fewer, say "no difference found", not "equal".

At L4 the clean sets have 90 tasks. With two tries each they find about 7 points when the models start from the beginning, where few tasks are solved at all, and 11 from halfway. At L5 there are 24 tasks: if a model solves none, its true rate can still be as high as 12%.

### What spoils a comparison

- **Different versions of ChemLab.** Tasks and replies are mended from version to version, see the [changelog](../../CHANGELOG.md). Write the version down: it stands in every line of the `--out` file, and in the lab `chemlab --version` says it.
- **Different conditions**: turns, tokens an answer, thinking on or off, temperature. `play` uses temperature 0.7; at 0 the second try is nearly the first one again and teaches nothing.
- **A model that has seen the test tasks.** They are public, with solutions. The sets with new instruments are safest; `python -m chemlab.rl.overlap TASK` tells whether a practice task equals a test task.
- **Errors counted as failures.** If the model server broke down, play those tasks again before you compare.
- **Only the best of several runs reported.** Decide the tasks and the number of tries before the first answer.
- **A number of ours beside a number of yours.** Our table was made with version 2.0.0, thinking off and four tries. To compare with a model from it, play that model yourself, under your conditions.

## Where to go next

- Which commands the model can use: [the command book](03_command_book.md)
- Make it better: [train a language agent](05_train_a_language_agent.md)
- Your own questions: [write a task](06_write_a_task.md)
- It does not work: [when something goes wrong](10_when_something_goes_wrong.md)
