# 接入你自己的智能体

[English](04_run_your_own_agent.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：让你选的模型在实验室里做一道题，再做一组题，然后你能说清楚它有多好，以及它是不是比另一个模型更好。

先按[最初十分钟](01_first_ten_minutes_zh.md)装好实验室，包括仪器数据。不需要显卡，除非模型要在你自己的机器上跑。下面的命令都在仓库的 `chemlab/` 目录里执行，用实验室的 Python（新开的终端里先 `source ../.venv/bin/activate`）。

## 1. 先不用模型，跑一局

智能体就是一个循环：把对话发给模型，执行它回的命令，把结果接到对话后面，再问下一步。在花钱调模型之前，可以先用一个替身看看循环怎么转。替身是一个很小的网页服务，说话方式和模型服务一样，内容是这道题的参考解法，一轮给一条命令。

把[下一节](#2-两个程序)的两个程序存成 `agent.py` 和 `stand_in.py`，然后：

```bash
python stand_in.py &
python agent.py http://127.0.0.1:8000/v1 replay l3g_th04_recover_safety_limit_s226
```

五到十秒就能看完一整道题。加热板拒绝了 145 °C，因为它的安全上限更低；智能体读了报错，调高上限，再设一次：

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

最后几行检查读的是加热板本身的状态，不是智能体自己怎么说。替身会继续在后台运行，第 5 节还要用；看完这一页后用 `kill %1` 停掉它。

## 2. 两个程序

`agent.py` 就是完整的智能体：53 行，只用 Python 标准库和实验室本身。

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

里面有四处要紧：

- **`env.reset(task)`** 为这道题单独开一个实验室，返回第一条消息：题目、可用的实验室时间、有哪些仪器。
- **`env.tools('openai')`** 描述交给模型的两个工具：`bash`，在它自己的终端里执行一条命令；`submit`，表示做完了。（`env.tools('anthropic')` 给出同样的内容，格式是 Anthropic 接口的。）
- **`env.step(...)`** 执行一次调用。终端在整道题里一直开着，变量和文件都留着。它是锁住的：模型只碰得到实验室和少数文本工具，碰不到你的文件，也上不了网。
- **每一轮都把整段对话发给模型。** 这样最简单，短题够用。一个完整实验（L4）大约要 190 轮，对话就必须压缩了，[第 5 节](#5-跑一组题)的程序会做这件事。

`stand_in.py` 代替模型回答。它从第一条消息里找到题号，再数现在是第几轮：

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

## 3. 换成真的模型

只要服务端支持通用的聊天接口（`/v1/chat/completions`，OpenAI 定的格式）就行，要改的只有地址和模型名。

还没想好用哪个模型？可以从 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 开始：谁都可以下载使用，不经训练就能做出我们 62% 的 L2、L3 测试题，做对和做错的样子你都能看到。

**用自己的显卡，SGLang**（一个开源的大模型推理程序）：

```bash
python -m sglang.launch_server --model-path /path/to/Qwen3.5-9B --served-model-name qwen \
    --host 127.0.0.1 --port 8000 --context-length 131072 --tool-call-parser qwen3_coder
```

它要装在单独的 Python 环境里，不要和实验室混装；[下一页](05_train_a_language_agent_zh.md#5-启动训练)装的那个环境里就有。`--tool-call-parser` 不能省：它把模型输出的文字解析成工具调用。Qwen3.5 用 `qwen3_coder`，其他名字看 `--help`。

**用 vLLM**（另一个同类程序）要两个参数：`--enable-auto-tool-choice` 和 `--tool-call-parser 名字`，名字查[它的文档](https://docs.vllm.ai/en/latest/features/tool_calling.html)。

**用线上服务**：把密钥放进环境变量，填服务商给的地址和模型名：

```bash
export OPENAI_API_KEY=...
python agent.py https://ADDRESS/v1 MODEL l3g_th04_recover_safety_limit_s226
```

跑很多题之前先看费用。线上服务按 *token* 收费，一个 token 是一小段文字，英文大约三四个字母。每一轮都要重发整段对话，所以长题比短题贵得多：

| 做一次 | 轮数 | 各轮合计读入的 token |
|---|--:|--:|
| 一道短题（L2），模型先看一遍帮助，然后每步都做对 | 8 | 约 3 万，最多 6 万 |
| 一个完整实验（L4） | 190 | 最多约 1000 万 |

边试边做的模型还要更多。先跑三道题（`--n 3`），看[记录](#6-看记录)里的 `tokens`。

**模型回答前要不要思考？** 有的模型会先写很长的思考过程，更慢、更费 token，成绩也会不一样。Qwen3.5 可以在启动服务时关掉，SGLang 的写法是 `--default-chat-template-kwargs '{"enable_thinking": false}'`。我们[公布的成绩](../results_zh.md)是关掉思考测的。

## 4. 你已经有智能体了

如果你的智能体本来就会敲命令行，就不需要我们的循环。一个 *session* 会让实验室在两次调用之间一直开着：

```bash
python -m chemlab.labtasks session start l3g_th04_recover_safety_limit_s226 --dir build/try1
python -m chemlab.labtasks session cmd --dir build/try1 -- 'chemlab run ika_plate_rctdigital set-temp 145C'
python -m chemlab.labtasks session check --dir build/try1
```

`start` 打印题目；`cmd` 在实验室的终端里执行一条命令，退出码就是那条命令的退出码；`check` 交卷并打印得分。下面是交早了的样子：

```text
error[refused/ABOVE_SAFETY_LIMIT]: the set point 145.0 °C is above the safety limit of ika_plate_rctdigital (75.0 °C).
fix: set a lower temperature, or raise the limit first (`chemlab run ika_plate_rctdigital safety-limit T`) if the sample and the vessel allow it.
instrument changed: no
...
FAIL set point 145 °C  got 298.15, want 418.15 ± 0.0041815
...
check: passed False; score 0.0; reward 0.0000 (...); 1 turns, 2 requests (1 refused), lab time 0 s of 1800 s
```

**注意一点。** 只有经过 `session cmd` 的命令才是锁住的。一个能在你机器上敲命令的智能体也打得开仓库，而参考解法就在仓库里。要测它的水平，就只让它用这三条命令，或者用 `agent.py` 这样的循环，模型没有别的途径动手。

你的智能体不是 Python 写的？实验室也能通过 HTTP 调用，见[下一页](05_train_a_language_agent_zh.md#8-接你自己的训练程序)。

## 5. 跑一组题

一道题说明不了什么。仓库里有一个程序，同时开几个实验室跑很多题，最后给一张表。它和上面是同一个循环，只是补上了长时间运行要用的东西：服务忙时会重试，对话太长会压缩，中断后能接着跑。

替身也能用在这里。模型名写 `forgets-5` 时，它每条命令有 5% 的概率漏掉，就成了一个会犯错的模型。先抽 42 道练习题，再开跑：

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

两个实验室一共用了不到一分钟。换成真模型，时间几乎都花在等它回答上。（替身是随机漏的，所以你的数字会不同，做错的也会是别的题。）

| 想要 | 这样写 |
|---|---|
| 先大致看看一个模型：20 道干净的 L2 和 L3 题 | 只写 `--url` 和 `--model` |
| L2 和 L3 全部 213 道干净的题 | `--n 0` |
| 也要完整实验，L4 和 L5 | `--levels 2,3,4,5`。做一个的花费可能超过一百道短题，先看[前面的表](#3-换成真的模型) |
| 练习题，换一个 `--seed` 就是一批新的 | `--split train --levels 1,2,3 --n 50` |
| 同时开更多或更少的实验室 | `--workers 16`；不写就是 8 个，每个大约占一个处理器核 |
| 限制每次回答的长度 | `--max-tokens`，默认每轮 8192，思考也算在内 |

“干净”指的是测试集里的仪器在训练题里从来没出现过，[划分办法在这里](../../chemlab/chemlab/rl/README.md#which-tasks-to-train-on)。凡是集合名以 `test_` 开头的题，请不要拿去训练。

## 6. 看记录

`--out` 每道题写一行，`--talks` 每道题写一个文件，里面是模型写的和实验室回的全部内容。一行长这样：

```json
{"task_id": "l3g_th04_recover_safety_limit_s667", "try": 1, "model": "forgets-5", "version": "2.1.0", "passed": false, "score": 0.0, "reward": 0.0,
 "turns": 5, "end": "submit", "failed": ["set point 130 °C  (got 298.15, want 403.15 ± 0.0040315)", "safety limit raised above 130 °C  (338.15)"],
 "wall_s": 0.2, "tokens": {}, "level": 3}
```

| 字段 | 含义 |
|---|---|
| `passed` | 所有检查都通过。表里的 solved 数的就是它，对外报告也用它 |
| `score` | 0 到 1，做对了多少。L4 按各部分加权，L5 是产率乘纯度 |
| `reward` | 训练时会给的奖励：通过占一半，部分结果占一半，再减去扣分 |
| `end` | 怎么结束的：`submit` 交卷，`turn_cap` 轮数用完，`time_budget` 实验室时间用完，`safety` 出了严重事故 |
| `failed` | 没通过的检查，实际是什么，应该是什么 |
| `error` | 只在机器或模型服务出故障时才有。表里先按没做出来算；把同一条命令再跑一遍，只会重做这些题 |
| `tokens` | 服务端报的读写 token 数 |

想知道*为什么*没做出来，先看 `failed`，再看对话。文件名换成你那里做错的题，`ls runs/talks` 能看到有哪些：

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

第一条命令被拒绝了（拒绝的内容写进了文件 `s.json`）。接下来该调高安全上限、再设一次 130 °C，这两步都漏了，所以加热板只按 25 °C 加热。这很典型：最后一条回复说的是 `ok`，原因却在好几轮之前。

## 7. 两个模型哪个更好？

让两个模型做**同一批题**，再逐题比较。下面的程序读 `play` 写出的文件：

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

这里比的是漏 5% 命令的替身和漏 15% 的替身，先每题一次，再每题三次：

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

括号里是 95% 区间：换一批同类的题，数字大多还会落在里面。如果*差值*的区间包含 0，这次测试就没能分出高下。

`--out` 文件里已经有的不会重做：写了 `--tries 3`，这里只补做第二次和第三次。在 `--talks` 目录里，第二次的文件名以 `__try2` 结尾。替身用完了，就用 `kill %1` 停掉它。

### 要多少题、每题几次？

干扰比较的偶然因素有两种：抽到了哪些题，以及某一次尝试恰好顺不顺。我们[公布的表](../results_zh.md)里两种都有，所以可以从那里算出来：L2 和 L3 共 504 道题，每题四次，提高 29.4 个百分点，区间是 ±2.8。

- 504 道题得到 ±2.8，说明单独一道题上的提高幅度，波动约为 32 个百分点（2.8 / 1.96 × √504）。
- 由两个模型各自的区间，可以看出其中多少来自单次尝试的运气：每题四次时，大约一半。
- 合起来：*n* 道题、每题 *k* 次，差值的区间大约是 ±196 × √((0.051 + 0.207 / *k*) / *n*) 个百分点。我们拿表里另外十一行 L2、L3 数据核对过：题数在 50 以上的行，误差最多 1.2；最小的一行只有 26 道题，误差 2.7。对上面的 42 道题，公式给出 ±15 和 ±10，实测是 ±19 和 ±10。

据此，这样的测试十次里有八次能发现的最小真实差距是：

| 题数 | 每题 1 次 | 2 次 | 4 次 |
|--:|--:|--:|--:|
| 20 | 32 个百分点 | 25 | 20 |
| 50 | 20 | 16 | 13 |
| 100 | 14 | 11 | 9 |
| 213（L2 和 L3 全部干净的题） | 10 | 8 | 6 |
| 504 | 6 | 5 | 4 |

从中可以记住三点：

- **二十道题只够看个大概，不够做比较。** 单个模型的成绩这时也只精确到 ±21 个百分点。
- **加题比加次数有用。** 同样跑 200 次，200 道题各一次能分辨 10 个百分点，50 道题各四次只能分辨 13 个。没有更多题了，再考虑重复。
- **同一模型的两个版本相差 3 个百分点**，要约 1350 道题、每题两次才看得出来。不够的话，请写“没有发现差别”，不要写“一样好”。

L4 干净的题有 90 道。每题两次时，从头开始做能分辨约 7 个百分点（因为做出来的本来就少），从一半开始能分辨 11 个。L5 有 24 道：一道都没做出来，真实成功率仍可能高达 12%。

### 哪些事会让比较失效

- **ChemLab 版本不同。** 题目和回复每个版本都会修，见[更新记录](../../CHANGELOG.md)。请写明版本：`--out` 文件的每一行里都有，在实验室里也可以用 `chemlab --version` 查看。
- **条件不同**：轮数、每次回答的 token 数、是否思考、温度。`play` 用的温度是 0.7；设成 0，第二次几乎就是第一次的重复，没有新信息。
- **模型见过测试题。** 题目和解法都是公开的。仪器全新的测试集最可靠；`python -m chemlab.rl.overlap 题号` 会告诉你某道练习题是否与测试题相同。
- **把故障当成做错。** 模型服务出过故障的题，重跑之后再比较。
- **跑了几次，只报最好的一次。** 先定好题目和次数，再看第一个结果。
- **拿我们的数字和你的数字直接对比。** 我们的表是在 2.0.0 版本上测的，关掉思考，每题四次。想和表里的模型比，请在你自己的条件下把它也跑一遍。

## 接下来

- 模型能用哪些命令：[命令手册](03_command_book_zh.md)
- 让它变得更好：[训练语言智能体](05_train_a_language_agent_zh.md)
- 出你自己的题：[写一道题](06_write_a_task_zh.md)
- 跑不起来：[出了问题怎么办](10_when_something_goes_wrong_zh.md)
