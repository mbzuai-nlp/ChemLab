# 训练语言智能体

[English](05_train_a_language_agent.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：弄清实验室为什么给模型奖励，启动一次训练，并且能从记录里看出模型是真的在进步，还是哪里坏了。

训练需要显卡：小规模试跑要一张 140 GB 的，正式训练要四张或八张。第 1 到 3 节不需要显卡，用[最初十分钟](01_first_ten_minutes_zh.md)装好的实验室就能看到奖励是怎么给的。还没跑过一组题的话，请先看[接入你自己的智能体](04_run_your_own_agent_zh.md)。

## 1. 一轮一轮地看奖励

训练时，实验室跑在一个单独的服务里，叫*环境服务*。训练程序向它要一个实验室，把模型的命令发过去，拿回实验室的回复和这条命令值多少分。你也可以自己去问它。在 `chemlab/training` 目录里，用装实验室的那个 Python：

```bash
mkdir -p ../build
python env_server.py --port 18911 --n 2 --log ../build/episodes.jsonl --turn-rewards --graded \
    --max-turns 1:101,2:151,3:151,4:301 --repeat-cost 0.005 &
```

很快它会说 `env server ready on 127.0.0.1:18911 with 2 envs`，然后一直在后台运行。看完这一页后用 `kill %1` 停掉它（如果你还在后台开了别的程序，`jobs` 会列出编号）。把下面的程序存成同一目录下的 `watch_reward.py`。它按参考解法做一道题，把每个得了分的轮次打印出来：

```python
"""Watch the reward of every turn: a reference solution is played against the environment server.   python watch_reward.py TASK [STOP_AFTER]"""
import json
import sys
import urllib.request

from chemlab.rl.experts import split_gold
from chemlab.rl.tasks import resolve


def post(route, what):
    with urllib.request.urlopen('http://127.0.0.1:18911' + route, json.dumps(what).encode()) as reply:
        return json.load(reply)


task = sys.argv[1]
commands = split_gold(resolve(task)['gold'])
stop = int(sys.argv[2]) if len(sys.argv) > 2 else len(commands)
episode = post('/reset', {'task_id': task, 'tag': 'train'})['ep']
print('turn  progress  reward  command')
for n, command in enumerate(commands[:stop], 1):
    now = post('/step', {'ep': episode, 'action': {'name': 'bash', 'arguments': {'command': command}}})
    line = next((x for x in command.split('\n') if not x.startswith('#')), '')
    if abs(now['turn_reward']) >= 0.0005 or n in (1, stop):
        print('%4d  %8.3f  %+.3f  %s' % (n, now['progress_score'], now['turn_reward'], line[:90]))
    if now['done']:
        break
end = post('/finish', {'ep': episode})
print('handed in: ' + '  '.join('%s %s' % (k, end[k]) for k in ('passed', 'q', 'outcome', 'process', 'penalties', 'rb_return')))
```

```bash
PYTHONPATH=.. python watch_reward.py l4_acid_base_extraction_s943676895
```

这道题要从混合物里取出苯甲酸：用碱溶解，在分液漏斗里分层，加酸让它重新析出，再放到冰上冷却。

```text
turn  progress  reward  command
   1     0.000  +0.000  r() { echo "+ chemlab $*"; chemlab "$@"; }
  17     0.111  +0.022  r robot pour --to $F --all
  20     0.361  +0.050  for K in $(seq 1 3); do
  22     0.416  +0.011  r robot pour --to bottle_100ml_1 --all
  24     0.472  +0.011  r robot recap bottle_100ml_1
  28     0.869  +0.079  r robot pour --to $E --volume 9.4mL
  36     1.000  +0.026  r wait 20min
  37     1.000  +0.000  r robot look $E
handed in: passed True  q 1.0  outcome 1.0  process 0.2  penalties 0.0  rb_return 1.2
```

混合物进了漏斗，给一点；洗了三次，再给一点；加酸让产物析出，给得最多。拿玻璃器皿本身不得分，它只是让下一次得分成为可能。

现在换一种做法，第 28 轮之后就交卷，不做冷却：

```bash
PYTHONPATH=.. python watch_reward.py l4_acid_base_extraction_s943676895 28
```
```text
handed in: passed False  q 0.955919  outcome 0.4779595  process 0.173859  penalties 0.0  rb_return 0.6518189
```

`rb_return` 是总和，也就是这一次尝试得到的全部奖励：0.65，而不是 1.2。（每次运行最后几位会略有不同，因为没有哪两次倒出的量完全一样。）整套奖励的思路就在这里：做到一半也值一些分，所以总也做不完的模型仍然有东西可学；而真正做完，值得多得多。

## 2. 什么会得分

对一个完整实验（L4），奖励由这几部分组成：

| 部分 | 回复里的名字 | 大小 |
|---|---|---|
| 结果有多好，0 到 1，按实验室的真实状态算 | `q` | 给它的一半 |
| 所有检查都通过 | `passed` | 0.5；如果是被外部截断的，0.4 |
| 沿着题目的里程碑前进 | `process` | 总共 0.2，在取得进展的那一轮给 |
| 被拒绝的命令、无谓的重复、小事故 | `penalties` | 每次 −0.01、−0.005、−0.05，有上限 |
| 严重事故，比如加热密闭容器 | | 当场结束，记 −0.2，已给的进展分收回 |

L1 到 L3 更简单：通过占一半，判分程序给的部分得分占一半。准确的规则：这套训练的见 [chemlab/training/README.md](../../chemlab/training/README.md#how-it-trains)，实验室自带的普通奖励见 [chemlab/rl/README.md](../../chemlab/chemlab/rl/README.md#the-reward)。

模型怎么评价自己的工作，一概不看。只有题目要求交报告时报告才算数，而且要和真实值对照。

## 3. 模型怎么从中学习

```mermaid
flowchart LR
    T[一道题] --> G[16 个实验室，同一道题]
    M[模型] -- 命令 --> G
    G -- 回复 --> M
    G --> R[16 个奖励]
    R --> C[比其他几次好还是差？]
    C -- 更新 --> M
```

这个方法叫 GRPO。模型把同一道题做 16 遍（称为一*组*）。比其他几遍做得好的，以后更可能出现；做得差的，更少出现。没有人告诉模型标准答案。

由此得出实践中最要紧的一条：**一组之内要有好有坏，才学得到东西。** 16 遍全对，或者全都错在同一个地方，就没有可比的，这一组会被丢掉。所以对*当下*的模型来说，题目不能太容易，也不能太难。训练程序会自己调节，这就是它的*课程*：

- **每一步**做 16 组：8 组完整实验（L4），8 组较短的题（L1 到 L3）。L5、L6 和所有测试题，服务端一律拒绝。
- **从半路开始。** 完整实验大约要 190 轮，没训练过的模型几乎走不到头。所以每三组 L4 里有两组，前一段由参考解法代做，模型从二分之一或四分之三处接手。从那里能做成一半以后，就开放更早的起点：四分之一处，最后是从头开始。第三组始终从头做。
- **学会的题退出。** L1 到 L3 的题，连续两组都有九成通过，就不再出。
- **半会不会的题多出**：上一组通过率在 10% 到 90% 之间的，出现机会是三倍；连续三组全部失败的，降到四分之一。
- **进展分会停发**：某道题上一组有 30% 以上通过，这道题就不再给进展分，只看结果。

每个决定都会记下来，一组一行，写在 `curriculum.jsonl` 里。下面两行来自一次试跑：做题的是替身，不是模型，每组 4 次而不是 16 次：

```json
{"t": 1798713441.6, "task": "l4_uv_organic_sulfur_s976843008", "start": 0.5, "level": 4, "requested": "l4_distill_kdl_purify_s249298217", "n": 4, "counted": 4, "passes": 3, "rate": 0.75, "unlocked": 0.25}
{"t": 1798713508.0, "task": "l2g_ps02_turbiscan_tsi_s123591367", "start": 0.0, "level": 2, "requested": "l2g_th08_freezer_s75649841", "n": 4, "counted": 4, "passes": 4, "rate": 1.0}
```

第一行：一个从一半开始的实验（`start` 0.5），四次里通过了三次，于是开放四分之一处的起点（`unlocked`）。`requested` 只是这一步里的一个空位，填哪道题（`task`）由服务自己决定。

## 4. 机器和时间

数字来自[我们自己的训练](../results_zh.md)：Qwen3.5-9B，370 步，NVIDIA H200 显卡。

| 阶段 | 显卡 | 每步做题次数 | 时间 |
|---|--:|--:|--:|
| 第 1 到 100 步，先 L1 到 L3，后来加上 L4 | 4 | 128 | 14 小时 |
| 第 101 到 170 步 | 4 | 256 | 29 小时 |
| 第 171 到 370 步 | 8 | 256 | 39 小时 |

测试和重启的时间没有算在内。

`train.sh` 跑的是最后那种步子，共 200 步。照这份记录推算，八张卡约 12 分钟一步，总共一天半；四张卡约 25 分钟一步，总共三天半。

| 还需要 | 多少 |
|---|---|
| 处理器 | 每个忙着的实验室大约一个核；我们在 192 个核上同时开 448 个实验室 |
| 硬盘 | 训练用的 Python 环境 15 GB，每个检查点约 110 GB：请设置 `KEEP_CKPTS` |
| 安装时间 | 我们的机器上 16 分钟，其中 14 分钟在编译一个包；机器忙时可能要 40 分钟 |

训练带来了什么：504 道 L2 和 L3 测试题，做出来的比例从 62.1% 升到 91.5%；L4 实验从一半开始，从 31.3% 升到 53.7%；从头开始，从 5.5% 升到 11.6%。全部数字和区间见[测试结果](../results_zh.md)。

## 5. 启动训练

都在 `chemlab/training` 目录里做。实验室要先装好；训练程序 [veRL](https://github.com/volcengine/verl) 用另一个独立的 Python 环境。每条命令需要什么：

| 命令 | 实验室 | veRL 的 Python 和 `settings.sh` | 模型目录 | 显卡 |
|---|:-:|:-:|:-:|:-:|
| `tests/run_all.sh` | 18 项测试里的 10 项 | 其余 8 项 | | |
| `./prepare.sh small` | 要 | 要 | | |
| 空跑，`--cfg job` | 要 | 要 | 要 | |
| `small.sh`、`train.sh`、`evaluate.sh` | 要 | 要 | 要 | 要 |

也就是说，不装那 11 GB，这一节基本做不了；第 1 节和第 8 节不受影响。

**安装，填设置。** 需要 git、CUDA 工具包（NVIDIA 显卡的编译工具，默认在 `/usr/local/cuda`，不在那里就用 `CUDA_HOME` 指出来），还有 [uv](https://docs.astral.sh/uv)，一个安装 Python 包的程序。第一行把 uv 装进实验室的环境：

```bash
../../.venv/bin/python -m pip install uv
./install.sh /path/to/verl               # 给 veRL 一个新目录；要下载 11 GB
cp settings.example.sh settings.sh       # 然后填好它
```

`settings.sh` 里有五项要紧：`VERL_PY`（安装的最后一行会告诉你）、`LAB_PY`（装实验室的 Python）、`MODEL`（Hugging Face 格式的模型目录）、`WORK`（放大文件的目录）、`GPUS`（小试写 `0`，正式训练写 `0,1,2,3`）。

**先不用显卡，检查一遍。** 下面三条能在占用显卡之前查出大部分错误。*空跑*（dry run）是把启动过程完整走一遍，到真正开始训练之前停下：

```bash
tests/run_all.sh                                       # 我们这里两到三分钟
./prepare.sh small                                     # 抽 64 道练习题、32 道评测题，几秒钟
GPUS=0 ENV_N=2 ./small.sh look --cfg job               # 空跑
```

测试会打印 18 行 `ok`，最后一行是 `all 18 passed`。没装 veRL 时最后一行不一样，例如 `4 passed, 14 left out (LAB_PY, VERL_PY not set)`，意思是大部分没有测到。在这里的任何一个启动脚本最后加上 `--cfg job`，它就会检查设置、模型目录、补丁和题目文件，启动环境服务，让训练程序读入全部选项并写进日志，然后停下。退出码是 0、表格是空的，说明启动没有问题。你改过的值，到日志里核对一下。

**小规模试跑**，一张卡，用 Qwen3.5-4B：

```bash
./small.sh look                          # 用 32 道题评测模型，不训练
./small.sh train                         # 评测，训练 4 步，再评测
```

它只说明各处都接通了。四步学不出能测到的东西。

**正式训练：**

```bash
./prepare.sh                             # 抽题，并重放约 390 份参考解法，要一小时以上
ENV_N=2 ./train.sh --cfg job             # 空跑
./train.sh                               # 200 步
```

想先用小一点的规模试 `prepare.sh`：`FAMILIES=4 PER_FAMILY=3 JOBS=2 ./prepare.sh` 只重放 16 份解法，我们这里用了九分半钟。

| 写在 `./train.sh` 前面 | 作用 |
|---|---|
| `STEPS=100` | 训练多少步；从检查点（checkpoint，训练中途存下的状态）接着训时，从最早的第一步算起 |
| `SAVE_EVERY=20` | 每 20 步存一个检查点（不写是 10） |
| `KEEP_CKPTS=3` | 只留这次训练最新的三个检查点，训练过程中删掉更早的。不写就全部保留 |
| `RESUME_FROM=.../global_step_100` | 从这个检查点接着训，显卡数量必须和保存时一样 |
| `CURRICULUM=.../curriculum.json` | 和 `RESUME_FROM` 一起用：沿用之前对各道题的掌握情况。不写，课程从头来 |
| `HALF_SHARE=0.5` | 把一部分“从后半段开始”换成“从头做前半段”。我们最后 80 步用了它 |

其他任何训练选项都写在命令后面，例如 `./train.sh actor_rollout_ref.actor.optim.lr=1.5e-6`。全部选项和理由在 `configs/train.yaml` 里。

**评测一个检查点**，之后可以像普通模型一样使用：

```bash
./evaluate.sh $WORK/ckpt/<name>/global_step_200
```

它会合并出一个普通的模型目录 `global_step_200/merged`，然后做 26 个换了数值的实验，从头开始和从一半开始都做，再加 26 道短题。表格写在 `report.md` 里。下面是这种表的前几列。做题的不是模型，是一个替身（照参考解法做，每条命令有 2% 的概率漏掉），只有四个实验：

| step | start | tasks / eps | pass@1 [95 % CI] | pass@k [95 % CI] |
|---|---|---|---|---|
| all | scratch | 4 / 16 | 0.500 [0.312, 0.688] | 1.000 [1.000, 1.000] (k=4) |
| all | 0.5 | 4 / 16 | 0.875 [0.625, 1.000] | 1.000 [1.000, 1.000] (k=4) |
| all | L1-L3 forgetting | 26 / 26 | 0.923 [0.808, 1.000] | 0.923 [0.808, 1.000] (k=1) |

`scratch` 是从头开始，`0.5` 是从一半开始，最后一行看短题有没有被忘掉。`pass@1` 是所有尝试里通过的比例，`pass@k` 是至少通过一次的题目比例。注意方括号里的区间：只有四个实验，宽得得不出任何结论。要对外给数字，请用 SGLang 启动合并后的模型，去做测试集：[接入你自己的智能体](04_run_your_own_agent_zh.md#5-跑一组题)。`evaluate.sh` 里的实验，种类大多是模型练过的；干净的测试集不是。

## 6. 看懂曲线

每次训练有一个目录 `$WORK/results/<name>/`：

| 文件 | 内容 |
|---|---|
| `episodes.jsonl` | 每次尝试一行：题目、起点、奖励和它的各部分、没通过的检查、事故、轮数、为什么结束 |
| `metrics.jsonl` | 训练程序自己的数字，每步一行 |
| `curriculum.jsonl`、`curriculum.json` | 每一组的结果；目前学到了哪里 |

训练过程中，下面的命令每步打印一行：

```bash
$VERL_PY train_report.py $WORK/results/<name> $WORK/logs/<name>.log
```

| 列 | 说明什么 |
|---|---|
| `step s (gen / update)` | 一步多少秒，其中做题多少、更新多少。`gen` 变长，说明在等慢的实验：处理器核不够，或者每次尝试变长了 |
| `L4 groups` | 应该是 8。少了，说明实验来不及做完 |
| `passed`、`q`、`outcome` | 这一步的各次尝试。高兴或着急之前，先看下一段 |
| `process` | 进展分；题目学会后会停发，所以它会往下走 |
| `penalties`、`repeats` | 下降说明模型写的命令更干净了，往往最先好转 |
| `forced`、`loop`、`stall` | 被截断的尝试：轮数太多或太长；同一条命令连发五次；200 轮没有进展 |
| `infra` | 因机器故障中断的尝试，不参与训练，应该接近 0 |

**训练题的通过率不是成绩。** 题目一直在变：学会的退出，起点往前移。模型在进步，这条线也可能是平的，甚至往下走。我们自己的第一张图里，灰线停在第 60 步就是这个原因。要看的是始终不变、从没练过的那些题：

<p align="center"><img src="../media/figs/text_rl_l1_l3.png" width="820" alt="21 道 L1 到 L3 测试题的通过率，训练 100 步从 45% 升到 88%"></p>
<p align="center"><sub>蓝线：每个点都是同样的 21 道测试题，每题 2 到 4 次，带 95% 区间。灰线：训练题上的约 17,700 次尝试。</sub></p>

**蓝线也很粗。** 只有 21 道题，一个点可以差出 13 到 19 个百分点。同一个最终模型，隔一周测两次，从头开始的实验分别是 21% 和 31%。所以不要因为某个点偏低就停掉或改动训练。拿最初的模型和最后的模型，在很多题上比：[要多少题](04_run_your_own_agent_zh.md#要多少题每题几次)。

**慢是正常的。** L1 到 L3 在 100 步之内就上来了，完整实验要几百步：

<p align="center"><img src="../media/figs/text_rl_l4.png" width="820" alt="21 个 L4 实验的通过率。从头开始：训练前 8%，训练后 21%。从一半开始：训练前 37%，训练后 67%"></p>

**数字解释不通的时候，去读具体的尝试。** 从 `episodes.jsonl` 里挑同一道题的十次失败，看 `failed_checks`。如果都败在同一项检查上，先自己开一个 [session](04_run_your_own_agent_zh.md#4-你已经有智能体了) 走到那一步看看，再怪模型：也许题目没有写清楚检查要的是什么。我们自己的测试集里，504 道题有 12 道是这种情况（2.0.1 已修）。

## 7. 常见问题

| 看到什么 | 原因 | 怎么办 |
|---|---|---|
| `The setting VERL_PY is empty` 之类 | `settings.sh` 有空项 | 填上，提示里写了是哪一项 |
| `RAY_TMPDIR=... is too long (51 letters, at most 37)` | Ray 负责把工作分到各张卡上，它在这个目录里放套接字文件，路径不能长 | 换个短目录，比如 `/tmp/chemlab_ray` |
| `Something already answers on port 18911` | 另有一个训练在跑，或者上次的服务没停 | 停掉它，或给这次换一个 `ENV_PORT` |
| `the training needs an even number of cards` | 两张卡合做一条长样本 | `GPUS=0,1` 或 `0,1,2,3`；只有一张卡就用 `small.sh` |
| 空跑时出现 `unrecognized arguments` | `--cfg job` 写在了其他选项前面 | 把它放到最后 |
| `veRL has not all the patches` | veRL 更新过，或者是手动装的 | `VERL_PY=... patches/apply.sh` |
| 检查点读不进来 | 保存时的显卡数量不同 | 让 `evaluate.sh` 合并它，再把 `global_step_N/merged` 填成 `MODEL` |
| `small.sh` 显存不够 | 它要用掉 140 GB 显卡的一半以上 | 用 [Good to know](../../chemlab/training/README.md#good-to-know) 里更省的设置 |
| 什么都没学会，`passed` 一直是 0 | 一组里全都败得一样，没法比较 | 先出容易的：多放 L1 到 L3，起点靠后，或换更强的模型。训练前用 `small.sh look` 可以看出模型会多少 |
| 全都通过，然后不再变化 | 同一个问题的另一头 | 出更难的题：给 `prepare.sh` 换 `FAMILIES`、`PER_FAMILY` 或 `SEED` |
| 训练里很好，测试没有提高 | 模型记住的是这些题，不是本事 | 增加题目的种类，而不是步数 |
| 硬盘满了 | 一个检查点 110 GB | `KEEP_CKPTS=3`，`SAVE_EVERY` 调大 |

## 8. 接你自己的训练程序

环境服务并不认识 veRL。它用 HTTP 收发 JSON，同一台机器上任何语言写的程序都能用：

```bash
curl -s localhost:18911/sample -d '{"split": "train", "levels": [2], "n": 1}'
curl -s localhost:18911/reset -d '{"task_id": "l2g_ps03_autosorb_bet_s43470773", "tag": "train"}'
curl -s localhost:18911/step -d '{"ep": "aa3ca987f17e", "action": {"name": "bash", "arguments": {"command": "chemlab list"}}}'
curl -s localhost:18911/step -d '{"ep": "aa3ca987f17e", "action": {"name": "submit", "arguments": {}}}'
curl -s localhost:18911/finish -d '{"ep": "aa3ca987f17e"}'
```

```text
{"task_ids": ["l2g_ps03_autosorb_bet_s43470773"]}
{"ep": "aa3ca987f17e", "obs": "TASK l2g_ps03_autosorb_bet_s43470773 (level 2)\n\n...", "info": {..., "level": 2, "budget_s": 1980.0, "max_turns": 151, ...}}
{"obs": "1 instruments, t = 0.0 s (simulated)\n...", "done": false, "reward": 0.0, "info": {"exit": 0, "invalid": false, ...}, "turn_reward": 0.0, "progress_score": 0.0}
{"obs": "submitted; the task is checked now.\n...", "done": true, "reward": 0.0, "info": {..., "done_reason": "submit", ...}, "turn_reward": 0.0, ...}
{"reward": 0.0, "done_reason": "submit", "passed": false, "infra": false, ..., "turn_reward": 0.0, "turn_refunds": [], "rb_return": 0.0}
```

`ep` 是这一次尝试的名字，每次 `reset` 都会给一个新的，请把你拿到的填进后面几行。要知道的几件事：

- **用哪个数来训练。** 像第 1 节那样带着 `--turn-rewards --graded` 启动时，用 `turn_reward`：每轮之后有一个，`/finish` 的回复里还有一个。它们加起来就是 `rb_return`，即整次尝试的奖励。不带这两个选项时，用 `reward`，只在最后给一次，最高 1。
- **一次尝试怎样结束。** 模型用动作 `submit` 交卷，这时 `done` 是 `true`。轮数或实验室时间用完，出了严重事故，或者连续五轮发同一条不起作用的命令，也会自动结束。
- **每次尝试之后都要发 `/finish`，** 交过卷也要发：它把这次尝试写进记录，并把实验室腾出来给下一次。如果还没交卷，它就从外面代为交卷（`forced_submit`）。

- 不写 `--max-turns` 时，一次尝试的轮数上限是 L1 10 轮、L2 120、L3 80、L4 850、L5 950。我们训练时用的是第 1 节里的数字，这个服务也是。
- 测试题会被拒绝：`task l5_aspirin is in split test_l5; only ('train', 'dev') are served`。

现在可以停掉服务了：`kill %1`。

用 Python 的话不需要服务，直接并排开很多实验室。把下面的程序存在 `chemlab/` 目录里（`training/` 的上一级），比如叫 `try_pool.py`，在那里用 `python try_pool.py` 运行：

```python
from chemlab.rl.pool import EnvPool

if __name__ == '__main__':
    tasks = ['l2g_th07_incubator_s1179', 'l3g_th04_recover_safety_limit_s1226']
    with EnvPool(2) as pool:                                 # two processes, one lab each
        first = pool.reset(tasks)                            # the two first messages
        for seen, reward, done, info in pool.step(['chemlab list', 'chemlab run ika_plate_rctdigital set-temp 145C']):
            print(done, reward, info['exit'], seen.split('\n')[0])
        for seen, reward, done, info in pool.step(['submit', 'submit']):
            print(done, reward, info['result']['passed'], info['reward_parts']['partial'])
```

```text
False 0.0 0 1 instruments, t = 1285.0 s (simulated)
False 0.0 3 error[refused/ABOVE_SAFETY_LIMIT]: the set point 145.0 °C is above the safety limit of ika_plate_rctdigital (60.0 °C).
True 0.0 False 0.0
True 0.0 False 0.0
```

一次尝试的奖励在最后一步给出。怎样让模型一轮轮作答、怎样压缩长对话、怎样把一次尝试切成几段去更新，可以参考 `chemlab_agent_loop.py`，它是为 veRL 写的。

**请不要拿测试题训练。** `Sampler('train')`、环境服务和 `prepare.sh` 都不会按名字抽到测试题。但某道练习题的内容仍可能恰好和一道测试题相同，`python -m chemlab.rl.overlap 题号` 会告诉你。

## 接下来

- 用自己出的题训练：[写一道题](06_write_a_task_zh.md)
- 训练机器人模型：[机器人](08_robots_zh.md)
- 全部选项和文件：[chemlab/training/README.md](../../chemlab/training/README.md)
