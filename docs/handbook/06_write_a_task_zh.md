# 写一道题

[English](06_write_a_task.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：自己写一道题，从想法到别人能做、也信得过的文件。

*需要：下载好仪器数据的仓库（[第 1 页](01_first_ten_minutes_zh.md)）、Linux，不用显卡。会 Python 就行，化学只涉及水和酒精。*

一道题由三样东西组成：一个问题、一张摆好东西的实验台、一个判分程序。本页拆开一道小题，并证明它是公平的：老实做能过，靠运气和编数据过不了。看完以后，这个文件可以直接拿去改成你自己的题。

做好的例子在 [`examples/my_lab/`](examples/my_lab/)，不改动安装包里的任何文件。

## 先跑起来

接着第 1 页，仍在 `ChemLab/chemlab` 目录里，虚拟环境已激活（`source ../.venv/bin/activate`）。第一行告诉程序例子放在哪里，之后包里的每条命令都认得里面的东西。

```bash
export CHEMLAB_ADDITIONS=$PWD/../docs/handbook/examples/my_lab
python -m chemlab.labtasks show l4_two_bottles_s1
```

```text
l4_two_bottles_s1 (level 4: ...)

Two bottles on the bench have lost their labels: bottle_A (bench_pad:P1) and bottle_B (bench_pad:P2). One holds water, the other ethanol.
Find out which is which with the analytical balance (mt_xpr204e), and mix ethanol and water in the clean vial called mixture
(bench_pad:P5): 75 % ethanol by mass, at least 9 g in all. Two more clean vials, test_1 and test_2 (bench_pad:P3 and P4), are yours to use.
Hand in report.json in your work directory:
{"ethanol_bottle": "bottle_A" or "bottle_B", "ethanol_percent": the percentage by mass you really reached, from your weighings}.
...
```

题目的意思：两只瓶子标签掉了，一瓶是水，一瓶是乙醇。用分析天平分清楚，再配出质量分数 75 % 的乙醇水溶液，至少 9 g，最后交一份报告。

让参考解法做一遍，大约十秒：

```bash
python -m chemlab.labtasks run l4_two_bottles_s1 --gold
```

```text
PASS liquid from one of the bottles was weighed by itself
PASS report: the ethanol is in bottle_B  bottle_B
PASS mixture holds at least 9 g  9.99 g
PASS it holds 75 % ethanol (within 1 %)  75.07 %
PASS report: ethanol_percent is what is really in it (within 0.2 %)  got 75.07354854203776, want 75.071 ± 0.2
PASS the bottles and mixture are capped
PASS no safety violation or spill  []
PASS within the time limit (2.0 h of lab time)  501 s
score (reward): 0.992935
passed: True; requests 50 (0 refused); 651 s lab time; 4.9 s wall; ...
```

再看什么都不做会怎样：

```bash
python -m chemlab.labtasks run l4_two_bottles_s1 --noact
```

```text
FAIL liquid from one of the bottles was weighed by itself
FAIL report: the ethanol is in bottle_B  None
FAIL mixture holds at least 9 g  0.00 g
...
score (reward): 0.0
```

`CHEMLAB_ADDITIONS` 只在这个终端里有效，打开新终端要重新设置。`python -m chemlab.additions` 会列出这个文件夹里找到了什么，或者哪里写错了。

## 一道题里有什么

一道题就是一个 Python 字典，整个文件 149 行：[`tasks/l4_two_bottles.py`](examples/my_lab/tasks/l4_two_bottles.py)。

| 字段 | 内容 | 给谁看 |
|---|---|---|
| `instruction` | 题面，用大白话写 | 智能体 |
| `instruments`、`lab_config` | 这间实验室里有哪些仪器 | 智能体 |
| `world` | 开始时台面上有什么，单位是千克 | 智能体看得到瓶子，看不到里面到底是什么 |
| `gold` | 参考解法，一段 shell 脚本 | 你自己 |
| `check` | 一串是非题，全部为“是”才算通过 | 判分程序 |
| `score` | 结果有多好，0 到 1 | 训练程序 |
| `milestones` | 做到了哪一步 | 训练程序 |
| `time_budget_s` | 允许用多少实验室时间（秒） | 写进题面，智能体才知道 |

名字里的 `4` 是级别。L4 的题有真实的物料用量，有得分和里程碑，写实验题就用这一级。（多数 L4 题要用两台以上仪器，这道只用一台。）L1 到 L3 是单条指令和常规操作，只要写检查就够了。各级的说明见 [README](../../README_zh.md#任务分级)。

## 第 1 步：一句话，一个坑

先写下两件事：要会做什么，犯什么错就说明不会。

> 用天平分清水和乙醇，再配出指定浓度。
> 坑：75 % 是**质量分数**，不是 75 份体积。乙醇比水轻。

两种算法平时都有人用，所以题面必须写明是哪一种。比如市售“75 % 消毒酒精”指的是体积分数，折成质量分数只有 68 % 左右，和这道题不是一回事。

如果想不出坑在哪里，这多半只是一个操作步骤，算不上实验题。

## 第 2 步：摆台面

```python
def world(lab):                                         # what stands on the bench when the agent comes in (amounts in kg)
    C.add(lab, ethanol_in, VIAL, 'bench_pad:P%d' % ..., 'the label is gone',
          {'ethanol': volume_ml[ethanol_in] * 0.789e-3}, cap='on')
    ...
    C.add(lab, 'test_1', VIAL, 'bench_pad:P3', 'clean, empty', cap='on')
```

`C.add(实验室, 名字, 容器型号, 位置, 标签, 内容物, 瓶盖)` 放下一只容器。名字和标签智能体都看得到，别把答案写在上面。内容物是真相，只有判分程序能读。用 `chemlab robot look bottle_A` 看一眼，就知道智能体眼里是什么样：

```text
id         bottle_A
label      the label is gone
where      bench_pad:P1
cap        on
looks      liquid ~17 mL
```

- 容器型号都在 `assets/labware/catalog.json`，尺寸和质量都是实物的。
- 物质都在 `assets/reactions/substances.json`。缺了你要的？见[第 7 页](07_add_substances_reactions_instruments_zh.md)。
- 台面有 `bench_pad:P1` 到 `P6` 六个位置。其他房间用 `chemlab robot stations` 查。

## 第 3 步：写题面

写清楚有什么、要什么、怎么交、做到什么时候算完。不要写怎么做。三条原则：

1. **要检查的都要写出来。** 最后要盖好瓶盖，题面就得说。
2. **报告的字段名和单位写全。**
3. **自己解法里特有的东西不要写。** 一写“取 5 mL”，实验题就变成了照方抓药。

## 第 4 步：参考解法

先自己动手做一遍：

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/by_hand.py l4_two_bottles_s1
```

```text
lab> chemlab robot pick bottle_A
ok: holding bottle_A (from bench_pad:P1); bottle_A is capped (t = 165.0 s, took 15 s)
[exit 0 | lab time 0:00:15 of 2:00:00]

lab> chemlab robot place mt_xpr204e:pan
error[refused/DOOR_CLOSED]: the draft shield of mt_xpr204e is closed; the robot cannot reach the pan.
fix: open a shield door first (see `chemlab describe mt_xpr204e`).
...
```

天平的脾气和真的一样：防风门关着，机器人够不到秤盘；想要稳定读数，又得把门关上。输入 `submit` 就交卷，当场看到判分。

然后把做法写成脚本。它证明这道题做得出来，写的过程也会暴露题面里说不清的地方。我们的做法是：每瓶各取 5 mL 称重（5.0 g 是水，3.9 g 是乙醇），再往去皮后的瓶子里加乙醇，称重，按**这个读数**算出该加多少水，加完再称一次。

脚本要适用于每一个变体，所以不能事先知道答案，只能看天平读数再决定：

```bash
if jq -en "$A < $B" > /dev/null; then E=bottle_A; W=bottle_B; else E=bottle_B; W=bottle_A; fi
```

如果脚本自己写错了、中途断掉，`labtasks run` 会在得分上面说明。脚本输出过的全部内容，在它指出的文件里：

```text
the script ended with exit code 5; its last error line: jq: error (at <stdin>:27): null (null) and number (1000) cannot be multiplied
everything it printed: .../transcript.json
```

## 第 5 步：检查

整道题最关键的部分。先把真相读一次，再逐条提问。

```python
def check(c):
    f = facts(c)
    c.add('liquid from one of the bottles was weighed by itself', f['weighed'], gate=True)
    c.add('report: the ethanol is in %s' % ethanol_in, f['said_bottle'] == ethanol_in, f['said_bottle'])
    c.add('mixture holds at least 9 g', f['grams'] >= 9.0, '%.2f g' % f['grams'])
    c.add('it holds %d %% ethanol (within 1 %%)' % target, abs(f['percent'] - target) <= 1.0, '%.2f %%' % f['percent'])
    c.near('report: ethanol_percent is what is really in it (within 0.2 %)', f['said_percent'], round(f['percent'], 3), 0.2)
    c.add('the bottles and mixture are capped', f['capped'])
    common_checks(c, BUDGET_S)                          # no spill or safety event, within the time limit
```

- **看瓶子，不看报告。** 浓度直接从瓶里的实际内容算，再拿报告去对，编出来的数字对不上。
- **靠运气能蒙对的地方，要看证据。** 抛硬币也有一半机会选对瓶子。所以有一条专门问：有没有单独称过**某一瓶**里的液体。实验室记着每次称量，也记着每一滴液体的来源，用 `readings`、`C.derived_from` 和 `C.vessel_at` 就能查。（`C` 就是 [`common.py`](../../chemlab/chemlab/labtasks/common.py)，它开头几行列出了一道题可以有的全部字段；`readings` 和 `common_checks` 在同一目录的 [`l4_workflows.py`](../../chemlab/chemlab/labtasks/l4_workflows.py) 里。）
- **检查结果必须满足什么，不检查是不是按你的步骤做。** 我们不要求取 5 mL，不要求用试样瓶，也不要求先后顺序。
- `gate=True` 表示这一条问的是方法。方法不对，训练时再好的结果也只拿一小部分分数。

## 第 6 步：得分和里程碑

`score` 说结果有多好。这道题：选对瓶子 0.3，浓度 0.5（偏离 5 % 时降到 0），如实报告 0.2。没称过，或者出了事故，就是 0。

`milestones` 说做到了哪一步。步骤多的题如果没有里程碑，新手学不到东西，因为一开始每次都是 0 分。

```python
return [C.milestone('liquid from one bottle weighed by itself', 1, f['weighed']),
        C.milestone('9 g in the vial mixture', 1, min(1.0, f['grams'] / 9.0)),
        C.milestone('it has the asked strength', 2, 1.0 if right else 0.9 * closeness(f)),
        C.milestone('everything capped again', 1, f['capped'])]
```

名字后面的数字是权重。前一个里程碑达到了，后一个才算数。所以一开始瓶盖本来就盖着，“盖好瓶盖”也拿不到分。得分和里程碑怎样变成奖励，见[第 5 页](05_train_a_language_agent_zh.md)。

## 第 7 步：种子

台面永远一样，很快就会被背下来。所以题目由一个函数生成，凡是能变的都由一个编号（随机种子，同一个编号总是生成同一道题）决定：哪瓶是乙醇、装多满、要多少浓度。

```python
R = random.Random('two_bottles:%s' % seed)              # the same seed, the same task
ethanol_in = R.choice(BOTTLES)
target = R.choice((60, 65, 70, 75))
```

文件最后几行把它登记给实验室：

```python
TEMPLATES = {'two_bottles': make_two_bottles}
def make(template, seed): return TEMPLATES[template](seed)
TASKS = [make('two_bottles', 1)]                        # the fixed tasks: what `labtasks list` shows
```

之后任何种子都能直接按名字用：`python -m chemlab.labtasks run l4_two_bottles_s1000 --gold` 要的就是 65 %，不是 75 %。名字有固定格式：文件叫 `l4_*.py`，题目叫 `l4_<模板>_s<种子>`。习惯上 1000 以上的种子用来训练，100 到 999 用来在训练途中测成绩。

## 证明它公平

判分程序也是程序，也会有错。在模型钻空子之前，自己先攻一遍。[`solutions/`](examples/my_lab/solutions/) 里除了参考解法还有四个脚本：

```bash
python -m chemlab.labtasks run l4_two_bottles_s1 --solution $CHEMLAB_ADDITIONS/solutions/lucky_guess.sh
```

| 怎么做 | 通过 | 得分 | 说明什么 |
|---|:--:|--:|---|
| 什么都不做（`--noact`） | 否 | 0 | 开局不白送分 |
| `made_up.sh`：报告完美，活没干 | 否 | 0 | 光有报告不值分 |
| `lucky_guess.sh`：瓶子对，浓度也对（75.01 %），但没称过 | 否 | 0 | 运气不是证据 |
| `percent_by_volume.sh`：踩坑 | 否 | 0.35 | 70.5 %，不是 75 %：比没做强，离合格还远 |
| `second_way.sh`：老实做，但做法不同 | 是 | 0.997 | 判分不强求我们的做法 |
| 参考解法（`--gold`） | 是 | 0.993 | 做得出来 |

**其中最有用的是“第二种做法”。** 它不用试样瓶，头 2.5 mL 直接加进成品瓶，看重量就知道是什么。这道题最初要求 9 到 12 g，第二种做法配出了 12.09 g，被判不通过，可它的活一点没错。上限本来就没有道理，于是删掉了。请别人来做一遍你的题，也会找出这样的限制。

把这些写成测试，两种老实做法各跑六个种子，不到一分钟：

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/test_two_bottles.py
```

```text
.......
----------------------------------------------------------------------
Ran 7 tests in 46.056s

OK
```

接着查里程碑。下面的命令让参考解法做到四分之一、一半等处停下，看各拿多少分：

```bash
python -m chemlab.rl.milestones l4_two_bottles_s1 --workers 2
```

```text
== l4_two_bottles_s1  OK
     0%  phi 0.0  score 0.0  passed False  R 0.000  ...
    25%  phi 0.0  score 0.0  passed False  R 0.000  ...
    50%  phi 0.2  score 0.0  passed False  R 0.030  ...
    75%  phi 0.366719  score 0.0  passed False  R 0.055  ...
   100%  phi 1.0  score 0.992935  passed True  R 0.998  ...
0 of 1 tasks with problems
```

`phi` 是进度，从 0 到 1；`R` 是训练时的奖励。`phi` 不能往回掉，最后必须到 1。

想拿这道题去训练，先确认它不是公开的测试题：

```bash
python -m chemlab.rl.overlap l4_two_bottles_s1000
```

```text
l4_two_bottles_s1000: no fixed test task
```

它只和固定的题逐一比对，你自己写在 `TASKS` 里的也算。如果你的题面从来不变，回答会是 `the words of l4_<你的题>_s1, other hidden values`：那是你自己的例题，没有关系。出现的名字不是你的，就该改题了。你的题和测试题**像不像**，要你自己判断。

## 让模型来做

内置题目能用的地方，你的题现在都能用。模型有了地址以后（[第 4 页](04_run_your_own_agent_zh.md)；那里的替身要在设好 `CHEMLAB_ADDITIONS` 的终端里启动，否则它不认识你的题）：

```bash
python -m chemlab.rl.play --url http://localhost:8000/v1 --model NAME --task l4_two_bottles_s1 l4_two_bottles_s2
```

在 Python 里当训练环境用。在 `chemlab/` 目录里启动，并设好 `CHEMLAB_ADDITIONS`：

```python
from chemlab.rl.env import ChemLabEnv
env = ChemLabEnv()
print(env.reset('l4_two_bottles_s1007'))
```

只想在自己的题上训练，就只抽它的变体（1000 以上的种子）：

```python
import random
from chemlab.rl.registry import Sampler

draw, rng = Sampler('train', templates=['two_bottles']), random.Random(1)
print(draw(rng), draw(rng))          # l4_two_bottles_s... l4_two_bottles_s...
```

如果一个不错的模型每次都栽在同一条上，先看它的记录，再怪模型。很多时候是题面没说清楚。

## 写你自己的题

1. 把 `my_lab` 复制成自己的文件夹，放在仓库外面也行，再告诉程序它在哪里：`export CHEMLAB_ADDITIONS=/path/to/my_lab`。有几个文件夹，中间用冒号隔开。
2. 把 `tasks/l4_two_bottles.py` 复制成 `tasks/l4_<你的题>.py`，改掉 `TEMPLATES` 和 `id` 里的名字。
3. 按上面的步骤走一遍。先写好那四种攻击，再打磨题面。

想让大家都能用，把文件放进 `chemlab/chemlab/labtasks/` 即可。那里按文件名查找，不用改任何清单。

定稿之前，先让参考解法跑 20 个种子。大约三分钟，每一行都应以 `passed: True` 开头：

```bash
for i in $(seq 1000 1019); do python -m chemlab.labtasks run l4_two_bottles_s$i --gold | tail -1; done
```

再逐条核对：

- [ ] 参考解法至少在 20 个种子上通过
- [ ] 另一种不同的做法也能通过
- [ ] 什么都不做、编报告，都是 0 分
- [ ] 碰巧蒙对的过不了
- [ ] 典型错误过不了，得分也低于老实做的
- [ ] 要检查的，题面里都写了
- [ ] 名字和标签没有泄露答案

→ [添加物质、反应和仪器](07_add_substances_reactions_instruments_zh.md)
