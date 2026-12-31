# 实验室里的机器人

[English](08_robots.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：跟着机器人的一个步骤，从 shell 命令一直看到判分程序的结论。然后让模型来做，训练一个模型，换上你自己的机器人。

在 ChemLab 里，一切都是 shell 里的命令，机器人只是其中一部分：`chemlab robot pick vial_2ml_1`。在前几页的文字版实验室里，只要规则允许，这一步就算完成了。到了*训练场*，同一条命令交给一台有两只手的机器人，房间里有真实的物理：手要够得着小瓶，要抓稳，要端过去，也可能掉在地上。

| 做什么 | 需要什么 | 实测时间 |
|---|---|---|
| [1. 跟着看一个步骤](#1-跟着看一个步骤不用显卡) | Python 3.12，2.3 GB 硬盘，不用显卡 | 第一张清单马上就有；下载 17 分钟；其余每条命令一分钟左右 |
| [2. 模型看到什么，回答什么](#2-模型看到什么回答什么) | 只需要读 | |
| [3. 让模型来做](#3-让模型来做) | Linux、一块 NVIDIA 显卡、Isaac Sim | 安装 26 分钟，打开一个房间 2 到 10 分钟，模型做一个步骤约 2 分钟 |
| [4. 训练](#4-训练) | 模型服务占 58 GB 显存，训练程序占 32 GB | 最小规模的第一轮：1 小时 |
| [5. 换上自己的机器人](#5-换上自己的机器人) | 同第 3 部分 | 第一步检查不用显卡 |

![机器人站在分析台前，一只手在试管架上方](../media/labs/robot_at_bench.webp)

*宇树 G1-D，装两只 Dex3-1 三指手。默认就是它，我们也只用它训练过。*

## 1. 跟着看一个步骤，不用显卡

做过[第 1 页](01_first_ten_minutes_zh.md)的话，代码已经有了，跳过第一行。

```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab
cd ChemLab/training_ground
python3.12 rua/docs/steps.py l6_lab1_gc_monitored_ester vial_2ml_1
```
```text
 110  pick        Pick up vial_2ml_1.
 112  place       Place vial_2ml_1 at analysis_pad.
...
 117  recap       Recap vial_2ml_1.
 118  pick        Pick up vial_2ml_1.
 120  place       Place vial_2ml_1 at agilent_gc8890b:vial.
...
19 steps
```

这是一项*实验*：合成一种酯，用气相色谱（GC，把少量样品分开，看里面有什么）跟踪反应。它的 shell 命令被拆成 354 个*步骤*：237 个要动手，117 个是走路。上面只列出和一个小瓶有关的那些。我们就跟着这个小瓶进 GC：**118** 拿起来，**119** 走到 GC 前，**120** 放进进样位。在 shell 里就是两条命令：

```bash
chemlab robot pick vial_2ml_1
chemlab robot place agilent_gc8890b:vial
```

一共有十项实验、五个房间，名字见[训练场的 README](../../training_ground/README.md)。那里把一项实验叫作 *job*，和第 2 页说的长测量 `job-1` 不是一回事。

### 先用一台假的机器人走一遍

先要有一个 Python 环境。第 1 页建的那个就可以：`source ../.venv/bin/activate`，然后直接去下载。没有的话，新建一个：

```bash
python3.12 -m venv ../.venv && source ../.venv/bin/activate && which python
```

显示的路径必须以 `ChemLab/.venv/bin/python` 结尾。不是这样，或者报错了，就先不要往下做，看[第 10 页](10_when_something_goes_wrong_zh.md#安装)。然后：

```bash
../.venv/bin/python -m pip install numpy pyyaml huggingface_hub
```

再把实验室下载到 `ChemLab` 旁边的文件夹：

```bash
cd ../..                                            # 回到放 ChemLab 的文件夹
hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir labs
mv labs/training_ground ChemLab/lab                 # 实验室改名叫 lab，放进 ChemLab
cd ChemLab/training_ground
python rua/where.py                                 # 最后一行应该是：lab/ is there
```

大约 7,000 个文件，2.3 GB。不登录 Hugging Face 的话，下载时会不时停下来，显示 `Rate limited. Waiting ...`，过一会儿自己继续；我们用了 17 分钟。

然后走一遍 118 到 120。实验室的账是真的，只有机器人是假的：它对什么都说“做完了”，判分程序也就当它做完了。

```bash
standin() {
  env HOST2_HAND_PARTS=2 HOST2_GC_SAMPLER=1 HOST2_PARTS_TOLD=1 HOST2_PARR_VENT=1 \
      HOST2_COVER_REPAIR=parr_4591,antonpaar_autosorb6100 HOST2_XRD_DOOR=2 HOST2_FTIR_LID=1 \
      HOST2_DR6000_LID=1 HOST2_DR6000_WIDE=2 HOST2_TURBISCAN_LID=1 \
      python -B -m rua.host2.labtask.standin_run --task l6_lab1_gc_monitored_ester "$@"
}
standin --on-fail assist --start-verb 118 --max-verbs 2 --out ../../try/vial
```
```text
...
{"end": "max_verbs", "task_finished": false, "score": 0.2, "failed_at": null}
```

`standin` 里那串设置，就是真的仿真器启动时用的。一项实验拆成哪些步骤由它们决定，少了它们，编号就对不上。（出现 `No module named 'torch'` 这类行不要紧。）每个步骤的结果写在 `labtask.json` 里：

```bash
python -c "
import json
for v in json.load(open('../../try/vial/labtask.json'))['verbs'][-4:]:
    print(v['k'], v['instruction'], '|', v['verdict']['code'], '| by', v['verdict']['by'])"
```
```text
117 Recap vial_2ml_1. | ASSISTED | by helper
118 Pick up vial_2ml_1. | OK | by host
119 Move the robot to agilent_gc8890b. | OK | by auto
120 Place vial_2ml_1 at agilent_gc8890b:vial. | OK | by host
```

记住三个词：

- **by helper**：*辅助程序*直接把东西放到该在的地方，不用手。前面 117 个步骤是它做的，所以我们能从实验中间开始。
- **by auto**：走路由程序完成，不问模型。
- **by host**：要求机器人做的步骤。`host` 是管着那个仿真房间的程序。

shell 里看到的内容在 `steps.jsonl` 里，每输入一条命令占一行；我们这两条机器人命令排在一条更长的命令末尾，那是一个循环，从头开始准备这个小瓶。下面打印最后一行的回复：

```bash
python -c "
import json
print(json.loads(open('../../try/vial/chemlab/steps.jsonl').read().splitlines()[-1])['reply'])"
```
```text
...
+ chemlab robot pick vial_2ml_1
ok: holding vial_2ml_1 (from analysis_pad:P3); vial_2ml_1 is capped (t = 2180.2 s, took 15 s)
+ chemlab robot place agilent_gc8890b:vial
ok: placed vial_2ml_1 at agilent_gc8890b:vial; the GC knows this vial as sample vial_2ml_1 (`chemlab call agilent_gc8890b sample.load --sample_id vial_2ml_1`); vial_2ml_1 is capped; walked 0.7 m first (pads_analysis -> agilent_gc8890b, 1 s) (t = 2196.5 s, took 16 s)
...
```

（后面是循环剩下的部分，都被拒绝了，因为假机器人做完我们要的两个步骤就停了。）

### 手没做成会怎样？

```bash
standin --on-fail assist --start-verb 118 --max-verbs 2 --fail place:vial_2ml_1 --out ../../try/vial_lost
```

用同样的办法看 `try/vial_lost/labtask.json`：

```text
118 Pick up vial_2ml_1. | OK | by host
119 Move the robot to agilent_gc8890b. | OK | by auto
120 Place vial_2ml_1 at agilent_gc8890b:vial. | PLACE_FAILED | by host
```

这次运行的最后一行里有 `"failed_at": {"step": 75, "k": 120, ...`。`k` 就是我们说的步骤编号 120；前面的 `step` 数的是另一样东西：在 shell 里输入的命令，也就是 `steps.jsonl` 的行号。

这个步骤就记作失败，不会改。随后辅助程序把小瓶放进 GC，实验接着做。这样丢一个瓶子不会连累后面 234 个步骤，每个步骤开始时实验室也都是正常的。所以整项实验的 `score` 说明不了手做得好不好，这两次都是 0.2。要看每个步骤自己的结论。

`standin --out ../../try/whole` 走完整项实验：两分钟，`"score": 1.0`。

## 2. 模型看到什么，回答什么

```mermaid
flowchart LR
  A["shell 命令<br/>chemlab robot place agilent_gc8890b:vial"] --> B["步骤<br/>119 走路，120 放下"]
  B --> C["模型读到<br/>两张图、事实、状态"]
  C --> D["模型回答<br/>几行 Python"]
  D --> E["机器人的控制<br/>move, hand, base ..."]
  E -- "发生了什么，新的画面" --> C
  E --> F["判分程序<br/>看场景，不听模型怎么说"]
```

模型回答一次叫*一轮*。一个步骤有 12 轮，很多种步骤更多：拿起 16 轮，移液 24 轮，刮粉 36 轮。

### 看到的：两张图和一页事实

![通风柜里的瓶子、加热板和移液器，机器人三个相机的画面](../media/labs/robot_eyes.webp)

*左手腕、头部、右手腕，都看着通风柜里面。画得很简单：纯色，没有影子，因为要快。*

画图的程序会挑出最能看清相关物品的相机：头上一个，手腕各一个，工位旁还有固定的。它从中裁出两张方图给模型，边长 256 到 512 像素。每张图下面写着是哪个相机、中间是什么、离多远、哪边是右哪边是上。

文字告诉模型东西在哪、有多大、实验室要求什么，从不告诉它该怎么做。下面是安装包为“拿起”和“放下”写出的文字；场景取自它自己的测试样例，是空台面上一个大一点的瓶子：

```text
== THE STEP (pick) ==
Instruction: Pick up hs_vial_20ml_1.
== FACTS (measured as the step starts: until something moves, locate() gives the same places; positions and directions in the action frame, metres) ==
- hs_vial_20ml_1: 50 mm across, 100 mm tall. It stands at bench_1:P1: its middle is at [0.650, 0.120, 0.950], the centre of its base is at [0.650, 0.120, 0.900], its top at z 1.000.
- hs_vial_20ml_1 is open and holds 10.0 mL: tilted 80 deg or more from upright, some of it runs out (SPILLS, at any time in the step).
== THE START (also in the variable start_state) ==
[state] left hand [0.500, 0.120, 1.020], fingers forward, palm down (ypr [0, 0, 0]), shape pinch, opening 50 mm, holding nothing
...
```
```text
== THE STEP (place) ==
Instruction: Place hs_vial_20ml_1 at hood_pad:P1.
== FACTS ...
- hs_vial_20ml_1: 50 mm across, 100 mm tall. It is in the left hand: the centre of its base is at [0.650, 0.120, 1.050], its top at [0.650, 0.120, 1.150].
- The place hood_pad:P1: the centre of the base goes to [0.650, -0.120, 0.900], within 10 mm sideways and 10 deg of upright.
```

位置写成 `[x, y, z]`，单位是米：x 是机器人前方，y 是它的左边，z 从地面往上。这些之前还有一段固定的文字，讲机器人、每轮的规矩和可用的函数。加上两张图，第一次的提示有 4,800 到 7,000 个 token。

### 回答的：几行 Python

安装包里带了一份能做成的回答：同一项实验的第 28 号步骤，拿起一瓶 100 mL 的乙酸（[`example_reply.txt`](../../training_ground/rua/docs/example_reply.txt)）：

```python
x, y, z = 0.518, 0.127, 1.0                     # its middle, from the facts of the prompt
move('left', [x - 0.12, y, z + 0.01], fingers='forward', palm='right', shape='power', value=1)
move('left', [x, y, z + 0.005], fingers='forward', palm='right', speed_m_s=0.1)
hand('left', 'power', -1)
r = move('left', [x, y, z + 0.06], speed_m_s=0.1)
print(r['status'], state()['hands']['left']['holding'])
```

意思是：张开手，移到瓶子前 12 cm；慢慢靠近；合拢，直到手指碰到东西；抬高 6 cm；说出手里拿着什么。

控制函数有 `move`、`move_both`、`hand`、`fingers`、`posture`、`tuck`、`base`、`press`、`turn`、`actuate` 和 `hold`。`state()`、`locate(name)` 和 `seen()` 只看不动。`done()` 结束这个步骤。一次回答最多调用机器人 12 次，一个步骤多数情况下最多 60 次。

我们的小瓶要多少次，安装包里的表有记录：拿起来 9 次调用，实验室时间 5.5 秒；放进 GC 的进样位 7 次，12.4 秒。表里还写了这个位置难在哪：GC 的柱温箱门开着，机器人要离仪器正面 20 cm，才不会碰到门（[`doable/unitree_g1d_dex3.json`](../../training_ground/rua/rl_lab/doable/unitree_g1d_dex3.json)，键 `place|vial_2ml|agilent_gc8890b:vial`）。

### 回答之后发生什么

程序取出 Python 代码，在一个封闭的小环境里运行（不能碰文件，不能导入别的包），然后写回来：每次调用一行，接着是状态，再一行说明东西现在在哪，最后是新的画面。真实的回复：

| 回答 | 写回来的 |
|---|---|
| 一次成功的 `move` | `1. move(left -> [0.398, 0.127, 1.010], fingers forward, palm right): reached` |
| 旁边没东西时 `hand('left', 'power', -1)` | `reached: closed to its end, nothing between its fingers; holding nothing` |
| 只有话，没有代码 | ```` [refused, nothing ran] no ```python block in the reply; nothing ran ```` |
| `import os` | `[refused, nothing ran] line 1: import os not allowed (only math, numpy, numpy.linalg)` |
| 两段代码 | 只运行最后一段 |

移动被挡住（比如碰到柱温箱门）不算报错。调用会返回 `r['status']` 和原因，后面几行代码可以接着处理。

### 怎样算做成

判分程序看的是场景，不看模型怎么说。

- **拿起**：`done()` 之后再静止半秒，点名的那个小瓶还在手里。否则是 `PICK_FAILED`。
- **放下**：离开了手，立在指定位置，直立，偏差在这个位置允许的范围内。否则是 `STILL_HELD`（还在手里）、`MISPLACED`（放偏了）、`TOPPLED`（倒了）或 `DROPPED`（掉在地上）。

允许多大偏差要看位置。台面上的垫子允许几厘米，GC 的小瓶进样位只允许水平偏 5 mm、高度差 10 mm。瓶子还在路上时，模型会读到差多少（这一行取自安装包的测试）：

```text
that is 2.3 mm sideways (asked: at most 5) and 13 mm (asked: at most 10) above its place agilent_gc8890b:vial
```

训练时只有“成”和“不成”太粗。所以每轮之后还有一个 0 到 1 的*进度*，也是从场景里量出来的：

| 拿起 | 进度 | 放下 | 进度 |
|---|---|---|---|
| 手在靠近 | 最多 0.16 | 东西在手里，离目标越来越近 | 最多 0.60 |
| 小瓶在拇指和手指之间 | 0.22 | 进了允许的范围 | 0.70 到 0.78 |
| 两侧都碰到了 | 0.30 | 立住了，手还抓着 | 0.80 |
| 抓稳 | 0.50 | 松手 | 0.90 |
| 抬起，抬够 3 cm 为止 | 最多 0.95 | | |
| 判分程序说成了 | 1 | 判分程序说成了 | 1 |

一轮的奖励是进度的变化。一个步骤做成得 1，没做成得已有进度的一半。代码没跑起来、过早说 `done()`、把东西掉落、洒出或碰倒，都要扣一点。模型看不到这个数。全部数值见 [`CONTRACT.md`](../../training_ground/rua/rl_lab/CONTRACT.md)。

## 3. 让模型来做

*从这里开始要用显卡。命令取自[训练场的 README](../../training_ground/README.md)，怎么装 Isaac Sim、机器要什么配置，也写在那里。*

```bash
export RL_SIM_PY=/path/to/isaac/python PY=/path/to/isaac/python
export RL_ROOT=/path/to/a/new/folder PYTHONDONTWRITEBYTECODE=1
RL_LAB=room:lab1 rua/rl_lab/host_up.sh 1 0 19101      # 1 号位，0 号显卡，端口 19101
curl -s http://127.0.0.1:19101/rua/health
```

仿真器一两分钟就能启动。房间要到第一次运行任务时才打开：头一回最长十分钟，以后两到五分钟，中间没有任何输出。Isaac Sim 会问一次你是否接受 NVIDIA 的许可。

**先自己当一回模型。** 用 `--model spool:文件夹`，每次的提示会写进一个文件，程序等着你把回答写进另一个文件：

```bash
mkdir -p $RL_ROOT/by_hand
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester \
    --model spool:$RL_ROOT/by_hand --on-fail assist --start-verb 118 --max-verbs 2 --out $RL_ROOT/vial
```

另开一个终端，读 `by_hand/prompt_1.txt`，把一段 Python 写进 `by_hand/reply_1.txt`，再读 `prompt_2.txt`，一直这样下去。（函数说明在 `system_1.txt`。）评价一个模型之前最好先做一次：你会知道文字给了多少，又有多少要靠手自己解决。想先看一个做得成的，就用第 28 号步骤和上面那份回答，README 里有现成的命令。

**换成你的模型。** 本机上任何一个服务都行，只要用 OpenAI 的对话格式、能收图片、不要密钥：

```bash
rua/rl_lab/eyes_up.sh 0 18770                         # 画图的程序，用 0 号显卡
export RUA_VISION_URL=http://127.0.0.1:18770          # 不设的话，模型只有文字
export RUA_LOCAL_URL=http://127.0.0.1:8000/v1 RUA_LOCAL_MODEL=name-in-its-/models-list
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester \
    --model local_qwen --on-fail assist --start-verb 118 --max-verbs 2 --out $RL_ROOT/vial_model
```

`local_qwen` 只是这个入口的名字，用什么模型都可以。判分程序的结论在 `vial_model/labtask.json` 里，读法同第 1 部分。建议先用 `--start-verb 28 --max-verbs 1` 拿那个瓶子。小瓶很难：同一张表里，我们训练中的模型从分析台的垫子上拿小瓶，14 次成了 2 次。

结束：`kill $(cat $RL_ROOT/logs/eyes_18770.pid); rua/rl_lab/host_down.sh 1`

**不用手，做同样的实验。** [`robot_harness/`](../../training_ground/robot_harness/README.md) 让语言模型在 shell 里做这十项实验，机器人的步骤只要规则允许就会成功，不用显卡。用第 1 部分的环境，播放参考解法：

```bash
cd robot_harness
./run.sh run configs/oracle_gold.yaml --tasks l6_lab1_gc_monitored_ester --out ../../../try/text
cd ..
```
```text
  l6_lab1_gc_monitored_ester: passed=True score=1.0 ended=submit commands=125 lab=9410.869 wall=... codes={}
```

一到两分钟。打开实验文件夹里的 `viewer.html`，每条命令和它的回复都在。

## 4. 训练

这里用的是强化学习：很多步骤各试很多次，得分比平时高的回答以后更容易出现。训练的只是模型上一个小的附加部分（LoRA），不是整个模型。默认模型是 Qwen3.5-9B，下面的结果来自 Qwen3.8-27B。

| 部分 | 占用 | |
|---|---|---|
| 一个仿真器：一个房间、一台机器人 | 0.7 GB 显存，7 GB 内存，一个 CPU 核 | |
| 画图的程序 | 每个房间约 1 GB 显存 | |
| 模型服务 | 58 GB 显存（9B），110 到 118 GB（27B） | |
| 训练程序 | 32 GB（9B），86 到 95 GB（27B） | 27B 时不能和模型服务同卡 |

能算训练的最小规模：四个仿真器，一项实验，两轮，中间更新一次。训练程序要另装一套 Python（`requirements_train.txt`）。

```bash
export RL_TRAIN_PY=/path/to/the/trainers/python RL_MODEL=/path/to/Qwen3.5-9B RUN=/path/to/a/new/run_folder
export TASK=l6_lab1_gc_monitored_ester SLOTS=61-64 STARTS=4 SIM_CARDS=0 SERVER_CARD=1 TRAIN_CARDS=2 QUOTA=10 LOOP_ARGS="--rounds 2"
rua/rl_lab/start_run.sh $RUN
tail -f $RUN/loop.log                                  # 进展；按 Ctrl-C 退出查看
$PY -B rua/rl_lab/fleet.py status --run $RUN           # 每个仿真器一行
cat $RUN/ALERT                                         # 没有这个文件，就没有问题
$RUN/code/rua/rl_lab/stop_run.sh $RUN                  # 结束："still_up" 应该是 []
```

用这个安装包实际跑过一次：两个仿真器，9B，全部放在一块 141 GB 的显卡上。第一轮 31 次尝试用了一小时，更新用了三分钟。大规模的训练用 60 个仿真器、四块显卡，一轮约 12 分钟，一次更新约 5 分钟。

**别只看曲线，要看具体的尝试。** `python3 -I -B rua/docs/read_try.py $RUN 61` 列出 61 号仿真器最近的尝试；后面再加一个编号，就把那一次按模型看到的样子打印出来。

**到底有没有进步？** 要靠考试来回答：训练过的和没训练过的模型，同时做同样的步骤。用 `rua/rl_lab/evaluate.py`，做法见 [`GUIDE.md`](../../training_ground/rua/GUIDE.md) 第 3 节。

**用你自己的训练程序**，可以把一个房间当成环境，[`rua/rl_lab/env.py`](../../training_ground/rua/rl_lab/env.py)：

```python
from rua.rl_lab.env import RuaLabEnv
with RuaLabEnv(port=19101) as env:                     # 第 3 部分打开的仿真器
    obs = env.reset("l6_lab1_gc_monitored_ester", start_verb=118)
    while obs is not None:
        obs, reward, done, info = env.step(my_model(obs["messages"]))
```

`obs["messages"]` 是带图片的对话消息，`reward` 属于刚才那一次回答。不接模型的示例：`rua/rl_lab/example_random.py PORT`。

哪些步骤值得练，安装包里有统计，看它不用显卡：

```bash
python -B rua/rl_lab/curriculum.py tasks --pick 3
```
```text
...
  l6_lab1_gc_monitored_ester           worth 3.86  shown/all  door 20/20  pick 58/58  pipette 19/19  place 58/58  pour 7/7  press 12/12  recap 14/31  uncap 19/31  valve 1/1
...
```

读法：这项实验有 31 个盖瓶盖的步骤，其中 14 个属于这台机器人的手至少做成过一次的类型。

**我们训练的结果。** Qwen3.8-27B 更新 171 次，约 39 小时，单个步骤从 75.1% 升到 90.4%；在从没练过的三项实验上从 69.3% 升到 78.8%。提高的主要是拿东西、开关门和开盖。你可以训练并考核自己的模型，但我们的数字没法原样复现，因为训练好的模型和考核程序都没有放进安装包。还没有模型独自做完一整项实验。更多见[结果](../results_zh.md)和[已知的局限](../../training_ground/KNOWN_LIMITS.md)。

## 5. 换上自己的机器人

实验室的规则和判分程序里没有任何机器人的名字。一台机器人就是一个文件夹 `rua/bodies/<名字>/`，加一个在它和实验室之间做转换的类。现成的有两台：`unitree_g1d_dex3` 和 `unitree_h2plus`；在 `host_up.sh` 前面加 `RL_BODY=unitree_h2plus` 就用第二台。

**先说明它会什么。** 每台机器人在自己的 `__init__.py` 里说明会做哪些事。步骤分成 17 个*技能包*（拿起、放下、按键、开门……），每个包写明需要哪些能力。两边一对，不用仿真器就知道行不行：

```bash
python -B -c '
from rua import bodies
for pack, (ok, missing, symbolic) in bodies.runs("unitree_h2plus").items():
    print(f"{pack:<11}", "yes" if ok else "no, it lacks: " + ", ".join(missing))'
```
```text
pick        yes
place       yes
...
scrape      no, it lacks: tool_thin
...
```

**从复制开始**，再一件件换掉：

1. 把 `rua/bodies/unitree_g1d_dex3` 复制成 `rua/bodies/my_robot`，把 `__init__.py` 里的旧名字换掉。
2. 把 `"my_robot"` 加进 `rua/bodies/__init__.py` 和 `rua/host2/bodies.py` 的 `NAMES`，还有 `rua/host2/manual.py` 的 `TWO_HANDED`。
3. 在 `rua/host2/bodies.py` 里加一个类，实现 `HandBody` 的方法，并在 `get()` 里返回它。只是复制的话，`class MyRobot(G1D): name = "my_robot"` 就够了。
4. `../.venv/bin/python -m pip install pytest`，再运行 `python -m pytest -q rua/tests/test_bodies_registry.py`：`6 passed`。

这样程序就把它当成另一台机器人了，接下来替换不一样的部分：

| 文件 | 内容 |
|---|---|
| `spec.py` | 所有数字和出处：关节、限位、手型 |
| `session.py` | 控制：`act()` 和 `observe()` |
| `manual.py`、`terms.py` | 告诉模型的机器人说明；手上各部分怎么称呼 |
| `cameras.json` | 相机装在哪。没有它就没有画面 |
| `checks/primitives_check.py` | 在仿真器里把每个控制试一遍 |

- 试出来能做到，才把这项能力写进 `__init__.py`。
- 不要为自己的机器人改实验室的规则或判分程序，也不要在那里写它的名字：规则对所有的手都一样。
- 看住这些的测试，以及训练另外需要的东西，都列在 [`GUIDE.md`](../../training_ground/rua/GUIDE.md) 第 6 节。它们要用 Isaac Sim 的 Python 来跑。

**想用到真机之前。** 这里的东西都没有在真机器人上试过。Dex3-1 手的厂家给的上限是 500 g，仿真里它拿起过 2 kg 以上的瓶子。训练时机器人是直接放到下一个工位的，并没有走过去。

遇到问题看[出了问题怎么办](10_when_something_goes_wrong_zh.md)。
