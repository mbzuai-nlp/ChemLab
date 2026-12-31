# 实验室是怎样运转的

[English](02_how_the_lab_works.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：弄懂实验室的规矩，看到它的回复不再觉得意外。先读完[最初十分钟](01_first_ten_minutes_zh.md)。

```text
   you, a language model, a robot model
                 │
                 │  chemlab ...        one command line for everything
                 ▼
   the lab:  clock │ vessels │ robot │ instruments │ doors │ gases
                 ▲
                 │  reads the lab itself, not what you say about it
             the checker
```

图里从上到下：你、语言模型或机器人模型；命令 `chemlab`；实验室（时钟、容器、机器人、仪器、门、气体）；最下面是判分程序，它直接读实验室的状态，不听你怎么说。

可以只读，也可以跟着做。跟着做就随便打开一道题，把它的实验室当练习场，题目不做也没关系。在 `chemlab/` 目录里，用第 1 页装好的 Python：

```bash
python -m chemlab.labtasks session start l4_lod_watch_glass_s1000 --dir build/play
lab() { python -m chemlab.labtasks session cmd --dir build/play -- "$*"; }
```

## 时钟

实验室有自己的钟。等待的时候走，做事的时候也走：机器人开过去、倒液体、测量。你在想的时候它不动，模型在想的时候也不动。

```bash
lab chemlab time
lab chemlab wait 10min
```

```text
t = 150.000 s (simulated)
[exit 0 | lab time 0:00:00 of 6:00:00]
t = 150.0 s -> 750.0 s (waited 600 s)
[exit 0 | lab time 0:10:00 of 6:00:00]
```

每次回复的最后一行来自 shell，不是仪器说的：退出码，以及这道题的时间用掉了多少。时钟从几百秒开始，因为仪器在你来之前已经预热好了。题目的时间用完以后，实验室不再接受命令。

没什么事的时候，等待几乎不占电脑时间：安静的一小时不到 0.1 秒。有东西在挥发、反应或升温时，实验室一步一步地算，一小时可能要半分钟。

## 每个容器都有一本账

题目里的每个容器，从试剂瓶到烘箱里的托盘，都有一本账：里面有哪些物质，各有多少，是固体、液体还是气体，温度多少。发生的一切都会记进去。这本账你看不到，你看到的是人眼能看到的样子。

取一个烧杯，先称空的，再倒点丙酮进去。天平有防风门：放东西之前打开，称之前关上。

```bash
lab chemlab robot goto storage
lab chemlab robot pick beaker_100ml_1
lab chemlab robot goto bench
lab chemlab run mt_xpr204e door open
lab chemlab robot place mt_xpr204e:pan
lab chemlab run mt_xpr204e door close
lab chemlab run mt_xpr204e weigh --stable
lab chemlab run mt_xpr204e door open
lab chemlab robot pick beaker_100ml_1
lab chemlab robot place bench_pad:P1
lab chemlab robot pick acetone_500ml
lab chemlab robot pour --to beaker_100ml_1 --volume 40mL
```

```text
...
net 70.0000 g · gross 70.0000 g · tare 0.0000 g
[exit 0 | lab time 0:11:11 of 6:00:00]
...
ok: holding acetone_500ml (from bench_shelf:T1-03); acetone_500ml is capped (t = 866.0 s, took 15 s)
[exit 0 | lab time 0:11:56 of 6:00:00]
error[refused/CAPPED]: acetone_500ml is capped.
fix: `chemlab robot uncap acetone_500ml` (it must stand, not be held).
side effects: none
request: r-0015
[exit 3 | lab time 0:11:56 of 6:00:00]
```

空烧杯重 70 g。倒丙酮被拒绝了，因为瓶子还盖着。放下，打开，倒，放回去，盖好。然后再称一次烧杯，天平的门这时还开着：

```bash
lab chemlab robot place bench_pad:P2
lab chemlab robot uncap acetone_500ml
lab chemlab robot pick acetone_500ml
lab chemlab robot pour --to beaker_100ml_1 --volume 40mL
lab chemlab robot place bench_shelf:T1-03
lab chemlab robot recap acetone_500ml
lab chemlab robot pick beaker_100ml_1
lab chemlab robot place mt_xpr204e:pan
lab chemlab run mt_xpr204e door close
lab chemlab wait 1min
lab chemlab run mt_xpr204e weigh
lab chemlab wait 1h
lab chemlab run mt_xpr204e weigh
lab chemlab robot look beaker_100ml_1
```

```text
...
ok: poured 40 mL from acetone_500ml into beaker_100ml_1 (t = 936.2 s, took 28 s)
...
net 102.1615 g (NOT stable - use --stable for a stable value) · gross 102.1615 g · tare 0.0000 g
[exit 0 | lab time 0:15:06 of 6:00:00]
t = 1056.2 s -> 4656.2 s (waited 3600 s)
[exit 0 | lab time 1:15:06 of 6:00:00]
net 101.3646 g (NOT stable - use --stable for a stable value) · gross 101.3646 g · tare 0.0000 g
[exit 0 | lab time 1:15:06 of 6:00:00]
id         beaker_100ml_1
type       labutopia.beaker_100ml
label      mixture made in this lab
where      mt_xpr204e:pan
station    bench
cap        none (open vessel)
looks      liquid ~40 mL
you added: poured 40 mL from acetone_500ml
```

从中能学到三件事：

- **倒液体靠眼睛估。** 102.2 g 减去烧杯的 70 g，倒进去的是 32.2 g 丙酮，而不是 40 mL 对应的 31.4 g。要知道准确的量，就称。移液器是准的。
- **事情会自己往下走。** 一小时里有 0.8 g 跑进了空气，天平也稳定不下来，因为还在挥发。
- **`look` 说的是看到的样子：** 标签、“大约 40 mL”，以及你自己加过什么。它不会告诉你未知样品是什么，那是仪器的事：203 台里有 150 台测的是真正放进去的东西。

这本账和现实有多接近，哪里做了简化：[物质世界](../results_zh.md#物质世界)。

## 机器人和它的手

容器由机器人搬，命令是 `chemlab robot ...`。在 shell 里它只有一只夹爪，规矩和只腾得出一只手的人一样：

- 东西在哪里，它就得站在哪里。`chemlab robot stations` 列出所有工位，`goto` 开过去。
- 一次只能拿一样。开盖、盖盖时夹爪要空着，瓶子要立在台面上。
- 工作时敞着的东西就一直敞着。用完把瓶子盖好：溶剂会挥发，很多题也会检查。
- 每个动作都花实验室时间（开一段路 10 到 30 秒，抓一次 15 秒，开盖或盖盖 12 到 15 秒），这期间仪器照常运行。

有几个地方夹爪够不着，比如自动进样器里面。那里的命令以 `person-` 开头，由一位同事替你做。

在 3D 房间里，同样的命令指挥的是物理仿真里一台有两只灵巧手的机器人，瓶子会滑，会倒：[机器人](08_robots_zh.md)。

## 仪器和后台测量编号（job）

仪器用名字来称呼，有两种和它说话的方式：

| | 用来做什么 | 数值怎么写 |
|---|---|---|
| `chemlab run 仪器 动作` | 日常操作，同一类仪器用同一套动作 | 带单位：`80C`、`5min`、`300rpm` |
| `chemlab call 仪器 功能` | 仪器的全部功能，一次一个 | 按数据表的写法，国际单位：`--temperature_k 353.15` |

先用 `run`。只写 `chemlab run 仪器`，会列出它的动作。

测量时间长，也不会把实验室占住。它会变成一个带编号的 **job**，这期间你可以做别的：

```bash
lab chemlab run mt_mp70 method start=110C end=130C rate=1K/min criterion=transmission
lab chemlab run mt_mp70 measure
lab chemlab wait 5min
lab chemlab status job-1
lab chemlab run mt_mp70 measure
lab chemlab wait job-1
lab chemlab run mt_mp70 result
```

```text
...
started job-1: measure on mt_mp70
follow it: chemlab status job-1 | chemlab wait job-1 | chemlab cancel job-1; then `chemlab run mt_mp70 result`
...
job-1 measure on mt_mp70: running (mt_mp70, started at t = 4656.2 s, now t = 4956.2 s)
  cycle.phase = "running"
...
error[refused/BUSY]: mt_mp70 is busy with a run (cycle.phase = running).
fix: wait for it (`chemlab run mt_mp70 status`) or stop it (`chemlab run mt_mp70 stop`).
...
job-1 succeeded after 16 min 43 s of waiting (t = 5959.2 s)
  cycle.phase = "succeeded"
...
  clear point (channel 1) = 123.1 °C   onset=121.7 °C   [the lab's benzoic acid check standard]
```

在动作后面加 `--wait`，就把启动、等待、看结果合成一步。

仪器有自己的状态，和真的一样：可能没开机，可能还在预热，可能气用完了，里面可能还留着上一位的样品，也可能正忙着别人的测量。回复里会说。

## 门

关着的门就是关着的。天平有防风门，烘箱有门，气相色谱仪有柱温箱门。用仪器自己的动作打开（`door open`、`open lid`），门没开，机器人就会被拒绝。在天平上，往秤盘上刮粉、移液、倒液体也一样：

```text
error[refused/DOOR_CLOSED]: the draft shield of mt_xpr204e is closed; the robot cannot reach the pan.
fix: open a shield door first (see `chemlab describe mt_xpr204e`).
```

在五间完整的实验室里，柜子和冰箱也有门：空着手，`chemlab robot open-door acids_cabinet`。

通风柜是一个带推拉窗的柜子，里面有风机把蒸气抽走。`chemlab run esco_efa5uduvw sash safe` 把窗调到工作高度，再高就起不到保护作用了。

## 气体

气体来自钢瓶。每个钢瓶有一个阀门和一个减压器，减压器用来设定出口压力。`chemlab robot lines` 列出所有钢瓶和压力，以及所有能接管子的接口：

```bash
lab chemlab robot goto storage
lab chemlab robot valve cyl_n2_1 open
lab chemlab robot regulator cyl_n2_1 2bar
lab 'chemlab robot lines | grep "cyl_n2_1 "'
lab chemlab robot valve cyl_n2_1 close
```

```text
ok: at the storage (drove 12 s from the bench) (t = 5971.2 s, took 12 s)
[exit 0 | lab time 1:37:01 of 6:00:00]
ok: cylinder valve of cyl_n2_1 open (cylinder 205 bar) (t = 5981.2 s, took 10 s)
[exit 0 | lab time 1:37:11 of 6:00:00]
ok: regulator of cyl_n2_1 set to 2.00 bar (gauge) (t = 5991.2 s, took 10 s)
[exit 0 | lab time 1:37:21 of 6:00:00]
  cyl_n2_1     nitrogen                     cylinder   205 bar  valve open   regulator 2.00 bar
[exit 0 | lab time 1:37:21 of 6:00:00]
...
```

`chemlab robot connect 接口 接口` 在两个接口之间接一根管子，`disconnect` 拆掉。气体会流动、充满、泄漏，也会用完。仪器缺气时，启动时会告诉你。

## 事故和废液

实验室允许你做危险的事。它当时不警告，只是记下来。比如在台面上，而不是在通风柜里，打开一瓶有毒的苯胺：

```bash
lab chemlab robot pick aniline_100ml
lab chemlab robot goto bench
lab chemlab robot place bench_pad:P3
lab chemlab robot uncap aniline_100ml
lab chemlab robot recap aniline_100ml
python -m chemlab.labtasks session check --dir build/play --peek --masked
```

```text
...
ok: aniline_100ml is open; its cap lies next to it (t = ... s, took 12 s)
...
.... most of the cake spread on the watch glass (>= 80 %)
...
provisional look (masked): progress 0.0 (from 0.0); safety events: 0 severe, 2 minor; ...
```

机器人说了 “ok”，但记了两次事件。一次就足以让一道题不通过。最后那条命令只看做到哪里了，不交卷（`--peek`）。它只列出里程碑（还没达到的前面是几个点）和事故次数，不显示最后的检查项（`--masked`）：做题途中，智能体最多也只能知道这么多。

`chemlab safety` 会打印全部规则：13 条严重的，例如加热密闭容器、把易燃溶剂放进烘箱；21 条轻微的。训练时，严重事故会让这一局当场结束。

用过的液体也要有去处。在完整的实验室里有废液瓶，标签上记着倒进去过什么：

```text
$ chemlab robot look waste_org_rotavap
label      empty; since then: poured 20 mL from acetone_500ml
```

有些题要求在报告里写出这份记录，并和废液瓶的账对照。

## 回复和退出码

回复以 `ok:` 或 `error[...]` 开头。报错会说哪里不对，有没有改动过什么，很多时候还会说怎么改，也就是 `fix:` 那一行。没有这一行时，只告诉你事实，和真的实验室一样：柜门关着，手里有东西。接下来怎么办，由你自己想。

程序看的是退出码：

| 退出码 | 意思 | 例子 |
|--:|---|---|
| 0 | 做完了，或者已经启动 | |
| 2 | 命令写错了，什么也没发出去 | 名字不存在，单位不对，最高 310 °C 的加热板要设 900 °C |
| 3 | 听懂了，但被拒绝或没做成 | 瓶盖没开，门关着，仪器没开机或正忙 |
| 4 | 程序内部出了问题 | 请提一个 [issue](https://github.com/mbzuai-nlp/ChemLab/issues) |
| 5 | 实验室没有应答 | 这一局已经结束 |
| 6 | 这个型号的仪器没有这项功能 | |

训练时，退出码 2 的命令会扣一点分，退出码 3 不扣。可以试，但不能乱写。

## 记录了什么，按什么判分

每条命令和每次回复都会保存。你可以查自己的：`chemlab log` 看以前的命令，`chemlab history 3` 看第三轮的全文。题目结束后，目录里有：

| 文件（在这一局的目录里） | 内容 |
|---|---|
| `turns.jsonl` | 每条命令，连同输出、退出码、实验室时间 |
| `run/core_log.jsonl` | 每次对实验室的请求，以及用到的仪器功能 |
| `run/work/` | 你写的文件，例如 `report.json` |
| `run/check.json` | 每一项检查过没过，还有分数 |

**判分程序**在 shell 外面运行。它直接读容器的账和仪器的状态：瓶子里真正有多少产物，天平是不是真的用过，瓶子盖好没有。你报告的内容会和这些对照。它看到的东西，从 shell 里面拿不到。

关掉练习场：

```bash
python -m chemlab.labtasks session stop --dir build/play
```

## 五间完整的实验室

到现在为止，实验室只是一串工位。另有五间实验室是按真实尺寸画的房间：机器人要走好几米，柜子有门，气体走管道，每个房间有自己的库存。

<p align="center"><img src="../media/labs/labs_four.webp" width="820" alt="五间实验室中的四间：分析、材料、光谱、工艺与气体"></p>

| 实验室 | 里面的实验，举例 |
|---|---|
| 合成 | 制备乙酸异戊酯，用气相色谱跟踪反应 |
| 分析 | 测河水里的阴离子、有机碳和汞 |
| 材料 | 煅烧石灰石并跟踪重量，还原氧化铜 |
| 光谱 | 做出指定粒径的纳米颗粒 |
| 工艺与气体 | 加压氢化苯乙烯，喷雾干燥甘露醇溶液 |

`list --level 6` 列出这五间实验室的十道题，`session start` 会打开题目所在的那一间。想在命令行里进去走走：

```bash
python -m chemlab.labtasks list --level 6 | cut -c1-90
python -m chemlab.labtasks session start l6_lab1_gc_monitored_ester --dir build/lab1
python -m chemlab.labtasks session cmd --dir build/lab1 -- 'chemlab robot goto acids_cabinet; chemlab robot pick acetic_acid_100ml'
python -m chemlab.labtasks session stop --dir build/lab1
```

```text
l6_lab1_acetanilide_campaign ...
l6_lab1_gc_monitored_ester ...
...
ok: at acids_cabinet (the storage; drove 11.8 m in 24 s from pads_bench) (t = 663.5 s, took 24 s)
error[refused/DOOR_SHUT]: the doors of acids_cabinet (asecos_sl_196_120, 2 hinged doors) are shut: the hand does not reach acetic_acid_100ml behind them.
...
```

`labtasks show` 会打印题面。这十道题按实验室里的说法来写。以上面这道为例：conversion 是转化率，即原料已经反应掉的比例；response factor 是响应因子，即同样一克物质，在气相色谱上的峰面积是参照物的几倍。

同样的房间也有 3D 版，给有两只手的机器人用，也可以戴上头显自己进去：[机器人](08_robots_zh.md)、[头显和拍照](09_vr_and_pictures_zh.md)。

## 接下来

[命令手册](03_command_book_zh.md) · [接入你自己的智能体](04_run_your_own_agent_zh.md) · [写一道题](06_write_a_task_zh.md)
