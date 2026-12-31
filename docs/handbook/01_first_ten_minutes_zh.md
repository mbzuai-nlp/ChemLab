# 最初十分钟

[English](01_first_ten_minutes.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：装好 ChemLab，操作一台仪器，把样品从瓶子送到密度计，弄清瓶子里是什么，并拿到分数。

需要一台 Linux 电脑（x86-64），有 Python 3.12、git、C 编译器（`gcc`）和 3 GB 空闲硬盘。不用显卡，不用语言模型，也不用懂化学。

| 步骤 | 我们电脑上的用时 |
|---|--:|
| 1. 安装 | 5 分半 |
| 2. 第一分 | 12 秒 |
| 3. 亲手操作一台仪器 | 2 秒 |
| 4. 送样，做一道题 | 9 秒 |

这是从空目录开始、网速较快时电脑花的时间。打字和阅读另算，十分钟里留够了。

## 1. 安装

一段一段地运行。哪一段报错，就停在那里，去看[出了问题怎么办](10_when_something_goes_wrong_zh.md#安装)。

先取程序：

```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab && cd ChemLab
```

建立一个只给本项目用的 Python 环境（虚拟环境，放在 `.venv` 目录里），并让这个终端切换进去：

```bash
python3.12 -m venv .venv && source .venv/bin/activate && which python
```

```text
.../ChemLab/.venv/bin/python
```

出现这样一行就说明成功了。下面把软件包装进这个 Python，不会装到别处：

```bash
.venv/bin/python -m pip install -r chemlab/requirements.txt
```

下载仪器数据，0.9 GB，2,690 个小文件：

```bash
.venv/bin/python tools/download_assets.py --data-only
```

大部分时间都花在这里，可以先往下读。如果显示 `Rate limited. Waiting 105.0s before retry`，不用管：Hugging Face 限制不登录的访问五分钟内能取多少个文件，过一会儿它会自己继续。中断了就把同一条命令再运行一次，已经下好的不会重来。

从这里开始，都在 `chemlab` 目录里操作。以后打开新终端，要先 `cd` 到 `ChemLab`，再运行一次 `source .venv/bin/activate`。

```bash
cd chemlab
```

## 2. 第一分

一道**题**由三样东西组成：一个问题、一间可以动手的实验室、一个检查结果的程序。先看一道最小的：

```bash
python -m chemlab.labtasks show l1_agilent_gc8890b__open-lid
```

```text
l1_agilent_gc8890b__open-lid (level 1: single instruction: one operation or one reading)

Open the lid of the Agilent 8890B GC gas chromatograph (agilent_gc8890b).

instruments: agilent_gc8890b
```

气相色谱仪是用来分辨样品里有哪些易挥发物质的仪器。这道题只要求打开它的 “lid”，实验室里这个词指的是柱温箱门。把答案写进文件，只有一条命令，然后交上去：

```bash
echo 'chemlab run agilent_gc8890b open lid' > answer.sh
python -m chemlab.labtasks run l1_agilent_gc8890b__open-lid --solution answer.sh
```

```text
PASS lid.closed is False (was True in the default lab)  got False
score (reward): 1.0
passed: True; requests 1 (0 refused); 640 s lab time; ... s wall; results in ...
```

没有人读你的答案。判分程序看的是仪器：门确实开了。

## 3. 亲手操作一台仪器

现在打开一间只有两台仪器的实验室，一台加热板，一台天平，坐到它的终端前：

```bash
python -m chemlab.gserve --only ika_plate_rctdigital mt_xpr204e --shell
```

大约三秒后出现提示符。这就是语言模型看到的界面：一个命令行窗口（shell），只能用 `chemlab` 操作实验室。把加热板设到 80 °C，开始加热，等十分钟，看一眼：

```bash
chemlab run ika_plate_rctdigital set-temp 80C
chemlab run ika_plate_rctdigital heat on
chemlab wait 10min
chemlab run ika_plate_rctdigital status
```

```text
ok: set point 80.0 °C (was 25.0 °C); now 22.0 °C
note: heating is off - start it with `chemlab run ika_plate_rctdigital heat on`.
ok: ika_plate_rctdigital heating on (set point 80.0 °C, now 22.0 °C)
t = 150.0 s -> 750.0 s (waited 600 s)
ika_plate_rctdigital (temperature control) at t = 750.0 s
  80.2 °C (set point 80.0 °C)
  heating on; safety limit 370.0 °C; stirring off
```

这十分钟一眨眼就过去了。实验室有自己的钟，只有你动手或等待时才走。

要求过分了，仪器会拒绝，说明原因，并告诉你怎么改：

```bash
chemlab run ika_plate_rctdigital set-temp 900C
```

```text
error[usage/OUT_OF_RANGE]: set point 900.0 °C is outside the range of ika_plate_rctdigital (0.0 °C to 310.0 °C).
fix: give a set point from 0.0 °C to 310.0 °C.
instrument changed: no
request: r-0005
```

离开实验室：

```bash
exit
```

## 4. 送样，做一道题

这次有瓶子、注射器，还有一台搬东西的机器人。在单独的目录 `build/first` 里打开一道题的实验室：

```bash
python -m chemlab.labtasks session start l4_liquid_identity_s1000 --dir build/first
```

```text
TASK l4_liquid_identity_s1000 (level 4)

Identify the unknown liquid U-179 (a 100 mL bottle unknown_179 at analysis_pad:P1, capped) by its density and refractive index at 20 C.  It is one of the liquids on the lab's reference sheet (values at 20 C):
  benzyl alcohol     1.04608 g/cm3   nD 1.53960
  acetophenone       1.02810 g/cm3   nD 1.53720
  n-butyl acetate    0.88250 g/cm3   nD 1.39410
  methyl acetate     0.93420 g/cm3   nD 1.36140
  toluene            0.86230 g/cm3   nD 1.49670
  ethylbenzene       0.86694 g/cm3   nD 1.49590
...
```

题目的意思：有一瓶没有名字的液体（表里依次是苯甲醇、苯乙酮、乙酸正丁酯、乙酸甲酯、甲苯、乙苯）。测出它的密度和折射率（nD，光线进入液体时偏折的程度），再和表对照。甲苯（toluene）和乙苯（ethylbenzene）很接近，所以操作要干净。

实验室在后台一直开着，你一条一条地发命令。定义一个小助手，少打些字：

```bash
lab() { python -m chemlab.labtasks session cmd --dir build/first -- "$*"; }
```

**先看看周围。** 机器人在哪里，瓶子里是什么样，密度计怎么进样？

```bash
lab chemlab robot status
lab chemlab robot look unknown_179
lab chemlab robot look antonpaar_dma5002
```

```text
robot at the bench, gripper empty; t = 150.0 s
[exit 0 | lab time 0:00:00 of 2:00:00]
id         unknown_179
type       labware.duran_gl45_100ml_clear
label      unknown liquid U-179 (about 17.9 mL)
where      analysis_pad:P1
station    analysis
cap        on
looks      liquid ~20 mL
[exit 0 | lab time 0:00:00 of 2:00:00]
antonpaar_dma5002 (analysis): container slots
  inlet          (free)                       sample inlet adapter (Luer): a filled 2 mL Luer syringe set here injects its entire content into the clean, dry U-tube (approx. 1 mL needed; ...)
  cell           dma_u_tube                   the oscillating U-tube (dma_u_tube): emptied by `clean`
[exit 0 | lab time 0:00:00 of 2:00:00]
```

你得到的是人眼能看到的东西：标签、瓶盖、大约 20 mL。（标签上写的 17.9 mL 是准确的量；`looks` 是看一眼的估计，比较粗。）里面到底是什么，要自己测。

**密度。** 先清洗，因为密度计里还留着上一位用户的样品。然后往注射器里装 1.5 mL，注进去。这里有两处比真实操作简单：`clean` 一条命令包含了溶剂冲洗、擦净和吹干；注射器是由机器人用移液器装的，人会直接用注射器抽。

```bash
lab chemlab robot goto analysis
lab chemlab run antonpaar_dma5002 clean --wait
lab chemlab robot uncap unknown_179
lab chemlab robot pick syringe_2ml_1
lab chemlab robot place analysis_pad:P2
lab chemlab robot pipette --from unknown_179 --to syringe_2ml_1 --volume 1.5mL
lab chemlab robot pick syringe_2ml_1
lab chemlab robot place antonpaar_dma5002:inlet
lab chemlab run antonpaar_dma5002 set-temp 20C
lab chemlab run antonpaar_dma5002 measure --wait
```

```text
ok: at the analysis (drove 14 s from the bench) (t = 164.0 s, took 14 s)
[exit 0 | lab time 0:00:14 of 2:00:00]
ok: antonpaar_dma5002 cleaned with 10 mL (60 s of lab time)
[exit 0 | lab time 0:01:14 of 2:00:00]
ok: unknown_179 is open; its cap lies next to it (t = 236.0 s, took 12 s)
[exit 0 | lab time 0:01:26 of 2:00:00]
...
ok: placed syringe_2ml_1 at antonpaar_dma5002:inlet; injected 1.5 mL from syringe_2ml_1 into the U-tube (`chemlab run antonpaar_dma5002 measure`) (t = 316.0 s, took 15 s)
[exit 0 | lab time 0:02:46 of 2:00:00]
ok: antonpaar_dma5002 set to 20.0 °C (was 20.0 °C); now 20.0 °C
[exit 0 | lab time 0:02:46 of 2:00:00]
measured on antonpaar_dma5002 after 30 s of waiting:
antonpaar_dma5002 result:
  density = 0.86230 g/cm³   temperature=20.0 °C, bubble_warning=false
[exit 0 | lab time 0:03:16 of 2:00:00]
```

**折射率。** 折射仪的样品是滴在玻璃棱镜上的一小滩，上面有盖子：

```bash
lab chemlab run antonpaar_abbematadvanced open lid
lab chemlab run antonpaar_abbematadvanced clean --wait
lab chemlab robot pipette --from unknown_179 --to abbemat_prism --volume 1mL
lab chemlab run antonpaar_abbematadvanced close lid
lab chemlab run antonpaar_abbematadvanced set-temp 20C
lab chemlab run antonpaar_abbematadvanced measure --wait
lab chemlab robot recap unknown_179
```

```text
...
measured on antonpaar_abbematadvanced after 10 s of waiting:
antonpaar_abbematadvanced result:
  refractive index nD = 1.49670   temperature=20.0 °C, mass_fraction=n/a
[exit 0 | lab time 0:04:16 of 2:00:00]
ok: unknown_179 is capped (t = 421.0 s, took 15 s)
[exit 0 | lab time 0:04:31 of 2:00:00]
```

0.86230 和 1.49670，是甲苯。（熟悉甲苯的人会发现：20 °C 时它真实的密度是 0.8669。实验室的数值取自一条数据库记录，那条记录把 25 °C 的数写成了 20 °C。瓶子里和表里用的是同一个数，所以不影响这道题。）按题目要求写报告，交卷：

```bash
lab 'echo "{\"identity\": \"toluene\", \"density_g_cm3\": 0.86230, \"nD\": 1.49670}" > report.json'
python -m chemlab.labtasks session check --dir build/first
```

```text
[exit 0 | lab time 0:04:31 of 2:00:00]
PASS report.json with identity, density_g_cm3, nD  ['density_g_cm3', 'identity', 'nD']
PASS identity = the liquid in the bottle  ('toluene', 'toluene')
PASS density measured on the DMA 5002 at 20 C from the unknown, reported within 0.0002 g/cm3 of the reading  [('syringe_2ml_1', 862.3000000000001, 293.15)]
PASS nD measured on the Abbemat at 20 C from the unknown, reported within 0.0001 of the reading  [(1.4967, 293.15)]
PASS the unknown is capped again
PASS no safety violation or spill  []
PASS within the time limit (2.0 h of lab time)  271 s
check: passed True; score 1.0; reward 1.0000 (...); ... turns, ... requests (0 refused), lab time 271 s of 7200 s
```

这就是一个完整的实验：实验室里四分半钟，电脑上几秒钟。只猜对名字是不够的，判分程序还要看到你确实用两台仪器测过这瓶液体。

## 故意做错试试

再打开一次（同样用 `session start`），这次不清洗，也不进样，直接测密度：

```bash
lab chemlab run antonpaar_dma5002 measure --wait
```

```text
measured on antonpaar_dma5002 after 30 s of waiting:
antonpaar_dma5002 result:
  density = 0.78930 g/cm³   temperature=20.0 °C, bubble_warning=false
```

这是上一位用户留下的样品，没有任何提示。把这个数写进报告，题就不通过。有些错误会被拒绝：密度计没清洗，不收新样品；瓶盖没打开，吸不到液体。随便试，不会弄坏任何东西。最后用 `python -m chemlab.labtasks session stop --dir build/first` 关掉。

## 你的文件在哪里

一次操作留下的东西都在 `build/` 里，就在你输入命令的 `chemlab` 目录下；这一页的实验室是 `build/first`。没有实验室开着的时候，可以把 `build/` 整个删掉，下次会自动重新建立。

## 接下来

- 弄懂刚才看到的：[实验室是怎样运转的](02_how_the_lab_works_zh.md)
- 查命令：[命令手册](03_command_book_zh.md)
- 让语言模型来做：[接入你自己的智能体](04_run_your_own_agent_zh.md)
- 哪里不对：[出了问题怎么办](10_when_something_goes_wrong_zh.md)
