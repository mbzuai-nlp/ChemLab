<div align="center">

<img src="docs/media/labs/lab_synthesis.webp" alt="ChemLab 五间实验室中的合成实验室：实验台上有旋转蒸发仪、烘箱、水分测定仪和试剂架，墙边是药品柜和紧急喷淋" width="100%">

# ChemLab 2.0

**科学实验的 Physical Agentic Infra：让 AI 的想法变成动手做的实验**

<a href="https://mbzuai-nlp.github.io/ChemLab/"><img alt="项目网站" src="https://img.shields.io/badge/website-project%20page-0a6bc2"></a>
<a href="https://huggingface.co/datasets/Ziruibest/ChemLab"><img alt="Hugging Face 数据集" src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-models%20and%20labs-ff9d00"></a>
<a href="https://huggingface.co/spaces/Ziruibest/ChemLab-Explorer"><img alt="3D 浏览器" src="https://img.shields.io/badge/%F0%9F%A4%97%20space-3D%20explorer-ff9d00"></a>
<img alt="代码许可" src="https://img.shields.io/badge/code-MIT-15202a">
<img alt="资产许可" src="https://img.shields.io/badge/assets-CC%20BY--NC%204.0-15202a">

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/figs/mbzuai_logo_white.svg"><img src="docs/media/figs/mbzuai_logo.svg" width="230" alt="Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)"></picture>

Zirui Song · Jiadong Zhang · Xiaosong Ma · Xiaojun Chang · Xiuying Chen

[English](README.md) · **中文**

[快速上手](#快速上手) · [里面有什么](#里面有什么) · [训练结果](#训练结果) · [排行榜](https://mbzuai-nlp.github.io/ChemLab/zh/leaderboard/) · [接入真实仪器](#接入真实仪器) · [基础设施](#基础设施) · [画面与 VR](#画面与-vr) · [仓库内容](#仓库里有什么) · [文档](#文档) · [引用](#引用)

</div>

<table>
<tr>
<td align="center" width="25%"><b>203</b><br>台仪器，每台对应一款真实产品</td>
<td align="center" width="25%"><b>2,267</b><br>个任务，从给一台仪器下一条命令，到在一整间实验室里做完一项实验</td>
<td align="center" width="25%"><b>62.1% → 91.5%</b><br>语言模型在 504 道仪器操作题上的通过率，训练前后</td>
<td align="center" width="25%"><b>75.1% → 90.4%</b><br>机器人模型在 312 个单步动作里做成的比例，训练前后</td>
</tr>
</table>

<p align="center"><a href="https://mbzuai-nlp.github.io/ChemLab/research/#video"><img src="docs/media/video/chemlab_2_0_zh_teaser.webp" width="820" alt="一分钟看 ChemLab 2.0：仿真的实验室，在命令行里合成阿司匹林，双手机器人拧开管盖，学习曲线，戴头显走进实验室"></a></p>
<p align="center"><sub><a href="https://mbzuai-nlp.github.io/ChemLab/research/#video">观看短片（一分钟）</a></sub></p>

**一个问题，所有实验室。** AI 已经能提出下一个该做的实验。要真正做出来，还需要能调用的仪器、能动手的机器人、如实给出结果的实验室，以及从结果里学习的办法。ChemLab 就是想法和实验台之间的这一层，并且是开源的。

| | |
|---|---|
| **调用** | 一个命令行 `chemlab`，连起 119 家厂商的 203 台仪器、机器人和五间完整的实验室 |
| **动手** | 仪器要预热，设错了会报错；试剂用掉就少了；反应要等时间；瓶子会碰倒 |
| **结果** | 每个容器都有一本账，仪器测的是里面真正有的东西 |
| **评判** | 程序检查实验室的实际状态，不听智能体自己怎么说 |
| **学习** | 语言智能体和机器人的训练代码都有，六十间实验室同时运行 |

实验室在仿真中运行。同一个命令行已完成与泊菲莱（PerfectLight）设备的桥接，正在进行真机测试。[接入你的仪器](#接入真实仪器)。

你可以用它测试一个语言模型，训练一个语言模型，训练一台机器人，也可以把 203 台 3D 仪器放进你自己的仿真器。

## 接入真实仪器

我们正在把 `chemlab` 命令行接到真实的实验仪器上，一家一家地接。

- [x] **泊菲莱（PerfectLight）**：桥接完成
- [ ] 泊菲莱：真机测试（进行中）
- [ ] 公开桥接代码（coming soon）
- [x] [厂商接入指南](docs/connect_your_instrument_zh.md)
- [ ] 更多厂商：**现已开放**

**你是仪器厂商吗？我们免费帮你接入。** 接入之后，会用命令行的 AI 智能体都能查询、设置和读取你的仪器。你提供接口说明（Modbus、串口、SDK 或文件导出）、安全范围和一次测试机会，适配代码由我们来写。每一步怎么做，见[厂商接入指南](docs/connect_your_instrument_zh.md)。

请写信到 **[zirui.song@mbzuai.ac.ae](mailto:zirui.song@mbzuai.ac.ae?subject=%E4%BB%AA%E5%99%A8%E6%8E%A5%E5%85%A5%20ChemLab)**。

**合作厂商**

<a href="https://www.perfectlight.com.cn/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/partners/perfectlight_white.png"><img src="docs/media/partners/perfectlight.png" height="60" alt="泊菲莱 PerfectLight"></picture></a>

## 看它怎么做实验

在[网站](https://mbzuai-nlp.github.io/ChemLab/research/#examples)上可以看[机器人的双手](https://mbzuai-nlp.github.io/ChemLab/research/#ex-hands)怎么操作，看看[五间实验室](https://mbzuai-nlp.github.io/ChemLab/research/#ex-rooms)，逐条命令读[智能体做实验的记录](https://mbzuai-nlp.github.io/ChemLab/research/#ex-shell)，连同每一项检查，其中一题是训练前后对照；还有[同一个实验做两遍](https://mbzuai-nlp.github.io/ChemLab/research/#ex-chem)，一次认真做，一次赶着做：

<!-- pairs table -->
|  | 认真做 | 赶着做 |
|---|---|---|
| 阿司匹林：干燥产物，开始熔化 | 1.198 g，134.4 °C | 0.454 g，129.9 °C |
| 氧化铜：按重量算的产率，主要的 X 射线图样 | 100%，氧化铜 | 137%，碱式碳酸铜 |
| 白醋，实际含酸 2.29%：滴定测得 | 2.30% | 2.24% |
| 水杨酸：回收的晶体 | 93.4%，冰冷时过滤 | 86.3%，温热时过滤 |
<!-- end of pairs -->

## 里面有什么

### 1. 203 台仪器，连同器具和试剂

天平、加热板、通风柜、气相色谱、电子显微镜、核磁共振仪……203 台仪器来自 119 个厂家，每台都照着一款具体的商用产品做。门能开，按键能按，106 台的屏幕菜单能翻，读数由仪器自己的行为模型实时算出。每台都有一份机器可读的规格表，写明每个状态、每项功能和它的依据，并把智能体看得到的和只有判定程序看得到的分开。

配套的有 176 种器具的 3D 模型，从瓶子、试管到架子和柜子（目录里共 203 种，另外 27 种出自另外两个开源项目，这里不带 3D 文件）；305 种物质的危险性和储存数据，209 种化合物的参考谱图和色谱数据，115 个化学反应。每台仪器带 GLB、URDF 和网格，其中 201 台带 Blender 源文件。

<p align="center"><img src="docs/media/banner.jpg" width="820" alt="203 台仪器中的 24 台"></p>

→ [仪器目录和用法](docs/instruments_zh.md) · [在浏览器里看 3D 模型](https://huggingface.co/spaces/Ziruibest/ChemLab-Explorer)

### 2. 一个会记账的物质世界

ChemLab 里每个容器都有一本账：装着哪些物质，各有多少，是固体、液体还是气体，温度多高。结果由操作决定：加热烧瓶，它会升温、反应、冒出蒸气；冷却，就析出晶体；倒液体，手会有一点偏差；刮固体，总有一点留在原处。

203 台仪器里有 150 台直接作用在这些内容物上，所以熔点或色谱峰说的就是瓶子里真正有的东西。检查程序拿智能体的报告和账本对照。3D 实验室里的机器人用的是同一本账：液体真的倒进了容器，才会记账。

<p align="center"><img src="docs/media/figs/material_world_aspirin_zh.png" width="820" alt="两列图。左，认真做：混合物加热到 85 °C，水杨酸用完，生成 1.3 g 阿司匹林；冰浴和过滤之后称得 1.198 g，134.4 °C 开始熔化。右，赶时间：40 °C 只有一分钟，只有一部分反应；称得 0.454 g，其中 0.097 g 是没反应的水杨酸，129.9 °C 开始熔化"></p>
<p align="center"><sub>同一个阿司匹林合成，一次认真做，一次赶时间，各做一次。产率和熔点由烧瓶里真正有什么决定。</sub></p>

倒一杯丙酮，称一下，一小时后再称：

```text
$ chemlab robot pour --to beaker_100ml_1 --volume 40mL
ok: poured 40 mL from acetone_500ml into beaker_100ml_1 (t = 324.2 s, took 28 s)
$ chemlab robot place ohaus_px224e:pan
ok: placed beaker_100ml_1 at ohaus_px224e:pan (t = 384.2 s, took 15 s)
$ chemlab run ohaus_px224e weigh
net 32.1727 g (NOT stable ...) · gross 102.1727 g · tare 70.0000 g
$ chemlab wait 1h
t = 394.2 s -> 3994.2 s (waited 3600 s)
$ chemlab run ohaus_px224e weigh
net 31.3755 g (NOT stable ...) · gross 101.3755 g · tare 70.0000 g
```

有 0.8 g 跑到了空气里；天平一直没稳下来，因为丙酮还在挥发。

这一切只用一个处理器核：上面那次阿司匹林合成在实验室里要 3 小时 35 分钟，在电脑上一分半钟。做完以后账是平的：24 个完整合成，每一个对不上的质量都不到所移动质量的百万分之一。

→ [数据来源和核对方法](docs/results_zh.md#物质世界)

### 3. 语言智能体的训练场

一条 `chemlab` 命令就能操作全部 203 台仪器。智能体查仪器、读说明、设参数、等时间、取结果，和人在实验台前做事的顺序一样。命令用错了，报错会说清楚错在哪、怎么改。它也可以像人一样操作面板：按键、拧旋钮，再把屏幕存成图片交给视觉模型看。命令在沙箱里运行，也能作为 MCP 工具（让模型直接调用程序的通用接口）接入。

任务从 L1 排到 L6：先学会用一台仪器，再处理故障，再做完一整套合成，最后在一整间实验室里把一项实验从头做到尾。检查程序直接读实验室的状态，比如瓶子里实际生成了多少产物。

**L2 到 L6 的题目、检查程序和参考解法全部公开**，每道都标明用来训练还是用来考试；L1 是练习题。现成的任务有 2,267 个，另有 275 个模板，给一个种子就出一道变体。奖励一半给通过全部检查，一半给结果的好坏和做到了哪一步。

<p align="center"><img src="docs/media/figs/chemlab_tour.webp" width="820" alt="一段 chemlab 会话：列出仪器，把加热板设到 80 °C 并开始加热，等 600 秒后读到 80.2 °C；设定值超出范围时被拒绝，并给出改法"></p>

→ [把你的 LLM 接进来](#让你的-llm-进实验室) · [命令手册](chemlab/README.md)

### 4. 机器人的训练场

五间完整的实验室：合成、分析、材料、光谱，还有一间做工艺和气体。机器人用两只灵巧手在里面做十项实验，比如合成乙酸异戊酯并用气相色谱跟踪反应，测河水里的阴离子、有机碳和汞，在加压下给苯乙烯加氢。十项实验一共 2,158 个手上的动作，其中 2,147 个已在仿真里做成过。动作分 17 类，比如拿、放、拧开盖子、倒液体、移液、开门、按键、开阀门。

<p align="center"><img src="docs/media/labs/robot_at_bench.webp" width="820" alt="实验台前，双手各有三指的机器人 Unitree G1-D 正在拧开一支样品管的管盖，面前是试管架、试剂瓶和移液器"></p>
<p align="center"><sub>分析实验室里，宇树 G1-D 正在拧开一支 50 mL 样品管的管盖，接下来要测清洗水里的铜和锌。画面由 Blender 根据仿真中记录的状态渲染。</sub></p>

指挥机器人的是一个看得懂图的语言模型。每一轮它收到两张相机画面和一页事实（东西在哪、有多大、手被什么挡住了），然后写几行 Python 让机器人动起来。动作在物理仿真里执行，瓶子会滑、会倒、会洒。

<p align="center"><img src="docs/media/labs/labs_four.webp" width="820" alt="另外四间实验室：分析、材料、光谱、工艺与气体"></p>
<p align="center"><sub>页首是合成实验室，这里是另外四间。上：分析、材料；下：光谱、工艺与气体。Isaac Sim 渲染的展示图。</sub></p>

训练用的机器人是 Unitree G1-D，每只手三根手指；五指的 Unitree H2 Plus 也已接入。实验室的规则和判定与机器人无关：换成你自己的机器人，加一个文件夹和一个适配类。

→ [训练场说明](training_ground/README.md) · [完整指南](training_ground/rua/GUIDE.md)

**接下来：工作台旁的机械臂。** 391 项较难的 L4、L5 任务，包括 24 项完整的合成，已经有了 Isaac Sim 里的物理版本：Franka 机械臂搬动器皿，开关阀门，按键，由同一套检查程序判定。其中 300 项已由脚本控制的机械臂做成并通过检查，少数装样步骤留给人做。代码和场景稍后发布。

<p align="center"><img src="docs/media/labs/arm_helium.webp" width="820" alt="Franka 机械臂在仿真的气瓶间里打开氦气瓶的阀门"></p>
<p align="center"><sub>找漏气点的任务：机械臂打开氦气瓶的阀门。仿真画面。</sub></p>

### 5. 训练代码

两个训练场都带强化学习代码。机器人这边，60 个仿真房间同时跑，模型服务收集操作，训练器更新模型，再用固定的考题比较训练前后。语言智能体这边，在 veRL 和 SGLang（开源的训练库和推理引擎）上做多轮强化学习，许多座实验室由一个小的 HTTP 服务统一管理。

已经有自己的训练程序？把实验室当作一个环境接上：接口是 `reset` 和 `step`，用 Python 或 HTTP 都行。

→ [怎么训练机器人模型](#训练机器人模型)

### 6. 接入真实设备

`chemlab` 命令行已完成与泊菲莱（PerfectLight）设备的桥接，正在进行真机测试。桥接代码即将公开（coming soon）。进度和接入方法见[接入真实仪器](#接入真实仪器)。

## 训练结果

两个模型都从公开的开放权重出发，只用强化学习训练。模型反复做实验，程序按做成了多少给分，再按得分更新模型。

<!-- results table -->
| 测试 | 题数 | 训练前 | 训练后 | 提高 |
|---|--:|--:|--:|--:|
| **Agentic mode（命令行）：Qwen3.5-9B** | | | | |
| L2 和 L3，三组合计 | 504 | 62.1%（59.1 到 65.1） | 91.5%（89.7 到 93.2） | **+29.4**（26.6 到 32.2） |
| &nbsp;&nbsp;&nbsp;从没用过的仪器 | 162 | 60.2%（54.9 到 65.4） | 87.7%（83.5 到 91.5） | **+27.5**（22.2 到 32.7） |
| &nbsp;&nbsp;&nbsp;从没见过的厂家 | 51 | 63.7%（53.4 到 74.0） | 87.7%（79.9 到 94.6） | **+24.0**（16.7 到 31.9） |
| &nbsp;&nbsp;&nbsp;训练里有的仪器，没见过的题目 | 291 | 62.9%（58.9 到 66.8） | 94.3%（92.6 到 95.9） | **+31.4**（27.7 到 35.2） |
| L4，完整的实验，从头做 | 190 | 5.5%（3.2 到 8.4） | 11.6%（8.2 到 15.5） | **+6.1**（2.9 到 9.2） |
| L4，从半途接着做 | 190 | 31.3%（26.1 到 36.8） | 53.7%（47.6 到 59.7） | **+22.4**（17.1 到 27.6） |
| L5，最长的实验，从头做 | 24 | 0% | 0% | 0 |
| L5，从半途接着做 | 24 | 0% | 4.2%（0 到 10.4） | +4.2（0 到 10.4） |
| L1，公开的开发题 | 44 | 98.9%（97.2 到 100） | 100% | 训练前已经到顶 |
| **RUA（机器人双手）：Qwen3.8-27B** | | | | |
| 全部十个实验 | 312 | 75.1%（72.5 到 77.6） | 90.4%（88.1 到 92.6） | **+15.3**（12.7 到 17.8） |
| 训练过的七个实验 | 224 | 76.9%（74.3 到 79.6） | 92.3%（89.9 到 94.4） | **+15.4**（12.6 到 18.1） |
| 从没训练过的三个实验 | 88 | 69.3%（61.9 到 76.8） | 78.8%（70.6 到 88.4） | **+9.5**（4.5 到 14.5） |
<!-- end of table -->

Agentic mode：同一个开放模型，在 ChemLab 里训练 370 步之前和之后，做同样的题，每题试 4 次（L4 和 L5 试 2 次；“从半途接着做”是说前一半由录好的解法做完）。RUA：同一个开放模型在 ChemLab 里训练之前和之后；一题是一个单步动作，逐个出题，由仿真器判定。括号里是 95% 区间；提高的幅度先算差、再取整。

**[排行榜](https://mbzuai-nlp.github.io/ChemLab/zh/leaderboard/)**：看看别的模型做得怎样。分两张榜，语言智能体做化学实验题，机器人做单步动作；每个模型都由我们来跑。想让自己的模型上榜，请[提交 issue](https://github.com/mbzuai-nlp/ChemLab/issues)。

### 语言智能体：在命令行里做实验

在 504 道 L2 和 L3 测试题上，**通过率从 62.1% 升到 91.5%**。其中 162 道用的是模型训练时从没用过的仪器，也从 60.2% 升到 87.7%。

下图是 370 步训练里的前 100 步，用专门留出的 21 道 L1 到 L3 测试题跟踪：

<p align="center"><img src="docs/media/figs/text_rl_l1_l3.png" width="820" alt="21 道 L1 到 L3 测试题的通过率在 100 步训练里从 45% 升到 88%"></p>
<p align="center"><sub>Qwen3.5-9B，在训练所用的命令行版本上测。蓝线：21 道测试题，每题 2 到 4 次，浅蓝为 95% 区间；灰线：训练题上的约 1.77 万次尝试。</sub></p>

L4 是完整的实验，通常要用 2 到 4 台仪器，一次要下近两百条命令。录好的解法先做一半，模型接着做完，190 道题里**做成的比例从 31.3% 升到 53.7%**；从头到尾自己做，从 5.5% 升到 11.6%。最长的实验 L5，目前还没有攻下来。

下图是 L4 到第 370 步的变化，用另外专门留出的 21 道题跟踪，几乎都是模型练过的实验类型：

<p align="center"><img src="docs/media/figs/text_rl_l4.png" width="820" alt="21 项 L4 实验的通过率。从头做：训练前 8%，训练后 21%；从一半接手：训练前 37%，训练后 67%"></p>
<p align="center"><sub>21 道 L4 测试题，每题 4 次，附 95% 区间；空心圆是同一天测的训练前和训练后。一半：完成一半的阶段目标。</sub></p>

→ [方法和完整数字](docs/results_zh.md#语言智能体)

### 机器人模型：在整间实验室里动手

考 312 个单步动作，模型做成的比例**从 75.1% 升到 90.4%**。在练过的七个实验上，从 76.9% 升到 92.3%；在从没练过的另外三个实验上，也从 69.3% 升到 78.8%。

<p align="center"><img src="docs/media/figs/robot_exam.png" width="820" alt="同一场考试，机器人模型训练前后。全部十个实验从 75.1% 到 90.4%，练过的七个从 76.9% 到 92.3%，没练过的三个从 69.3% 到 78.8%"></p>
<p align="center"><sub>Qwen3.8-27B 训练前后，在同样的房间里做同样的 312 个单步动作，分别尝试 1,596 次和 1,551 次，由仿真器判定。细线为 95% 区间。</sub></p>

十二小时的训练里，模型从 68% 升到 74%；同时做同样动作的原样副本，最后是 59%。

<p align="center"><img src="docs/media/figs/robot_training.png" width="820" alt="十二小时训练。训练中的模型从 68% 升到 74%，原样副本最后是 59%"></p>
<p align="center"><sub>副本是这次训练开始时的模型，随机分到约十分之一的动作。模型 14,927 次尝试，副本 1,665 次。</sub></p>

→ [方法和完整数字](docs/results_zh.md#机器人模型)

## 基础设施

**仿真一秒机器人动作，从 23 秒降到 3.8 秒，结果不变；训练时静止的仪器休眠，只要 1.5 秒。** 60 个房间在四块 GPU 上同时运行，每个房间都是一间完整的实验室和一台机器人，合起来每秒产出 21 秒的实验室工作。

<p align="center"><img src="docs/media/figs/infra_architecture.png" width="820" alt="架构：语言智能体通过命令行、机器人模型通过仿真房间，操作同一份实验室状态；检查程序读这份状态打分，训练器据此更新模型"></p>
<p align="center"><sub>文字和机器人背后是同一份实验室状态：各部分在哪里运行，彼此传递什么。</sub></p>

训练和实验同时进行。机器人模型学习时，房间照常工作；更新完成后，新权重通常一分钟左右就用上。语言智能体的一个训练步缩短了每次尝试，从 952 秒降到 287 秒，GPU 空闲时间从 29% 降到 3%。

<p align="center"><img src="docs/media/figs/infra_speed.png" width="820" alt="七个部分的提速：仿真一秒 15 倍，结果不变时 6.1 倍，行走 5.9 倍，token 4.7 倍，语言智能体训练步 3.3 倍，机器人模型更新 2.7 倍，手臂求解 2.6 倍"></p>

| 做了什么 | 以前 | 现在 | 提速 |
|---|--:|--:|--:|
| **仿真一秒（训练中）。** 静止的仪器休眠，没变的数值不重写 | 23.2 秒 | 1.5 秒 | 15× |
| **仿真一秒（结果不变）。** 跳过不改变答案的计算 | 23.2 秒 | 3.8 秒 | 6.1× |
| **实验台之间行走。** 训练中直接把机器人放到路径终点 | 272 秒 | 46 秒 | 5.9× |
| **训练机器人模型要算的 token。** 相同的开头只算一次 | 4.46 亿 | 0.96 亿 | 4.7× |
| **语言智能体的一个训练步。** 按级别限制轮数，不再空等最后几个回合，复用已有的对数概率 | 952 秒 | 287 秒 | 3.3× |
| **机器人模型的一次更新。** 只对模型自己的回答求梯度 | 412 秒 | 154 秒 | 2.7× |
| **计算手臂怎么够到目标** | 346 秒 | 132 秒 | 2.6× |

→ [每个数字怎么测的](docs/results_zh.md#基础设施)

## 画面与 VR

**走进实验室。** 戴上 Meta Quest 3，就能站在 ChemLab 的实验室里。整间屋子都有物理：跟着房间里的提示，拉开柜门，取出药瓶，用两只手拧下瓶盖。在 RTX 5090 笔记本上，整间实验室开着物理时每秒 36 帧，只看不动手时约 70 帧。需要 Windows 和 Isaac Sim。

<p align="center"><img src="docs/media/figs/headset_open_bottle.webp" width="720" alt="头显里看到的画面：两只手拧开瓶盖"></p>
<p align="center"><sub>头显里看到的画面：拧开瓶盖。</sub></p>

**用虚幻引擎 5 出图。** 我们的渲染服务接收物理仿真发来的位姿，为机器人的每个相机返回彩色图和深度图：在 RTX 5090 笔记本上，424 × 240 分辨率下每秒各 48 张。16 个仿真器曾同时共用一个渲染器，没有出错。

→ [VR](vr/) · [虚幻引擎渲染](render_ue5/)

## 快速上手

第一次用 ChemLab？[手册](docs/handbook/README_zh.md)一步一步带你做：从第一条命令，到自己的任务、模型和机器人。

先取代码。下面几种用法互不依赖，挑一种就行。

```bash
git clone https://github.com/mbzuai-nlp/ChemLab && cd ChemLab
python3.12 -m venv .venv && source .venv/bin/activate      # 给它一个独立的 Python 环境
.venv/bin/python -m pip install -r requirements.txt
```

### 运行一台仪器

```bash
python tools/download_assets.py esco_efa5uduvw     # 一台通风柜，147 MB；不写名字就下载全部 203 台
python examples/quickstart_fume_hood.py
```

脚本升起通风柜的移门，看到风速读数偏低，用风速计实测，再把报警器校准好：

```text
before calibration   reading 0.28 m/s   alarm low
anemometer           0.309 m/s
after calibration    reading 0.31 m/s   alarm none
```

### 让你的 LLM 进实验室

有 Linux、Python 和 C 编译器就能跑，不需要显卡。先看一道题，写下答案，让检查程序判定：

```bash
.venv/bin/python -m pip install -r chemlab/requirements.txt
python tools/download_assets.py --data-only                        # 仪器的数据，不含 3D 模型，0.9 GB
cd chemlab
python -m chemlab.labtasks show l1_agilent_gc8890b__open-lid       # 题目
echo 'chemlab run agilent_gc8890b open lid' > answer.sh            # 你的答案
python -m chemlab.labtasks run l1_agilent_gc8890b__open-lid --solution answer.sh
```

```text
PASS lid.closed is False (was True in the default lab)  got False
score (reward): 1.0
```

再换成你的模型来答，任何兼容 OpenAI 接口的地址都行。它会做 20 道短题（L2 和 L3），最后给出每一级的通过率。完整实验的花费可能高出一百倍以上，加上 `--levels 2,3,4,5` 才会抽到：

```bash
python -m chemlab.rl.play --url http://localhost:8000/v1 --model NAME --n 20 --workers 8
```

要训练它，把实验室当作环境：`from chemlab.rl import ChemLabEnv`，然后 `reset` 和 `step`。我们自己的训练代码见 [chemlab/training](chemlab/training/README.md)。

### 训练机器人模型

需要 Linux、一张 NVIDIA 显卡、45 GB 可用磁盘，以及 gcc、numactl、curl。下面把 Isaac Sim 6.0 和 Isaac Lab 3.0 按 NVIDIA 的条款装进一个单独的 Python（第一次启动会问你是否同意），打开合成实验室，走过酯化实验开头的十二条命令：

```bash
python3.12 -m venv sim                                  # 下载 12 GB，约半小时
sim/bin/pip install -r training_ground/requirements_sim.txt --extra-index-url https://pypi.nvidia.com
hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir labs
export RL_SIM_PY=$PWD/sim/bin/python PY=$PWD/sim/bin/python RL_ROOT=$HOME/chemlab_runs
mv labs/training_ground lab && cd training_ground
RL_LAB=room:lab1 rua/rl_lab/host_up.sh 1 0 19101        # 1 号仿真器，0 号显卡
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester \
    --model nothing --on-fail assist --max-commands 12 --out $RL_ROOT/try
rua/rl_lab/host_down.sh 1
```

第一次运行时，那条长命令最多十分钟没有任何输出，Isaac Sim 在准备实验室；以后约三分钟。结尾是 `"end": "max_commands"`。这里没有接模型，手上的活由辅助程序完成，所以得分是 0，步骤显示 `ABSTAINED`。

接上你自己的模型、开始训练、考试：见[训练场说明](training_ground/README.md)。

## 任务分级

| 级别 | 任务是什么样的 | 例子 | 文字 | 机器人 |
|:--:|---|---|--:|:--:|
| **L1** | 对一台仪器做一件事：设定、开关、读数 | 打开气相色谱仪的盖子 | 1,317 | |
| **L2** | 在一台仪器上走完一套标准操作，并交报告 | 给烧杯去皮，跑一个液相方法，测熔点 | 288 + 91 个模板 | |
| **L3** | 出了问题：看懂报错，改正，把活干完 | 天平没开，烘箱门没关，别人的任务还在跑 | 258 + 77 个模板 | |
| **L4** | 用几台仪器和真实的物料做一项实验 | 查出瓶里是哪种固体，重结晶，用气相色谱跟踪反应 | 370 + 107 个模板 | 367，稍后发布 |
| **L5** | 一整套合成，带后处理和检测 | 阿司匹林，乙酰苯胺，乙酸异戊酯，Suzuki 偶联 | 24 | 24，稍后发布 |
| **L6** | 在一整间实验室里做完一项实验 | 分析实验室的水质分析，合成实验室的合成 | 10 | 10，共 2,158 个动作 |

给模板一个种子，它就出一道题：275 个模板能出几千道不同的练习题。`python -m chemlab.rl.overlap` 会告诉你抽到的题是不是和某道考试题相同。

考试题也是公开的，所以拜托一件事：**请不要拿标为考试的任务训练**，这样大家的成绩才能互相比较。文字任务的划分见 [splits.md](chemlab/chemlab/rl/data/splits.md)；L6 里，河水分析、氧化铜还原和甘露醇喷雾干燥这三项用来考试，其余七项用来训练。

## 仓库里有什么

代码在 GitHub，模型和数据在 [Hugging Face](https://huggingface.co/datasets/Ziruibest/ChemLab)。

| 文件夹 | 内容 |
|---|---|
| `assets/`（HF） | 203 台仪器：3D 模型、URDF、规格表、面板、参考数据；`assets/labware/` 是器具，`assets/reactions/` 是化学反应 |
| `scripts/` | 203 台仪器的行为模型、面板引擎、305 种物质的数据、光谱和色谱模板库 |
| `chemlab/` | 命令行，L1 到 L6 的任务和检查程序，L2 到 L6 的参考解法，训练用的环境，沙箱，MCP 工具 |
| `chemlab/chemlab/world/` | 物质世界：账本、反应、相态、传热、蒸发，以及仪器怎么从中取样 |
| `chemlab/training/` | 语言智能体的强化学习 |
| `docs/handbook/` | 手册，中英文各十一页，附一个示例文件夹：自己的任务、物质、反应和仪器 |
| `chemlab/COMPILE_GUIDE.md` | 怎样让命令行认识一类新仪器 |
| `training_ground/` | 机器人的训练场（代码）；五间实验室在 HF 的同名文件夹里，2.3 GB |
| `training_ground/rua/rl_lab/` | 强化学习：仿真器调度、模型服务、训练器、考试、`reset`/`step` 环境接口 |
| `training_ground/rua/skills/` | 17 类动作的说明、判定和奖励 |
| `training_ground/rua/bodies/` | 机器人：Unitree G1-D、Unitree H2 Plus，以及怎么加你自己的 |
| `training_ground/rua/host2/`、`isaac/`、`perception/` | 仿真器一侧：房间、接触和夹持、相机画面、场景里的事实 |
| `training_ground/rua/report/` | 把每次尝试做成一张网页，逐步回看 |
| `training_ground/rua/physcheck/` | 自动检查一间实验室的物理：放得稳不稳、门和抽屉动不动得了 |
| `training_ground/robot_harness/` | 不开仿真器，用文字方式跑同样的十项实验；执行动作的部分可以替换 |
| `training_ground/third_party/` | X-Harness：模型一轮一轮写代码、看结果的框架 |
| `catalog/` | 仪器目录：厂家、型号、CHEM 编号、所在文件夹（CSV、JSON） |
| `examples/` | 两个小例子：校准通风柜；预览仪器菜单，每一步存一张屏幕图 |
| `tools/` | 下载脚本，按仪器取数据 |
| `skills/chemistry-lab-assets/` | 规格表格式、调用协议和校验工具：做一台新仪器时用 |
| `tests/` | 每台仪器的测试 |
| `docs/`、`explorer/` | 项目网站和 3D 浏览器的源码 |
| `vr/` | 戴 Meta Quest 3 走进实验室 |
| `render_ue5/` | 虚幻引擎 5 渲染服务，为机器人相机出图 |

缺你实验室里的某台仪器？[告诉我们厂家和型号](https://github.com/mbzuai-nlp/ChemLab/issues/new?template=instrument_request.yml)。

## 文档

- [仪器目录和用法](docs/instruments_zh.md)：203 台仪器逐台列出，怎么用 Python 操作，怎么放进自己的仿真器
- [命令手册](chemlab/README.md)：`chemlab` 命令行和任务
- [机器人训练场](training_ground/README.md)和[完整指南](training_ground/rua/GUIDE.md)：运行、训练、考试、加自己的机器人
- [训练结果：方法和完整数字](docs/results_zh.md)
- [已知问题](docs/results_zh.md#已知问题)，机器人训练场的[逐条清单](training_ground/KNOWN_LIMITS.md)

## 更新动态

- **[2027-01-01] [排行榜](https://mbzuai-nlp.github.io/ChemLab/zh/leaderboard/)：** 语言智能体和机器人各一张榜，每个模型都由我们来跑。
- **[2027-01-01] v2.1.0：** 新增十一页的手册；自己的任务、物质、反应和仪器可以放在自己的文件夹里。
- **[2026-12-26] v2.0.0：** ChemLab-Assets 改名为 ChemLab。新增会记账的物质世界、语言智能体和机器人的训练场、五间完整的实验室、训练代码、训练结果、VR 和虚幻引擎 5 渲染；154 台仪器有改进，器具从 75 种增加到 203 种，物质从 239 种增加到 305 种。
- **[2026-10-25] v1.5.0：** 新增 chemlab：LLM 智能体用命令行操作全部 203 台仪器；新增实验器具、储存柜和试剂。
- **[2026-10-21] v1.4.0：** 106 台仪器有了前面板菜单。

更早的版本见[这里](docs/instruments_zh.md#更早的版本)。

## 许可

我们的代码用 [MIT](LICENSE) 许可，仪器、实验室和数据用 [CC BY-NC 4.0](LICENSE-ASSETS.md)，供非商业使用。少数文件来自别人，保留各自的条款，逐个列在 [NOTICE.md](NOTICE.md) 和 [training_ground/NOTICE](training_ground/NOTICE) 里。产品名和公司名只用来说明仿照的是哪款仪器。除了与泊菲莱的真机测试，各厂商没有参与本项目，也未为它背书。

## 引用

```bibtex
@misc{song2026chemlab,
  title        = {ChemLab: A Simulated Chemistry Laboratory for Training
                  Language Agents and Robots},
  author       = {Song, Zirui and Zhang, Jiadong and
                  Ma, Xiaosong and Chang, Xiaojun and Chen, Xiuying},
  year         = {2026},
  howpublished = {\url{https://github.com/mbzuai-nlp/ChemLab}},
  note         = {Release 2.1.0}
}
```
