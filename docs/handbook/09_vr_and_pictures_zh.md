# 走进实验室，给它拍照

[English](09_vr_and_pictures.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：戴上头显在实验室里走一圈，从柜子里拿出一个瓶子，把盖子拧开。之后用 Unreal Engine 给实验室拍照，再看一张图要花多少时间。

![戴着头显看到的画面：在分析实验室里拧开一个棕色瓶子的盖子](../media/figs/headset_open_bottle.webp)

*在头显里录的，地点是分析实验室。*

| 做什么 | 需要什么 | 时间 |
|---|---|---|
| [1. 检查文件](#1-检查文件) | 任何装了 Python 3.12 的电脑，2.3 GB 硬盘 | 下载 17 分钟，检查半分钟（实测） |
| [2. 戴上头显](#2-戴上头显) | 带 NVIDIA RTX 显卡的 Windows 电脑、Isaac Sim 6.0.1、Meta Quest 3 | 每个实验室先准备一次，约 7 分钟；以后启动不到一分钟 |
| [3. 自己写一条参观路线](#3-自己写一条参观路线) | 一个文本编辑器 | 几分钟 |
| [4. 用 Unreal 拍照](#4-用-unreal-拍照) | Linux、NVIDIA RTX 显卡、Unreal Engine 5.8 | 准备实验室的一角半分钟，两台小相机一次约 40 毫秒 |

这些房间就是[机器人](08_robots_zh.md)干活的那些房间。

## 1. 检查文件

**Windows。** 实验室要放在很短的路径下，因为 Windows 的路径最长 260 个字符，而里面最长的文件名已经有 156 个：

```bat
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab
cd ChemLab\vr
python -m venv env
env\Scripts\python -m pip install usd-core numpy pillow huggingface_hub
env\Scripts\hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir C:\chemlab
ren C:\chemlab\training_ground lab
```

**Linux。** 做过[第 1 页](01_first_ten_minutes_zh.md)的话，从第二段开始，在 `ChemLab` 目录里执行：

```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab && cd ChemLab
python3.12 -m venv .venv && source .venv/bin/activate && which python     # 必须以 ChemLab/.venv/bin/python 结尾
```
```bash
.venv/bin/python -m pip install usd-core numpy pillow huggingface_hub
.venv/bin/hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir ../labs
mv ../labs/training_ground lab
```

做过[机器人](08_robots_zh.md)那一页的第一部分，实验室就已经在了，只需要带 `pip` 的那一行。

`usd-core` 用来读 USD，房间就是这种格式的文件。要下载整个 `training_ground/`：房间会用到其中好几个文件夹里的部件，只有 `rooms/` 的话，下面的检查会发现少了关节。

现在检查。它把房间当成文件打开，不用仿真器，也不用显卡。这半分钟里它会用上电脑的全部处理器核。和别人共用机器时，先限制为八个：`export PXR_WORK_THREAD_LIMIT=8`（Windows：`set PXR_WORK_THREAD_LIMIT=8`）。Windows：

```bat
env\Scripts\python start_vr.py --check --lab lab2 --guide lab2_open_a_bottle --labs-dir C:\chemlab\lab
```

Linux：

```bash
cd vr
python start_vr.py --check --lab lab2 --guide lab2_open_a_bottle
```
```text
stage: .../rooms/l6/lab2v7phys/lab2v7phys_l6.usda
in it: {"prims": 192929, "rigid_bodies": 2189, "articulations": 85, "joints": 1272, "colliders": 86252, "screw_caps": 619, ...}
start spot icp_corner: (6.40, 15.15) m, looking -138 degrees: free
guide lab2_open_a_bottle: 6 steps, everything it points at is there
longest path of a layer: ... characters
check: ok
```

也就是说，这个房间里有 2,189 个能动的物体，1,272 个门、抽屉和把手的关节，619 个能拧下来的盖子。最后一行如果不是 `check: ok`，上面几行会写明缺了什么。

## 2. 戴上头显

除了电脑、头显和两个手柄，还需要：

- [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/)，按 NVIDIA 的条款自己安装。下面假设它在 `C:\isaacsim`。
- 电脑上装 Meta Horizon Link，用 USB 3 线或 Air Link 连接头显，并在它的设置（通用）里把它设为 *OpenXR runtime*。Isaac Sim 就是通过 OpenXR 这个接口找到头显的。

每个实验室先做一次准备，不用戴头显。Isaac Sim 会算好碰撞用的形状并保存下来，大约 7 分钟：

```bat
C:\isaacsim\python.bat start_vr.py --precook --lab lab2 --labs-dir C:\chemlab\lab
```

然后在头显里启动 Link，再运行：

```bat
C:\isaacsim\python.bat start_vr.py --lab lab2 --guide lab2_open_a_bottle --labs-dir C:\chemlab\lab
```

不到一分钟，你就站在分析实验室里了，跟着绿光走就行。如果头显里一直是黑的：在 Isaac Sim 里点 *Window*、*XR*、*Start VR*。

![参观路线的第一块提示牌](../../vr/guide/lab2_open_a_bottle_0.png)

路线有六站：走到天平前，拉开一扇玻璃门，走到柜子前，拿出棕色瓶子，两只手把盖子拧开，结束。我们的测试者走完用了三分钟。

### 你的手

| 操作 | 作用 |
|---|---|
| 握持键 | 抓住小白球碰到的东西，松开就放手 |
| 右摇杆 | 往上推：跳到指着的位置；左右推：转身 |
| 左摇杆 | 移动 |

- 一只手最多能拉 200 N，差不多是提起 20 kg 的力气，最多能拧 8 N·m。所以沉重的钢瓶搬不动，门开到头也就停了。
- 东西卡住了而你的手还在走，离开 35 cm 后它会从手里滑脱。
- **拧盖子：** 一只手拿住瓶子，另一只手掌心对着盖子，按住握持键，逆时针转，松开，转回来，再握。一共要转一圈又四分之一。盖子拧下来以后不能再拧回去。

### 换个实验室，换个位置

`--lab` 选房间，`--start` 选你站的位置：

| `--lab` | 房间 | `--start` |
|---|---|---|
| `lab1` | 合成 | `fume_hood`、`rotary_evaporator`、`balance` |
| `lab2` | 分析 | `icp_corner`、`balance`、`gas_chromatograph` |
| `lab3` | 材料 | `furnace`、`x_ray_diffractometer`、`ball_mill` |
| `lab4` | 光谱 | `raman_microscope`、`fluorescence`、`fume_hood` |
| `lab5` | 工艺与气体 | `pressure_reactor`、`spray_dryer`、`robot_arm` |

`--start-at X,Y,LOOKX,LOOKY` 可以站到任何地方，单位是米。`--no-xr` 不用头显，直接在桌面窗口里打开实验室。

### 画面不流畅

每次启动都会写一个 `vr/logs/vr_<时间>.log`，每五秒记一次帧率。在一台 RTX 5090（24 GB）的笔记本上，整个实验室都开着物理时每秒 36 帧；加上 `--no-physics` 是 68 到 72 帧，那样只能看、能走，不能拿东西。还有两个选项可以试：`--xr-res 0.8`（减少像素）和 `--xr-quality performance`。

## 3. 自己写一条参观路线

一条路线就是 `vr/guide/` 里的一个文本文件。下面这条在合成实验室，只有两站，存成 `vr/guide/my_first.json`：

```json
{
 "about": "My first guide: walk to the balance of the synthesis lab.",
 "lab": "lab1",
 "steps": [
  {"title": "Hello", "text": ["Follow the green light", "to the balance"], "log": "walk to the balance",
   "target": "/World/L6/Instruments/mt_xpr204e_01", "check": {"type": "near", "r": 1.2}},
  {"title": "Done", "text": ["Take the headset off to finish"], "log": "done",
   "target": null, "check": {"type": "none"}}
 ]
}
```

`target` 是绿光所在的地方，写房间里某样东西的名字。`check` 说明这一站怎样算完成：

| `type` | 什么时候算完成 |
|---|---|
| `near` | 你走到目标 `r` 米以内 |
| `joint_ge` | `prim` 的某个关节（`joints`）打开到 `value` 以上（单位米，转动的门用度） |
| `moved` | 物体 `body` 被带走了 `d` 米 |
| `cap_off` | 盖子 `cap` 拧下来了 |
| `none` | 最后一站 |

画提示牌，检查，然后就能去了（Windows 上把 `python` 换成 `env\Scripts\python`，第二行末尾再加 `--labs-dir C:\chemlab\lab`）：

```bash
python make_panels.py my_first
python start_vr.py --check --lab lab1 --guide my_first
```
```text
2 panels in .../vr/guide
...
guide my_first: 2 steps, everything it points at is there
...
check: ok
```

提示牌用 DejaVu Sans 字体，Windows 上用 Arial。要写中文，就另外指定一个：`--font FILE.ttf`。

## 4. 用 Unreal 拍照

*这是给机器人的相机用的，也可以拍静态图。上面的头显不用 Unreal。*

物理仿真器知道每个物体在哪。它把位置发给 Unreal Engine 5.8 里的一个小服务，每个相机拿回一张彩色图和一张深度图（每个点离相机多远）。两个程序可以在两台机器上。

```mermaid
flowchart LR
  A["实验室的一角<br/>USD 文件"] -- "导出、生成<br/>不用显卡" --> B["给 Unreal 的场景"]
  B -- "导入一次" --> C["渲染服务<br/>Unreal Engine 5.8"]
  D["仿真器<br/>或你的程序"] -- "每个物体的位置" --> C
  C -- "彩色图 + 深度图" --> D
```

**前一半不用显卡。** 它把分析实验室里放天平的那一角切出来，半径 2.5 m，并转换材质。在 Linux 上，进入 `ChemLab/render_ue5` 目录，激活第 1 部分的环境：

```bash
export LAB=$PWD/../lab                                 # 第 1 部分的实验室
python export_from_usd.py $LAB/rooms/l6/lab2v7phys/lab2v7phys_l6.usda out/balance \
    --center 23.2 2.7 --radius 2.5 --eye 21.9 3.9 1.7 --look 23.5 2.6 1.1
python build_ue_stage.py out/balance work/scenes/balance
python ue5_client.py out/balance/export.json --dry-run
```
```text
61 bodies -> out/balance/export.json
{
 "bodies": 61,
 "missing": [],
...
}
61 bodies, cameras {'scene': '848x480'}: ok
```

用八个处理器核，导出 5 秒，生成场景 11 秒，占 180 MB 硬盘。这两个程序也会用上全部处理器核，除非像第 1 部分那样设了 `PXR_WORK_THREAD_LIMIT`。`--center` 是这一角在地面上的中心，`--eye` 是相机的位置，`--look` 是它看的点，单位都是米。

**后一半要有 Unreal**，按 Epic Games 的许可自己获取，再建一个空的 C++ 工程，打开 *USD Importer* 和 *Python Editor Script Plugin* 两个插件：

```bash
export UE_ROOT=~/UnrealEngine UE_PROJECT=~/MyProject/MyProject.uproject
unreal/ue.sh plugin                                    # 编译我们的插件，约一分钟，只做一次
unreal/ue.sh import balance
unreal/ue.sh serve balance                             # 约 15 秒后开始应答
python ue5_client.py out/balance/export.json --out pictures
unreal/ue.sh stop
```

在自己的程序里用（在 `render_ue5/` 里启动）：

```python
from pxr import Usd
from export_from_usd import bodies_near, camera, packet
from ue5_client import Ue5Frames

stage = Usd.Stage.Open(".../rooms/l6/lab2v7phys/lab2v7phys_l6.usda")   # 或者仿真器手里的那个 stage
bodies = bodies_near(stage, (23.2, 2.7), 2.5)                          # 和上面是同一角
cameras = {"scene": camera((21.9, 3.9, 1.7), (23.5, 2.6, 1.1))}
renderer = Ue5Frames()
for step in range(100):
    ...                                                                # 你的物理仿真走一步
    out = renderer.render(packet(stage, bodies, cameras, step))        # 从 stage 里读出位置
    out["scene"]["rgb"], out["scene"]["depth"]                         # 深度的单位是毫米
```

- Unreal 在另一台机器上：`ssh -N -L 18990:127.0.0.1:18990 USER@RENDER_MACHINE`。服务只听本机的连接。
- 很多仿真器共用一个渲染服务：`python broker.py --port 18992 --upstream 127.0.0.1:18990` 会让它们排队。
- 每次请求，服务的内存增加约 5 MB。大约每 3,000 次重启一次，要 22 秒。
- 玻璃画成不透明的。

## 5. 一张图要花多少时间

| 画面 | 机器 | 时间 |
|---|---|---|
| 头显，整个实验室带物理 | RTX 5090 笔记本 | 每秒 36 帧 |
| 头显，`--no-physics` | 同上 | 每秒 68 到 72 帧 |
| Unreal，两台相机 424 x 240，彩色加深度 | 同上，经过 SSH 隧道 | 四张图一共 37 毫秒（中位数），每秒 23.8 次 |
| Unreal，一台相机 848 x 480 | 同上 | 94 毫秒，大部分花在隧道上 |
| Unreal，一台相机 1272 x 720 | 同上 | 195 毫秒，同样如此 |
| Unreal，32 个程序共用一个渲染服务 | 同上 | 合计每秒 12.7 次请求 |
| 机器人[训练](08_robots_zh.md#4-训练)时用的画面，640 x 480，纯色 | 训练机器上的一块显卡 | 每个房间第一张 5 到 35 秒，之后 0.01 到 0.03 秒 |

用 Unreal 时，瓶颈几乎不在显卡：只占 2.3 到 2.8 GB 显存，接一个程序时负载 13%。真正限制速度的是一个 CPU 核。它和 Isaac Sim 自带渲染器的公平对比，我们没有做过。

所以机器人训练时用简单的画面：一轮训练要画几千张。

## 6. 试过什么，没试过什么

- **头显：** 只试过分析实验室，一个人，用上面那台笔记本，文件是早一点的版本。公开的文件和另外四间实验室都通过了 `--check`，还没有人戴着头显进去过。如果你试了，欢迎[告诉我们](https://github.com/mbzuai-nlp/ChemLab/issues)结果。
- **Unreal：** 试过四个工作台，机器人拿瓶子时实时渲染。第 4 部分的那一角已经导出并生成，还没有导入过 Unreal。
- 整个实验室有 1,140 万个三角形，曾经用 138 秒导入 Unreal，速度没有测。

简短的说明和全部限制见 [`vr/README.md`](../../vr/README.md) 和 [`render_ue5/README.md`](../../render_ue5/README.md)。遇到问题看[出了问题怎么办](10_when_something_goes_wrong_zh.md)。
