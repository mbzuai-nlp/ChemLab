# 出了问题怎么办

[English](10_when_something_goes_wrong.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：屏幕上有一条报错，你想接着往下做。拿报错里的几个词在本页搜索。这里写的都是真实发生过的情况。

实验室自己的报错很多会带上办法，先看 `fix:` 开头的那一行。本页收的是没有这一行，或者这一行还不够用的情况。

[安装](#安装) · [打开实验室或题目](#打开实验室或题目) · [在实验室里](#在实验室里) · [自己写的题和自己加的东西](#自己写的题和自己加的东西) · [模型和训练](#模型和训练) · [机器人](#机器人) · [头显和拍照](#头显和拍照)

## 安装

**找不到 `python3.12`，或者 `python3.12 -m venv` 报错**（`ensurepip is not available`、`ensurepip ... returned non-zero exit status 1`）。系统自带的是别的版本，或者这个 Python 缺少创建虚拟环境的部分。下面都在 `ChemLab` 目录里做。

先试系统自己的 Python 3.12。终端里最先找到的 `python3.12` 可能是另一个，比如 uv 以前放进 `~/.local/bin` 的：

```bash
/usr/bin/python3.12 -m venv --clear .venv && source .venv/bin/activate && which python
```

还是不行，有两种办法。

有管理员权限，系统是 Ubuntu 24.04 或其他提供 Python 3.12 的版本：

```bash
sudo apt install python3.12-venv
rm -rf .venv
python3.12 -m venv .venv && source .venv/bin/activate && which python
```

没有管理员权限：用 uv（Astral 公司的一个小程序），它把 Python 3.12 装进你自己的目录：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --clear --seed --python 3.12 .venv && source .venv/bin/activate && which python
```

其中第一行把 uv 装进 `~/.local/bin`，并可能把这个目录写进你的 shell 启动文件。

无论哪种办法，最后一行都必须以 `ChemLab/.venv/bin/python` 结尾。然后回到第 1 页，从安装软件包的那一行接着做。

| 现象 | 原因 | 办法 |
|---|---|---|
| `which python` 显示的是别的目录，或者什么也没有 | 这个终端里没有激活虚拟环境 | 在 `ChemLab` 目录里 `source .venv/bin/activate`。在这之前不要安装任何东西 |
| `download_assets.py` 报 `httpx.DecodingError: brotli: ...` 或 `No module named ...` | 用的不是 `.venv` 里的 Python，或者软件包装到了别处 | 先 `.venv/bin/python -m pip install -r chemlab/requirements.txt`，再 `.venv/bin/python tools/download_assets.py --data-only`。写明路径，就不会弄错 |
| `A virtual environment already exists at: .venv` | 上次失败留下了一个目录，uv 不会直接覆盖 | 加 `--clear`，见上 |
| `Rate limited. Waiting 105.0s before retry` | Hugging Face 对不登录的访问，限制五分钟内能取多少个文件 | 等，它会自己继续。用 `hf auth login` 登录后限制会宽一些 |
| 下载中断了 | | 同一条命令再运行一次，已经下好的不会重来 |
| `a C compiler (cc, gcc or clang; or set CC) is needed once` | 小程序 `chemlab` 在第一次启动时编译 | Ubuntu、Debian：`sudo apt install gcc` |
| 启动时说沙箱缺少条件 | 这个 shell 用 Linux 内核的 Landlock 把自己关起来，内核 6.2 以上才有；`uname -r` 能看到版本 | 换新一点的内核。只是自己试试，可以加 `--no-sandbox`。让模型来做题时千万不要加，那样它能碰到你的文件 |

## 打开实验室或题目

| 现象 | 原因 | 办法 |
|---|---|---|
| `No module named chemlab.labtasks` | 目录不对 | 进入仓库里的 `chemlab/`，就是放着 `requirements.txt` 的那一层 |
| 出现 `skipped module l4_distill (... No module named 'numpy')` 之类的行 | 这个终端里没有激活虚拟环境 | 在 `ChemLab` 目录里 `source .venv/bin/activate` |
| `most tasks are left out, because the instruments' data are not here`，或 `the instruments' data are not here` | 仪器数据没有下载，或者没有下完 | 在 `ChemLab` 目录里 `python tools/download_assets.py --data-only` |
| `... assets is a link to ...` | `assets` 是指向别处的软链接，仪器的程序只读仓库里面的文件 | 放一个真实文件夹：把数据复制或下载到 `assets/` |
| `unknown task id 'l4_...'`、`no such task: l4_...` | 名字打错了 | `python -m chemlab.labtasks list --level 4` 会列出固定的题名，例如 `l4_identify_solid_1`。同一个名字加 1000 以上的编号就是练习版：`l4_identify_solid_s1000` |
| `this kind of task is kept for the tests, because it needs an instrument that no training task uses` | L4 里大约四分之一的题型没有练习版 | 后面的 `fix:` 列出了固定的几道，例如 `l4_acid_titration_1`；或者换一类题 |
| `a session (...) is already running in ...: stop it first` | 这个目录里还开着上一道题 | `python -m chemlab.labtasks session stop --dir 目录`，或换一个 `--dir` |
| `no session is running in ...` | 已经结束了：交过卷、停掉了，或者电脑重启过 | 重新打开 |

## 在实验室里

| 现象 | 原因 | 办法 |
|---|---|---|
| `error[refused/NOT_AT_STATION]` | 机器人站在别处 | `chemlab robot goto 工位`，报错里写了去哪里。自己加的仪器：`chemlab robot goto room:名字` |
| `error[refused/CAPPED]` | 瓶子盖着 | 先放下，`chemlab robot uncap 瓶子`，再拿起来 |
| `error[refused/HELD]` | 要开的瓶子正拿在手里 | 先放下 |
| `error[refused/GRIPPER_FULL]` | 手里有东西。开盖、开门、用移液器、拿东西，都要空手 | 先放下；`chemlab robot status` 会说手里是什么 |
| 天平上 `error[refused/DOOR_CLOSED]` | 防风门关着 | `chemlab run mt_xpr204e door open` |
| 柜子或冰箱 `error[refused/DOOR_SHUT]` | 柜门关着 | 空手 `chemlab robot open-door 名字` |
| `error[refused/UNSTABLE]: the reading ... is not stable` | 防风门开着，或刚放上东西，或样品正在挥发 | 关门，等半分钟再称。会挥发的液体装在盖好的瓶子里称，或者 `weigh` 不加 `--stable` |
| `error[refused/BUSY]` | 仪器还在测 | `chemlab wait job-1`，或者停掉它 |
| `error[usage/NO_ROBOT]` | 这个实验室是用 `gserve` 开的，里面只有仪器 | 用 `labtasks session` 打开一道题 |
| `error[refused/HEATING_OFF]` | 设定值给了，加热没打开，这样永远热不起来 | `chemlab run 仪器 heat on`，再 `wait-temp` |
| `chemlab call` 报 `error[refused/INVALID_ARGUMENT]` | 参数名或数值不对，报错里写了是哪一个 | 照抄 `chemlab help 仪器 功能` 里的写法，注意大小写：`--temperature_k`、`--pressure_Pa` |
| `python3: Permission denied`、`curl: Permission denied`、`/tmp/x: Permission denied` | 实验室的 shell 里只有 bash 和文本工具，没有网络，也只有一个目录能写 | 计算用 `jq`、`awk`、`bc`；文件写在进来时所在的目录 |
| `the lab-time budget of this task (6:00:00) is used up; nothing was sent. Submit.` | 每道题的实验室时间有上限 | 交卷：`session check`。下次让两件事同时进行 |
| `chemlab wait 8h` 在你的钟上要几分钟 | 敞口的容器要一秒一秒地算。没什么事的一小时只要 0.1 秒，烧杯在挥发的一小时要半分钟 | 等。盖好的容器快得多 |
| 结果明明对，题目还是没过，有一行 `FAIL no safety violation or spill` | 一次事故就够了，哪怕当时的回复没有提 | `chemlab safety` 列出哪些算事故；最常见的是在通风柜外面打开了有毒的瓶子 |

## 自己写的题和自己加的东西

| 现象 | 原因 | 办法 |
|---|---|---|
| 自己写的题报 `no such task: l4_...` 或 `unknown task id 'l4_...'` | 这个终端不知道你的文件夹在哪 | `export CHEMLAB_ADDITIONS=/path/to/my_lab`，每个新终端都要；`python -m chemlab.additions` 会列出它在那里找到了什么（[写一道题](06_write_a_task_zh.md)） |
| 无论什么命令都报错，末尾写着 `(set in CHEMLAB_ADDITIONS)` | 你的文件夹里有错，这句话写明了是哪个文件、错在哪 | 改好后用 `python -m chemlab.additions` 再检查一遍。想先不用自己的文件夹：`unset CHEMLAB_ADDITIONS` |
| `labtasks: skipped module l4_... (SyntaxError: ... line 81)`，接着是 `no such task` | 题目文件的 Python 写错了，读不进来 | 改它指出的那一行，再用 `python -m chemlab.additions` 检查 |
| `the task cannot set up its lab: the lab has no vessel type '...' (did you mean ...?)` | 容器型号的名字打错了 | 报错里有最接近的名字，还有文件名和行号。全部型号在 `assets/labware/catalog.json` |
| PASS 和 FAIL 几行下面写着 `the script ended with exit code ...; its last error line: ...` | 解法脚本中途断了，那些 FAIL 只是后果 | 改脚本。它输出过的全部内容在下一行指出的 `transcript.json` 里 |
| `the reaction ... names the substance ..., which the lab does not know` | 名字打错了，或者这种物质是新的，还没有记录 | 报错里会提示最接近的名字。新物质的加法见[添加物质、反应和仪器](07_add_substances_reactions_instruments_zh.md) |
| 自己加的固体不溶解，也不反应 | 记录里没有 `water_solubility_kg_per_kg`，只有溶解的部分才反应 | 补上溶解度和出处（[添加物质、反应和仪器](07_add_substances_reactions_instruments_zh.md)） |
| 脚本被拒绝后还接着跑，或者第一次被拒绝就停 | 开头写了 `set -e` 就停，没写就继续 | 二选一。参考解法应该停 |

## 模型和训练

| 现象 | 原因 | 办法 |
|---|---|---|
| `rl.play` 报 `the model server at ... does not answer: ... Connection refused` | 地址写错，或者服务还在加载模型 | 地址以 `/v1` 结尾。等服务提示就绪，再跑同一条命令；这次一道题都没做 |
| `the model never sent a command: five answers without a call of a tool` | 模型只说话：服务没有把它的文字解析成工具调用 | 启动服务时写对 `--tool-call-parser`（[接入你自己的智能体](04_run_your_own_agent_zh.md)）；vLLM 还要加 `--enable-auto-tool-choice` |
| 一组题全是 “not solved”，`--out` 文件里每行都有 `error` | 出故障的是模型服务或电脑，不是模型 | 修好后重跑同一条命令，只会重做这些题 |
| 第二次跑 `rl.play` 立刻结束，什么也没做 | 这些题已经在 `--out` 文件里 | 每道题再做一次就写 `--tries 2`；或者换一个 `--out` 文件 |
| 同一个模型跑两次，数字不一样 | 偶然因素：20 道题时上下可以差 21 个百分点 | 多做几道题 |
| `task l5_aspirin is in split test_l5; only ('train', 'dev') are served` | 训练用的服务不给测试题 | 测试题用 `rl.play` 做，训练用 `train` |
| `tests/run_all.sh` 最后一行是 `4 passed, 14 left out (LAB_PY, VERL_PY not set)` | 大部分没有测到：这些测试需要实验室的 Python 和 veRL 的 Python | 填好 `settings.sh`（[训练语言智能体](05_train_a_language_agent_zh.md#5-启动训练)），最后一行就会是 `all 18 passed` |
| `RAY_TMPDIR=... is too long (51 letters, at most 37)` | Ray 在这个目录里放套接字文件，路径要短 | `RAY_TMPDIR=/tmp/chemlab_ray` |
| `Something already answers on port 18911: choose another ENV_PORT.` | 另有训练在跑，或上次的服务没停 | 停掉它，或 `ENV_PORT=18913` |
| `GPUS=0: the training needs an even number of cards` | 两张卡合做一条长样本 | `GPUS=0,1`；只有一张卡用 `./small.sh` |
| `main_ppo.py: error: unrecognized arguments: ...` | `--cfg job` 写在了其他选项前面 | 把 `--cfg job` 放到最后 |
| `install.sh` 好像停在 `causal-conv1d` | 正在编译，我们这里 14 分钟，机器忙时可能 40 分钟 | 等 |

## 机器人

| 现象 | 原因 | 办法 |
|---|---|---|
| `the lab of the simulators is not there: ...`，或 `FileNotFoundError: ... lab/textworld/Chemistry-Sim/chemlab` | 实验室要单独下载，程序在约定的位置没找到 | 放到 `ChemLab/lab`；放在别处就 `export CHEMLAB_LAB=/path/to/lab`。`python rua/where.py` 会说找到了什么 |
| 动作编号和手册上不一样，最后还有 `next places: 3 steps asked differ from the task's list` | 启动假机器人时少了那串设置，一项实验拆成哪些动作由它们决定 | 用[机器人](08_robots_zh.md)那一页的 `standin`，带上 `HOST2_...` 那些设置。真的仿真器不用管，`host_up.sh` 会设好 |
| 反复出现 `No module named 'torch'`，但程序照常往下走 | 有一部分只给真仿真器用，它在找 PyTorch | 不用管 |
| 每个动作都是 `OK`，`score` 却只有 0.2（或 0） | `score` 是整项实验的分，而实验的大部分还没做 | 看 `labtask.json` 里每个动作的 `verdict` |
| 模型下一次的提示里有 `[refused, nothing ran] ...` | 回答里没有写完整的 Python 代码块，或者导入了 `math`、`numpy` 以外的东西 | 这一行后面写了是哪一种。可以把自带的 `example_reply.txt` 给模型看 |
| `host_up.sh: RL_ROOT is not set` | 仿真器不知道往哪里写文件 | `export RL_ROOT=/path/to/a/new/folder` |
| `host_up.sh` 十分钟没有任何输出 | 第一次打开房间，Isaac Sim 在准备形状，只做一次 | 等。以后打开要两到五分钟。状态在 `$RL_ROOT/logs/start_slot1.json` |
| 测试自己的机器人时报 `assert ('unitree_g1d_dex3', ..., 'my_robot') == ...` | 名字还差一处没有加 | `rua/host2/manual.py` 的 `TWO_HANDED` 也要加 |
| 机器人的测试报 `No module named 'isaaclab'` | H2 Plus 的测试要加载 Isaac Lab | 用 Isaac Sim 的 Python 跑；登记表的测试用什么 Python 都行 |

## 头显和拍照

| 现象 | 原因 | 办法 |
|---|---|---|
| 下载时显示 `Rate limited. Waiting 154.0s before retry` | Hugging Face 对不登录的访问限速，而实验室有约 7,000 个文件 | 它会自己继续。中断了就把同一条命令再运行一次，已经下好的不会重来。`hf auth login` 登录后限制会宽一些 |
| `the labs were not found (looked for rooms/l6 in: ...)` | `--labs-dir` 指错了文件夹 | 指向里面有 `rooms/` 的那个文件夹 |
| `PROBLEM guide step 2: no joint door_left_joint in ...`，或 `PROBLEM missing file: ...` | `training_ground/` 只下载了一部分 | 下载整个文件夹，房间会用到其他文件夹里的部件 |
| `Isaac Sim is missing in this python` | 用普通的 Python 启动了 `start_vr.py` | 用 `C:\isaacsim\python.bat start_vr.py ...`。普通 Python 只能做 `--check` |
| `make_panels.py` 报 `OSError: cannot open resource` | 这台电脑既没有 DejaVu Sans 也没有 Arial 字体 | `--font FILE.ttf` |
| `no renderer at 127.0.0.1:18990: ... Connection refused` | 渲染服务没开，或者还没准备好 | 看 `unreal/ue.sh status`；`serve` 之后约 15 秒才应答。服务在另一台机器上的话，看 SSH 隧道开了没有 |
| `UE_ROOT: set UE_ROOT to the folder that holds Engine/` | 脚本不知道你的 Unreal 在哪 | `export UE_ROOT=... UE_PROJECT=...` |

## 这里没有？

提一个 [issue](https://github.com/mbzuai-nlp/ChemLab/issues)。带上这些最有用：命令、完整的回复（包括 `request:` 那一行）、你的系统。`chemlab log --last 20 --full` 会打印最近的命令和回复。
