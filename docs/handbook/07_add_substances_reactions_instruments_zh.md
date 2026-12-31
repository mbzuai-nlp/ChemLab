# 添加物质、反应和仪器

[English](07_add_substances_reactions_instruments.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：让自己加的物质、反应和仪器在实验室里用起来。

*需要：下载好仪器数据的仓库（[第 1 页](01_first_ten_minutes_zh.md)）、Linux，不用显卡。看过[第 6 页](06_write_a_task_zh.md)更好，没看过也行。*

库里有 305 种物质、115 个反应、203 台仪器，总有你要的那一样没有。本页各加一个：柠檬酸、泡腾片冒泡的反应、一支温度计。所有东西都放在自己的一个文件夹 [`examples/my_lab/`](examples/my_lab/) 里，不改安装包。最后有一份[照着做的步骤](#添加你自己的)。

## 先跑起来

仍在 `ChemLab/chemlab` 目录里，虚拟环境已激活；本页的命令都在这里运行。第一行告诉程序新加的东西放在哪里，之后包里的每条命令都认得它们。柠檬酸和碳酸氢钠的干粉放在天平上，往里加水：

```bash
export CHEMLAB_ADDITIONS=$PWD/../docs/handbook/examples/my_lab
PYTHONPATH=. python $CHEMLAB_ADDITIONS/try_additions.py $CHEMLAB_ADDITIONS/scripts/fizz.sh
```

```text
...
ok: pipetted 10 mL from water into powder (t = 224.0 s, took 20 s)
ok: mt_xpr204e doors closed
234.0 s   26.8619 g
264.0 s   26.771 g
294.0 s   26.7304 g
324.0 s   26.7123 g
354.0 s   26.7043 g
384.0 s   26.7007 g
414.0 s   26.6991 g
```

瓶子越来越轻，因为二氧化碳跑掉了。这种酸和这个反应，库里原本都没有。

## 1. 物质

先查一下库里是不是已经有了（这条命令不看我们加的东西）：

```bash
env -u CHEMLAB_ADDITIONS python -c "from chemlab.world import substances as S; print([s for s in ('water', 'sodium_bicarbonate', 'citric_acid') if S.known(s)])"
```

```text
['water', 'sodium_bicarbonate']
```

一种物质有两条记录。第一条说它是什么（[`data/substances.json`](examples/my_lab/data/substances.json)，有删节）：

```json
"citric_acid": {
 "name_zh": "柠檬酸", "formula": "C6H8O7", "cas": "77-92-9",
 "molar_mass_kg_mol": 0.192123, "phase": "solid", "density_kg_m3": 1665.0,
 "source": "... density: PubChem CID 311, Density, HSDB: '1.665 g/cu cm at 20 °C' (CRC Handbook ...)",
 "ghs": {"hazard_codes": ["H319", "H335"], ...},
 "storage_class": "general"
}
```

第二条说它有什么性质（[`data/material_properties.json`](examples/my_lab/data/material_properties.json)）。这里是水中溶解度，每对数字是温度（K）和每千克水能溶多少千克：

```json
"water_solubility_kg_per_kg": {
 "value": [[283.15, 1.174], [293.15, 1.451], [303.15, 1.801], ...],
 "source": "PubChem CID 311, Solubility, HSDB: '54.0% w/w at 10 °C; 59.2% at 20 °C; ...' (The Merck Index, 2013, p. 416)"
}
```

单位一律用国际单位：千克、开尔文、立方米。要填哪些，看这种物质要做什么：

| 要让它 | 就填 |
|---|---|
| 装在瓶里、能称重 | `formula`、`molar_mass_kg_mol`、`phase`（25 °C 时的状态）、`density_kg_m3` |
| 溶于水 | `water_solubility_kg_per_kg`。不填，固体在水里就不溶，也就不会在水里反应 |
| 熔化 | `melting_point_K` |
| 挥发、沸腾、蒸馏 | `boiling_point_K`、`dhvap_J_mol`（汽化热） |
| 在水和有机液体之间分配 | `logP`（它有多偏爱有机相）；酸和碱还要 `acid_base` 和 `pKa` |
| 安全存放和取用 | `ghs`（全球统一标签制度 GHS 的危险性说明代码，如 H319 表示刺激眼睛）、`storage_class` |

**不知道就写 `null`，绝不猜。** 无水柠檬酸钠的密度没有查到，记录里就是 `null`，并写明原因。每个数字都要有别人也能打开的出处。

## 2. 反应

1 mol 柠檬酸与 3 mol 碳酸氢钠反应，放出 3 mol 二氧化碳（[`data/reactions.json`](examples/my_lab/data/reactions.json)，有删节）：

```json
"citric_acid_bicarbonate_fizz": {
 "equation": "C6H8O7(aq) + 3 NaHCO3(aq) -> Na3C6H5O7(aq) + 3 CO2(g) + 3 H2O",
 "reactants": {"citric_acid": 1, "sodium_bicarbonate": 3},
 "products": {"trisodium_citrate": 1, "carbon_dioxide": 3, "water": 3},
 "conditions": {"temperature_K": [273.15, 373.15], "requires_stirring": false, "catalyst": null, "phase": "aqueous"},
 "rate": {"level": 2, "time_constant_s": 30.0, "reference_temperature_K": 298.15, "q10": 2.0, "max_conversion": null},
 "enthalpy_J_per_mol": null,
 "sources": [{"item": "time constant 30 s at 25 °C, ...", "evidence": "assumption", "reference": "not measured: ..."}, ...]
}
```

反应不用谁去调用。哪只容器里反应物齐了、条件也满足，它就自己开始，跟着实验室时钟往前走。只有溶解的部分参与，所以干粉放多少年都没事。

**速率定律**决定快慢，一共五种，按手上有什么数据来选：

| `level` | 类型 | 要填 | 什么时候用 |
|:--:|---|---|---|
| 1 | 匀速，到时间就反应完 | `duration_s` | 几乎瞬间完成，比如酸碱中和 |
| 2 | 先快后慢：每过一个时间常数，剩下的再消耗 63 % | `reference_temperature_K` 下的 `time_constant_s`；`q10` 是温度每升 10 °C 快几倍 | 大概知道要多久 |
| 3 | 同上，也可以是两种反应物，速率来自实测（阿伦尼乌斯公式） | `order`、`A`、`Ea_J_mol` | 文献给了速率和活化能 |
| 4 | 光驱动 | `quantum_yield`、`absorber`、`wavelength_band_m` 等 | 光化学 |
| 5 | 电流驱动 | `n_electrons`、`faradaic_efficiency` 等 | 电解 |

我们用的是第 2 种。30 s 是假设，记录里也写明是假设。反应到平衡就停的，再加 `max_conversion`（最高转化率）或 `equilibrium_constant`。

**前面的读数对得上吗？** 实验室是 22 °C，时间常数是 30 s × 2^0.3 = 37 s，所以每过 30 s 应剩下 44 %。以 26.698 g 为最终重量，从天平读数算出还没跑掉的气体：0.164 g、0.073 g、0.032 g、0.014 g，每个都是前一个的 44 %。

### 证明它对

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/test_additions.py
```

```text
.............
----------------------------------------------------------------------
Ran 13 tests in ...

OK
```

其中四个是库里自带的测试（[`test_mass_balance.py`](../../chemlab/tests_world/test_mass_balance.py)），带上你加的内容再跑一遍：每个反应的原子数和质量都要守恒，纸面上算一次，容器里再算一次。其余的问化学上该有的结果：0.30 g 柠檬酸放出 0.206 g 气体，天平上正好少这么多；35 °C 时快一倍；碳酸氢钠不够就提前停；干粉不反应。

看看测试怎么抓错。把 `data/reactions.json` 里碳酸氢钠的 3 改成 2，再跑一遍。会有四项失败，最后一项说得最清楚：

```text
...
FAIL: test_every_template_balances (test_mass_balance.Templates.test_every_template_balances)
...
First list contains 2 additional elements.
First extra element 0:
('citric_acid_bicarbonate_fizz', 'mass', 0.360137, 0.44414000000000003)
```

360 g 变出了 444 g。记得改回 3。

只想用库里的守恒测试检查你的反应：`(cd tests_world && python -m unittest test_mass_balance.Templates)`。

**局限。** 填了 `enthalpy_J_per_mol` 才会记热量，而且只有在量热仪里才会让容器升温。普通密闭小瓶里的压力不计算：运行 `scripts/closed_vial.sh`，气体留在盖好的瓶里，什么事也没有。真瓶子可能会炸：在命令前面加上 `CHEMLAB_STRICT_PHYSICS=gas`，压力就会计算，这里约 7 bar，并算作一次事故。会放气的东西，千万不要密封。

## 3. 仪器

一支装在支架上的温度计：探头伸进敞口容器，屏幕显示温度。它是为本页虚构的，不对应任何厂家的产品。

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/try_additions.py $CHEMLAB_ADDITIONS/scripts/temperature.sh
```

```text
dip_thermometer - Dip thermometer on a stand (ChemLab handbook example)
...
state (2)   chemlab read dip_thermometer [SLOT ...]
  display.temperature_k  NUM(K, 223.15..573.15)|null
  power.enabled          BOOL  writable (chemlab write, or power.set)

class-level verbs   chemlab run dip_thermometer VERB ...
  on               switch it on
  off              switch it off
  measure          wait until the display stands still (at most 2 min) and give the temperature
...
ok: dip_thermometer is on
22.3 °C (stable after 5 s)
...
ok: placed warm_water at dip_thermometer:under_probe; warm_water is open (t = 197.0 s, took 15 s)
57.4 °C (stable after 25 s)
```

`describe`、`read`、拒绝时的提示、每次调用的记录，都是现成的，不用写。这台设备由四个文件组成，再用很短的第五个文件登记：

```mermaid
flowchart LR
  A["智能体：chemlab run ... measure"] --> C["commands.py<br/>它自己的命令"]
  C --> R["runtime.py<br/>设备怎样工作"]
  K["asset.contract.json<br/>能问什么、能看什么"] -.-> C
  K -.-> R
  W["探头下的容器"] --> B["bridge.py<br/>和物料世界的接口"] --> R
```

**设备说明文件**（[`asset.contract.json`](examples/my_lab/dip_thermometer/asset.contract.json)，仓库里也叫“合同”，contract）最先写。它列出部件、状态和能力（能让设备做什么），每一项都带单位和范围。里面最要紧的一个词是 `visibility`：

| 状态 | `visibility` | |
|---|---|---|
| `power.enabled` | `agent` | 开或关 |
| `display.temperature_k` | `agent` | 屏幕上的读数，每格 0.1 K |
| `probe.temperature_k` | `evaluator` | 真实温度。判分程序可以读，智能体永远读不到 |

这个文件很长，但不难写：拿我们这份去改。以 `_zh` 结尾的字段是说明文字，库里都写中文，你用别的语言也可以。缺什么，校验器会告诉你：

```bash
python ../skills/chemistry-lab-assets/scripts/asset_tool.py validate $CHEMLAB_ADDITIONS/dip_thermometer/asset.contract.json \
    --asset-root $CHEMLAB_ADDITIONS/dip_thermometer --check-files
```

```text
{
  "valid": true,
  "contract": ".../dip_thermometer/asset.contract.json",
  "errors": [],
  ...
```

它只检查这个文件写得对不对，不管设备能不能用。提示是英文的。

**设备程序**（[`runtime.py`](examples/my_lab/dip_thermometer/runtime.py)，94 行）决定设备怎样工作，核心是两个方法：

```python
def step(self, dt_s):
    """The lab clock moved on by dt_s."""
    tau = TAU_LIQUID_S if self.in_liquid else TAU_AIR_S
    self.probe_K += (self.medium_K - self.probe_K) * (1.0 - math.exp(-dt_s / tau))

def values(self):
    shown = round(self.probe_K - 273.15 + OFFSET_K, 1) + 273.15
    return {'power.enabled': self.powered, 'display.temperature_k': shown if self.powered else None, 'probe.temperature_k': self.probe_K}
```

探头要过一会儿才跟得上，屏幕有最小刻度，这一支还偏高 0.3 K。如果模型一放进去就显示真值，智能体学到的就是坏习惯。文件其余部分是 `Session` 类，按统一格式回答 `describe`、`read`、`invoke`、`write`，照抄即可。

**连接容器的程序**（[`bridge.py`](examples/my_lab/dip_thermometer/bridge.py)，18 行，bridge 是“桥”）让设备碰得到瓶子里的东西。它开出一个位置 `dip_thermometer:under_probe`，不收盖着盖子的瓶子，时钟每走一步之前，告诉设备探头现在泡在什么里。没有它，设备也能开机，只是碰不到你的样品。

**命令**（[`commands.py`](examples/my_lab/dip_thermometer/commands.py)，34 行）是智能体敲的那几个词。`measure` 会等到读数稳定。没有这个文件，`chemlab call dip_thermometer power.set --enabled true` 和 `chemlab read dip_thermometer` 照样能用。

第五个文件 [`instrument.json`](examples/my_lab/dip_thermometer/instrument.json) 告诉实验室怎样创建这台设备：

```json
{
 "name": "Dip thermometer on a stand", "brand": "ChemLab handbook", "model": "example", "domain": "example",
 "recipe": {"module": "dip_thermometer.runtime", "cls": "DipThermometerRuntime", "instance_in_ctor": true, "advance": "step_dt"},
 "adapter": "dip_thermometer.commands:DipThermometerCommands",
 "bridge": "dip_thermometer.bridge:DipThermometerBridge",
 "station": "bench"
}
```

`recipe` 说明怎样启动设备程序、怎样把时间传给它。文件夹的名字就是设备在命令里的名字。设好 `CHEMLAB_ADDITIONS` 以后，它和库里的仪器一样用：

```bash
python -m chemlab.gserve --only mt_xpr204e dip_thermometer --run 'chemlab run dip_thermometer on; chemlab run dip_thermometer measure'
```

```text
lab: 2 instruments, t = 150.0 s simulated, ready in ... s (run dir ...)
ok: dip_thermometer is on
22.3 °C (stable after 5 s)
```

题目里这样写：`'lab_config': lambda: C.world_config(['mt_xpr204e', 'dip_thermometer'])`。

### 证明它对

温度计的测试也在 `test_additions.py` 里：说明文件有效；过一个时间常数，探头走完 63 % 的温差；在实验室里读数和真值相差不到 0.5 °C；盖着的瓶子放不上去；真实温度对智能体不可见。

接真实设备用的是同一种说明文件，见[连接你的仪器](../connect_your_instrument_zh.md)。给机器人用的 3D 模型是另一回事，见[第 8 页](08_robots_zh.md)和[仪器页](../instruments_zh.md)。

## 添加你自己的

1. 把 `my_lab` 复制成自己的文件夹，告诉程序它在哪里：`export CHEMLAB_ADDITIONS=/path/to/my_lab`。
2. **物质。** 在 `data/substances.json` 里复制 `citric_acid` 那条记录，换个名字（小写字母加下划线，如 `tartaric_acid`），把每个数值和出处都换掉。再到 `data/material_properties.json` 用同一个名字加一条，要填什么看[第 1 节](#1-物质)的表。
3. **反应。** 在 `data/reactions.json` 里复制那条记录，改名，换掉方程式、计量数和速率。里面的每种物质，库里或你的文件里要有。
4. **仪器。** 复制 `dip_thermometer` 文件夹，新文件夹的名字就是仪器的名字。文件里的名字也要换：`grep -rl dip_thermometer my_thing | xargs sed -i 's/dip_thermometer/my_thing/g'`。然后依次改说明文件、设备程序、连接容器的程序、命令。
5. 看程序是否都找到了：`python -m chemlab.additions`。文件夹里哪里写错，会在这里指出，比如反应里用了一种谁也不认识的物质。
6. 试一试。物质：写进 `try_additions.py` 开头的 `POWDER`，再仿照 `scripts/fizz.sh` 写一段操作。仪器：`python -m chemlab.gserve --only my_thing --run 'chemlab describe my_thing'`。
7. 证明它对：把 `test_additions.py` 里的数字换成你的。库里自带的四个测试不用改，会自动检查你的反应。

```text
/path/to/my_lab
  task files     l4_two_bottles
  substances     citric_acid, disodium_tartrate, tartaric_acid, trisodium_citrate
  properties of  citric_acid, disodium_tartrate, tartaric_acid, trisodium_citrate
  reactions      citric_acid_bicarbonate_fizz, tartaric_fizz
  instruments    dip_thermometer, my_thing
```

这是我们用酒石酸做完第 2 到第 4 步之后，第 5 步的输出。我们的例子里用不到的，删掉就行。

## 加在安装包外面，还是里面

**外面**（本页的做法）。`CHEMLAB_ADDITIONS` 写明你的文件夹（有几个就用冒号隔开），每条命令都认得里面的东西。`git pull` 不会和你的文件冲突。名字和库里的重复、数值又不同，就会报错，不会不小心改掉库里的内容。

**里面**，适合想贡献回来的人。会动到这些文件：

| | 文件 |
|---|---|
| 物质 | `assets/reactions/substances.json` 和 `assets/reactions/material_properties.json`（两个都要加） |
| 反应 | 新建 `assets/reactions/world_template_patches_<名字>.json`：`{"add": {"<id>": {"set": { 那条记录 }}}}`，按文件名自动找到 |
| 说明文件 | 新建文件夹 `assets/<名字>/asset.contract.json`，自动找到 |
| 设备程序 | 在 `scripts/asset_runtime/` 新建文件；它的 recipe 写进 `chemlab/configs/host_recipes.json` 的 `RECIPES` |
| 放进默认实验室 | 在 `chemlab/configs/all203.json` 加一条；在 `chemlab/chemlab/world/layout.py` 的 `STATIONS` 里给它一个位置（不给，它就自己占一个房间） |
| 连接容器的程序 | 新建 `chemlab/chemlab/world/bridges_<名字>.py`，末尾写 `BRIDGES['<id>'] = 你的类` |
| 命令 | 你自己的命令程序（adapter），在上面那条配置里写明；或者归入现有 30 个类别之一，见 [COMPILE_GUIDE.md](../../chemlab/COMPILE_GUIDE.md) |

`assets/` 是下载来的，不在 git 里，改过的内容要自己留一份。然后跑库里的测试：

```bash
python -m unittest tests/test_substances_storage.py          # 在仓库根目录：格式、危害和存放数据
cd chemlab/tests_world
python -m unittest test_mass_balance.Templates test_mass_balance.KineticsSteps test_plugins_load
```

各用一秒左右，最后一行是 `OK`。

→ [机器人](08_robots_zh.md)
