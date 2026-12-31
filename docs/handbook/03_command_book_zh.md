# 命令手册

[English](03_command_book.md) · **中文** · [手册目录](README_zh.md)

这一页的目标：你想在实验室里做某件事，在这里找到命令和真实的回复。这页用来查，不用从头读到尾。

[例子用到的实验室](#例子用到的实验室) · [有什么](#有什么) · [怎么用](#怎么用) · [设定](#设定) · [测量](#启动等待看结果) · [谱图](#光谱和色谱图) · [时间](#让时间过去) · [搬运](#搬运) · [倒和移液](#开盖倒移液) · [称量](#称量) · [报告和脚本](#写报告在脚本里用回复) · [过滤](#过滤) · [分液](#分液) · [气体](#气体) · [按键和屏幕](#按键和屏幕) · [回看](#回看) · [题目和实验室](#题目和实验室从外面操作) · [仪器种类](#各类仪器的动作)

## 例子用到的实验室

下面每个例子都是在这七间实验室之一里输入的，例子上方写着是哪一间。打开同一间，就能得到同样的回复。

| 实验室 | 打开它的题 | 里面有什么 |
|---|---|---|
| **A** | `l4_hotplate_recrystallization_s1000` | 加热板、天平、烘箱、熔点仪、通风柜、真空泵、反应工作站 |
| **B** | `l4_filter_recovery_s1000` | 和 A 一样，少一台加热板；烧瓶里有等着过滤的晶体 |
| **C** | `l4_acid_base_extraction_s1000` | 通风柜、分液漏斗、两种互不相溶的液体 |
| **D** | `l4_air_stripping_s1000` | 钢瓶、气体流量控制器、气相色谱仪 |
| **E** | `l4_identify_solid_s1000` | 红外光谱仪、熔点仪、气相色谱仪、天平 |
| **F** | `l6_lab1_gc_monitored_ester` | 一间完整的实验室，柜子有门 |
| **G** | `l4_liquid_identity_s1000` | 第 1 页的那间：密度计、折射仪 |

打开一间，在里面做，做完丢掉。在 `chemlab/` 目录里，先激活虚拟环境：

```bash
python -m chemlab.labtasks session start l4_hotplate_recrystallization_s1000 --dir build/book
while read -er -p 'lab> ' c; do history -s "$c"; python -m chemlab.labtasks session cmd --dir build/book -- "$c" </dev/null; done
python -m chemlab.labtasks session stop --dir build/book
```

中间那一行给你一个通往实验室的提示符。例子里 `$` 后面的内容就在那里输入，按上箭头找回上一条命令，按 Ctrl-D 离开。每条回复末尾都有一行 `[exit 0 | lab time ...]`，这里省略了；`...` 表示省略了几行。

写着**实验室 A**，意思是刚打开的 A，命令从上到下依次输入。写着**接着上面的实验室 A**，就从上一段停下的地方继续。

不需要机器人和瓶子的话，这样更快，直接就有提示符，用 `exit` 离开：

```bash
python -m chemlab.gserve --only ika_plate_rctdigital mt_xpr204e --shell
```

`chemlab help` 列出所有命令，`chemlab robot` 列出机器人会做的事。

## 有什么

在**实验室 A** 里：

```console
$ chemlab list
7 instruments, t = 150.0 s (simulated)

ID                              DOMAIN           NAME
binder_vd56                     metrology        Vacuum drying oven - BINDER VD 56  [panel]
esco_efa5uduvw                  facility         Chemical fume hood - Esco Lifesciences Frontier Acela EFA-5UDUVW-9  [panel]
ika_plate_rctdigital            metrology        Magnetic hotplate stirrer - IKA Plate RCT digital  [panel]
...
```

第一列是命令里用的名字。

```console
$ chemlab list --inventory storage | grep -i toluene
  toluene_2_5l           flammables_cabinet:S2-01           cap on   liquid ~2500 mL              toluene 2.5 L (>= 99.5 %)
```

每个容器一行：名字、位置、盖没盖、看上去怎样、标签。不写工位就列出整个实验室。

```console
$ chemlab robot stations
bench      the robot bench: two-tier shelf, work pad, analytical balances, hotplate stirrer, Quantos, vial rack, desiccator
fume_hood  the fume hood (Esco Frontier Acela) and the synthesis instruments run in it; ice bath, filtration line
workup     drying and separation: vacuum oven, drying oven, centrifuge, freeze dryer, concentrator, ultrasonic bath, orbital shaker
...
$ chemlab robot look bench_pad
bench_pad (bench): work surface at the bench (R1, R2: cork rings for round-bottom flasks)
  P1             (free)
  P2             (free)
...
```

`look` 后面可以是位置、容器或仪器。对仪器，它会说明样品从哪里放进去。

## 怎么用

| 想知道 | 命令 |
|---|---|
| 这台仪器有哪些动作？ | `chemlab run mt_xpr204e` |
| 这个动作怎么写？ | `chemlab help mt_xpr204e door` |
| 它的全部功能和全部状态值 | `chemlab describe mt_xpr204e` |
| 其中某个功能的完整说明 | `chemlab help mt_mp70 acquisition.start` |
| 按键和屏幕 | `chemlab help ika_plate_rctdigital panel` |

**实验室 A**：

```console
$ chemlab help ika_plate_rctdigital set-temp
usage: chemlab run ika_plate_rctdigital set-temp TEMP [--wait] [--max TIME]

set the temperature set point

arguments:
  TEMP           set point, e.g. 80C, 353.15K or 176F (a bare number is °C)
...
```

## 设定

**实验室 A**：

```console
$ chemlab run binder_vd56 power on
ok: binder_vd56 switched on
$ chemlab run ika_plate_rctdigital set-temp 80C
ok: set point 80.0 °C (was 25.0 °C); now 22.0 °C
note: heating is off - start it with `chemlab run ika_plate_rctdigital heat on`.
$ chemlab run ika_plate_rctdigital heat on
ok: ika_plate_rctdigital heating on (set point 80.0 °C, now 22.0 °C)
$ chemlab run ika_plate_rctdigital stir 300rpm
ok: ika_plate_rctdigital stirring at 300 rpm
```

数值带单位：`80C`、`353.15K`、`2mL`、`50uL`、`300rpm`、`200mbar`、`5min`。设定和打开是两件事，和真的加热板一样。

方法就是一次给好几个设定，写成 `名字=数值`。下面这个方法把样品从 110 °C 加热到 130 °C，每分钟升 1 °C，看它在哪里熔化：

```console
$ chemlab run mt_mp70 method start=110C end=130C rate=1K/min criterion=transmission
ok: method of mt_mp70 set: method.configure {"method_id": "chemlab", "start_k": 383.15, "end_k": 403.15, "ramp_k_s": 0.0166667, "criterion": "transmission"}; method.select {"method_id": "chemlab"}
```

只看会发生什么，不真的做：

```console
$ chemlab run ika_plate_rctdigital set-temp 90C --dry-run
dry-run (nothing was sent to ika_plate_rctdigital):
  1. set the set point to 90.0 °C -> heating.set_temperature {"temperature_k": 363.15}
checks passed: set point within 0.0 °C..310.0 °C; power on; below the safety limit
```

门、盖子、通风柜的推拉窗：

```console
$ chemlab run mt_xpr204e door open
ok: mt_xpr204e doors opened
...
$ chemlab run esco_efa5uduvw sash safe
ok: esco_efa5uduvw sash at 457 mm (safe) (was 0 mm)
```

没有现成动作的设定，用仪器自己的功能来设，单位按它的数据表；或者直接写入一个值：

```console
$ chemlab call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
ok: binder_vd56 pressure.set_setpoint (succeeded, t = 150.0 s)
...
$ chemlab write binder_vd56 thermal.target_k 333.15
ok: binder_vd56 thermal.target_k = 333.15 (t = 150.0 s)
```

参数名照抄 `chemlab help 仪器 功能` 里的写法，大小写也要一致。

## 启动、等待、看结果

一步做完。**实验室 G**，密度计里还留着上一位用户的样品：

```console
$ chemlab run antonpaar_dma5002 measure --wait
measured on antonpaar_dma5002 after 30 s of waiting:
antonpaar_dma5002 result:
  density = 0.78930 g/cm³   temperature=20.0 °C, bubble_warning=false
```

当作 job 启动，中间去做别的。**实验室 A**：

```console
$ chemlab run mt_mp70 method start=110C end=130C rate=1K/min criterion=transmission
ok: method of mt_mp70 set: method.configure {"method_id": "chemlab", "start_k": 383.15, "end_k": 403.15, "ramp_k_s": 0.0166667, "criterion": "transmission"}; method.select {"method_id": "chemlab"}
$ chemlab run mt_mp70 measure
started job-1: measure on mt_mp70
follow it: chemlab status job-1 | chemlab wait job-1 | chemlab cancel job-1; then `chemlab run mt_mp70 result`
$ chemlab wait 5min
t = 150.0 s -> 450.0 s (waited 300 s)
$ chemlab status job-1
job-1 measure on mt_mp70: running (mt_mp70, started at t = 150.0 s, now t = 450.0 s)
  cycle.phase = "running"
$ chemlab wait job-1
job-1 succeeded after 16 min 43 s of waiting (t = 1453.0 s)
  cycle.phase = "succeeded"
$ chemlab run mt_mp70 result
mt_mp70 result:
  clear point (channel 1) = 123.1 °C   onset=121.7 °C   [the lab's benzoic acid check standard]
...
```

`chemlab cancel job-1` 提前停掉它。只写 `chemlab status`，会列出你的所有 job。用 `call` 启动的长功能叫 operation，编号 `op-1`，跟踪办法相同。

等温度到位，或者随时看一眼仪器：

```console
$ chemlab run ika_plate_rctdigital set-temp 80C
ok: set point 80.0 °C (was 25.0 °C); now 21.6 °C
...
$ chemlab run ika_plate_rctdigital heat on
ok: ika_plate_rctdigital heating on (set point 80.0 °C, now 21.6 °C)
$ chemlab run ika_plate_rctdigital wait-temp
reached 79.9 °C (target 80.0 °C ± 1.00 K) after 65 s of waiting (t = 1518 s)
$ chemlab run ika_plate_rctdigital status
ika_plate_rctdigital (temperature control) at t = 1518.0 s
  79.9 °C (set point 80.0 °C)
  heating on; safety limit 370.0 °C; stirring off
$ chemlab read binder_vd56 thermal.target_k door.angle_rad
binder_vd56 at t = 1518.0 s (state revision 4)
  door.angle_rad   = 0.0 rad
  thermal.target_k = 304.15 K  (= 31.0 °C)
```

`read` 后面不写名字，就显示这台仪器的全部值。

## 光谱和色谱图

谱图有专门的动作。屏幕上只给出峰，文件里有每一个点。

红外光谱能看出一种物质含有哪些官能团。**实验室 E**：取一点未知粉末，测它的光谱：

```console
$ chemlab robot uncap unknown_667
ok: unknown_667 is open; its cap lies next to it (t = 652.0 s, took 12 s)
$ chemlab robot pick unknown_667
ok: holding unknown_667 (from vial_rack_bench:A12); unknown_667 is open (t = 667.0 s, took 15 s)
$ chemlab robot goto analysis
ok: at the analysis (drove 14 s from the bench), holding unknown_667 (t = 681.0 s, took 14 s)
$ chemlab run jasco_ftir4700 power on
ok: jasco_ftir4700 switched on
$ chemlab run jasco_ftir4700 blank
job-1: background
job-1 succeeded after 20 s of waiting (t = 701.0 s)
...
$ chemlab run jasco_ftir4700 open lid
ok: jasco_ftir4700 lid opened
$ chemlab robot place jasco_ftir4700:atr
ok: placed unknown_667 at jasco_ftir4700:atr; a drop of unknown_667 is on the ATR crystal as sample unknown_667 (`chemlab call jasco_ftir4700 sample.load --sample_id unknown_667`); unknown_667 is open (t = 716.0 s, took 15 s)
$ chemlab run jasco_ftir4700 load unknown_667
ok: unknown_667 loaded into jasco_ftir4700
$ chemlab run jasco_ftir4700 close lid
ok: jasco_ftir4700 lid closed
$ chemlab run jasco_ftir4700 measure
job-2: measurement
job-2 succeeded after 20 s of waiting (t = 736.0 s)
...
$ chemlab run jasco_ftir4700 spectrum --save-to ir.json
jasco_ftir4700 spectrum: 833 points, wavenumber from 672 cm-1 to 4000 cm-1
  maximum absorbance 1 at 1184 cm-1; minimum 0 at 3396 cm-1
  measurement.spectrum.reported_mode = "absorbance"
  measurement.spectrum.resolution_m_inv = 400.0
saved the full record to ir.json (in your work dir)
```

`blank` 先测空白背景，之后每次测量都会自动扣除。

气相色谱仪（GC）用来分离混合物：每种易挥发的物质在不同的时间流出一根细长的管子，也就是色谱柱，各出一个峰。色谱柱放在柱温箱里。**实验室 D**：有一瓶水，里面有微量溶剂，取一点装进小瓶，盖好，进样：

```console
$ chemlab robot goto storage
ok: at the storage (drove 12 s from the bench) (t = 652.0 s, took 12 s)
$ chemlab robot pick vial_2ml_1
ok: holding vial_2ml_1 (from vial_2ml_tray:V1); vial_2ml_1 is capped (t = 667.0 s, took 15 s)
$ chemlab robot goto fume_hood
ok: at the fume_hood (drove 14 s from the storage), holding vial_2ml_1 (t = 681.0 s, took 14 s)
$ chemlab robot place hood_pad:P2
ok: placed vial_2ml_1 at hood_pad:P2; vial_2ml_1 is capped (t = 696.0 s, took 15 s)
$ chemlab robot uncap vial_2ml_1
ok: vial_2ml_1 is open; its cap lies next to it (t = 708.0 s, took 12 s)
$ chemlab robot uncap wash_water
ok: wash_water is open; its cap lies next to it (t = 720.0 s, took 12 s)
$ chemlab robot pipette --from wash_water --to vial_2ml_1 --volume 1mL
ok: pipetted 1 mL from wash_water into vial_2ml_1 (t = 740.0 s, took 20 s)
$ chemlab robot recap vial_2ml_1
ok: vial_2ml_1 is capped (t = 755.0 s, took 15 s)
$ chemlab robot pick vial_2ml_1
ok: holding vial_2ml_1 (from hood_pad:P2); vial_2ml_1 is capped (t = 770.0 s, took 15 s)
$ chemlab robot goto analysis
ok: at the analysis (drove 16 s from the fume_hood), holding vial_2ml_1 (t = 786.0 s, took 16 s)
$ chemlab run agilent_gc8890b open
ok: agilent_gc8890b lid opened
$ chemlab robot place agilent_gc8890b:vial
ok: placed vial_2ml_1 at agilent_gc8890b:vial; the GC knows this vial as sample vial_2ml_1 (`chemlab call agilent_gc8890b sample.load --sample_id vial_2ml_1`); vial_2ml_1 is capped (t = 801.0 s, took 15 s)
$ chemlab run agilent_gc8890b method oven=40C:2min..200C@20C/min:0min inlet=250C split=50
ok: method of agilent_gc8890b set: oven=40C:2min..200C@20C/min:0min, inlet=250C, split=50
$ chemlab run agilent_gc8890b load vial_2ml_1
ok: vial_2ml_1 loaded into agilent_gc8890b
  steps: load vial_2ml_1; close the oven lid
$ chemlab run agilent_gc8890b run --wait-ready 30min
started job-1: agilent_gc8890b run (run.start)
follow it: chemlab status job-1 | chemlab wait job-1 | chemlab cancel job-1
$ chemlab wait job-1
job-1 succeeded after 10 min 00 s of waiting (t = 1486.0 s)
  the run finished after 600.0 s (gc.run = null); its result: `chemlab run agilent_gc8890b chromatogram`
$ chemlab run agilent_gc8890b chromatogram
agilent_gc8890b chromatogram: complete, 599 points, signal_A from 1.0 to 599.0
  peaks (from the instrument; position = time, s):
    #    position     area           height         label
    1    367.7        4.174e-10      2.397e-10
  gc.last_run.sample_id = "vial_2ml_1"
  gc.last_run.elapsed_s = 600.0
  gc.last_run.aborted = false
```

方法的意思是：柱温箱在 40 °C 保持 2 分钟，然后每分钟升 20 °C，升到 200 °C。

## 让时间过去

**实验室 A**：

```console
$ chemlab time
t = 150.000 s (simulated)
$ chemlab wait 90
t = 150.0 s -> 240.0 s (waited 90 s)
$ chemlab wait 1.5h
t = 240.0 s -> 5640.0 s (waited 5400 s)
```

不带单位的数字是秒。shell 里的 `sleep` 对实验室不起作用。`chemlab wait job-1 --max 5min` 等一个 job，但最多等这么久。

## 搬运

**实验室 A**：

```console
$ chemlab robot status
robot at the bench, gripper empty; t = 150.0 s
$ chemlab robot goto storage
ok: at the storage (drove 12 s from the bench) (t = 162.0 s, took 12 s)
$ chemlab robot pick beaker_100ml_1
ok: holding beaker_100ml_1 (from glassware_cabinet:G1) (t = 177.0 s, took 15 s)
$ chemlab robot goto bench
ok: at the bench (drove 12 s from the storage), holding beaker_100ml_1 (t = 189.0 s, took 12 s)
$ chemlab robot place bench_pad:P1
ok: placed beaker_100ml_1 at bench_pad:P1 (t = 204.0 s, took 15 s)
```

目标写成 `地方:位置` 或 `仪器:插槽`，例如 `mt_xpr204e:pan`、`agilent_gc8890b:vial`、`binder_vd56:shelf_1`、`ice_bath:A`。圆底烧瓶只能放在软木圈上，也就是台面的 `R1` 和 `R2`。

## 开盖、倒、移液

**接着上面的实验室 A**，烧杯已经在台面上：

```console
$ chemlab robot uncap acetone_500ml
ok: acetone_500ml is open; its cap lies next to it (t = 216.0 s, took 12 s)
$ chemlab robot pick acetone_500ml
ok: holding acetone_500ml (from bench_shelf:T1-03); acetone_500ml is open (t = 231.0 s, took 15 s)
$ chemlab robot pour --to beaker_100ml_1 --volume 40mL
ok: poured 40 mL from acetone_500ml into beaker_100ml_1 (t = 259.2 s, took 28 s)
$ chemlab robot place bench_shelf:T1-03
ok: placed acetone_500ml at bench_shelf:T1-03; acetone_500ml is open (t = 274.2 s, took 15 s)
$ chemlab robot recap acetone_500ml
ok: acetone_500ml is capped (t = 289.2 s, took 15 s)
```

顺序很重要：立着的时候开盖，拿起来，倒，放下，盖好。`--all` 把瓶子倒空，`--mass 10g` 倒干粉。

| 要做的事 | 命令 | 准不准 | 在哪里试 |
|---|---|---|---|
| 倒液体 | `chemlab robot pour --to beaker_100ml_1 --volume 40mL` | 靠眼睛，差百分之几 | 实验室 A |
| 移液，0.1 到 10 mL | `chemlab robot pipette --from wash_water --to vial_2ml_1 --volume 1mL` | 准 | 实验室 D |
| 加到刻度线 | `chemlab robot fill-to-mark digitube_1 --mark 25mL` | 准，用手里的瓶子加 | `l4_acid_insoluble_s1000` |
| 用药匙取固体 | `chemlab robot scrape --from khp_primary_std --to watch_glass_1 --mass 500mg` | 大概，要称 | 实验室 A |
| 摇匀 | `chemlab robot swirl slurry_781 --time 20s` | | 实验室 B |

用移液器时，两个容器都要开着盖立好，手要空着。

五间完整的实验室里，柜子有门，开门也要空着手。**实验室 F**：

```console
$ chemlab robot goto storage
ok: at the storage: the robot walks to the station of each thing it works on here (it stands at pads_bench) (t = 640.0 s, took 0 s)
$ chemlab robot open-door acids_cabinet
ok: the doors of acids_cabinet (asecos_sl_196_120, 2 hinged doors) swung open 90 deg; walked 11.8 m first (pads_bench -> acids_cabinet, 24 s) (t = 673.5 s, took 34 s)
$ chemlab robot close-door acids_cabinet
ok: the doors of acids_cabinet (asecos_sl_196_120, 2 hinged doors) shut (t = 683.5 s, took 10 s)
```

## 称量

空的表面皿去皮，然后加一份固体（这里是邻苯二甲酸氢钾）。**实验室 A**：

```console
$ chemlab robot goto storage
ok: at the storage (drove 12 s from the bench) (t = 162.0 s, took 12 s)
$ chemlab robot pick watch_glass_1
ok: holding watch_glass_1 (from watch_glass_tray:W1) (t = 177.0 s, took 15 s)
$ chemlab robot goto bench
ok: at the bench (drove 12 s from the storage), holding watch_glass_1 (t = 189.0 s, took 12 s)
$ chemlab run mt_xpr204e door open
ok: mt_xpr204e doors opened
...
$ chemlab robot place mt_xpr204e:pan
ok: placed watch_glass_1 at mt_xpr204e:pan (t = 204.0 s, took 15 s)
$ chemlab run mt_xpr204e door close
ok: mt_xpr204e doors closed
...
$ chemlab run mt_xpr204e tare --wait 30s
ok: tared 7.7470 g on mt_xpr204e (net now 0.0000 g)
$ chemlab robot uncap khp_primary_std
ok: khp_primary_std is open; its cap lies next to it (t = 231.0 s, took 12 s)
$ chemlab run mt_xpr204e door open
ok: mt_xpr204e doors opened
...
$ chemlab robot scrape --from khp_primary_std --to watch_glass_1 --mass 500mg
ok: scraped the solid of khp_primary_std into watch_glass_1 (some always stays behind) (t = 291.0 s, took 60 s)
$ chemlab run mt_xpr204e door close
ok: mt_xpr204e doors closed
...
$ chemlab run mt_xpr204e weigh --stable
net 0.6449 g · gross 8.3919 g · tare 7.7470 g
$ chemlab robot recap khp_primary_std
ok: khp_primary_std is capped (t = 318.0 s, took 15 s)
```

往秤盘上放东西时防风门要开着，读数时要关上。`--stable` 会等到读数稳定；稳定不下来就不给数，比如样品正在挥发。

## 写报告，在脚本里用回复

这里就是普通的 bash，有 `jq`、`grep`、`sed`、`awk`、`bc`。文件只能写在进来时所在的目录。里面没有 Python，也没有网络。

`--json` 给出适合程序读的回复。从中取一个数，写进报告。**接着上面的实验室 A**，表面皿还在天平上：

```console
$ M=$(chemlab run mt_xpr204e weigh --stable --wait 30s --json | jq .net_g); echo "$M g"
0.6449 g
$ jq -n --argjson m "$M" '{mass_g: $m}' > report.json; cat report.json
{
  "mass_g": 0.6449
}
```

`--save-to 文件` 把任何命令的完整回复存成文件。屏幕上的 JSON 会把长表格缩短，文件里是完整的。

一行写几条命令、循环、按退出码做判断，都可以。脚本想在第一次被拒绝时停下，就在开头写 `set -e`。

程序有时会把同一条命令误发两次，比如断线重连之后。给命令加一个自己的编号就不会重复执行：

```console
$ chemlab wait 1min --request-id my-wait-1
t = 319.0 s -> 379.0 s (waited 60 s)
$ chemlab wait 1min --request-id my-wait-1
t = 319.0 s -> 379.0 s (waited 60 s)
(replayed the reply of request my-wait-1; nothing was sent again)
```

## 过滤

用抽滤把晶体滤出来。**实验室 B** 里，抽滤瓶已经接在真空泵上。先把晶体冷却，再取来布氏漏斗和表面皿：

```bash
chemlab robot goto fume_hood
chemlab robot pick slurry_781
chemlab robot place ice_bath:A
chemlab robot goto storage
chemlab robot pick watch_glass_1
chemlab robot goto fume_hood
chemlab robot place hood_pad:P5
chemlab robot goto storage
chemlab robot pick buchner_1
chemlab robot goto fume_hood
```

然后把漏斗装到抽滤瓶上，铺好滤纸，开泵，倒进去：

```console
$ chemlab robot place filter_flask_1:top
ok: placed buchner_1 at filter_flask_1:top (t = 304.0 s, took 15 s)
$ chemlab robot fit-paper buchner_1
ok: a filter paper (Cytiva Whatman Grade 1 qualitative filter paper, 55 mm circles (1001-055), pack of 100) lies in buchner_1 (t = 324.0 s, took 20 s)
$ chemlab run vacuubrand_pc3001_vario_select setpoint 200mbar
ok: vacuubrand_pc3001_vario_select pressure set point 200.0 mbar (absolute) (was 2.0 mbar); now 1.013 bar
$ chemlab run vacuubrand_pc3001_vario_select start
ok: vacuubrand_pc3001_vario_select started (pumping: yes)
$ chemlab wait 5min
t = 324.0 s -> 624.0 s (waited 300 s)
$ chemlab robot swirl slurry_781 --time 20s
ok: swirled slurry_781 for 20 s (t = 644.0 s, took 20 s)
$ chemlab robot pick slurry_781
ok: holding slurry_781 (from ice_bath:A) (t = 659.0 s, took 15 s)
$ chemlab robot pour --to buchner_1 --all
ok: poured all from slurry_781 into buchner_1 (t = 688.0 s, took 29 s)
$ chemlab wait 10min
t = 688.0 s -> 1288.0 s (waited 600 s)
$ chemlab run vacuubrand_pc3001_vario_select stop
ok: vacuubrand_pc3001_vario_select stopped (pumping: False)
$ chemlab run vacuubrand_pc3001_vario_select vent
ok: vacuubrand_pc3001_vario_select venting to atmosphere (the pump stops)
$ chemlab wait 1min
t = 1288.0 s -> 1348.0 s (waited 60 s)
$ chemlab robot place ice_bath:A
ok: placed slurry_781 at ice_bath:A (t = 1363.0 s, took 15 s)
$ chemlab robot scrape --from buchner_1 --to watch_glass_1
ok: scraped the solid of buchner_1 into watch_glass_1 (some always stays behind) (t = 1423.0 s, took 60 s)
```

倒之前先摇一摇，不然晶体会留在瓶子里。

## 分液

两种互不相溶的液体用分液漏斗分开。盖好塞子摇，每次摇完放气，取下塞子，静置，再从下面的活塞放出下层。**实验室 C**：先放好接下层的烧瓶，把两种液体倒进漏斗：

```bash
chemlab robot goto storage
chemlab robot pick erlenmeyer_250ml_1
chemlab robot goto fume_hood
chemlab robot place hood_pad:P6
chemlab robot uncap crude_473
chemlab robot pick crude_473
chemlab robot pour --to sepfunnel_250ml_1 --all
chemlab robot place hood_pad:P2
chemlab robot uncap wash_875
chemlab robot pick wash_875
chemlab robot pour --to sepfunnel_250ml_1 --volume 20mL
chemlab robot place hood_pad:P3
```

```console
$ chemlab robot recap sepfunnel_250ml_1
ok: sepfunnel_250ml_1 is capped (t = 235.7 s, took 15 s)
$ chemlab robot swirl sepfunnel_250ml_1 --time 5s
ok: shook sepfunnel_250ml_1 (stoppered) for 5 s - vent it (`chemlab robot vent sepfunnel_250ml_1`) (t = 240.7 s, took 5 s)
$ chemlab robot vent sepfunnel_250ml_1
ok: vented sepfunnel_250ml_1 (a hiss of gas) (t = 245.7 s, took 5 s)
$ chemlab robot swirl sepfunnel_250ml_1 --time 30s
ok: shook sepfunnel_250ml_1 (stoppered) for 30 s - vent it (`chemlab robot vent sepfunnel_250ml_1`) (t = 275.7 s, took 30 s)
$ chemlab robot vent sepfunnel_250ml_1
ok: vented sepfunnel_250ml_1 (little pressure) (t = 280.7 s, took 5 s)
$ chemlab robot uncap sepfunnel_250ml_1
ok: sepfunnel_250ml_1 is open; its cap lies next to it (t = 292.7 s, took 12 s)
$ chemlab wait 2min
t = 292.7 s -> 412.7 s (waited 120 s)
$ chemlab robot look sepfunnel_250ml_1
id         sepfunnel_250ml_1
type       labware.dwk_duran_separating_funnel_250ml
label      mixture made in this lab
where      hood_pad:P1
station    fume_hood (inside the hood)
cap        off
looks      two liquid layers: upper ~30 mL, lower ~20 mL (sharp interface)
you added: poured all from crude_473; poured 20 mL from wash_875
$ chemlab robot drain sepfunnel_250ml_1 --to erlenmeyer_250ml_1 --phase lower
ok: drained the lower phase from sepfunnel_250ml_1 into erlenmeyer_250ml_1 (t = 438.2 s, took 25 s)
```

## 气体

气体从钢瓶经过流量控制器通进瓶子，出来的气接到排风。**实验室 D**：

```console
$ chemlab robot goto storage
ok: at the storage (drove 12 s from the bench) (t = 652.0 s, took 12 s)
$ chemlab robot valve cyl_n2_1 open
ok: cylinder valve of cyl_n2_1 open (cylinder 205 bar) (t = 662.0 s, took 10 s)
$ chemlab robot regulator cyl_n2_1 1.5bar
ok: regulator of cyl_n2_1 set to 1.50 bar (gauge) (t = 672.0 s, took 10 s)
$ chemlab robot goto fume_hood
ok: at the fume_hood (drove 14 s from the storage) (t = 686.0 s, took 14 s)
$ chemlab robot uncap wash_water
ok: wash_water is open; its cap lies next to it (t = 698.0 s, took 12 s)
$ chemlab robot fit-head wash_water
ok: gas washing head on wash_water: wash_water:gas_in goes down to the frit (gas bubbles through the liquid), wash_water:gas_out leaves the headspace (t = 728.0 s, took 30 s)
$ chemlab robot connect cyl_n2_1:outlet alicat_mc_1slpm_rev6:inlet
ok: connected cyl_n2_1:outlet to alicat_mc_1slpm_rev6:inlet (tube-1, 1/8 in. tubing) (t = 788.0 s, took 60 s)
$ chemlab robot connect alicat_mc_1slpm_rev6:outlet wash_water:gas_in
ok: connected alicat_mc_1slpm_rev6:outlet to wash_water:gas_in (tube-2, 1/8 in. tubing) (t = 848.0 s, took 60 s)
$ chemlab robot connect wash_water:gas_out hood_exhaust:in
ok: connected wash_water:gas_out to hood_exhaust:in (tube-3, 1/8 in. tubing) (t = 908.0 s, took 60 s)
$ chemlab robot disconnect wash_water:gas_in
ok: disconnected alicat_mc_1slpm_rev6:outlet - wash_water:gas_in (t = 938.0 s, took 30 s)
```

阀门和减压器要到放钢瓶的 storage 去操作，管子在仪器所在的工位接。`chemlab robot lines` 列出钢瓶、压力和所有连接。

## 按键和屏幕

有 106 台仪器带前面板，操作起来和真的一样。**实验室 A**：转一下旋钮，给显示屏拍张照：

```console
$ chemlab panel ika_plate_rctdigital turn knob_temperature +5
ika_plate_rctdigital: turn knob_temperature +5 -> accepted (t = 150.0 s); see it with chemlab screen ika_plate_rctdigital
$ chemlab screen ika_plate_rctdigital -o plate.png
wrote plate.png (656 x 168 PNG of ika_plate_rctdigital lcd, t = 150.0 s)
```

图片在 `build/book/run/work/` 里，你在实验室里写的文件都在那里。

<p align="center"><img src="pictures/hotplate_display.png" width="420" alt="加热板的显示屏：当前 22.2 度，设定 85 度，安全上限 370 度，转速 0"></p>

**实验室 E** 有一台带触摸屏的仪器：

```console
$ chemlab screen agilent_gc8890b -o gc.png
wrote gc.png (800 x 480 PNG of agilent_gc8890b touch, t = 640.0 s)
$ chemlab panel agilent_gc8890b touch touch 110 20
agilent_gc8890b: touch touch 110 20 -> accepted (t = 640.0 s); see it with chemlab screen agilent_gc8890b
```

<p align="center"><img src="pictures/gc_touch_screen.png" width="420" alt="气相色谱仪的触摸屏：进样口、色谱柱、检测器的数值和启动按钮"></p>

`touch touch` 没有写错：第一个是动作“触摸”，第二个是这块屏幕的名字。两个数字是图上的坐标，从左上角数起，单位是像素；这里点的是最上面一行的 *Method*，会打开方法设置。点到没有按钮的地方，回复是 `ignored by the instrument`。有哪些按键和屏幕：`chemlab help 仪器 panel`。

## 回看

**实验室 A**。先故意做错一次，再把它查出来：

```console
$ chemlab robot pick beaker_100ml_1
error[refused/NOT_AT_STATION]: beaker_100ml_1 is at the storage; the robot is at the bench.
fix: `chemlab robot goto storage` first.
side effects: none
request: r-0002
$ chemlab robot goto storage
ok: at the storage (drove 12 s from the bench) (t = 162.0 s, took 12 s)
$ chemlab robot pick beaker_100ml_1
ok: holding beaker_100ml_1 (from glassware_cabinet:G1) (t = 177.0 s, took 15 s)
$ chemlab log --last 3
r-0002     t=   150.0s  chemlab robot pick beaker_100ml_1                                -> refused/NOT_AT_STATION (exit 3)
r-0003     t=   162.0s  chemlab robot goto storage                                       -> ok
r-0004     t=   177.0s  chemlab robot pick beaker_100ml_1                                -> ok
$ chemlab history --grep NOT_AT_STATION
turn 1: error[refused/NOT_AT_STATION]: beaker_100ml_1 is at the storage; the robot is at the bench.
turn 4: r-0002     t=   150.0s  chemlab robot pick beaker_100ml_1                                -> refused/NOT_AT_STATION (exit 3)
```

`chemlab history 1` 显示那一轮的全文，在题目里可用。`chemlab safety` 列出哪些算事故。

## 题目和实验室，从外面操作

这些命令在仓库的 `chemlab/` 目录里输入，不在实验室里面。

| 要做的事 | 命令 |
|---|---|
| 列出某一级的题 | `python -m chemlab.labtasks list --level 2` |
| 看题目 | `python -m chemlab.labtasks show l4_identify_solid_s1000` |
| 交一个命令脚本 | `python -m chemlab.labtasks run 题名 --solution answer.sh` |
| 看参考解法做一遍 | `python -m chemlab.labtasks run 题名 --gold` |
| 打开一道题，自己动手做 | `python -m chemlab.labtasks session start 题名 --dir build/try1` |
| 往里发一条命令 | `python -m chemlab.labtasks session cmd --dir build/try1 -- 'chemlab list'` |
| 看看做到哪里了，不交卷 | `python -m chemlab.labtasks session check --dir build/try1 --peek --masked` |
| 交卷，拿分数 | `python -m chemlab.labtasks session check --dir build/try1` |
| 不做了 | `python -m chemlab.labtasks session stop --dir build/try1` |
| 只要实验室，不要题目 | `python -m chemlab.gserve --only mt_xpr204e --shell` |
| 203 台仪器全开，执行一条命令 | `python -m chemlab.gserve --run 'chemlab list'`（半分钟准备好） |
| 让模型来做 | `python -m chemlab.rl.play ...`，见[接入你自己的智能体](04_run_your_own_agent_zh.md) |

`l4_identify_solid_1` 这样的名字是固定的题，属于公开的测试题。`l4_identify_solid_s1000` 是同一类题，用编号 1000 生成：瓶子不同，物质也不同。练习和训练用这些，1000 以上任何编号都会给出另一道。L4 共有 144 类题，其中 94 类有这样的练习版。其余的会报 `this kind of task is kept for the tests`（这类题专门留给测试），后面列出固定的几道；或者报 `unknown task id`。

```console
$ python -m chemlab.labtasks run l4_identify_solid_s1000 --gold
...
score (reward): 1.0
passed: True; requests 29 (0 refused); 2638 s lab time; ... s wall; results in ...
```

## 各类仪器的动作

203 台仪器里有 198 台分属 30 类，每一类有自己的一套动作。（台数加起来是 201，因为有三台同时出现在两行里。）另外五台各自成类，只有所有仪器共用的动作，如 `power`、`start`、`stop`、`result`：多肽合成仪、寡核苷酸合成仪、溶剂纯化系统、露点传感器和 BOD 测定仪。`status` 和 `--help` 到处都能用。每台仪器会去掉自己做不到的动作，`chemlab run 仪器` 会说明去掉了哪些，为什么。

| 种类 | 台数 | 例如 | 动作（`status` 之外） |
|---|--:|---|---|
| 微孔板和细胞检测 | 6 | `biorad_cfxopus` | `load` `unload` `start` `stop` `data` `analyze` `method` `prime` `set-temp` `pause` |
| 自动粉末称量 | 1 | `mt_quantos_q2_xpe206dr` | `dose` `head` `vial` `open` `close` `tare` `result` `stop` |
| 天平 | 3 | `mt_xpr204e` | `power` `zero` `tare` `weigh` `unit` `door` |
| 色谱、电泳 | 13 | `agilent_gc8890b` | `method` `run` `stop` `chromatogram` `flow` `set-temp` `load` |
| 消解 | 4 | `buchi_hydrolexh` | `method` `start` `stop` `result` `load` `set-temp` `preheat` |
| 电学和磁学测量 | 5 | `lakeshore_8604vsm` | `temp` `method` `start` `stop` `result` `analyze` `calibrate` `move` `contact` `set-temp` `wait-temp` |
| 电化学 | 4 | `gamry_reference620` | `start` `stop` `data` `technique` `zero` `move` `connect` `rotate` |
| 蒸发、干燥、蒸馏 | 7 | `ika_rv10_digital_v` | `method` `start` `stop` `result` `set-temp` `vacuum` `preheat` `rotate` |
| 萃取、膜分离 | 6 | `biotage_extrahera_classic` | `method` `start` `stop` `result` `pressure` `prime` `set-temp` `vent` |
| 通风柜、手套箱、安全柜 | 3 | `esco_efa5uduvw` | `fan` `light` `read` `sash` `mode` `uv` `cycle` `open` `close` |
| 气液供应、泵、传感器 | 10 | `vacuubrand_pc3001_vario_select` | `read` `setpoint` `start` `stop` `zero` `vent` `calibrate` `select` |
| 研磨、筛分、压片 | 5 | `retsch_as200` | `method` `start` `stop` `result` `program` `intensity` `pause` `rearm` |
| 微孔板和试管的自动操作 | 4 | `azenta_automated_roll_heat_sealer_a4s` | `result` `configure` `start` `stop` `open` `close` `set-temp` `move` `pick` `place` |
| 热分析（DSC、TGA）、量热 | 9 | `ta_dsc2500` | `method` `temp` `start` `stop` `result` `analyze` `calibrate` `load` `open` `close` `set-temp` `wait-temp` `unload` `gas` `zero` |
| 加热板、烘箱、水浴 | 11 | `ika_plate_rctdigital` | `power` `set-temp` `temp` `wait-temp` `safety-limit` `door` `heat` |
| 物质或元素的定量 | 13 | `shimadzu_icpe9800` | `method` `calibrate` `measure` `stop` `result` `blank` `export` `source` `use-curve` `records` |
| 制粒、纺丝、微胶囊 | 5 | `buchi_encapsulatorb` | `set-temp` `heat` `method` `start` `stop` `result` `wait` `temp` `wait-temp` `feed` `hv` `clean` |
| 力学测试、流变 | 8 | `antonpaar_hit300` | `method` `start` `stop` `result` `calibrate` `analyze` `move` `zero` `clamp` `contact` `set-temp` |
| 显微镜 | 8 | `jeol_jem1400flash` | `load` `unload` `acquire` `result` `zoom` `focus` `move` `source` `approach` `retract` |
| 单项性质：密度、pH、熔点 | 9 | `antonpaar_dma5002` | `method` `measure` `result` `calibrate` `set-temp` `check` |
| 颗粒、孔隙、表面 | 15 | `ametek_oxtran` | `load` `method` `calibrate` `start` `stop` `result` `unload` `analyze` `prepare` `set-temp` `atmosphere` |
| 反应器、反应工作站 | 8 | `radleys_mya4` | `stop` `result` `wait` `temp` `start` `set-temp` `wait-temp` `method` `stir` `heat` `open` `close` `flow` `pressure` |
| 色谱进样装置 | 5 | `agilent_hs8697` | `method` `start` `stop` `result` `rinse` |
| 振荡、离心、超声 | 6 | `eppendorf_5910ri` | `start` `stop` `result` `time` `speed` `intensity` `load` |
| 光谱、波谱、质谱 | 13 | `jasco_ftir4700` | `power` `method` `measure` `spectrum` `stop` `analyze` `open` `close` `blank` `source` `set-temp` |
| 注射泵、移液工作站 | 2 | `newera_ne1000` | 注射泵：`syringe` `rate` `volume` `direction` `run` `stop` `purge`；移液工作站：`labware` `pick-up-tip` `aspirate` `dispense` `transfer` `run-protocol` 等 |
| 薄膜和镀层 | 8 | `arradiance_gemstarxt` | `method` `start` `stop` `result` `move` `vacuum` `set-temp` `home` `gap` |
| 滴定 | 3 | `metrohm_omnis` | `method` `start` `stop` `curve` `result` `stir` `titrant` `sample` `connect` |
| 清洗机、高压灭菌器 | 2 | `tuttnauer_3870elvd` | `program` `configure` `start` `stop` `open` `close` `pause` `load` `unload` |
| X 射线衍射和散射、XPS | 5 | `rigaku_miniflex600_external_cooling` | `load` `unload` `scan` `result` `source` `analyze` `vacuum` `align` |

命令行的全部选项和限制：[命令参考](../../chemlab/README.md)（英文）。203 台仪器逐台介绍：[仪器列表](../instruments_zh.md)。
