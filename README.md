<div align="center">

<img src="docs/media/labs/lab_synthesis.webp" alt="The synthesis lab, one of the five labs of ChemLab: benches with rotary evaporators, an oven, a moisture titrator and reagent shelves, chemical cabinets and an emergency shower along the walls" width="100%">

# ChemLab 2.0

**Physical agentic infrastructure for science: where an AI's idea becomes an experiment**

<a href="https://mbzuai-nlp.github.io/ChemLab/"><img alt="Website" src="https://img.shields.io/badge/website-project%20page-0a6bc2"></a>
<a href="https://huggingface.co/datasets/Ziruibest/ChemLab"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-models%20and%20labs-ff9d00"></a>
<a href="https://huggingface.co/spaces/Ziruibest/ChemLab-Explorer"><img alt="3D explorer" src="https://img.shields.io/badge/%F0%9F%A4%97%20space-3D%20explorer-ff9d00"></a>
<img alt="Code licence" src="https://img.shields.io/badge/code-MIT-15202a">
<img alt="Asset licence" src="https://img.shields.io/badge/assets-CC%20BY--NC%204.0-15202a">

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/figs/mbzuai_logo_white.svg"><img src="docs/media/figs/mbzuai_logo.svg" width="230" alt="Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)"></picture>

Zirui Song · Jiadong Zhang · Xiaosong Ma · Xiaojun Chang · Xiuying Chen

**English** · [中文](README_zh.md)

[Quick start](#quick-start) · [What is in it](#what-is-in-it) · [Results](#results) · [Leaderboard](https://mbzuai-nlp.github.io/ChemLab/leaderboard/) · [Real instruments](#real-instruments) · [Infrastructure](#infrastructure) · [Pictures and VR](#pictures-and-vr) · [In the repository](#what-is-in-the-repository) · [Documents](#documents) · [Citation](#citation)

</div>

<table>
<tr>
<td align="center" width="25%"><b>203</b><br>instruments, each modelled on a real product</td>
<td align="center" width="25%"><b>2,267</b><br>tasks, from one command to one instrument to a whole experiment in a whole laboratory</td>
<td align="center" width="25%"><b>62.1% → 91.5%</b><br>pass rate of a language model on 504 instrument tasks, before and after training</td>
<td align="center" width="25%"><b>75.1% → 90.4%</b><br>of 312 single actions done by a robot model, before and after training</td>
</tr>
</table>

<p align="center"><a href="https://mbzuai-nlp.github.io/ChemLab/research/#video"><img src="docs/media/video/chemlab_2_0_teaser.webp" width="820" alt="ChemLab 2.0 in one minute: a simulated laboratory, an aspirin synthesis typed into a shell, a two-handed robot unscrewing a cap, learning curves and a walk through the lab with a headset"></a></p>
<p align="center"><sub><a href="https://mbzuai-nlp.github.io/ChemLab/research/#video">Watch the film (one minute)</a></sub></p>

**One question. Every lab.** An AI model can already propose the next experiment. To carry it out it needs instruments it can command, hands that move things, a laboratory that answers truthfully, and a way to learn from the answer. ChemLab is this layer between the idea and the bench, and it is open.

| | |
|---|---|
| **Reach** | One command line, `chemlab`, for 203 instruments from 119 makers, for robots, and for five whole laboratories |
| **Do** | Instruments warm up and refuse a wrong setting, reagents run down, reactions take time, bottles tip over |
| **Answer** | Every flask keeps a ledger, and instruments measure what is really in it |
| **Judge** | Checkers read the state of the lab, not the agent's words |
| **Learn** | Training code for language agents and for robots, with sixty laboratories running side by side |

The laboratories run in simulation. The same shell is bridged to PerfectLight equipment, and tests on the real machines are under way. [Connect your instrument](#real-instruments).

Use it to test a language model, to train one, to train a robot, or to put 203 instruments into a simulator of your own.

## Real instruments

We are connecting the `chemlab` shell to real laboratory instruments, maker by maker.

- [x] **PerfectLight**: bridge complete
- [ ] PerfectLight: tests on the real machines (under way)
- [ ] Release the bridge code (coming soon)
- [x] [Connection guide for instrument makers](docs/connect_your_instrument.md)
- [ ] More makers: **open now**

**Do you make instruments? We connect yours for free.** Once it is connected, any AI agent that works at a command line can look it up, set it and read it. You bring the interface description (Modbus, serial, SDK or file export), the safe limits and a chance to test. We write the adapter. The [connection guide](docs/connect_your_instrument.md) explains each step.

Write to **[zirui.song@mbzuai.ac.ae](mailto:zirui.song@mbzuai.ac.ae?subject=Connect%20our%20instrument%20to%20ChemLab)**.

**Partners**

<a href="https://www.perfectlight.com.cn/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/partners/perfectlight_white.png"><img src="docs/media/partners/perfectlight.png" height="60" alt="PerfectLight"></picture></a>

## See it at work

On the [website](https://mbzuai-nlp.github.io/ChemLab/research/#examples) you can watch the [robot's hands](https://mbzuai-nlp.github.io/ChemLab/research/#ex-hands), look around the [five labs](https://mbzuai-nlp.github.io/ChemLab/research/#ex-rooms), and read [an agent's sessions](https://mbzuai-nlp.github.io/ChemLab/research/#ex-shell) command by command, with every check, one of them before and after training. It also shows [the same experiment twice](https://mbzuai-nlp.github.io/ChemLab/research/#ex-chem), done by a recorded solution, with care and in a rush:

<!-- pairs table -->
|  | With care | In a rush |
|---|---|---|
| Aspirin: dry product, starts to melt at | 1.198 g, 134.4 °C | 0.454 g, 129.9 °C |
| Copper oxide: yield by weight, main X-ray pattern | 100%, copper oxide | 137%, copper carbonate |
| Vinegar, really 2.29% acid: found by titration | 2.30% | 2.24% |
| Salicylic acid: crystals recovered | 93.4%, filtered ice-cold | 86.3%, filtered warm |
<!-- end of pairs -->

## What is in it

### 1. 203 instruments, with labware and reagents

Balances, hotplates, fume hoods, gas chromatographs, electron microscopes, NMR spectrometers: 203 instruments from 119 makers, each modelled on one commercial product. Doors open, keys can be pressed, 106 instruments have working screen menus, and every reading is computed live by the instrument's own behaviour model. Each comes with a machine-readable data sheet (called its contract) that lists every state and function with its source, and keeps what an agent may see apart from what only the judge sees.

With them come 3D models of 176 kinds of labware, from bottles and tubes to racks and cabinets (the catalogue lists 203; the other 27 belong to two other open projects and come without 3D files), hazard and storage data for 305 substances, reference spectra and chromatography data for 209 compounds, and 115 chemical reactions. Every instrument ships as GLB, URDF and meshes, 201 of them also as Blender source.

<p align="center"><img src="docs/media/banner.jpg" width="820" alt="24 of the 203 instruments"></p>

→ [The instruments and how to use them](docs/instruments.md) · [See them in 3D in your browser](https://huggingface.co/spaces/Ziruibest/ChemLab-Explorer)

### 2. A material world that keeps its books

Every container in ChemLab has a ledger: which substances are in it, how much of each, whether solid, liquid or gas, and how warm. The result comes out of what was done. Heat a flask and it warms up, reacts and gives off vapour. Cool it and crystals form. Pour, and the hand is a little off. Scrape out a solid, and some stays behind.

150 of the 203 instruments work on these contents, so a melting point or a chromatography peak tells you what is really in the vial. The checker compares the agent's report with the ledger. Robots in the 3D labs use the same ledger: a pour is booked only when the liquid really went into the vessel.

<p align="center"><img src="docs/media/figs/material_world_aspirin.png" width="820" alt="Two columns of charts. Left, done with care: the mixture is heated to 85 °C, the salicylic acid is used up and 1.3 g of aspirin forms; after the ice bath and the filter 1.198 g is weighed, melting from 134.4 °C. Right, rushed: at 40 °C for one minute only part reacts; 0.454 g is weighed, of which 0.097 g is unreacted salicylic acid, melting from 129.9 °C"></p>
<p align="center"><sub>The same aspirin synthesis, done once with care and once in a rush. Yield and melting point follow from what was in the flask.</sub></p>

Pour acetone, weigh it, come back an hour later:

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

0.8 g has gone into the air, and the balance has not settled because the acetone is still evaporating.

All of this takes one processor core: the aspirin synthesis above lasts 3 hours 35 minutes in the lab and a minute and a half on the computer. Afterwards the books close: in each of the 24 complete syntheses, less than a millionth of the mass moved is unaccounted for.

→ [Where the numbers come from](docs/results.md#material-world)

### 3. A training ground for language agents

One command, `chemlab`, runs all 203 instruments. An agent looks up an instrument, reads its help, sets it, waits and reads the result, in the order a person would at the bench. When a command is wrong, the error says what is wrong and how to fix it. The agent can also work the front panel as a person does, pressing keys and turning knobs, and save the screen as a picture for a vision model to read. Commands run in a sandbox and are also available as MCP tools, the common interface through which models call programs.

The tasks climb from L1 to L6: operate one instrument, recover from a fault, carry out a complete synthesis, and finally run an experiment from start to finish in a whole laboratory. The checker reads the lab itself, for example how much product is really in the flask.

**Questions, checkers and worked solutions of levels 2 to 6 are open**, each task labelled for training or for testing; level 1 holds practice tasks. There are 2,267 ready-made tasks, and 275 templates that draw new variants from a seed. Half of the reward is for passing every check, half for how good the result is and how far the work came.

<p align="center"><img src="docs/media/figs/chemlab_tour.webp" width="820" alt="A chemlab session: list the instruments, set a hotplate to 80 °C and start heating, wait 600 s, read 80.2 °C; a set point out of range is refused, with the fix"></p>

→ [Put your LLM in the lab](#put-your-llm-in-the-lab) · [Command reference](chemlab/README.md)

### 4. A training ground for robots

Five whole laboratories: synthesis, analysis, materials, spectroscopy, and process and gas. In them a robot with two dexterous hands carries out ten experiments, among them making isoamyl acetate and following it by gas chromatography, measuring anions, organic carbon and mercury in river water, and hydrogenating styrene under pressure. Together they take 2,158 actions of the hands, of which 2,147 have been done in simulation. There are 17 kinds, among them pick, place, uncap, pour, pipette, open a door, press a key, turn a valve.

<p align="center"><img src="docs/media/labs/robot_at_bench.webp" width="820" alt="The Unitree G1-D, a robot with two three-fingered hands, unscrews the cap of a sample tube at a lab bench; racks, bottles and pipettes stand in front of it"></p>
<p align="center"><sub>The Unitree G1-D unscrews the cap of a 50 mL sample tube in the analysis lab, on the way to measuring copper and zinc in a rinse water. Rendered in Blender from a recorded state of the simulation.</sub></p>

A language model that can see drives the robot. Each turn it gets two camera pictures and a page of facts (where things are, how large they are, what stopped the hand) and writes a few lines of Python that move the robot. The motion runs in a physics simulation, where bottles slip, tip over and spill.

<p align="center"><img src="docs/media/labs/labs_four.webp" width="820" alt="The other four labs: analysis, materials, spectroscopy, process and gas"></p>
<p align="center"><sub>The synthesis lab is at the top of this page; here are the other four. Top: analysis, materials. Bottom: spectroscopy, process and gas. Showcase renders from Isaac Sim.</sub></p>

The robot used in training is the Unitree G1-D, with three fingers a hand; the five-fingered Unitree H2 Plus is connected too. The lab's rules and judges do not depend on the robot: to add yours, you add a folder and one adapter class.

→ [About this training ground](training_ground/README.md) · [Full guide](training_ground/rua/GUIDE.md)

**Coming next: a robot arm at the benches.** 391 of the harder L4 and L5 tasks, 24 complete syntheses among them, already exist as physics scenes in Isaac Sim. A Franka arm moves vessels and works valves, doors and keys, and the same checkers judge the result. A scripted arm has completed 300 of them, judged by the same checks, with a few loading steps left to a person. Code and scenes to follow.

<p align="center"><img src="docs/media/labs/arm_helium.webp" width="820" alt="A Franka arm opens the valve of a helium cylinder in a simulated gas store"></p>
<p align="center"><sub>A leak-search task: the arm opens a helium cylinder. Simulation.</sub></p>

### 5. Training code

Both training grounds come with reinforcement-learning code. For the robot, 60 simulated rooms run at once, a model server collects their tries, a trainer updates the model, and a fixed exam compares it before and after. For the language agent, multi-turn reinforcement learning runs on veRL and SGLang, an open training library and an open inference engine, with many laboratories behind one small HTTP server.

Have a trainer of your own? Use the lab as an environment: the interface is `reset` and `step`, in Python or over HTTP.

→ [Train a robot model](#train-a-robot-model)

### 6. Real equipment

The `chemlab` shell is bridged to PerfectLight equipment, and tests on the real machines are under way. The bridge code is coming soon. Where it stands, and how to connect yours: [Real instruments](#real-instruments).

## Results

Both models started from released open weights and were trained by reinforcement learning alone. The model tries an experiment, a program scores what was really done, and the scores update the model.

<!-- results table -->
| Test set | Tasks | Before | After | Gain |
|---|--:|--:|--:|--:|
| **Agentic mode (command line): Qwen3.5-9B** | | | | |
| L2 and L3, all three sets | 504 | 62.1% (59.1 to 65.1) | 91.5% (89.7 to 93.2) | **+29.4** (26.6 to 32.2) |
| &nbsp;&nbsp;&nbsp;Instruments it never used | 162 | 60.2% (54.9 to 65.4) | 87.7% (83.5 to 91.5) | **+27.5** (22.2 to 32.7) |
| &nbsp;&nbsp;&nbsp;Makers it never met | 51 | 63.7% (53.4 to 74.0) | 87.7% (79.9 to 94.6) | **+24.0** (16.7 to 31.9) |
| &nbsp;&nbsp;&nbsp;New tasks on instruments it trained on | 291 | 62.9% (58.9 to 66.8) | 94.3% (92.6 to 95.9) | **+31.4** (27.7 to 35.2) |
| L4, whole experiments, from the beginning | 190 | 5.5% (3.2 to 8.4) | 11.6% (8.2 to 15.5) | **+6.1** (2.9 to 9.2) |
| L4, from halfway | 190 | 31.3% (26.1 to 36.8) | 53.7% (47.6 to 59.7) | **+22.4** (17.1 to 27.6) |
| L5, the longest experiments, from the beginning | 24 | 0% | 0% | 0 |
| L5, from halfway | 24 | 0% | 4.2% (0 to 10.4) | +4.2 (0 to 10.4) |
| L1, open development tasks | 44 | 98.9% (97.2 to 100) | 100% | at its ceiling before the training |
| **RUA (robot, two hands): Qwen3.8-27B** | | | | |
| All ten experiments | 312 | 75.1% (72.5 to 77.6) | 90.4% (88.1 to 92.6) | **+15.3** (12.7 to 17.8) |
| The seven experiments it trained on | 224 | 76.9% (74.3 to 79.6) | 92.3% (89.9 to 94.4) | **+15.4** (12.6 to 18.1) |
| The three experiments it never trained on | 88 | 69.3% (61.9 to 76.8) | 78.8% (70.6 to 88.4) | **+9.5** (4.5 to 14.5) |
<!-- end of table -->

Agentic mode: the same open model before and after 370 training steps in ChemLab, on the same tasks, four tries each (two at L4 and L5; halfway means that a recorded solution does the first half). RUA: the same open model before and after training in ChemLab; a task is a single hand action, asked one by one and judged by the simulator. In brackets: 95% intervals. Gains are computed before rounding.

**[Leaderboard](https://mbzuai-nlp.github.io/ChemLab/leaderboard/)**: how other models do. Two boards, language agents on chemistry jobs and robots on single actions; we run every model ourselves. To enter yours, [open an issue](https://github.com/mbzuai-nlp/ChemLab/issues).

### The language agent, at the command line

On 504 test tasks of L2 and L3 the **pass rate rises from 62.1% to 91.5%**. On 162 of them the model works an instrument it never used in training, and still goes from 60.2% to 87.7%.

These are the first 100 of the 370 training steps, followed on 21 test tasks of L1 to L3 kept aside for it:

<p align="center"><img src="docs/media/figs/text_rl_l1_l3.png" width="820" alt="Pass rate on 21 L1 to L3 test tasks rises from 45% to 88% in 100 training steps"></p>
<p align="center"><sub>Qwen3.5-9B, measured on the shell it was trained with. Blue: 21 test tasks, 2 to 4 tries each, with 95% intervals. Grey: about 17,700 tries on the training tasks.</sub></p>

An L4 task is a whole experiment, usually on two to four instruments, and takes close to two hundred commands. When a recorded solution does the first half, the trained model **finishes 53.7% of 190 such tasks, up from 31.3%**. From the very beginning it finishes 11.6%, up from 5.5%. L5, the longest experiments, is still open.

This is how L4 developed up to step 370, on 21 tasks of its own, kept aside for it and nearly all of kinds the model practised:

<p align="center"><img src="docs/media/figs/text_rl_l4.png" width="820" alt="Pass rate on 21 L4 experiments. From the beginning: 8% untrained, 21% trained. From halfway: 37% untrained, 67% trained"></p>
<p align="center"><sub>21 L4 test tasks, 4 tries each, 95% intervals. Open circles: the untrained and the final model, tested on the same day. Halfway: half of the milestones reached.</sub></p>

→ [Method and full numbers](docs/results.md#language-agent)

### The robot model, in the whole labs

In an exam of 312 single actions, the model goes **from 75.1% to 90.4%**. On the seven experiments it trained on, it goes from 76.9% to 92.3%. On three others it had never trained on, it goes from 69.3% to 78.8%.

<p align="center"><img src="docs/media/figs/robot_exam.png" width="820" alt="One exam for the robot model, before and after training. All ten experiments: 75.1% to 90.4%. The seven it trained on: 76.9% to 92.3%. The three it never trained on: 69.3% to 78.8%"></p>
<p align="center"><sub>Qwen3.8-27B, untrained and trained, on the same 312 single actions in the same rooms: 1,596 and 1,551 tries, judged by the simulator. Thin bars: 95% intervals.</sub></p>

In twelve hours of training the model goes from 68% to 74%, while an untouched copy, given the same kinds of action, ends at 59%.

<p align="center"><img src="docs/media/figs/robot_training.png" width="820" alt="Twelve hours of training. The model in training goes from 68% to 74%; the untouched copy ends at 59%"></p>
<p align="center"><sub>The copy is the model this training began with; about one action in ten, drawn by lot, goes to it. 14,927 tries of the model, 1,665 of the copy.</sub></p>

→ [Method and full numbers](docs/results.md#robot-model)

## Infrastructure

**A second of simulated robot work takes 3.8 seconds to compute instead of 23, with the same results; in training, where instruments at rest sleep, 1.5.** Sixty rooms, each a whole lab with its own robot, run side by side on four GPUs. Together they produce 21 seconds of lab work every second.

<p align="center"><img src="docs/media/figs/infra_architecture.png" width="820" alt="Architecture: the language agent through the shell and the robot model through the simulated rooms act on one lab state; checkers score it, and the learners update both models"></p>
<p align="center"><sub>One lab state behind the text and the robot: what runs where, and what passes between the parts.</sub></p>

Training runs beside the labs. The rooms keep working while the robot model learns, and new weights are typically in use within about a minute of an update. With shorter tries, a training step of the language agent takes 287 seconds instead of 952, and its GPUs stand idle 3% of the time instead of 29%.

<p align="center"><img src="docs/media/figs/infra_speed.png" width="820" alt="How many times faster seven parts run: one simulated second 15 times, with results unchanged 6.1, walks 5.9, tokens 4.7, language agent training step 3.3, robot model update 2.7, arm reaches 2.6"></p>

| What was done | Before | Now | Faster |
|---|--:|--:|--:|
| **One simulated second, in training.** Instruments at rest sleep, unchanged values are not written again | 23.2 s | 1.5 s | 15× |
| **The same, with results unchanged.** Work that does not change the answer is skipped | 23.2 s | 3.8 s | 6.1× |
| **Walks between benches.** In training the robot is placed at the end of its path | 272 s | 46 s | 5.9× |
| **Tokens computed in training the robot model.** Shared beginnings are computed once | 446 M | 96 M | 4.7× |
| **Training step of the language agent.** Turn limits by level, no waiting for the last episodes, log-probabilities reused | 952 s | 287 s | 3.3× |
| **Update of the robot model.** Only the model's own replies carry the gradient | 412 s | 154 s | 2.7× |
| **Working out an arm's reach** | 346 s | 132 s | 2.6× |

→ [How each number was measured](docs/results.md#infrastructure)

## Pictures and VR

**Walk into the lab.** Put on a Meta Quest 3 and stand in a ChemLab laboratory. The whole room has physics: open a cabinet, take out a bottle, unscrew its cap with two hands, guided step by step. On an RTX 5090 laptop it runs at 36 pictures a second with physics in the whole lab, about 70 for looking around. It needs Windows and Isaac Sim.

<p align="center"><img src="docs/media/figs/headset_open_bottle.webp" width="720" alt="View through the headset: two hands unscrew the cap of a bottle"></p>
<p align="center"><sub>Seen through the headset: unscrewing a bottle.</sub></p>

**Draw it with Unreal Engine 5.** Our render server takes poses from the simulator and returns colour and depth for every robot camera: 48 pictures of each a second at 424 × 240 on an RTX 5090 laptop. Sixteen simulators have shared one renderer without an error.

→ [VR](vr/) · [Rendering with Unreal](render_ue5/)

## Quick start

New to ChemLab? The [handbook](docs/handbook/README.md) goes through it step by step, from the first command to your own tasks, models and robots.

Get the code first. The three uses below do not depend on one another; pick one.

```bash
git clone https://github.com/mbzuai-nlp/ChemLab && cd ChemLab
python3.12 -m venv .venv && source .venv/bin/activate      # a Python of its own
.venv/bin/python -m pip install -r requirements.txt
```

### Run an instrument

```bash
python tools/download_assets.py esco_efa5uduvw     # one fume hood, 147 MB; without a name: all 203
python examples/quickstart_fume_hood.py
```

The script raises the sash of the fume hood, sees that the air speed reads too low, measures it with an anemometer and calibrates the monitor:

```text
before calibration   reading 0.28 m/s   alarm low
anemometer           0.309 m/s
after calibration    reading 0.31 m/s   alarm none
```

### Put your LLM in the lab

It runs on Linux with Python and a C compiler; no GPU is needed. Look at a task, write down an answer and let the checker judge it:

```bash
.venv/bin/python -m pip install -r chemlab/requirements.txt
python tools/download_assets.py --data-only                        # the instruments' data, 0.9 GB
cd chemlab
python -m chemlab.labtasks show l1_agilent_gc8890b__open-lid       # the question
echo 'chemlab run agilent_gc8890b open lid' > answer.sh            # your answer
python -m chemlab.labtasks run l1_agilent_gc8890b__open-lid --solution answer.sh
```

```text
PASS lid.closed is False (was True in the default lab)  got False
score (reward): 1.0
```

Now let your model answer, at any address that speaks the OpenAI protocol. It plays 20 short tasks (L2 and L3) and ends with the pass rate at each level. A whole experiment can cost more than a hundred times as much; `--levels 2,3,4,5` adds them:

```bash
python -m chemlab.rl.play --url http://localhost:8000/v1 --model NAME --n 20 --workers 8
```

To train on it, use the lab as an environment: `from chemlab.rl import ChemLabEnv`, then `reset` and `step`. Our own training code is in [chemlab/training](chemlab/training/README.md).

### Train a robot model

You need Linux, one NVIDIA card, 45 GB of free disk, and gcc, numactl and curl. This installs Isaac Sim 6.0 and Isaac Lab 3.0 into a Python of their own, under NVIDIA's terms (the first start asks for your yes), opens the synthesis lab and takes the ester experiment through its first twelve commands:

```bash
python3.12 -m venv sim                                  # 12 GB to download, about half an hour
sim/bin/pip install -r training_ground/requirements_sim.txt --extra-index-url https://pypi.nvidia.com
hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir labs
export RL_SIM_PY=$PWD/sim/bin/python PY=$PWD/sim/bin/python RL_ROOT=$HOME/chemlab_runs
mv labs/training_ground lab && cd training_ground
RL_LAB=room:lab1 rua/rl_lab/host_up.sh 1 0 19101        # simulator 1, card 0
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester \
    --model nothing --on-fail assist --max-commands 12 --out $RL_ROOT/try
rua/rl_lab/host_down.sh 1
```

The first time, the long command prints nothing for up to ten minutes while Isaac Sim prepares the lab; later it takes about three. It ends with `"end": "max_commands"`. No model was asked here: a helper did the work of the hands, so the score is 0 and the steps read `ABSTAINED`.

To let your own model act, to train and to run the exam: [training_ground/README.md](training_ground/README.md).

## Levels

| Level | What a task is like | For example | Text | Robot |
|:--:|---|---|--:|:--:|
| **L1** | one instruction to one instrument: a setting, a switch, a reading | open the lid of a gas chromatograph | 1,317 | |
| **L2** | a standard procedure on one instrument, with its report | tare a beaker, run an HPLC method, measure a melting point | 288 + 91 templates | |
| **L3** | something is wrong: read the error, put it right, finish the job | the balance is off, the oven door is open, another job is running | 258 + 77 templates | |
| **L4** | an experiment on several instruments with real amounts of material | find out which solid is in the bottle, recrystallize, follow a reaction by GC | 370 + 107 templates | 367, to follow |
| **L5** | a complete synthesis with work-up and analysis | aspirin, acetanilide, isoamyl acetate, a Suzuki coupling | 24 | 24, to follow |
| **L6** | an experiment from start to finish in a whole laboratory | water analysis in the analysis lab, a synthesis in the synthesis lab | 10 | 10, with 2,158 actions |

A template draws a task from a number: 275 templates give thousands of different tasks to practise on. `python -m chemlab.rl.overlap` tells whether a drawn task equals a test task.

The test tasks are public too, so we have one request: **please do not train on tasks labelled for testing**, so that everybody's results can be compared. The split of the text tasks is in [splits.md](chemlab/chemlab/rl/data/splits.md). In L6, the river water, the copper oxide reduction and the spray-dried mannitol are for testing; the other seven are for training.

## What is in the repository

The code is on GitHub, the models and data are on [Hugging Face](https://huggingface.co/datasets/Ziruibest/ChemLab).

| Folder | What it holds |
|---|---|
| `assets/` (Hugging Face) | the 203 instruments: 3D models, URDF, data sheets, panels, reference data; labware in `assets/labware/`, reactions in `assets/reactions/` |
| `scripts/` | behaviour models of the 203 instruments, the panel engine, data on 305 substances, the library of spectra and chromatograms |
| `chemlab/` | the command line, the tasks and checkers of L1 to L6, the solutions of L2 to L6, the environment for training, the sandbox, the MCP tools |
| `chemlab/chemlab/world/` | the material world: ledger, reactions, phases, heat, evaporation, and how instruments draw samples from it |
| `chemlab/training/` | reinforcement learning of the language agent |
| `docs/handbook/` | the handbook, eleven pages in English and in Chinese, with an example folder for your own task, substances, reaction and instrument |
| `chemlab/COMPILE_GUIDE.md` | how to teach the command line a new kind of instrument |
| `training_ground/` | the training ground for robots (code); the five labs are in the folder of the same name on Hugging Face, 2.3 GB |
| `training_ground/rua/rl_lab/` | reinforcement learning: running many simulators, model server, trainer, exam, the `reset`/`step` environment |
| `training_ground/rua/skills/` | 17 kinds of action, each with its instructions, judge and reward |
| `training_ground/rua/bodies/` | the robots: Unitree G1-D, Unitree H2 Plus, and how to add yours |
| `training_ground/rua/host2/`, `isaac/`, `perception/` | the simulator's side: rooms, contact and grasping, camera pictures, facts read from the scene |
| `training_ground/rua/report/` | turns every try into a web page to step through |
| `training_ground/rua/physcheck/` | checks the physics of a lab by itself: do things stand still, do doors and drawers move |
| `training_ground/robot_harness/` | the same ten experiments as text, without a simulator; the part that acts can be exchanged |
| `training_ground/third_party/` | X-Harness, the frame in which the model writes code turn by turn and reads the result |
| `catalog/` | the list of instruments: maker, model, CHEM number, folder (CSV and JSON) |
| `examples/` | calibrate a fume hood; step through an instrument's menu and save a picture of each screen |
| `tools/` | download the data, instrument by instrument |
| `skills/chemistry-lab-assets/` | the data-sheet format, the call protocol and the validator, for building a new instrument |
| `tests/` | tests for every instrument |
| `docs/`, `explorer/` | the source of the project website and of the 3D explorer |
| `vr/` | walk into the labs with a Meta Quest 3 |
| `render_ue5/` | the Unreal Engine 5 render server for the robot's cameras |

Is an instrument from your lab missing? [Tell us the maker and model](https://github.com/mbzuai-nlp/ChemLab/issues/new?template=instrument_request.yml).

## Documents

- [The instruments](docs/instruments.md): all 203 one by one, how to run them from Python, how to put them into your own simulator
- [Command reference](chemlab/README.md): the `chemlab` command line and the tasks
- [Training ground for robots](training_ground/README.md) and its [full guide](training_ground/rua/GUIDE.md): run, train, examine, add your robot
- [Training results: method and full numbers](docs/results.md)
- [Known issues](docs/results.md#known-issues), with the [full list](training_ground/KNOWN_LIMITS.md) of the training ground for robots

## News

- **[2027-01-01] [Leaderboard](https://mbzuai-nlp.github.io/ChemLab/leaderboard/):** two boards, for language agents and for robots; every model is run by us.
- **[2027-01-01] v2.1.0:** a handbook in eleven pages, and a folder of your own for tasks, substances, reactions and instruments.
- **[2026-12-26] v2.0.0:** ChemLab-Assets is now ChemLab. New: a material world that keeps its books, training grounds for language agents and robots, five whole laboratories, training code, results, VR and rendering with Unreal Engine 5; 154 instruments improved, labware grown from 75 to 203 kinds and substances from 239 to 305.
- **[2026-10-25] v1.5.0:** chemlab, a command line that lets LLM agents run all 203 instruments; plus labware, storage and reagents.
- **[2026-10-21] v1.4.0:** front-panel menus for 106 instruments.

Earlier releases: [here](docs/instruments.md#earlier-releases).

## Licence

Our code is under the [MIT](LICENSE) licence. Our instruments, labs and data are under [CC BY-NC 4.0](LICENSE-ASSETS.md), for non-commercial use. A few files by others keep their own terms, listed one by one in [NOTICE.md](NOTICE.md) and [training_ground/NOTICE](training_ground/NOTICE). Product and company names say which instrument was modelled. Apart from the tests with PerfectLight, the makers took no part in this project, and none has endorsed it.

## Citation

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
