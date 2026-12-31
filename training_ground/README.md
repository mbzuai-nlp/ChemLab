# The training ground of ChemLab

Its name in the code is RUA, for robot-using agents.

RUA lets a language model that can see drive a simulated robot with two dexterous hands through whole chemistry-lab jobs, and trains it on them by
reinforcement learning. The model gets camera pictures and a page of measured facts, and answers with a few lines of Python that call the robot's
controls (`move`, `hand`, `press`, `turn`, `base`, ...). The lines run in a physics simulation of a full lab (Isaac Sim, Isaac Lab), and every step is
judged by what happened in the scene, not by what the model says.

<p align="center"><img src="rua/docs/robot_hand.webp" width="760" alt="Two black robot fingertips hold the white cap just above the open sample tube"></p>
<p align="center"><sub>Thumb and finger lift the cap off a sample tube. Rendered in Blender from a recorded state of the simulation.</sub></p>

- Ten jobs in five lab rooms, each with about 110 to 300 steps for the hands.
- A training loop (policy gradient) for a local vision-language model: many simulators, policy server, trainer, and an exam that asks one policy after another the same list of steps.
- One simulator can also serve as an environment for your own trainer (`rua/rl_lab/env.py`: `reset`, `step`, also over HTTP).
- Two robots, and a way to add your own.

This folder is the code. The other half, the labs, is the folder `training_ground/` of the [Hugging Face dataset](https://huggingface.co/datasets/Ziruibest/ChemLab/tree/main/training_ground);
"Get the two halves" below says where to put it. The texts here call the two halves `code/` (this folder) and `lab/` (the labs).

## Words
| word | meaning |
|---|---|
| job | one whole piece of lab work in its own room, e.g. "make an ester and follow it by gas chromatography" (in the code: task) |
| step | one thing the hands do, e.g. "Pick up bottle_100ml_1." (in the code: verb) |
| turn | one answer of the model within a step; then it reads what happened and gets new pictures |
| helper | puts the things of a step that failed, or was not asked, where they belong, so that the long job goes on; a failed step stays failed |
| judge | the program that looks at the scene after a step and says done or not done |
| round | many steps played by all simulators, then one update of the model |
| slot | the number of a simulator on your machine, 1 to 64 |
| text world | the program that keeps the lab's chemistry, amounts and instrument readings, and takes typed commands |

## The ten jobs
| job | what is done | room | steps for the hands | use |
|---|---|---|---|---|
| `l6_lab1_gc_monitored_ester` | make isoamyl acetate, follow it by gas chromatography | 1, synthesis | 237 | training |
| `l6_lab1_acetanilide_campaign` | make, recrystallise, dry and check acetanilide | 1, synthesis | 299 | training |
| `l6_lab2_icp_calibration` | copper and zinc in a rinse water by ICP emission | 2, analysis | 189 | training |
| `l6_lab3_calcination` | burn calcium carbonate to the oxide; X-ray diffraction and surface area | 3, materials | 291 | training |
| `l6_lab4_sensitiser_qc_photoox` | check a dye, then a photo-oxidation followed by NMR | 4, spectroscopy | 264 | training |
| `l6_lab4_plga_np_size` | make polymer nanoparticles and measure their size | 4, spectroscopy | 283 | training |
| `l6_lab5_parr_hydrogenation` | hydrogenate styrene in a pressure reactor | 5, process and gas | 158 | training |
| `l6_lab2_water_panel` | anions, organic carbon and mercury in one river water | 2, analysis | 197 | exam |
| `l6_lab3_cuo_reduction` | reduce copper oxide to copper in a tube furnace | 3, materials | 117 | exam |
| `l6_lab5_spray_dried_mannitol` | spray-dry mannitol and check the powder | 5, process and gas | 123 | exam |

Of these 2,158 steps 2,147 have been done at least once, by the model or by commands written by hand. 11 are not done yet. The helper does 11 steps, nine of them among those. Once is not reliable; `KNOWN_LIMITS.md` names the open ones.
Our own runs trained on the first seven and never on the last three. Please keep it so if you want to compare with others.
What is typed at the lab's instruments, and in which order, comes with the package as a recorded list and is typed for the model; the model is asked for the hands' work only.
The walks between the stations are steps too, but the model is not asked for them. With them the lists have 158 to 432 entries (the ester 354), and `--start-verb` counts these.

## What you need
- Linux on x86-64 with glibc 2.35 or newer (Ubuntu 22.04 or later) and one NVIDIA card. Isaac Sim asks for an RTX card; we have used H200 cards and nothing else. The physics runs on the processor.
- For one simulator: a whole processor core, 7 GB of main memory (measured 4.7 to 5.3 GB, at most 7.0), and 0.7 GB of the card's memory once the room is open. The program that draws the pictures takes 3 GB of main memory and about 1 GB on the card for a room.
- Disk: about 2.3 GB for `lab/`, 0.2 GB for `code/`, 26 GB for the simulator's Python (12 GB to download), about 10 GB for the training's. A room writes up to 2 GB an hour, mostly less than 0.6. While `pip` installs Isaac Sim it needs another 15 GB for temporary files: if `/tmp` is small, set `TMPDIR` to a larger folder.
- Python 3.12 with Isaac Sim 6.0 and Isaac Lab 3.0 (`requirements_sim.txt`). You install them yourself, under NVIDIA's terms. The list was installed once from scratch, on our machine, in 26 minutes; the quick start and our tests ran in it.
- The labs, `lab/`: instruments, labware, rooms and the text world, from Hugging Face (next section).
- From your Linux: `gcc` (or another C compiler called `cc`; the lab's terminal program is compiled at the first start), `numactl` and `curl`; `ss` and `bc` as well if a model runs on this machine.
- The first start fetches about 10 MB from NVIDIA's server; later starts need no net.
- For a training, or a model of your own on this machine: a second Python (`requirements_train.txt`; how to install it stands at its head; its second step compiles for a quarter of an hour and needs `nvcc` from CUDA 13) and more memory on the card, or more cards. Measured: Qwen3.5-9B 58 GB for the policy server and 32 GB for the trainer, Qwen3.8-27B 110 to 118 GB and 86 to 95 GB.

## Get the two halves
The code comes with the GitHub repository. Of the dataset you need only the folder `training_ground/`: 2.3 GB in about 7,000 files.
```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab
python3.12 -m venv env && source env/bin/activate
env/bin/python -m pip install -U huggingface_hub
hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir labs
mv labs/training_ground ChemLab/lab                 # the labs lie beside this folder and are called lab
cd ChemLab/training_ground
```
Do not download the labs into the repository itself: both halves are called `training_ground/`, and the files that both have (`LICENSE`, `NOTICE`, `README.md`) would overwrite each other.
Is every file there and whole? `(cd ../lab && awk -F'\t' '{print $1"  "$3}' FILES.tsv | sha256sum --quiet -c) && echo whole`

**No card at hand?** With the labs and any Python 3.12 that has `numpy` and `pyyaml` you can play a whole job against a made-up lab in which every action succeeds: `rua/GUIDE.md`, section 3, "A whole task without simulator, card and model". It takes two to four minutes and shows the steps, the questions to the model and the records.

## Quick start: one card, one room, one step
All commands are given from this folder, `ChemLab/training_ground/`.

**1. Say where things are.**
```bash
export RL_SIM_PY=/path/to/isaac/python PY=/path/to/isaac/python
export CHEMLAB_LAB=/path/to/lab                     # only when the labs lie elsewhere than in ChemLab/lab
export RL_ROOT=/path/to/a/new/folder                # everything you make is written here
export PYTHONDONTWRITEBYTECODE=1
```
The first start asks once whether you accept NVIDIA's Omniverse licence. To answer beforehand, or where nobody sits at the terminal: read it, then `export OMNI_KIT_ACCEPT_EULA=YES`.
`$PY rua/where.py` shows which folders will be used and what is missing. All settings that are meant for you: `rua/docs/SWITCHES.md`.

**2. Start the simulator.** It is up after one to two minutes; the room itself is opened by the first job, in step 3. It wants 4 GB free on the card and then holds about 0.7 GB (other limits: `RUA_GUARD_MIN_FREE_MB`, `RUA_GUARD_FLOOR_MB`).
```bash
RL_LAB=room:lab1 rua/rl_lab/host_up.sh 1 0 19101     # slot 1, card 0, port 19101
cat $RL_ROOT/logs/start_slot1.json                    # "healthy": true; if not, the reason stands there and in start_slot1.err
curl -s http://127.0.0.1:19101/rua/health
```

**3. Let the job run without a model.** Every step ends at once and the helper does the work. The first job after a start opens the room and prints nothing meanwhile. The very first time this takes up to ten minutes, because Isaac Sim prepares the shapes of the lab once and keeps them; later two to five. At the end stands `"end": "max_commands"`; the steps read `ABSTAINED` and the score is 0, because no model was asked.
```bash
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester --model nothing --on-fail assist --max-commands 12 --out $RL_ROOT/try
```

**4. Do one step yourself.** Each prompt is written to `prompt_<k>.txt` (the controls stand in `system_1.txt`); the program waits for your `reply_<k>.txt`, one block of Python. Here step 28, picking up a bottle of acetic acid; the reply that comes with the code does it. The helper first does the 27 steps before it: two to five minutes.
```bash
mkdir -p $RL_ROOT/by_hand                             # the replies may lie there before they are asked for
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester --model spool:$RL_ROOT/by_hand --on-fail assist --start-verb 28 --max-verbs 1 --out $RL_ROOT/one &
cp rua/docs/example_reply.txt $RL_ROOT/by_hand/reply_1.txt                       # what the model reads: prompt_1.txt; what came of the reply: prompt_2.txt
printf '```python\ndone()\n```\n' > $RL_ROOT/by_hand/reply_2.txt; wait
grep -B5 '"by": "host"' $RL_ROOT/one/labtask.json                 # the judge's word on step 28: "success": true, "code": "OK" (the 27 steps before it say "by": "helper")
```

**5. Let a model do it.** Any server on this machine that speaks the OpenAI chat form, takes pictures and wants no key (for example SGLang). The backend is called `local_qwen` whatever the model is.
```bash
rua/rl_lab/eyes_up.sh 0 18770                         # draws the camera pictures
export RUA_VISION_URL=http://127.0.0.1:18770          # without it the model gets text only
export RUA_LOCAL_URL=http://127.0.0.1:8000/v1 RUA_LOCAL_MODEL=name-in-its-/models-list
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester --model local_qwen --on-fail assist --max-verbs 1 --out $RL_ROOT/one_model                # the judge's word: "verdict" in $RL_ROOT/one_model/labtask.json
```

**6. End.**
```bash
kill $(cat $RL_ROOT/logs/eyes_18770.pid); rua/rl_lab/host_down.sh 1
```
Another step: `--start-verb N`, its number in the job's list; the helper does what stands before it. How to see the list: `rua/GUIDE.md`, section 3.
Training, watching a run, and the exam: `rua/GUIDE.md`.

**Tests**, without a simulator and without a card: `rua/rl_lab/suite.sh` (it asks NVIDIA's licence question too, because some tests use libraries that come with Isaac Sim). Expect about 8,100 passed, some 60 skipped and none failed, in 5 to 15 minutes on 18 cores; the last lines say so and give the reasons for skipping (most often: something that is not part of the package, or `RL_MODEL` is not set). How to run only the tests that your change can reach: `rua/GUIDE.md`, section 9.

## What a reward is
Two things are read from the scene, never from the model's words:

- **The judge**, after a step: a thing is picked when the hand carries it, placed when it stands at the asked place within that place's tolerance, a key is pressed when the finger pushed it as far as that key asks, a cap is on when it sits on its thread and is turned as far as the step asks.
- **Progress**, a number between 0 and 1 after every turn: for a pick, the hand comes nearer, touches from two sides, grips, lifts. It reaches 1 only when the judge says done.

A turn earns the change of the progress. A step earns 1 when it is done, else half of the progress it made. Small amounts are taken off for an answer that runs nothing, for saying "done" when it is not, and for things dropped, spilled or knocked over.
The model never sees the number or the verdict. It is told facts (where things are, sizes, limits, what stopped the hand), not how to do the step. All values: `rua/rl_lab/CONTRACT.md`.

## What training has shown
One exam on single hand steps, held on 28 December 2026: 312 steps from all ten jobs, asked of the untrained and the trained model (Qwen3.8-27B) at the same time in the same rooms.
- The trained model did **90.4 of 100 steps, the untrained one 75.1**: 15.3 more (95 % range 12.7 to 17.8). On the three jobs it had never trained on it was 9.5 more (4.5 to 14.5).
- The gain is in picking things up, in doors and in taking caps off. For pressing keys no difference could be told, and for putting things down only a small one that rests on four steps asked again after a judge was mended.
- This was measured on a newer version of the labs than the one in this package, and **you cannot repeat it from the package**: the trained model, the exam's own program and those labs are not in it.
- The trained model had 171 updates in about 39 hours. The last 64 of them, in two trainings, showed no further gain over the model each training began with.
- No model has done a whole job alone.

## Robots
- **Unitree G1-D with Dex3-1 hands** (three fingers each, wheels, a lifting column): the default, and the only one we trained with.
- **Unitree H2 Plus**: a job runs from beginning to end with it when the helper does the steps; few kinds of steps have been shown by hand, nothing was trained.

Your own robot: a folder `rua/bodies/<name>/` with its numbers, controls, cameras and the text the model is told, and an adapter for one hand interface. The lab's rules and judges name no robot. How: `rua/GUIDE.md`, section 6.

## Licences
- Our code: MIT (`LICENSE`), in the labs too. Our labs: CC BY-NC 4.0, no commercial use. Parts made by others keep their own terms: `NOTICE` (file by file), `CREDITS`, the texts in `licenses/`, and for the labs `lab/NOTICE` with the texts in `lab/licenses/`.
- Some instrument records in the labs hold reference data (spectra, tables) whose sources set narrower terms or state none; they are listed file by file in `lab/licenses/data_of_others.tsv`.
- Isaac Sim is NVIDIA's and is not part of this package. Neither are the manuals of the instruments' makers.
- The robots' descriptions are Unitree's (BSD-3-Clause), the loop of prompt, code and answer is built on X-Harness (Apache-2.0), the lab on Matterix, a framework for simulated laboratories, and on Isaac Lab (BSD-3-Clause).
- The instruments are models made after real products. Product names belong to their owners.

## More
- [rua/GUIDE.md](rua/GUIDE.md): the full guide: run, train, examine, add your robot.
- [KNOWN_LIMITS.md](KNOWN_LIMITS.md): what does not work yet, and what the numbers mean.
