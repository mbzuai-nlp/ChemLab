# Stand in a lab, and make pictures of it

**English** · [中文](09_vr_and_pictures_zh.md) · [Map of the handbook](README.md)

Goal of this page: you walk through a lab with a headset on, take a bottle out of a cabinet and unscrew it. After that: pictures of a lab with Unreal Engine, and what a picture costs in time.

![A hand unscrews the cap of a brown bottle in the analysis lab, seen through the headset](../media/figs/headset_open_bottle.webp)

*Recorded in the headset, in the analysis lab.*

| What | What it needs | Time |
|---|---|---|
| [1. Check the files](#1-check-the-files) | any computer with Python 3.12, 2.3 GB of disk | download 17 minutes, check half a minute (measured) |
| [2. Into the headset](#2-into-the-headset) | a Windows PC with an NVIDIA RTX card, Isaac Sim 6.0.1, a Meta Quest 3 | once 7 minutes to prepare a lab, then under a minute a start |
| [3. A tour of your own](#3-a-tour-of-your-own) | a text editor | minutes |
| [4. Pictures with Unreal](#4-pictures-with-unreal) | Linux, an NVIDIA RTX card, Unreal Engine 5.8 | half a minute to prepare a corner of a lab, about 40 ms a request for two small cameras |

These are the same rooms the [robot](08_robots.md) works in.

## 1. Check the files

**Windows.** The labs get a short path, because Windows stops at 260 characters and the longest file name inside already has 156:

```bat
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab
cd ChemLab\vr
python -m venv env
env\Scripts\python -m pip install usd-core numpy pillow huggingface_hub
env\Scripts\hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir C:\chemlab
ren C:\chemlab\training_ground lab
```

**Linux.** With [page 1](01_first_ten_minutes.md) done, begin at the second block, in the folder `ChemLab`:

```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab && cd ChemLab
python3.12 -m venv .venv && source .venv/bin/activate && which python     # has to end in ChemLab/.venv/bin/python
```
```bash
.venv/bin/python -m pip install usd-core numpy pillow huggingface_hub
.venv/bin/hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir ../labs
mv ../labs/training_ground lab
```

If you did the first part of [Robots](08_robots.md), the labs are there already; you need only the line with `pip`.

`usd-core` reads USD, the file format of the rooms. Take the whole folder `training_ground/`: the rooms use parts from several of its folders, and with `rooms/` alone the check below finds joints missing.

Now the check. It opens the room as a file, without a simulator and without a graphics card. For half a minute it takes every processor of the computer. On a machine that you share, hold it to eight first: `export PXR_WORK_THREAD_LIMIT=8` (Windows: `set PXR_WORK_THREAD_LIMIT=8`). Windows:

```bat
env\Scripts\python start_vr.py --check --lab lab2 --guide lab2_open_a_bottle --labs-dir C:\chemlab\lab
```

Linux:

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

So the room holds 2,189 bodies that can move, 1,272 joints of doors, drawers and levers, and 619 caps that can be screwed off. If the last line is not `check: ok`, the lines above it name what is missing.

## 2. Into the headset

You need, beside the PC and the headset with its two controllers:

- [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/), which you install yourself under NVIDIA's terms. Below it lies in `C:\isaacsim`.
- Meta Horizon Link on the PC, connected by a USB 3 cable or by Air Link, and chosen as the *OpenXR runtime* (in its settings, under General). OpenXR is the interface through which Isaac Sim finds a headset.

Once for every lab, without the headset. Isaac Sim works out the shapes for collisions and keeps them; about 7 minutes:

```bat
C:\isaacsim\python.bat start_vr.py --precook --lab lab2 --labs-dir C:\chemlab\lab
```

Then start Link in the headset, and:

```bat
C:\isaacsim\python.bat start_vr.py --lab lab2 --guide lab2_open_a_bottle --labs-dir C:\chemlab\lab
```

In less than a minute you stand in the analysis lab, with a green light to follow. If the headset stays dark: in Isaac Sim, *Window*, *XR*, *Start VR*.

![The first panel of the tour](../../vr/guide/lab2_open_a_bottle_0.png)

The tour has six stops: walk to the balance, slide one of its glass doors open, walk to the cabinet, take out the brown bottle, unscrew it with two hands, done. It took our tester three minutes.

### Your hands

| Control | What it does |
|---|---|
| Grip button | take hold of what the small white ball touches; let go to release |
| Right stick | up: jump to the spot you point at; sideways: turn |
| Left stick | move |

- A hand pulls with at most 200 N, about the weight of 20 kg, and turns with at most 8 N m. A heavy gas cylinder stays where it is, and a door stops where a real one would.
- If a thing gets stuck and your hand goes on, it slips out of the hand at 35 cm.
- **A screw cap:** one hand holds the bottle. Put the other palm on the cap, hold the grip, turn counter-clockwise, let go, turn back, grip again. It takes one and a quarter turns in all. A cap cannot be screwed back on.

### Another lab, another place

`--lab` chooses the room, `--start` the place where you stand:

| `--lab` | room | `--start` |
|---|---|---|
| `lab1` | synthesis | `fume_hood`, `rotary_evaporator`, `balance` |
| `lab2` | analysis | `icp_corner`, `balance`, `gas_chromatograph` |
| `lab3` | materials | `furnace`, `x_ray_diffractometer`, `ball_mill` |
| `lab4` | spectroscopy | `raman_microscope`, `fluorescence`, `fume_hood` |
| `lab5` | process and gas | `pressure_reactor`, `spray_dryer`, `robot_arm` |

`--start-at X,Y,LOOKX,LOOKY` puts you anywhere, in metres. `--no-xr` opens the lab in a window on the desktop, without a headset.

### When it is not smooth

Every start writes `vr/logs/vr_<time>.log`, with the frame rate every five seconds. On a laptop with an RTX 5090 (24 GB) we had 36 pictures a second with physics in the whole lab, and 68 to 72 with `--no-physics`: then you can look and walk, but take nothing. Two more options to try: `--xr-res 0.8` (fewer pixels) and `--xr-quality performance`.

## 3. A tour of your own

A tour is a text file in `vr/guide/`. This one has two stops, in the synthesis lab. Save it as `vr/guide/my_first.json`:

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

`target` is where the green light stands: the name of a thing in the room. `check` says when the stop is done:

| `type` | done when |
|---|---|
| `near` | you stand within `r` metres of the target |
| `joint_ge` | one of the `joints` of `prim` is open at least `value` (metres; degrees for a hinge) |
| `moved` | the thing `body` was carried `d` metres |
| `cap_off` | the cap `cap` is off |
| `none` | the last stop |

Draw the panels, check, go (on Windows `env\Scripts\python` in place of `python`, and `--labs-dir C:\chemlab\lab` behind the second line):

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

The panels are drawn with the font DejaVu Sans, on Windows with Arial. For Chinese text name another: `--font FILE.ttf`.

## 4. Pictures with Unreal

*This is for the cameras of a robot, or for a still picture. The headset above does not use Unreal.*

A physics simulator knows where every body is. It sends these places to a small server inside Unreal Engine 5.8, and gets back a colour picture and a depth picture (how far away each point is) for every camera. The two programs can stand on two machines.

```mermaid
flowchart LR
  A["a corner of the lab<br/>USD file"] -- "export, build<br/>no graphics card" --> B["scene for Unreal"]
  B -- "import, once" --> C["render server<br/>Unreal Engine 5.8"]
  D["simulator<br/>or your program"] -- "where every body is" --> C
  C -- "colour + depth" --> D
```

**The first half needs no graphics card.** It cuts out the corner with the balances of the analysis lab, 2.5 m around, and translates its materials. In the folder `ChemLab/render_ue5`, on Linux, with the environment of part 1 active:

```bash
export LAB=$PWD/../lab                                 # the labs of part 1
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

5 seconds for the export, 11 for the scene, on eight processors; 180 MB on the disk. Both programs, too, take every processor they find, unless `PXR_WORK_THREAD_LIMIT` is set as in part 1. `--center` is the middle of the corner on the floor, `--eye` the place of the camera, `--look` the point it looks at, all in metres.

**The second half needs Unreal**, which you get from Epic Games under its licence, and an empty C++ project with the plug-ins *USD Importer* and *Python Editor Script Plugin*:

```bash
export UE_ROOT=~/UnrealEngine UE_PROJECT=~/MyProject/MyProject.uproject
unreal/ue.sh plugin                                    # builds our plug-in: about a minute, once
unreal/ue.sh import balance
unreal/ue.sh serve balance                             # answers after about 15 seconds
python ue5_client.py out/balance/export.json --out pictures
unreal/ue.sh stop
```

In a program of your own, started in `render_ue5/`:

```python
from pxr import Usd
from export_from_usd import bodies_near, camera, packet
from ue5_client import Ue5Frames

stage = Usd.Stage.Open(".../rooms/l6/lab2v7phys/lab2v7phys_l6.usda")   # or the stage that your simulator holds
bodies = bodies_near(stage, (23.2, 2.7), 2.5)                          # the same corner as above
cameras = {"scene": camera((21.9, 3.9, 1.7), (23.5, 2.6, 1.1))}
renderer = Ue5Frames()
for step in range(100):
    ...                                                                # one step of your physics
    out = renderer.render(packet(stage, bodies, cameras, step))        # reads the places from the stage
    out["scene"]["rgb"], out["scene"]["depth"]                         # depth in millimetres
```

- Unreal on another machine: `ssh -N -L 18990:127.0.0.1:18990 USER@RENDER_MACHINE`. The server listens on its own machine only.
- Many simulators, one renderer: `python broker.py --port 18992 --upstream 127.0.0.1:18990` puts them in a queue.
- Its memory grows by about 5 MB a request. Start it anew every 3,000 requests or so; that takes 22 seconds.
- Glass is drawn opaque.

## 5. What a picture costs

| Pictures | Machine | Time |
|---|---|---|
| headset, whole lab with physics | laptop, RTX 5090 | 36 a second |
| headset, `--no-physics` | the same | 68 to 72 a second |
| Unreal, two cameras 424 x 240, colour and depth | the same, over an SSH tunnel | 37 ms for all four pictures (median), 23.8 times a second |
| Unreal, one camera 848 x 480 | the same | 94 ms, most of it the way through the tunnel |
| Unreal, one camera 1272 x 720 | the same | 195 ms, likewise |
| Unreal, 32 programs sharing one renderer | the same | 12.7 requests a second in all |
| the robot's own pictures in [training](08_robots.md#4-train), 640 x 480, flat colours | a card of the training machine | the first of a room 5 to 35 s, then 0.01 to 0.03 s |

For Unreal the card was hardly the limit: 2.3 to 2.8 GB of its memory, 13 % load with one program. One processor core was. We have no fair comparison with Isaac Sim's own renderer.

That is why the robot trains with the plain pictures: a round of training asks for thousands.

## 6. What was tried, and what not

- **In the headset:** the analysis lab, by one person, on the laptop above, with an earlier copy of the files. The published files and the other four labs passed `--check`; nobody has worn them yet. If you do, [tell us](https://github.com/mbzuai-nlp/ChemLab/issues) how it went.
- **With Unreal:** four work benches, live, while a robot picked up a bottle. The corner of part 4 was exported and built; it has not been imported into Unreal yet.
- A whole lab, 11.4 million triangles, was once imported into Unreal in 138 seconds. Its speed was not measured.

The short versions, with all limits: [`vr/README.md`](../../vr/README.md), [`render_ue5/README.md`](../../render_ue5/README.md). Something does not work? [When something goes wrong](10_when_something_goes_wrong.md).
