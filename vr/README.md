# Walk through the labs in virtual reality

Put on a Meta Quest 3 and stand in a ChemLab laboratory. The whole room has physics: doors and drawers move on their own hinges and
rails, bottles have weight, screw caps come off by turning. It runs in Isaac Sim 6.0.1 over OpenXR.

## What you need

- A Windows PC with an NVIDIA RTX card (tested: RTX 5090 Laptop, 24 GB) and [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/),
  which you install yourself under NVIDIA's terms.
- A Meta Quest 3 with its controllers, the Meta Horizon Link program on the PC, connected by a USB 3 cable or by Air Link, and Meta
  Horizon Link chosen as the OpenXR runtime (its settings, General).
- The labs: the folder `training_ground/` (2.3 GB) of the [ChemLab dataset](https://huggingface.co/datasets/Ziruibest/ChemLab), in a folder
  with a short path, because Windows stops at paths of 260 characters. Start where this page lies, with a Python of its own:

  ```bat
  python -m venv env
  env\Scripts\python -m pip install -U huggingface_hub
  env\Scripts\hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir C:\chemlab
  ren C:\chemlab\training_ground lab
  ```

  Take all of it: the rooms in `rooms/` use the instruments in `snapshot/`. If something is missing, `--check` below names it.

## Start

```bat
env\Scripts\python -m pip install usd-core numpy
env\Scripts\python start_vr.py --check --lab lab2 --guide lab2_open_a_bottle --labs-dir C:\chemlab\lab

C:\isaacsim\python.bat start_vr.py --precook --lab lab2 --labs-dir C:\chemlab\lab
C:\isaacsim\python.bat start_vr.py --lab lab2 --guide lab2_open_a_bottle --labs-dir C:\chemlab\lab
```

The first two lines look at the files without a simulator. The third prepares the collision shapes once (about 7 minutes); after that a
start takes less than a minute. Start Link in the headset before the last line. If it stays dark: Window, XR, Start VR in Isaac Sim.
The check takes every processor of the PC; `set PXR_WORK_THREAD_LIMIT=8` before it leaves some for you.

| Control | What it does |
|---|---|
| Grip button | take hold of what the small white ball touches; let go to release |
| Right stick | up: teleport, sideways: turn |
| Left stick | move |

Each hand pulls with at most 200 N and turns with at most 8 N m, so a heavy cylinder stays where it is, and a door stops at its stop.
`--lab lab1` to `lab5` choose the lab, `--start` the place, `--no-physics` is for looking only, `--mirror` sets what the desktop window
shows. Your own guide: copy the file in `guide/`, change the steps, run `make_panels.py`. `logs/` records the frame rate.

## What was tested

- In the headset, on the laptop above, in the analysis lab (`lab2`): one person walked the six steps of the guide in three minutes. They
  slid a balance door open, opened a cabinet, took a bottle out and unscrewed its cap with two hands.
- Frame rate in the headset: 36 pictures a second with physics in the whole lab (2,214 bodies), 68 to 72 with `--no-physics`.
- That was an earlier copy of this lab. The published files and the other four labs passed `--check`; they have not been worn in a headset.
- Limits: a cap cannot be screwed back on, and the under-counter fridge LGUex1500 closes harder than the hand can pull.

Licence: MIT (code), CC BY-NC 4.0 (labs). Meta Quest and Meta Horizon Link are trademarks of Meta, Isaac Sim of NVIDIA; neither company
is connected with this project.
