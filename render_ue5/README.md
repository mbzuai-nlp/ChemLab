# Draw a lab with Unreal Engine 5

A render server for robot cameras. A physics simulator sends the pose of every body; Unreal Engine 5.8 moves the scene to those poses and
sends back a colour and a depth picture for each camera. Simulator and renderer can stand on two machines: we ran Isaac Sim on one and
Unreal on a laptop with an RTX 5090.

| Measured on an RTX 5090 Laptop, over an SSH tunnel | |
|---|---|
| Two cameras, 424 x 240, colour and depth | 23.8 requests a second (48 colour and 48 depth pictures), median 37 ms |
| One camera, 848 x 480 / 1272 x 720 | median 94 ms / 195 ms, most of it the way through the tunnel |
| 32 clients sharing one renderer (`broker.py`) | 12.7 requests a second in all, no errors |
| Graphics memory; load of the card | 2.3 to 2.8 GB; 13 % with one client (one CPU core is the limit) |

## What is here

- `export_from_usd.py`, `build_ue_stage.py`, `usd_for_ue5.py`: turn a corner of a lab, or a whole one, into a stage Unreal reads, with
  Isaac's materials translated. OpenUSD only, no graphics card.
- `unreal/`: our plug-in `ChemCapture` (C++ source), the import scripts, the render server, and `ue.sh`, which runs them.
- `ue5_client.py`, `broker.py`, `clrb_protocol.py`: the Python client, the queue for many clients, the messages.

## Run it

You need Linux, an NVIDIA RTX card, Unreal Engine 5.8, which you get from Epic Games under its licence, and an empty C++ project with the
plug-ins *USD Importer* and *Python Editor Script Plugin*. `LAB` is the folder with the labs (`training_ground/` of the
[ChemLab dataset](https://huggingface.co/datasets/Ziruibest/ChemLab)).

```bash
python3 -m venv env && source env/bin/activate
env/bin/python -m pip install usd-core numpy pillow
export UE_ROOT=~/UnrealEngine UE_PROJECT=~/MyProject/MyProject.uproject
python export_from_usd.py $LAB/rooms/l6/lab2v7phys/lab2v7phys_l6.usda out/balance \
    --center 23.2 2.7 --radius 2.5 --eye 21.9 3.9 1.7 --look 23.5 2.6 1.1
python build_ue_stage.py out/balance work/scenes/balance
unreal/ue.sh plugin && unreal/ue.sh import balance && unreal/ue.sh serve balance
python ue5_client.py out/balance/export.json --out pictures        # after about 15 seconds
unreal/ue.sh stop
```

The two Python steps before Unreal use every processor of the machine. On a machine that others share, `export PXR_WORK_THREAD_LIMIT=8`
first: it limits the threads of the USD library.

From another machine: `ssh -N -L 18990:127.0.0.1:18990 USER@RENDER_MACHINE`; the server listens on its own machine only. In your own
loop, make a packet after each physics step (`export_from_usd.packet`) and call `Ue5Frames().render(packet)`.

## What was tested

- With Unreal: four work benches exported from a running Isaac Sim, and live while a robot picked a bottle up. At five moments of that pick
  the bottle was drawn where the physics had it, and its depth agreed (room camera).
- Without Unreal: these cleaned-up copies. The client, the broker and the messages pass their tests (`python -m unittest discover tests`);
  the corner in the example above was exported and built, 61 moving bodies. It has not been imported into Unreal yet.
- A whole lab (11.4 million triangles) was imported with an earlier version of `ue_import_lab.py` in 138 seconds. Its speed was not
  measured, and we have no fair comparison with Isaac Sim's own renderer.
- Limits: glass is drawn opaque, no Lumen in the server, one scene at a time. The server's memory grows by about 5 MB a request: restart
  it every 3,000 requests or so (22 seconds).
- This is for robot cameras. The virtual-reality walk in `vr/` runs in Isaac Sim, not in Unreal.

Licence: our code is MIT. Nothing of Unreal Engine is included. Unreal is a trademark of Epic Games, which is not connected with this
project.
