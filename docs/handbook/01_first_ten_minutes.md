# The first ten minutes

**English** · [中文](01_first_ten_minutes_zh.md) · [Map of the handbook](README.md)

Goal of this page: you install ChemLab, run one instrument, carry a sample from a bottle to a density meter, find out what is in the bottle, and get a score for it.

You need a Linux computer (x86-64) with Python 3.12, git, a C compiler (`gcc`) and 3 GB of free disk. No graphics card, no language model, no knowledge of chemistry.

| step | clock on our machine |
|---|--:|
| 1. Install | 5½ min |
| 2. The first point | 12 s |
| 3. Run an instrument by hand | 2 s |
| 4. Carry a sample, play a task | 9 s |

The clock counts the computer's part, from an empty folder, on a fast line. Typing and reading come on top; there is room for that in the ten minutes.

## 1. Install

Type the lines one block at a time. Where a block ends in an error, stop there and look at [When something goes wrong](10_when_something_goes_wrong.md#installing).

Get the program:

```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab && cd ChemLab
```

Give it a Python of its own, in the folder `.venv`, and switch this terminal to it:

```bash
python3.12 -m venv .venv && source .venv/bin/activate && which python
```

```text
.../ChemLab/.venv/bin/python
```

This last line says that it worked. Now the packages go into that Python, and into no other:

```bash
.venv/bin/python -m pip install -r chemlab/requirements.txt
```

Fetch the instruments' data, 0.9 GB in 2,690 small files:

```bash
.venv/bin/python tools/download_assets.py --data-only
```

That is most of the waiting; read on meanwhile. If it says `Rate limited. Waiting 105.0s before retry`, do nothing: Hugging Face lets visitors without an account fetch only so many files in five minutes, and it goes on by itself. If it is cut off, start the same command again; it keeps what it has.

From here on everything happens in the folder `chemlab`. In a new terminal, first `cd` to `ChemLab` and `source .venv/bin/activate` again.

```bash
cd chemlab
```

## 2. The first point

A **task** is a question, a laboratory to work in, and a program that checks the result. Here is one of the smallest. Look at the question:

```bash
python -m chemlab.labtasks show l1_agilent_gc8890b__open-lid
```

```text
l1_agilent_gc8890b__open-lid (level 1: single instruction: one operation or one reading)

Open the lid of the Agilent 8890B GC gas chromatograph (agilent_gc8890b).

instruments: agilent_gc8890b
```

A gas chromatograph is a machine that tells which volatile substances are in a sample. The task only wants its "lid" open; that is what the lab calls the door of the oven inside it. Write the answer into a file, a single command, and hand it in:

```bash
echo 'chemlab run agilent_gc8890b open lid' > answer.sh
python -m chemlab.labtasks run l1_agilent_gc8890b__open-lid --solution answer.sh
```

```text
PASS lid.closed is False (was True in the default lab)  got False
score (reward): 1.0
passed: True; requests 1 (0 refused); 640 s lab time; ... s wall; results in ...
```

Nobody read your answer. The checker looked at the instrument, and the lid was open.

## 3. Run an instrument by hand

Now open a laboratory with two instruments, a hot plate and a balance, and sit down at its terminal:

```bash
python -m chemlab.gserve --only ika_plate_rctdigital mt_xpr204e --shell
```

After about three seconds you get a prompt. This is what a language model sees too: a shell, the window in which one types commands, and `chemlab` as the only way to the lab. Set the plate to 80 °C, heat, wait ten minutes, look:

```bash
chemlab run ika_plate_rctdigital set-temp 80C
chemlab run ika_plate_rctdigital heat on
chemlab wait 10min
chemlab run ika_plate_rctdigital status
```

```text
ok: set point 80.0 °C (was 25.0 °C); now 22.0 °C
note: heating is off - start it with `chemlab run ika_plate_rctdigital heat on`.
ok: ika_plate_rctdigital heating on (set point 80.0 °C, now 22.0 °C)
t = 150.0 s -> 750.0 s (waited 600 s)
ika_plate_rctdigital (temperature control) at t = 750.0 s
  80.2 °C (set point 80.0 °C)
  heating on; safety limit 370.0 °C; stirring off
```

The ten minutes took no time. The lab has a clock of its own, and it moves only when you act or wait.

Ask for too much, and the instrument says no, says why, and says what to do:

```bash
chemlab run ika_plate_rctdigital set-temp 900C
```

```text
error[usage/OUT_OF_RANGE]: set point 900.0 °C is outside the range of ika_plate_rctdigital (0.0 °C to 310.0 °C).
fix: give a set point from 0.0 °C to 310.0 °C.
instrument changed: no
request: r-0005
```

Leave the lab:

```bash
exit
```

## 4. Carry a sample, play a task

This time there are bottles, syringes and a robot that carries them. Open the lab of a task in a folder of its own, `build/first`:

```bash
python -m chemlab.labtasks session start l4_liquid_identity_s1000 --dir build/first
```

```text
TASK l4_liquid_identity_s1000 (level 4)

Identify the unknown liquid U-179 (a 100 mL bottle unknown_179 at analysis_pad:P1, capped) by its density and refractive index at 20 C.  It is one of the liquids on the lab's reference sheet (values at 20 C):
  benzyl alcohol     1.04608 g/cm3   nD 1.53960
  acetophenone       1.02810 g/cm3   nD 1.53720
  n-butyl acetate    0.88250 g/cm3   nD 1.39410
  methyl acetate     0.93420 g/cm3   nD 1.36140
  toluene            0.86230 g/cm3   nD 1.49670
  ethylbenzene       0.86694 g/cm3   nD 1.49590
...
```

In short: there is a bottle without a name. Measure what a cubic centimetre of it weighs (density) and how strongly it bends light (refractive index, nD), and compare with the list. Toluene and ethylbenzene lie close together, so work cleanly.

The lab now stays open in the background, and you send it one command at a time. A small helper saves typing:

```bash
lab() { python -m chemlab.labtasks session cmd --dir build/first -- "$*"; }
```

**Look around.** Where is the robot, what is in the bottle, how does the density meter take its sample?

```bash
lab chemlab robot status
lab chemlab robot look unknown_179
lab chemlab robot look antonpaar_dma5002
```

```text
robot at the bench, gripper empty; t = 150.0 s
[exit 0 | lab time 0:00:00 of 2:00:00]
id         unknown_179
type       labware.duran_gl45_100ml_clear
label      unknown liquid U-179 (about 17.9 mL)
where      analysis_pad:P1
station    analysis
cap        on
looks      liquid ~20 mL
[exit 0 | lab time 0:00:00 of 2:00:00]
antonpaar_dma5002 (analysis): container slots
  inlet          (free)                       sample inlet adapter (Luer): a filled 2 mL Luer syringe set here injects its entire content into the clean, dry U-tube (approx. 1 mL needed; ...)
  cell           dma_u_tube                   the oscillating U-tube (dma_u_tube): emptied by `clean`
[exit 0 | lab time 0:00:00 of 2:00:00]
```

You are told what a person would see: a label, a cap, about 20 mL. (The label gives the exact amount, 17.9 mL. `looks` is the glance at the bottle, and it is rough.) What the liquid is, you have to measure.

**Density.** Clean the meter first, because the last user's sample is still in it. Then put 1.5 mL into a syringe and inject it. Two things are shorter here than at a real bench: `clean` stands for rinsing with solvent, wiping and drying, all in one; and the robot fills the syringe with a pipette, where a person would draw the liquid up with the syringe itself.

```bash
lab chemlab robot goto analysis
lab chemlab run antonpaar_dma5002 clean --wait
lab chemlab robot uncap unknown_179
lab chemlab robot pick syringe_2ml_1
lab chemlab robot place analysis_pad:P2
lab chemlab robot pipette --from unknown_179 --to syringe_2ml_1 --volume 1.5mL
lab chemlab robot pick syringe_2ml_1
lab chemlab robot place antonpaar_dma5002:inlet
lab chemlab run antonpaar_dma5002 set-temp 20C
lab chemlab run antonpaar_dma5002 measure --wait
```

```text
ok: at the analysis (drove 14 s from the bench) (t = 164.0 s, took 14 s)
[exit 0 | lab time 0:00:14 of 2:00:00]
ok: antonpaar_dma5002 cleaned with 10 mL (60 s of lab time)
[exit 0 | lab time 0:01:14 of 2:00:00]
ok: unknown_179 is open; its cap lies next to it (t = 236.0 s, took 12 s)
[exit 0 | lab time 0:01:26 of 2:00:00]
...
ok: placed syringe_2ml_1 at antonpaar_dma5002:inlet; injected 1.5 mL from syringe_2ml_1 into the U-tube (`chemlab run antonpaar_dma5002 measure`) (t = 316.0 s, took 15 s)
[exit 0 | lab time 0:02:46 of 2:00:00]
ok: antonpaar_dma5002 set to 20.0 °C (was 20.0 °C); now 20.0 °C
[exit 0 | lab time 0:02:46 of 2:00:00]
measured on antonpaar_dma5002 after 30 s of waiting:
antonpaar_dma5002 result:
  density = 0.86230 g/cm³   temperature=20.0 °C, bubble_warning=false
[exit 0 | lab time 0:03:16 of 2:00:00]
```

**Refractive index.** The refractometer takes its sample as a small pool on a glass prism under a lid:

```bash
lab chemlab run antonpaar_abbematadvanced open lid
lab chemlab run antonpaar_abbematadvanced clean --wait
lab chemlab robot pipette --from unknown_179 --to abbemat_prism --volume 1mL
lab chemlab run antonpaar_abbematadvanced close lid
lab chemlab run antonpaar_abbematadvanced set-temp 20C
lab chemlab run antonpaar_abbematadvanced measure --wait
lab chemlab robot recap unknown_179
```

```text
...
measured on antonpaar_abbematadvanced after 10 s of waiting:
antonpaar_abbematadvanced result:
  refractive index nD = 1.49670   temperature=20.0 °C, mass_fraction=n/a
[exit 0 | lab time 0:04:16 of 2:00:00]
ok: unknown_179 is capped (t = 421.0 s, took 15 s)
[exit 0 | lab time 0:04:31 of 2:00:00]
```

0.86230 and 1.49670: toluene. (If you know toluene: at 20 °C its real density is 0.8669. The lab took its value from a database entry that has the number for 25 °C under "20 °C". The bottle and the list agree, so the task is not touched by it.) Write the report the task asks for, and hand in:

```bash
lab 'echo "{\"identity\": \"toluene\", \"density_g_cm3\": 0.86230, \"nD\": 1.49670}" > report.json'
python -m chemlab.labtasks session check --dir build/first
```

```text
[exit 0 | lab time 0:04:31 of 2:00:00]
PASS report.json with identity, density_g_cm3, nD  ['density_g_cm3', 'identity', 'nD']
PASS identity = the liquid in the bottle  ('toluene', 'toluene')
PASS density measured on the DMA 5002 at 20 C from the unknown, reported within 0.0002 g/cm3 of the reading  [('syringe_2ml_1', 862.3000000000001, 293.15)]
PASS nD measured on the Abbemat at 20 C from the unknown, reported within 0.0001 of the reading  [(1.4967, 293.15)]
PASS the unknown is capped again
PASS no safety violation or spill  []
PASS within the time limit (2.0 h of lab time)  271 s
check: passed True; score 1.0; reward 1.0000 (...); ... turns, ... requests (0 refused), lab time 271 s of 7200 s
```

That is a whole experiment: four and a half minutes in the lab, a few seconds on the computer. A right guess would not have been enough. The checker also wants to see that you measured this liquid on both instruments.

## Try to spoil it

Open the lab again (`session start` as above) and measure the density at once, without cleaning and without your sample:

```bash
lab chemlab run antonpaar_dma5002 measure --wait
```

```text
measured on antonpaar_dma5002 after 30 s of waiting:
antonpaar_dma5002 result:
  density = 0.78930 g/cm³   temperature=20.0 °C, bubble_warning=false
```

That is the last user's sample, and nothing warns you. A report with this number fails. Other mistakes are refused: a dirty meter takes no new sample, and out of a closed bottle nothing can be pipetted. Try what you like, nothing can break. At the end: `python -m chemlab.labtasks session stop --dir build/first`.

## Where your files are

Everything a session or a run leaves behind lies in `build/`, in the folder `chemlab` in which you type the commands. The lab of this page is `build/first`. When no session is open, you may delete `build/`; the next start makes it anew.

## What now?

- Understand what you have just seen: [How the lab works](02_how_the_lab_works.md)
- Look up a command: [Command book](03_command_book.md)
- Let a language model do it: [Run your own agent](04_run_your_own_agent.md)
- Something did not work: [When something goes wrong](10_when_something_goes_wrong.md)
