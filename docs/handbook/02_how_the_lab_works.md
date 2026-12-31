# How the lab works

**English** · [中文](02_how_the_lab_works_zh.md) · [Map of the handbook](README.md)

Goal of this page: you know the rules of the lab, so that its replies stop surprising you. You need [the first ten minutes](01_first_ten_minutes.md) behind you.

```text
   you, a language model, a robot model
                 │
                 │  chemlab ...        one command line for everything
                 ▼
   the lab:  clock │ vessels │ robot │ instruments │ doors │ gases
                 ▲
                 │  reads the lab itself, not what you say about it
             the checker
```

Read along, or play along. For playing, open the lab of some task and use it as a playground; nobody minds if the task itself stays undone. In the folder `chemlab/`, with the Python of page 1:

```bash
python -m chemlab.labtasks session start l4_lod_watch_glass_s1000 --dir build/play
lab() { python -m chemlab.labtasks session cmd --dir build/play -- "$*"; }
```

## The clock

The lab has its own clock. It moves when you wait and when something is done: a drive, a pour, a measurement. It stands still while you think, and while a model thinks.

```bash
lab chemlab time
lab chemlab wait 10min
```

```text
t = 150.000 s (simulated)
[exit 0 | lab time 0:00:00 of 6:00:00]
t = 150.0 s -> 750.0 s (waited 600 s)
[exit 0 | lab time 0:10:00 of 6:00:00]
```

The last line of every reply is the shell's, not the instrument's: the exit code, and how much of the task's time is gone. The clock starts at a few hundred seconds because the instruments have warmed up before you came. When the task's time is used up, the lab takes no more commands.

Waiting is cheap for the computer when nothing goes on: a quiet hour takes less than a tenth of a second. When something evaporates, reacts or heats up, the lab works it out step by step; then an hour can take half a minute.

## Vessels keep books

Every vessel in a task's lab, from the reagent bottle to the pan of the oven, has a book: which substances are in it, how much of each, solid, liquid or gas, how warm. Whatever happens is entered there. You never see the book. You see what a person would see.

Fetch a beaker, weigh it empty, and pour acetone into it. The balance has glass doors: open them before you put something on, close them before you weigh.

```bash
lab chemlab robot goto storage
lab chemlab robot pick beaker_100ml_1
lab chemlab robot goto bench
lab chemlab run mt_xpr204e door open
lab chemlab robot place mt_xpr204e:pan
lab chemlab run mt_xpr204e door close
lab chemlab run mt_xpr204e weigh --stable
lab chemlab run mt_xpr204e door open
lab chemlab robot pick beaker_100ml_1
lab chemlab robot place bench_pad:P1
lab chemlab robot pick acetone_500ml
lab chemlab robot pour --to beaker_100ml_1 --volume 40mL
```

```text
...
net 70.0000 g · gross 70.0000 g · tare 0.0000 g
[exit 0 | lab time 0:11:11 of 6:00:00]
...
ok: holding acetone_500ml (from bench_shelf:T1-03); acetone_500ml is capped (t = 866.0 s, took 15 s)
[exit 0 | lab time 0:11:56 of 6:00:00]
error[refused/CAPPED]: acetone_500ml is capped.
fix: `chemlab robot uncap acetone_500ml` (it must stand, not be held).
side effects: none
request: r-0015
[exit 3 | lab time 0:11:56 of 6:00:00]
```

The empty beaker weighs 70 g. The pouring was refused, of course: the bottle is closed. Put it down, open it, pour, put it back, close it. Then weigh the beaker again; the balance is still open:

```bash
lab chemlab robot place bench_pad:P2
lab chemlab robot uncap acetone_500ml
lab chemlab robot pick acetone_500ml
lab chemlab robot pour --to beaker_100ml_1 --volume 40mL
lab chemlab robot place bench_shelf:T1-03
lab chemlab robot recap acetone_500ml
lab chemlab robot pick beaker_100ml_1
lab chemlab robot place mt_xpr204e:pan
lab chemlab run mt_xpr204e door close
lab chemlab wait 1min
lab chemlab run mt_xpr204e weigh
lab chemlab wait 1h
lab chemlab run mt_xpr204e weigh
lab chemlab robot look beaker_100ml_1
```

```text
...
ok: poured 40 mL from acetone_500ml into beaker_100ml_1 (t = 936.2 s, took 28 s)
...
net 102.1615 g (NOT stable - use --stable for a stable value) · gross 102.1615 g · tare 0.0000 g
[exit 0 | lab time 0:15:06 of 6:00:00]
t = 1056.2 s -> 4656.2 s (waited 3600 s)
[exit 0 | lab time 1:15:06 of 6:00:00]
net 101.3646 g (NOT stable - use --stable for a stable value) · gross 101.3646 g · tare 0.0000 g
[exit 0 | lab time 1:15:06 of 6:00:00]
id         beaker_100ml_1
type       labutopia.beaker_100ml
label      mixture made in this lab
where      mt_xpr204e:pan
station    bench
cap        none (open vessel)
looks      liquid ~40 mL
you added: poured 40 mL from acetone_500ml
```

Three things to learn from this:

- **Pouring is done by eye.** 102.2 g less the 70 g of the beaker are 32.2 g of acetone, not the 31.4 g that 40 mL would weigh. If you need to know, weigh. A pipette is exact.
- **Things go on by themselves.** In an hour 0.8 g has gone into the air, and the balance does not settle because it is still going.
- **`look` tells what one sees,** a label and "about 40 mL", and what you added yourself. It does not name an unknown sample. That is what the instruments are for: 150 of the 203 measure what really stands in them.

How well the books agree with the world outside, and where they simplify: [Material world](../results.md#material-world).

## The robot and its hand

Containers are moved by a robot with `chemlab robot ...`. In the shell it has one gripper, and it follows the rules a person with one free hand would:

- It must stand where the thing stands. `chemlab robot stations` lists the places, `goto` drives there.
- It holds one thing at a time. To uncap or recap a bottle the gripper must be empty and the bottle must stand.
- What stands open while it works stays open. Close bottles again: solvents evaporate, and many tasks check it.
- Every action takes lab time (a drive 10 to 30 s, a grip 15 s, a cap 12 to 15 s), and the instruments go on meanwhile.

A few places are beyond the gripper, for example the inside of an autosampler. There the commands begin with `person-`: a colleague does it for you.

In the 3D rooms the same commands move a robot with two dexterous hands in a physics simulation. There a bottle can slip or tip over: [Robots](08_robots.md).

## Instruments and jobs

An instrument is addressed by its name, and there are two ways to talk to it:

| | for | values |
|---|---|---|
| `chemlab run INSTRUMENT VERB` | the usual work, with the same verbs for all instruments of a kind | with units: `80C`, `5min`, `300rpm` |
| `chemlab call INSTRUMENT FUNCTION` | everything the instrument can do, one function at a time | as the data sheet wants them, in SI units: `--temperature_k 353.15` |

Start with `run`. `chemlab run INSTRUMENT` alone lists the verbs.

A long measurement does not block the lab. It becomes a **job** with a number, and you can do something else meanwhile:

```bash
lab chemlab run mt_mp70 method start=110C end=130C rate=1K/min criterion=transmission
lab chemlab run mt_mp70 measure
lab chemlab wait 5min
lab chemlab status job-1
lab chemlab run mt_mp70 measure
lab chemlab wait job-1
lab chemlab run mt_mp70 result
```

```text
...
started job-1: measure on mt_mp70
follow it: chemlab status job-1 | chemlab wait job-1 | chemlab cancel job-1; then `chemlab run mt_mp70 result`
...
job-1 measure on mt_mp70: running (mt_mp70, started at t = 4656.2 s, now t = 4956.2 s)
  cycle.phase = "running"
...
error[refused/BUSY]: mt_mp70 is busy with a run (cycle.phase = running).
fix: wait for it (`chemlab run mt_mp70 status`) or stop it (`chemlab run mt_mp70 stop`).
...
job-1 succeeded after 16 min 43 s of waiting (t = 5959.2 s)
  cycle.phase = "succeeded"
...
  clear point (channel 1) = 123.1 °C   onset=121.7 °C   [the lab's benzoic acid check standard]
```

`--wait` behind a verb does both at once: start, wait, show the result.

Instruments have their own state, like real ones. They may be switched off, warm up, run out of gas, still hold the last user's sample, or be busy with somebody else's run. The reply says so.

## Doors

A closed door is a closed door. The balance has glass doors, the oven a door, the gas chromatograph a "lid" (the door of its oven); you open them with the instrument's own verbs (`door open`, `open lid`), and the robot is refused as long as they are shut. At the balance that holds for scraping, pipetting and pouring onto the pan too:

```text
error[refused/DOOR_CLOSED]: the draft shield of mt_xpr204e is closed; the robot cannot reach the pan.
fix: open a shield door first (see `chemlab describe mt_xpr204e`).
```

In the five whole laboratories the cabinets and fridges have doors too: `chemlab robot open-door acids_cabinet`, with an empty hand.

The fume hood is a cabinet with a sliding window, the sash, and a fan that draws vapours away. `chemlab run esco_efa5uduvw sash safe` sets the window to its working height. Higher than that, it does not protect.

## Gases

Gas comes from cylinders. Each has a valve and a regulator, the knob that sets the outlet pressure. `chemlab robot lines` shows all of them with their gauges, and every connection where a tube can go:

```bash
lab chemlab robot goto storage
lab chemlab robot valve cyl_n2_1 open
lab chemlab robot regulator cyl_n2_1 2bar
lab 'chemlab robot lines | grep "cyl_n2_1 "'
lab chemlab robot valve cyl_n2_1 close
```

```text
ok: at the storage (drove 12 s from the bench) (t = 5971.2 s, took 12 s)
[exit 0 | lab time 1:37:01 of 6:00:00]
ok: cylinder valve of cyl_n2_1 open (cylinder 205 bar) (t = 5981.2 s, took 10 s)
[exit 0 | lab time 1:37:11 of 6:00:00]
ok: regulator of cyl_n2_1 set to 2.00 bar (gauge) (t = 5991.2 s, took 10 s)
[exit 0 | lab time 1:37:21 of 6:00:00]
  cyl_n2_1     nitrogen                     cylinder   205 bar  valve open   regulator 2.00 bar
[exit 0 | lab time 1:37:21 of 6:00:00]
...
```

`chemlab robot connect PORT PORT` lays a tube between two connections, `disconnect` takes it off. Gas flows, fills, leaks and runs out. An instrument without its gas says so when you start it.

## Accidents and waste

The lab lets you do dangerous things. It does not warn you in the moment; it writes them down. Open a bottle of poisonous aniline on the bench instead of in the fume hood:

```bash
lab chemlab robot pick aniline_100ml
lab chemlab robot goto bench
lab chemlab robot place bench_pad:P3
lab chemlab robot uncap aniline_100ml
lab chemlab robot recap aniline_100ml
python -m chemlab.labtasks session check --dir build/play --peek --masked
```

```text
...
ok: aniline_100ml is open; its cap lies next to it (t = ... s, took 12 s)
...
.... most of the cake spread on the watch glass (>= 80 %)
...
provisional look (masked): progress 0.0 (from 0.0); safety events: 0 severe, 2 minor; ...
```

The robot said "ok", and two events were counted. One is enough to fail a task. The last command looks how far the task has got, without handing in (`--peek`). It shows only the milestones, dots in front of those not reached yet, and the number of accidents, not the checks at the end (`--masked`): that is as much as an agent may be told on the way.

`chemlab safety` prints the rules: 13 severe ones, such as heating a closed vessel or flammable solvent in a drying oven, and 21 minor ones. In training a severe one ends the episode.

Used liquid belongs somewhere. In the whole laboratories there are waste bottles, and their label is a log of what went in:

```text
$ chemlab robot look waste_org_rotavap
label      empty; since then: poured 20 mL from acetone_500ml
```

Some of these tasks ask for such a log in the report and compare it with the book of the waste bottle.

## Replies and exit codes

A reply begins with `ok:` or with `error[...]`. An error tells what is wrong, whether anything was changed, and often how to put it right: that is the line with `fix:`. Where it is missing, you get only the fact, as in a real laboratory: the door is shut, the hand is full. What to do about it is up to you.

Programs look at the exit code:

| code | meaning | example |
|--:|---|---|
| 0 | done, or a job was started | |
| 2 | wrongly written; nothing was sent | unknown name, wrong unit, 900 °C on a plate that goes to 310 °C |
| 3 | understood, but refused or failed | cap on, door shut, instrument off or busy |
| 4 | something broke in the program | worth an [issue](https://github.com/mbzuai-nlp/ChemLab/issues) |
| 5 | the lab does not answer | the session has ended |
| 6 | this model of the instrument cannot do it | |

In training, commands with code 2 cost a little; a refusal with code 3 costs nothing. Trying is allowed, scribbling is not.

## What is recorded, and what is judged

Every command and every reply is kept. You can look at your own: `chemlab log` shows the past commands, `chemlab history 3` the third turn in full. When the task is over, its folder holds:

| file (in the folder of the session) | what is in it |
|---|---|
| `turns.jsonl` | every command with its output, exit code, lab time |
| `run/core_log.jsonl` | every request to the lab, with the functions of the instruments it used |
| `run/work/` | the files you wrote, such as `report.json` |
| `run/check.json` | every check, passed or not, and the score |

The **checker** runs outside the shell. It reads the vessels' books and the instruments directly: how much product is really in the flask, whether the balance was really used, whether the bottle is closed. What you report is compared with that. From inside the shell its view cannot be reached.

Close the playground:

```bash
python -m chemlab.labtasks session stop --dir build/play
```

## The five whole laboratories

So far the lab was a list of stations. In five laboratories the rooms are drawn to scale: the robot walks metres, cabinets have doors, gas comes through pipes, and each room has its own stock.

<p align="center"><img src="../media/labs/labs_four.webp" width="820" alt="Four of the five laboratories: analysis, materials, spectroscopy, process and gas"></p>

| laboratory | experiments in it, for example |
|---|---|
| synthesis | make isoamyl acetate and follow it by gas chromatography |
| analysis | anions, organic carbon and mercury in river water |
| materials | burn limestone to lime and follow its weight, reduce copper oxide |
| spectroscopy | nanoparticles of a wanted size |
| process and gas | hydrogenate styrene under pressure, spray-dry mannitol |

`list --level 6` names their ten tasks, `session start` opens the laboratory that belongs to one. To walk through it at the command line:

```bash
python -m chemlab.labtasks list --level 6 | cut -c1-90
python -m chemlab.labtasks session start l6_lab1_gc_monitored_ester --dir build/lab1
python -m chemlab.labtasks session cmd --dir build/lab1 -- 'chemlab robot goto acids_cabinet; chemlab robot pick acetic_acid_100ml'
python -m chemlab.labtasks session stop --dir build/lab1
```

```text
l6_lab1_acetanilide_campaign ...
l6_lab1_gc_monitored_ester ...
...
ok: at acids_cabinet (the storage; drove 11.8 m in 24 s from pads_bench) (t = 663.5 s, took 24 s)
error[refused/DOOR_SHUT]: the doors of acids_cabinet (asecos_sl_196_120, 2 hinged doors) are shut: the hand does not reach acetic_acid_100ml behind them.
...
```

`labtasks show` prints the text of a task. These ten are written for people who know the laboratory, so they speak its language. In the first example, *conversion* is the part of the starting material that has already reacted, and a *response factor* says how large a peak one gram of a substance gives in the gas chromatogram, compared with one gram of a reference.

The same rooms exist in 3D, for the robot with two hands and for you with a headset: [Robots](08_robots.md), [VR and pictures](09_vr_and_pictures.md).

## What now?

[Command book](03_command_book.md) · [Run your own agent](04_run_your_own_agent.md) · [Write a task](06_write_a_task.md)
