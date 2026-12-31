# Command book

**English** · [中文](03_command_book_zh.md) · [Map of the handbook](README.md)

Goal of this page: you want to do something in the lab and find the command for it, with a real reply. It is for looking things up, not for reading through.

[The labs of the examples](#the-labs-of-the-examples) · [What is here?](#what-is-here) · [How does it work?](#how-does-it-work) · [Set](#set-something) · [Measure](#start-wait-read-the-result) · [Curves](#spectra-and-chromatograms) · [Time](#let-time-pass) · [Carry](#carry-things) · [Pour and pipette](#open-pour-pipette) · [Weigh](#weigh) · [Reports and scripts](#write-a-report-use-replies-in-a-script) · [Filter](#filter) · [Separate](#separate-two-liquids) · [Gas](#gas) · [Keys and screens](#press-keys-look-at-the-screen) · [Look back](#look-back) · [Tasks and labs](#tasks-and-labs-from-outside) · [Kinds of instruments](#the-verbs-by-kind-of-instrument)

## The labs of the examples

Every example below was typed in one of these seven labs. Which one stands above it. Open the same lab and you get the same replies.

| lab | task that opens it | what stands in it |
|---|---|---|
| **A** | `l4_hotplate_recrystallization_s1000` | hot plate, balance, drying oven, melting point meter, fume hood, vacuum pump, reaction station |
| **B** | `l4_filter_recovery_s1000` | the same without the hot plate; crystals in a flask, ready to filter |
| **C** | `l4_acid_base_extraction_s1000` | fume hood, separatory funnel, two liquids that do not mix |
| **D** | `l4_air_stripping_s1000` | gas cylinders, flow controller, gas chromatograph |
| **E** | `l4_identify_solid_s1000` | infrared spectrometer, melting point meter, gas chromatograph, balance |
| **F** | `l6_lab1_gc_monitored_ester` | a whole laboratory, with cupboards that have doors |
| **G** | `l4_liquid_identity_s1000` | the lab of the first page: density meter, refractometer |

Open one, work in it, throw it away. In the folder `chemlab/`, with the environment active:

```bash
python -m chemlab.labtasks session start l4_hotplate_recrystallization_s1000 --dir build/book
while read -er -p 'lab> ' c; do history -s "$c"; python -m chemlab.labtasks session cmd --dir build/book -- "$c" </dev/null; done
python -m chemlab.labtasks session stop --dir build/book
```

The middle line gives you a prompt into the lab. Type there what stands behind the `$` in the examples; the up arrow brings back the last command, Ctrl-D leaves the prompt. Each reply ends with a line `[exit 0 | lab time ...]`, which is left out here, and `...` stands for lines that are left out.

**Lab A** means: a freshly opened lab A, and the commands one after the other. **Lab A, as left** goes on where the block before stopped.

You need no robot and no bottles? This is quicker, and it gives you a prompt at once; `exit` leaves it:

```bash
python -m chemlab.gserve --only ika_plate_rctdigital mt_xpr204e --shell
```

`chemlab help` prints the list of all commands, `chemlab robot` the list of what the robot can do.

## What is here?

In **Lab A**:

```console
$ chemlab list
7 instruments, t = 150.0 s (simulated)

ID                              DOMAIN           NAME
binder_vd56                     metrology        Vacuum drying oven - BINDER VD 56  [panel]
esco_efa5uduvw                  facility         Chemical fume hood - Esco Lifesciences Frontier Acela EFA-5UDUVW-9  [panel]
ika_plate_rctdigital            metrology        Magnetic hotplate stirrer - IKA Plate RCT digital  [panel]
...
```

The first column is the name you use in commands.

```console
$ chemlab list --inventory storage | grep -i toluene
  toluene_2_5l           flammables_cabinet:S2-01           cap on   liquid ~2500 mL              toluene 2.5 L (>= 99.5 %)
```

Every container: its name, its place, whether it is closed, what one sees, its label. Without a station you get the whole lab.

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

`look` takes a place, a container or an instrument. For an instrument it shows where a sample goes in.

## How does it work?

| question | command |
|---|---|
| Which verbs has this instrument? | `chemlab run mt_xpr204e` |
| What does this verb take? | `chemlab help mt_xpr204e door` |
| Everything it can do and every value it has | `chemlab describe mt_xpr204e` |
| One of these functions in full | `chemlab help mt_mp70 acquisition.start` |
| Its keys and screens | `chemlab help ika_plate_rctdigital panel` |

**Lab A**:

```console
$ chemlab help ika_plate_rctdigital set-temp
usage: chemlab run ika_plate_rctdigital set-temp TEMP [--wait] [--max TIME]

set the temperature set point

arguments:
  TEMP           set point, e.g. 80C, 353.15K or 176F (a bare number is °C)
...
```

## Set something

**Lab A**:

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

Values carry their unit: `80C`, `353.15K`, `2mL`, `50uL`, `300rpm`, `200mbar`, `5min`. A setting and switching on are two things, as on the real plate.

A method, that is several settings at once, is written as `name=value`. This one heats a sample from 110 to 130 °C, one degree a minute, to see where it melts:

```console
$ chemlab run mt_mp70 method start=110C end=130C rate=1K/min criterion=transmission
ok: method of mt_mp70 set: method.configure {"method_id": "chemlab", "start_k": 383.15, "end_k": 403.15, "ramp_k_s": 0.0166667, "criterion": "transmission"}; method.select {"method_id": "chemlab"}
```

See what would happen without doing it:

```console
$ chemlab run ika_plate_rctdigital set-temp 90C --dry-run
dry-run (nothing was sent to ika_plate_rctdigital):
  1. set the set point to 90.0 °C -> heating.set_temperature {"temperature_k": 363.15}
checks passed: set point within 0.0 °C..310.0 °C; power on; below the safety limit
```

Doors, lids and the window of the fume hood:

```console
$ chemlab run mt_xpr204e door open
ok: mt_xpr204e doors opened
...
$ chemlab run esco_efa5uduvw sash safe
ok: esco_efa5uduvw sash at 457 mm (safe) (was 0 mm)
```

What no verb covers is set with the instrument's own functions, in the units of its data sheet, or by writing a value directly:

```console
$ chemlab call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
ok: binder_vd56 pressure.set_setpoint (succeeded, t = 150.0 s)
...
$ chemlab write binder_vd56 thermal.target_k 333.15
ok: binder_vd56 thermal.target_k = 333.15 (t = 150.0 s)
```

Copy the argument's name from `chemlab help INSTRUMENT FUNCTION`, capital letters included.

## Start, wait, read the result

In one go. **Lab G**, where the density meter still holds the sample of the last user:

```console
$ chemlab run antonpaar_dma5002 measure --wait
measured on antonpaar_dma5002 after 30 s of waiting:
antonpaar_dma5002 result:
  density = 0.78930 g/cm³   temperature=20.0 °C, bubble_warning=false
```

As a job, to do something else meanwhile. **Lab A**:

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

`chemlab cancel job-1` stops it early, `chemlab status` alone lists your jobs. A long function started with `call` is an operation, `op-1`, and is followed in the same way.

Wait for a temperature, and look at an instrument at any time:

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

`read` without further names shows all values of the instrument.

## Spectra and chromatograms

Curves have their own verb. On the screen you get the peaks, in the file every point.

An infrared spectrum tells which groups of atoms a substance has. **Lab E**: take a little of an unknown powder and record its spectrum:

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

`blank` measures the empty instrument first; the spectrometer takes that away from every later one.

A gas chromatograph (GC) separates a mixture: each volatile substance leaves a long thin tube, the column, at its own time and gives a peak. The column lies in an oven. **Lab D**: fill a small vial from a bottle of water that has a trace of solvent in it, close it, and run it:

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

The method reads: hold the oven at 40 °C for 2 minutes, then go up to 200 °C at 20 °C a minute.

## Let time pass

**Lab A**:

```console
$ chemlab time
t = 150.000 s (simulated)
$ chemlab wait 90
t = 150.0 s -> 240.0 s (waited 90 s)
$ chemlab wait 1.5h
t = 240.0 s -> 5640.0 s (waited 5400 s)
```

A number without a unit is seconds. `sleep` in the shell does nothing for the lab. `chemlab wait job-1 --max 5min` waits for a job, but not longer than that.

## Carry things

**Lab A**:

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

A target is `PLACE:POSITION` or `INSTRUMENT:SLOT`, for example `mt_xpr204e:pan`, `agilent_gc8890b:vial`, `binder_vd56:shelf_1`, `ice_bath:A`. Round-bottom flasks stand only in the cork rings, `R1` and `R2` of a pad.

## Open, pour, pipette

**Lab A, as left**, with the beaker on the bench:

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

The order matters: uncap while it stands, pick it up, pour, put it down, recap. `--all` empties the bottle, `--mass 10g` pours a dry powder.

| to do | command | how exact | seen in |
|---|---|---|---|
| pour | `chemlab robot pour --to beaker_100ml_1 --volume 40mL` | by eye, a few percent off | lab A |
| pipette, 0.1 to 10 mL | `chemlab robot pipette --from wash_water --to vial_2ml_1 --volume 1mL` | exact | lab D |
| fill up to a mark | `chemlab robot fill-to-mark digitube_1 --mark 25mL` | exact, from the bottle in the hand | `l4_acid_insoluble_s1000` |
| move a solid with a spatula | `chemlab robot scrape --from khp_primary_std --to watch_glass_1 --mass 500mg` | roughly; weigh it | lab A |
| mix | `chemlab robot swirl slurry_781 --time 20s` | | lab B |

For the pipette both vessels stand open, and the hand is empty.

The cupboards of the five whole laboratories have doors, and those need an empty hand as well. **Lab F**:

```console
$ chemlab robot goto storage
ok: at the storage: the robot walks to the station of each thing it works on here (it stands at pads_bench) (t = 640.0 s, took 0 s)
$ chemlab robot open-door acids_cabinet
ok: the doors of acids_cabinet (asecos_sl_196_120, 2 hinged doors) swung open 90 deg; walked 11.8 m first (pads_bench -> acids_cabinet, 24 s) (t = 673.5 s, took 34 s)
$ chemlab robot close-door acids_cabinet
ok: the doors of acids_cabinet (asecos_sl_196_120, 2 hinged doors) shut (t = 683.5 s, took 10 s)
```

## Weigh

An empty watch glass, tared, then a portion of a solid on it. **Lab A**:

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

The glass doors must be open to put something on the pan and closed for the reading. `--stable` waits for a steady value and refuses to give one if there is none, for example while the sample evaporates.

## Write a report, use replies in a script

You are in a normal bash with `jq`, `grep`, `sed`, `awk` and `bc`. Files go into the folder you start in, nowhere else. There is no Python and no internet in there.

`--json` gives a reply for programs. Take a number out of it and put it into the report. **Lab A, as left**, with the watch glass on the balance:

```console
$ M=$(chemlab run mt_xpr204e weigh --stable --wait 30s --json | jq .net_g); echo "$M g"
0.6449 g
$ jq -n --argjson m "$M" '{mass_g: $m}' > report.json; cat report.json
{
  "mass_g": 0.6449
}
```

`--save-to FILE` writes the full reply of any command into a file. On the screen, long tables in a JSON reply are shortened; in the file they are complete.

Several commands in one line, a loop, `if` on the exit code: all allowed. Put `set -e` at the top of a script that should stop at the first refusal.

A program that sends the same command twice by mistake, after a broken connection for example, can guard itself with a number of its own:

```console
$ chemlab wait 1min --request-id my-wait-1
t = 319.0 s -> 379.0 s (waited 60 s)
$ chemlab wait 1min --request-id my-wait-1
t = 319.0 s -> 379.0 s (waited 60 s)
(replayed the reply of request my-wait-1; nothing was sent again)
```

## Filter

Filter crystals off with suction. The filter flask stands ready at the vacuum pump of **Lab B**. First cool the crystals and fetch a funnel and a watch glass:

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

Then set the funnel on the flask, a paper in it, the pump on, and pour:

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

Swirl the flask just before you pour, otherwise the crystals stay in it.

## Separate two liquids

Two liquids that do not mix are parted in a separatory funnel, a pear of glass with a stopper above and a tap below. Shake it closed, let the pressure out each time, take the stopper off, wait, run off the lower layer. **Lab C**; first a flask for the lower layer, and the two liquids into the funnel:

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

## Gas

From the cylinder through a flow controller into a bottle, and what comes out goes into the exhaust. **Lab D**:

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

Valve and regulator are worked at the cylinder, in the storage; tubes at the station of the instrument. `chemlab robot lines` lists cylinders, gauges and all connections.

## Press keys, look at the screen

106 instruments have a front panel that works like the real one. **Lab A**: turn a knob and take a picture of the display:

```console
$ chemlab panel ika_plate_rctdigital turn knob_temperature +5
ika_plate_rctdigital: turn knob_temperature +5 -> accepted (t = 150.0 s); see it with chemlab screen ika_plate_rctdigital
$ chemlab screen ika_plate_rctdigital -o plate.png
wrote plate.png (656 x 168 PNG of ika_plate_rctdigital lcd, t = 150.0 s)
```

The picture lies in `build/book/run/work/`, like every file you write in the lab.

<p align="center"><img src="pictures/hotplate_display.png" width="420" alt="Display of the hot plate: 22.2 degrees now, 85 degrees set, safety limit 370 degrees, 0 rpm"></p>

**Lab E** has a touch screen:

```console
$ chemlab screen agilent_gc8890b -o gc.png
wrote gc.png (800 x 480 PNG of agilent_gc8890b touch, t = 640.0 s)
$ chemlab panel agilent_gc8890b touch touch 110 20
agilent_gc8890b: touch touch 110 20 -> accepted (t = 640.0 s); see it with chemlab screen agilent_gc8890b
```

<p align="center"><img src="pictures/gc_touch_screen.png" width="420" alt="Touch screen of the gas chromatograph with inlet, column and detector values and the start button"></p>

`touch touch` is no slip of the pen: the first is what you do, the second is the name of this screen. The two numbers are the point in the picture, counted in dots from the upper left corner: here the word *Method* in the top line, which opens the settings of the method. Where there is no button, the reply is `ignored by the instrument`. The names of keys and screens: `chemlab help INSTRUMENT panel`.

## Look back

**Lab A**. Put something wrong on record first, then look it up:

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

`chemlab history 1` shows that turn in full. It works in task sessions. `chemlab safety` lists what counts as an accident.

## Tasks and labs, from outside

These are typed in the folder `chemlab/` of the repository, not inside a lab.

| to do | command |
|---|---|
| list the tasks of a level | `python -m chemlab.labtasks list --level 2` |
| read a question | `python -m chemlab.labtasks show l4_identify_solid_s1000` |
| hand in a script of commands | `python -m chemlab.labtasks run TASK --solution answer.sh` |
| watch the reference solution play | `python -m chemlab.labtasks run TASK --gold` |
| open a task and work by hand | `python -m chemlab.labtasks session start TASK --dir build/try1` |
| one command into it | `python -m chemlab.labtasks session cmd --dir build/try1 -- 'chemlab list'` |
| look at the progress without ending it | `python -m chemlab.labtasks session check --dir build/try1 --peek --masked` |
| hand in, get the score | `python -m chemlab.labtasks session check --dir build/try1` |
| throw it away | `python -m chemlab.labtasks session stop --dir build/try1` |
| a lab without a task | `python -m chemlab.gserve --only mt_xpr204e --shell` |
| all 203 instruments, one command | `python -m chemlab.gserve --run 'chemlab list'` (ready in half a minute) |
| let a model play | `python -m chemlab.rl.play ...`, see [Run your own agent](04_run_your_own_agent.md) |

A name such as `l4_identify_solid_1` is a fixed task, one of the public test tasks. `l4_identify_solid_s1000` is the same kind of task drawn from the number 1000: other bottle, other substance. Practise and train on these; any number from 1000 on gives another one. 94 of the 144 kinds of L4 tasks have such practice versions. For the others you get `this kind of task is kept for the tests` with the names of the fixed ones behind it, or `unknown task id`.

```console
$ python -m chemlab.labtasks run l4_identify_solid_s1000 --gold
...
score (reward): 1.0
passed: True; requests 29 (0 refused); 2638 s lab time; ... s wall; results in ...
```

## The verbs, by kind of instrument

198 of the 203 instruments belong to one of 30 kinds, and every kind has its verbs. (The numbers add up to 201, because three instruments stand in two rows.) The other five are alone of their kind and have only the verbs that all share, such as `power`, `start`, `stop`, `result`: a peptide and an oligonucleotide synthesiser, a solvent purifier, a dew point sensor and a meter for oxygen demand. `status` and `--help` work everywhere. Every instrument leaves out what it cannot do; `chemlab run INSTRUMENT` says which and why.

| kind | how many | for example | verbs (besides `status`) |
|---|--:|---|---|
| Assays on plates and cells | 6 | `biorad_cfxopus` | `load` `unload` `start` `stop` `data` `analyze` `method` `prime` `set-temp` `pause` |
| Automatic powder dosing | 1 | `mt_quantos_q2_xpe206dr` | `dose` `head` `vial` `open` `close` `tare` `result` `stop` |
| Balances | 3 | `mt_xpr204e` | `power` `zero` `tare` `weigh` `unit` `door` |
| Chromatography, electrophoresis | 13 | `agilent_gc8890b` | `method` `run` `stop` `chromatogram` `flow` `set-temp` `load` |
| Digestion with acid or heat | 4 | `buchi_hydrolexh` | `method` `start` `stop` `result` `load` `set-temp` `preheat` |
| Electrical and magnetic measurements | 5 | `lakeshore_8604vsm` | `temp` `method` `start` `stop` `result` `analyze` `calibrate` `move` `contact` `set-temp` `wait-temp` |
| Electrochemistry | 4 | `gamry_reference620` | `start` `stop` `data` `technique` `zero` `move` `connect` `rotate` |
| Evaporating, drying, distilling | 7 | `ika_rv10_digital_v` | `method` `start` `stop` `result` `set-temp` `vacuum` `preheat` `rotate` |
| Extraction, membranes | 6 | `biotage_extrahera_classic` | `method` `start` `stop` `result` `pressure` `prime` `set-temp` `vent` |
| Fume hood, glovebox, safety cabinet | 3 | `esco_efa5uduvw` | `fan` `light` `read` `sash` `mode` `uv` `cycle` `open` `close` |
| Gas and liquid supply, pumps, sensors | 10 | `vacuubrand_pc3001_vario_select` | `read` `setpoint` `start` `stop` `zero` `vent` `calibrate` `select` |
| Grinding, sieving, pressing | 5 | `retsch_as200` | `method` `start` `stop` `result` `program` `intensity` `pause` `rearm` |
| Handling of plates and tubes | 4 | `azenta_automated_roll_heat_sealer_a4s` | `result` `configure` `start` `stop` `open` `close` `set-temp` `move` `pick` `place` |
| Heat and weight on heating (DSC, TGA), calorimeters | 9 | `ta_dsc2500` | `method` `temp` `start` `stop` `result` `analyze` `calibrate` `load` `open` `close` `set-temp` `wait-temp` `unload` `gas` `zero` |
| Hot plates, ovens, baths | 11 | `ika_plate_rctdigital` | `power` `set-temp` `temp` `wait-temp` `safety-limit` `door` `heat` |
| How much of a substance or element | 13 | `shimadzu_icpe9800` | `method` `calibrate` `measure` `stop` `result` `blank` `export` `source` `use-curve` `records` |
| Making particles and fibres | 5 | `buchi_encapsulatorb` | `set-temp` `heat` `method` `start` `stop` `result` `wait` `temp` `wait-temp` `feed` `hv` `clean` |
| Mechanical tests, flow of liquids (rheology) | 8 | `antonpaar_hit300` | `method` `start` `stop` `result` `calibrate` `analyze` `move` `zero` `clamp` `contact` `set-temp` |
| Microscopes | 8 | `jeol_jem1400flash` | `load` `unload` `acquire` `result` `zoom` `focus` `move` `source` `approach` `retract` |
| One property of a sample: density, pH, melting point | 9 | `antonpaar_dma5002` | `method` `measure` `result` `calibrate` `set-temp` `check` |
| Particles, pores, surfaces | 15 | `ametek_oxtran` | `load` `method` `calibrate` `start` `stop` `result` `unload` `analyze` `prepare` `set-temp` `atmosphere` |
| Reactors, reaction stations | 8 | `radleys_mya4` | `stop` `result` `wait` `temp` `start` `set-temp` `wait-temp` `method` `stir` `heat` `open` `close` `flow` `pressure` |
| Sample feeders for chromatographs | 5 | `agilent_hs8697` | `method` `start` `stop` `result` `rinse` |
| Shaking, spinning, ultrasound | 6 | `eppendorf_5910ri` | `start` `stop` `result` `time` `speed` `intensity` `load` |
| Spectra | 13 | `jasco_ftir4700` | `power` `method` `measure` `spectrum` `stop` `analyze` `open` `close` `blank` `source` `set-temp` |
| Syringe pump, pipetting robot | 2 | `newera_ne1000` | pump: `syringe` `rate` `volume` `direction` `run` `stop` `purge`; pipetting robot: `labware` `pick-up-tip` `aspirate` `dispense` `transfer` `run-protocol` and more |
| Thin films and coatings | 8 | `arradiance_gemstarxt` | `method` `start` `stop` `result` `move` `vacuum` `set-temp` `home` `gap` |
| Titration | 3 | `metrohm_omnis` | `method` `start` `stop` `curve` `result` `stir` `titrant` `sample` `connect` |
| Washing machine, autoclave | 2 | `tuttnauer_3870elvd` | `program` `configure` `start` `stop` `open` `close` `pause` `load` `unload` |
| X-ray diffraction and scattering, XPS | 5 | `rigaku_miniflex600_external_cooling` | `load` `unload` `scan` `result` `source` `analyze` `vacuum` `align` |

More about the command line, its options and limits: [Command reference](../../chemlab/README.md). All 203 instruments one by one: [The instruments](../instruments.md).
