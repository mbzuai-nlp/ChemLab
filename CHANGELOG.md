# Changelog

Every change since 2.0.0. What a feature version brings stands in short under News in the [README](README.md).

## 2.1.0

**Handbook**

- `docs/handbook/`: eleven pages in English and in Chinese. The first ten minutes, how the lab works, a book of commands, your own agent, training, tasks, substances, reactions and instruments of your own, robots, VR and pictures, and what to do when something goes wrong. The example folder `my_lab` holds a task, two substances, a reaction and a thermometer, with their tests.

**A folder of your own**

- Tasks, substances, reactions and instruments of your own live in a folder outside the package. Name it in `CHEMLAB_ADDITIONS` and every command knows them: `labtasks`, `gserve`, `rl.play`, the training registry, the environment server. `python -m chemlab.additions` prints what was found, or what is wrong, down to a slip in the name of a substance or in a task file.
- A vessel type that does not exist is named in one sentence, with the nearest one.
- `Sampler('train', templates=[...])` and `/sample` of the environment server draw only from the tasks you name.

**The lab**

- The robot no longer reaches through the closed doors of a balance: scraping, pipetting and pouring onto the pan, and opening or closing what stands there, are refused with `DOOR_CLOSED`, as picking and placing were already. All reference solutions of L4 to L6 pass as before. A script that worked through the glass needs `door open` first; `CHEMLAB_STRICT_PHYSICS=0` brings the old behaviour back.
- Two more rules can be switched on: `sash` (no reaching through the shut sash of the fume hood) and `gas` (gas builds up pressure in every tightly capped vessel). `CHEMLAB_STRICT_PHYSICS=all` takes all three, a list such as `shield,sash` the ones it names.
- The tasks, their checks and their reference solutions are unchanged.

**Shell**

- Hot plate and drying oven take whole degrees, and stirring speeds and safety limits have steps too. The reply now says "rounded to 80.0 °C"; `set-temp 353K` used to end as an error.
- `set-temp ... --wait` with the heating off is refused at once; it used to wait an hour of lab time.
- A wrong argument is named, with the right one and its range beside it.
- `labtasks list --level 6` names the ten tasks, and `session start l6_...` opens the right laboratory by itself.
- `labtasks session cmd` shows errors where they happened, no longer after everything else. What an agent sees in training and in `rl.play` keeps its order.
- `chemlab safety` no longer names program files, and says of capped vessels only what is worked out.
- `gserve --run ... | head` ends quietly; an unknown instrument or a wrong setting is one line.
- `labtasks run`: a script that breaks off shows its exit code, its last error line and where everything it printed stands.
- `session start` says how to hand in there: `session check`. `labtasks --help` names `session`.
- `chemlab --version` prints the version. `weigh --json` has the full weight in grams too, `gross_g`.
- In the whole laboratories (L6) the robot's help and its refusal name `pipette --volume rest`: it draws what is there, at most 10 mL.

**First steps**

- Every page that installs something makes a Python of its own first and installs by its path.
- `huggingface_hub` is in `chemlab/requirements.txt`.
- `download_assets.py --data-only` leaves out the URDF files too: 2,690 files instead of 3,304. Tests that need 3D files are skipped without them.
- Missing data are said in one line, with the command that fetches them. An `assets` folder that is a link is named as the cause.
- A kind of task that is kept for the tests says so and names its fixed tasks.

**Language agents**

- `rl.play` without `--levels` plays level 2 and 3; it used to draw whole experiments too, of up to 950 turns each. `--levels 2,3,4,5` takes all.
- `rl.play --tries K` plays every task K times. Every line of its `--out` file names the version.
- `env_server.py` without `--max-turns` allows as many turns as `ChemLabEnv` (L1 10, L2 120, L3 80, L4 850, L5 950); it was 24 for all.
- A check that has nothing to compare with says so; it used to show "want -1000000000.0" or "want -1".
- `tests/run_all.sh` of the training says at the end how many tests ran and how many were left out.
- `install.sh` says that one step compiles for 15 to 40 minutes.

**Instruments' contracts**

- The contract checker speaks English, and its rules have an English page, `skills/chemistry-lab-assets/references/contract_en.md`.
- The tests no longer ask for exactly 203 instruments.

**Pictures and VR**

- `ue5_client.py` without a server ends with one sentence. `make_panels.py` looks for Arial on Windows, and names the option for another font. The pages say how to keep the USD library from taking every processor.

**Texts**

- Corrected: names of options and arguments, the number of substances (305), what is needed for VR, for vLLM and for a robot of your own.
- `chemlab.__version__` is the number of the release.

## 2.0.3

**Instruments**

- Edinburgh FLS1000 (TCSPC): after some hours of lab time a measurement could run for ever, and the whole lab stopped answering. Mended; the counts are the same as before.
- Bruker minispec mq20: a measurement that used up its RF energy could run for ever, with the same effect on the lab. It now ends as failed with `RF_BUDGET_EXHAUSTED`.
- Anton Paar TRB tribometer: a back-and-forth or swinging run started after some days of lab time could stop with a program error. Mended.
- Rigaku MiniFlex 600: a sample with three or more crystalline phases was sometimes refused without a reason, about one mixture in six. Its rounded weight fractions added up to a little more than 1; the largest now gives way.
- Microtrac Turbiscan LAB: waiting for a long measurement took minutes of real time. The wait is several times shorter; the readings are the same.
- BUCHI Lyovapor L-250 Pro: the longer the freeze dryer had been switched on, the more slowly the lab answered. The dryer's part of every time step is about three times quicker now; the readings are the same.
- The tasks and their reference solutions are unchanged.

**Shell**

- A command in the agent's shell had a time limit but no memory limit: one run-away program could take all the memory of the machine. Now a program gets at most 2 GB, and one shell with all its programs at most 4 GB and 64 programs at a time. A program that asks for more gets "cannot allocate memory" from the kernel, and the shell and the lab go on. The three limits are settings (`CHEMLAB_SHELL_PROGRAM_MEM_MB`, `CHEMLAB_SHELL_MEM_MB`, `CHEMLAB_SHELL_PROGRAMS`; 0 = no limit), see "Limits" in `chemlab/README.md`. They need Linux.

**Tests**

- New tests for measurements started late in the lab's day, for the phases of a mixture, and for the memory limits of the shell.

## 2.0.2

**Sandbox**

- The agent's shell could start programs outside its list, such as Python, in a roundabout way, and could reach other programs of the same user. Both are closed. The shell now reaches its text tools and the lab, nothing else.

**Unknown samples**

- A look at a waste bottle and the messages of some instruments named what a vessel really holds. The lab now shows the label and what you put in.
- An entry in the waste log may name the vessel the waste came from.
- Results on tasks with an unknown sample may differ from those of 2.0.0 and 2.0.1. `CHEMLAB_NAME_CONTENTS=1` brings the old messages back.

**Tests**

- New tests for the closed ways out of the sandbox, and for whether the lab names an unknown sample.

## 2.0.1

**Instruments**

- Agilent 8697 headspace sampler: when an injection was refused, for example with the lid open, the sampler lost its state and every later reading failed. It now logs the failed injection and goes on working. A sequence with a failed injection ends as failed, no longer as completed.
- Agilent 8890B gas chromatograph: a measurement with the flame detector exactly at its ignition minimum of 150 °C is refused with a message. It used to stop with a program error.
- Opentrons Flex: wells given in a wrong form for a quick transfer are refused with a message. They used to stop the program with an error.

**Tasks**

- 34 tasks are mended. In some, the text did not say everything the test asked for; now it does. In others, the test counted only one of several right ways to get or note a result; now it counts the others too.
- Five kinds of these tasks ask for a note on a refused start (`ti02`, `ti04`, `ti06`, `ec02`, `ec06`). The note must name a code the instrument really gave; if nothing was refused, none is needed.
- The tensile task (`me02_tensile_modulus`) gave a wrong size of the specimen and therefore expected a wrong modulus. Both are right now.
- Results on these tasks are not directly comparable with those of 2.0.0. The tables in the README and on the results page were measured on 2.0.0.

**Texts**

- The results page named the wrong figure for the L4 experiments.

**Tests**

- Two test files in `chemlab/tests_world` did not start the way the README says. They do now.
