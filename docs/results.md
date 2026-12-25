# Training results: method and full numbers

**English** · [中文](results_zh.md) · [Front page](../README.md)

[Language agent](#language-agent) · [Robot model](#robot-model) · [Material world](#material-world) · [Infrastructure](#infrastructure) · [Using the test tasks](#using-the-test-tasks) · [The arm at the benches](#the-arm-at-the-benches) · [Known issues](#known-issues)

Both models started from released open weights and were trained by reinforcement learning alone: no training on example answers, no fine-tuning before.

## Language agent

<p align="center"><img src="media/figs/text_rl_l1_l3.png" width="820" alt="Pass rate on 21 L1 to L3 test tasks rises from 45% to 88% in 100 training steps"></p>
<p align="center"><sub>Qwen3.5-9B from the untrained model (step 0). Blue: 21 test tasks that were not in its training (10, 6 and 5 for L1, L2 and L3), 2 tries each (4 at steps 50, 60 and 70), with 95% intervals. Grey: about 17,700 tries on the training tasks.</sub></p>

<p align="center"><img src="media/figs/text_rl_levels.png" width="820" alt="The same tasks by level: L1 from 65% to 100%, L2 from 33% to 83%, L3 from 20% to 70%"></p>
<p align="center"><sub>The same by level: 10, 6 and 5 tasks for L1, L2 and L3.</sub></p>

<p align="center"><img src="media/figs/text_rl_l4.png" width="820" alt="Pass rate on 21 L4 experiments. From the beginning: 8% untrained, 21% trained. From halfway: 37% untrained, 67% trained"></p>
<p align="center"><sub>21 L4 test tasks, 4 tries each, 95% intervals. Open circles: the untrained and the final model, tested on the same day.</sub></p>

**How it was measured**

| Test tasks | Before (95% interval) | After (95% interval) |
|---|--:|--:|
| L1 to L3, 21 tasks, 100 steps | 45% (26 to 64) | 88% (74 to 100) |
| L4 from the beginning, 21 tasks, 370 steps | 8% (0 to 21) | 21% (8 to 37) |
| L4 from halfway, 21 tasks, 370 steps | 37% (23 to 52) | 67% (51 to 81) |

- There were 52 test tasks at first, 26 in each set. Compared by content, 10 of them turned out to be copies of training tasks, so they are left out (7 exact; 3 that differ only in the name of a result file or in one hidden starting amount, with the same right answer). With them, L1 to L3 go from 38% to 85%, L4 from 11% to 25% from the beginning and from 35% to 72% from halfway.
- For 8 of the 21 L4 tasks, training held tasks with the same wording and other right values. On the other 13 the model goes from 8% to 23% from the beginning and from 46% to 75% from halfway.
- The test set is small, so the intervals are wide. The test tasks are of the same kinds as the training tasks.
- The grey line of figure 1 ends at step 60, because tasks already solved were then taken out of training.
- Figure 1 was measured on the shell the model was trained with. The shell has been improved since, and 2.0 ships the improved one: on it, with one try at each of the same 21 L1 to L3 tasks, the untrained model passes 16 and the model after 370 steps 20 (18 and 24 of 26 with the copies).
- "From halfway" in figure 2: a reference solution reaches half of the milestones, and the model carries on. By then the reference has usually given about 70% of its commands (25% to 91%, depending on the task), and the model can read them.
- From the beginning, about four of five tries in figure 2 still fail. 19 of the 21 kinds of experiment were practised in training. This is one training run; a test of the same final model a week earlier gave 31% and 70%.

**How it was trained**

- Model: Qwen3.5-9B as released, thinking mode off.
- Method: GRPO, which reinforces the tries that beat their group's average. The model tries each task 8 times (16 from step 61); 128 tries a step, 256 from step 101.
- Hardware: 4 NVIDIA H200 cards for steps 1 to 170 (43 hours, of which 14 for the first 100 steps), 8 cards for steps 171 to 370 (39 hours); tests and restarts not counted.
- Tasks: 768 tasks of levels L1 to L3 for 50 steps, then L4 as well, begun from the start or after 1/4, 1/2 or 3/4 of a reference solution, whose commands the model can then read; from step 121 L4 practice was narrowed to 30 kinds of experiment.
- Reward: about half for passing every check on the true state of the simulated lab, half for partial progress, less small penalties for invalid commands and unsafe acts.
- A try: one shell command a turn; typically 5 turns for L1, 20 for L2, 23 for L3 and about 190 for a whole experiment (limit 500).

## Robot model

<p align="center"><img src="media/figs/robot_exam.png" width="820" alt="One exam, before training, after 43 updates and after 107 updates. The five experiments it trained on: 72% to 86%. The five it never trained on: 62% to 73%"></p>
<p align="center"><sub>One exam, three states of the same Qwen3.8-27B, over the same 314 actions (pick up a bottle, open a furnace door), in 616, 314 and 920 tries, judged by the simulator. Thin bars: 95% intervals.</sub></p>

<p align="center"><img src="media/figs/robot_training.png" width="820" alt="Twelve hours of training. The model in training goes from 68% to 74%; the untouched copy ends at 59%"></p>
<p align="center"><sub>Twelve hours of training: 14,927 tries of the model, 1,665 of the copy, with 95% intervals.</sub></p>

**How it was measured**

- After training the model does 14 more actions in every 100 than before (95% interval 10 to 18). On the five experiments it trained on it does 14 more (10 to 19), on the five it never trained on 12 more (6 to 17). Differences are computed before rounding.
- The axis of both figures begins at 40%.
- The exam asked 335 actions; the figure shows the 314 that all three states of the model were asked.
- The exam was held on 24 December 2026, on a version of the labs before 2.0, with the Unitree G1-D. Some judges are stricter now; counted again with a stricter judge the gain is 13.6.
- The prompt holds two close-up pictures. The untrained model and the model after 43 updates met them for the first time in the exam, the final model knew them from its training, so a part of the gain can come from there.
- The five experiments it never trained on take place in the same five labs: the rooms were known, the experiments were not. On them, the later 64 updates added nothing we could measure.
- In the picture of the training, about one action in ten, drawn by lot, goes to a copy of the model this training began with, which had already been updated 47 times. The actions change a little from round to round, so the copy's line moves too, partly by chance. The gap opens from both sides: the model gains 6 points, the copy loses 10. Over the whole training the gap is 10 points (95% interval 7 to 13), in the last eleven rounds 16 (10 to 21). Rounds 1 and 2 are left out, because the model had not changed yet.

**Ten more hours, later on**, with seven experiments and a repaired lab: no measurable gain. The model and the untouched copy both complete 85% (difference −0.3 points, 95% interval −2.0 to +1.3; 12,278 against 2,912 tries). The actions differ from those of the picture above, so the two heights must not be compared. Another training of 3.4 hours on 24 December gave no measurable gain either (difference +0.4 points, 95% interval −3.0 to +4.0; 5,038 against 561 tries).

<p align="center"><img src="media/figs/robot_training_flat.png" width="780" alt="Ten later hours of training: the model and the untouched copy both stay at about 85%"></p>

**What did not improve**

- In the exam, pressing keys (96% before, 93% after), putting things down (80%, 84%) and taking caps off (49%, 51%) did not change measurably.
- The screw caps of 2 mL vials were never opened or closed: 0 of 131 tries in the first night; they were not trained after that.
- Whole experiments are out of reach: begun at the first action and without help, the model gets 4.5 actions far on average (69 tries); before the twelve hours above it was 2.1.

**How it was trained**

- Model: Qwen3.8-27B, open weights. Only a small added part (LoRA, rank 32) was trained.
- What it does: it reads the action asked for as text and two camera pictures, answers with a few robot moves, sees the result and answers again. Walking is done by the program.
- Method: policy gradient with a learned estimate of each answer's share in the result. No imitation.
- Reward: each answer earns the progress it makes towards the goal as the simulator measures it, less what it knocks over, drops or spills.
- Size: 107 updates in about 26 hours, on four H200 cards that also ran 40 to 60 simulators; about 23,000 tries and 212,000 answers of the model.
- Length of a try: half of them end within 5 answers, nine in ten within 18; on average 46 seconds of lab time.

<p align="center"><img src="media/labs/robot_eyes.webp" width="820" alt="Three cameras of the robot: left wrist, head, right wrist, looking at bottles, a hotplate and pipettes in a fume hood"></p>
<p align="center"><sub>The robot's three cameras: left wrist, head, right wrist. The model's pictures are taken from them.</sub></p>

## Material world

**The two aspirin runs.** One run each of the recorded solution of the task `l5_aspirin`, on 25 December 2026. In the second run three things were changed: 40 °C instead of 85 °C, one minute at temperature instead of fifteen, and no ice bath before the filter. Yield by weight 92% and 35%; the 0.454 g of the rushed run held 0.357 g of aspirin (27% of what was possible). The rate of the reaction is taken from a published measurement at 35 °C; its change with temperature is an assumption (twice as fast for every 10 °C).

**Do the books close?** On 25 December 2026 the recorded solutions of all 394 tasks of levels 4 and 5 were run with every change of every ledger traced. 391 of them work with real amounts of material, and all 391 pass. Mass at the start plus what came in from outside (air, gas cylinders, solvent lines) was set against mass at the end plus vapour, spills, melting point capillaries and what stood in the instruments' own tubing.

- In 321 experiments, all 24 syntheses of level 5 among them, the two sides agree to better than one part in a million of the mass moved.
- In 68 the difference is, to one part in a million, what an instrument used up or supplied and does not yet list in its own record: pellets in the melt flow tester, an injection into a chromatograph, a water sample that is burned, water from the purifier, rinse water of the glassware washer. The container itself is debited or credited correctly.
- In 2 (ashing and fusion) it is 8 micrograms, from rounded molar masses.
- 74 of the experiments contain a reaction. The atoms on both sides agree to 2 parts in a billion, the masses to 2 parts in 100,000, again because molar masses are rounded.

Run it yourself, in the folder `chemlab`: `python tests_world/test_mass_balance.py --tasks l5_aspirin`.

**Speed.** `l5_aspirin` from the first command to the last: 12,924 s of lab time in 75 s and 91 s (two runs, one core of a busy server, 260 MB of memory).

**What is behind the numbers.** Of the 115 reactions 85 run in any vessel when the contents, the catalyst and the temperature are right, 25 (solids and gases) run in furnaces and analysers, 5 are drying steps. Their data have 485 entries on where a number comes from: 319 cite a source, 166 are marked as assumptions. 237 physical values of 83 substances (solubility, vapour pressure, melting point, acidity and others) were added for this layer, each with its source. 34 kinds of breach or accident are booked, 13 of them severe, among them a closed vessel heated above boiling, a burst disc and flammable vapour in a drying oven.

**Limits.** Liquids are amounts in a ledger, not flowing bodies in 3D. The heat a reaction gives off is booked, and warms the vessel only in the calorimeters. Solid metals and carbonates dissolve in acid in the digestion instruments, not in a plain beaker. 53 of the 203 instruments, mostly for films, surfaces, solid specimens and biological plates, are not tied to the ledger yet; they measure the samples that come with them.

## Infrastructure

Measured on our own machines (Intel Xeon 8558, NVIDIA H200). New weights were in use, as the median of each of five trainings, 15, 25, 26, 66 and 72 seconds after an update.

| What was done | Before | Now | Faster | How it was measured |
|---|--:|--:|--:|---|
| **One simulated second, in training.** Instruments at rest sleep, unchanged values are not written again | 23.2 s | 1.5 s | 15× | Before: robot standing in one lab scene, two CPU cores. Now: 208 simulated hours of the robot's own motions in whole labs, one core a room |
| **The same, with results unchanged.** Work that does not change the answer is skipped | 23.2 s | 3.8 s | 6.1× | Robot standing, same scene, two cores, one run each; same end state in every motion played both ways |
| **Walks between benches.** In training the robot is placed at the end of its path | 272 s | 46 s | 5.9× | Three walks through a whole lab, one run each; same reading at the end |
| **Tokens computed in training the robot model.** Shared beginnings are computed once | 446 M | 96 M | 4.7× | 45 updates of a ten-hour training |
| **Training step of the language agent.** Turn limits by level, no waiting for the last episodes, log-probabilities reused | 952 s | 287 s | 3.3× | Four H200, Qwen3.5-9B, 16 tasks × 8 tries; mean of 2 and of 5 steps; 2.1× per token |
| **Update of the robot model.** Only the model's own replies carry the gradient | 412 s | 154 s | 2.7× | One H200, Qwen3.5-9B, the same 578 answers, one run each |
| **Working out an arm's reach** | 346 s | 132 s | 2.6× | 1,500 targets; every answer the same to the last bit |

## Using the test tasks

- Every task of L2 to L6 can be solved, and none passes by itself. On 25 December 2026 all 1,004 recorded solutions (every task of L2 to L6 and 54 of L1) passed their checks in the program as it is published; doing nothing passed none.
- The test tasks are public, with their solutions. Please do not train on them. The files of the L4 to L6 tasks carry a marker string (a canary), so they can be found in training data.
- The cleanest sets to report on are test_heldout_class (223 tasks, whole classes of instruments kept out of training), test_heldout_maker (80, whole makers kept out) and test_l5 (24).
- A task of test_iid (613) can equal a training task drawn from a template. In 40 draws of every template, 110 of 3,640 were equal at L2, 156 of 3,080 at L3 and 79 of 4,280 at L4; counting those that differ only in names of files or samples, 212, 294 and 125. `python -m chemlab.rl.overlap` tells it for any task.
- L5 and L6 have no templates: everybody has the same tasks. The 200 tasks of our own L1 exam are not in the repository.

## The arm at the benches

391 of the harder text tasks (367 of L4, 24 complete syntheses of L5) also exist as physics scenes in Isaac Sim, worked by a scripted Franka arm and judged by the same checkers as the text tasks. By November 2026, it had completed 300 of them, and they passed the checks: 295 of L4 and 5 of L5.

- Long tasks were continued, part by part, from saved states.
- Some steps are credited to a person.
- The arm is placed at each bench; it does not drive there.
- In the picture on the front page, the hall around the arm is decoration.
- No model was trained here. The code and scenes come later and are not in 2.0.

## Known issues

- No model does a whole L6 experiment alone yet; the robot results count single actions. The trained models are not part of 2.0.
- Of the 2,158 actions in the five labs, 2,147 have been done, by a model or by commands written by hand.
- The instruments reproduce behaviour described in public documents and were not calibrated against real units. 787 functions are marked "unsupported". The 203 instruments here are simulated.
- The training ground for robots has run on Linux with H200 cards, on no other machine so far. All models were trained with the Unitree G1-D; on the Unitree H2 Plus only a few kinds of action were tried.
- VR has been worn in one lab (analysis), with an earlier copy of its files; the published files of all five labs passed the file check. It runs in Isaac Sim on Windows.
- The Unreal renderer draws glass opaque and has no Lumen lighting. The published copy of its code has been tested without Unreal; the original ran with Unreal Engine 5.8.
- Some decorations in the showcase pictures of the labs come from other people's libraries and are not in the download; each is named in the [credits](media/labs/CREDITS.md).
- The full list of the training ground for robots is in [KNOWN_LIMITS.md](../training_ground/KNOWN_LIMITS.md).
