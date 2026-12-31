# Training results: method and full numbers

**English** · [中文](results_zh.md) · [Front page](../README.md)

[Language agent](#language-agent) · [Robot model](#robot-model) · [Material world](#material-world) · [Infrastructure](#infrastructure) · [Using the test tasks](#using-the-test-tasks) · [The arm at the benches](#the-arm-at-the-benches) · [Known issues](#known-issues)

Both models started from released open weights and were trained by reinforcement learning alone: no training on example answers, no fine-tuning before.

## Language agent

**Before and after**

<!-- results table -->
| Test set | Tasks | Before | After | Gain |
|---|--:|--:|--:|--:|
| L2 and L3, all three sets | 504 | 62.1% (59.1 to 65.1) | 91.5% (89.7 to 93.2) | **+29.4** (26.6 to 32.2) |
| &nbsp;&nbsp;&nbsp;Instruments it never used | 162 | 60.2% (54.9 to 65.4) | 87.7% (83.5 to 91.5) | **+27.5** (22.2 to 32.7) |
| &nbsp;&nbsp;&nbsp;Makers it never met | 51 | 63.7% (53.4 to 74.0) | 87.7% (79.9 to 94.6) | **+24.0** (16.7 to 31.9) |
| &nbsp;&nbsp;&nbsp;New tasks on instruments it trained on | 291 | 62.9% (58.9 to 66.8) | 94.3% (92.6 to 95.9) | **+31.4** (27.7 to 35.2) |
| L4, whole experiments, from the beginning | 190 | 5.5% (3.2 to 8.4) | 11.6% (8.2 to 15.5) | **+6.1** (2.9 to 9.2) |
| L4, from halfway | 190 | 31.3% (26.1 to 36.8) | 53.7% (47.6 to 59.7) | **+22.4** (17.1 to 27.6) |
| L5, the longest experiments, from the beginning | 24 | 0% | 0% | 0 |
| L5, from halfway | 24 | 0% | 4.2% (0 to 10.4) | +4.2 (0 to 10.4) |
| L1, open development tasks | 44 | 98.9% (97.2 to 100) | 100% | at its ceiling before the training |
| **L2 and L3 apart** | | | | |
| L2, all | 273 | 60.4% (56.1 to 64.6) | 91.8% (89.2 to 94.1) | **+31.3** (27.3 to 35.3) |
| L3, all | 231 | 64.1% (59.7 to 68.4) | 91.2% (88.5 to 93.7) | **+27.2** (23.3 to 31.2) |
| L2, instruments it never used | 80 | 59.1% (51.9 to 66.3) | 87.2% (80.9 to 92.8) | **+28.1** (20.3 to 35.6) |
| L3, instruments it never used | 82 | 61.3% (53.7 to 68.6) | 88.1% (82.3 to 93.3) | **+26.8** (19.8 to 33.8) |
| L2, makers it never met | 26 | 56.7% (42.3 to 71.2) | 83.7% (71.2 to 94.2) | **+26.9** (17.3 to 36.5) |
| L3, makers it never met | 25 | 71.0% (56.0 to 84.0) | 92.0% (82.0 to 100) | **+21.0** (10.0 to 33.0) |
| L2, new tasks on instruments of the training | 167 | 61.7% (56.1 to 67.1) | 95.2% (93.1 to 97.2) | **+33.5** (28.4 to 38.8) |
| L3, new tasks on instruments of the training | 124 | 64.5% (58.7 to 70.2) | 93.1% (90.5 to 95.6) | **+28.6** (23.2 to 34.1) |
| **L4 by test set** | | | | |
| L4 from the beginning, instruments it never used | 61 | 7.4% (2.5 to 13.1) | 17.2% (9.8 to 25.4) | **+9.8** (3.3 to 17.2) |
| L4 from halfway, instruments it never used | 61 | 37.7% (28.7 to 47.5) | 57.4% (45.9 to 68.9) | **+19.7** (10.7 to 28.7) |
| L4 from the beginning, makers it never met | 29 | 6.9% (0 to 15.5) | 10.3% (3.4 to 19.0) | +3.4 (0 to 8.6) |
| L4 from halfway, makers it never met | 29 | 27.6% (15.5 to 41.4) | 50.0% (34.5 to 65.5) | **+22.4** (8.6 to 36.2) |
| L4 from the beginning, new tasks on instruments of the training | 100 | 4.0% (1.5 to 7.0) | 8.5% (4.5 to 13.0) | **+4.5** (0.5 to 8.5) |
| L4 from halfway, new tasks on instruments of the training | 100 | 28.5% (21.5 to 36.0) | 52.5% (44.0 to 60.5) | **+24.0** (16.5 to 31.5) |
<!-- end of table -->

- Before is Qwen3.5-9B as released, after is the same model after 370 training steps in ChemLab. Both work at the shell of 2.0, on the same tasks, four tries each (two at L4 and L5; halfway means that a recorded solution does the first half). A try passes when every check on the true state of the lab passes.
- Every task counts the same. In brackets: 95% intervals. A gain in bold has an interval above zero.
- None of the 1,330 tasks it trained on uses an instrument of the 75 that were kept out for the rows "never used" and "never met". 42 more L2 and L3 test tasks equal one of the training tasks, or nearly so, and are left out for both.
- In 12 of the 504 tasks the test asks for something the text does not say. They are counted; without them the pass rate goes from 63.3% to 93.2%.
- In 4 of the 504 tasks an instrument's program broke down in 11 of the 4,032 tries, 9 before and 2 after the training. They count as not passed. Had all 11 passed, the pass rate would go from 62.5% to 91.6%.
- L4 has 190 tasks: all 90 on instruments or makers it never met, and 100 of the 247 others, drawn by lot. L5 has all 24. Each is tried twice from the beginning and twice from halfway, where a recorded solution has reached half of the milestones and the model can read its commands. 33 L4 test tasks that equal a training task, or differ from one only in a name or a single hidden value, are left out; for 55 of the 247, training held a task with the same words and other right values.
- In 10 of the 190 L4 tasks the test asks for something the text does not say, or an instrument's program is at fault. They are counted; without them L4 goes from 5.8% to 11.9% from the beginning and from 31.1% to 53.6% from halfway.
- L5 is still open: no try passes from the beginning, and from halfway 2 of 48 do after the training, none before.
- L1 has no test set. Its row uses 44 development tasks with settings the model was not trained on.
- Measured on ChemLab 2.0.0. Version 2.0.1 mends 33 of these tasks (texts and tests) and three instruments, so results from 2.0.1 are not directly comparable with this table. Version 2.0.2 changes what the lab says about unknown samples. Version 2.1.0 words many error messages anew and no longer lets the robot reach through the closed doors of a balance.

**The course of the training**

The first two figures show the first 100 of the 370 steps; the third goes up to step 370.

<p align="center"><img src="media/figs/text_rl_l1_l3.png" width="820" alt="Pass rate on 21 L1 to L3 test tasks rises from 45% to 88% in 100 training steps"></p>
<p align="center"><sub>Qwen3.5-9B from the untrained model (step 0). Blue: 21 test tasks that were not in its training (10, 6 and 5 for L1, L2 and L3), 2 tries each (4 at steps 50, 60 and 70), with 95% intervals. Grey: about 17,700 tries on the training tasks.</sub></p>

<p align="center"><img src="media/figs/text_rl_levels.png" width="820" alt="The same tasks by level: L1 from 65% to 100%, L2 from 33% to 83%, L3 from 20% to 70%"></p>
<p align="center"><sub>The same by level: 10, 6 and 5 tasks for L1, L2 and L3.</sub></p>

<p align="center"><img src="media/figs/text_rl_l4.png" width="820" alt="Pass rate on 21 L4 experiments. From the beginning: 8% untrained, 21% trained. From halfway: 37% untrained, 67% trained"></p>
<p align="center"><sub>21 L4 test tasks, 4 tries each, 95% intervals. Open circles: the untrained and the final model, tested on the same day.</sub></p>

**How the course was measured**

| Test tasks | Before (95% interval) | After (95% interval) |
|---|--:|--:|
| L1 to L3, 21 tasks, 100 steps | 45% (26 to 64) | 88% (74 to 100) |
| L4 from the beginning, 21 tasks, 370 steps | 8% (0 to 21) | 21% (8 to 37) |
| L4 from halfway, 21 tasks, 370 steps | 37% (23 to 52) | 67% (51 to 81) |

- There were 52 test tasks at first, 26 in each set. Compared by content, 10 of them turned out to be copies of training tasks, so they are left out (7 exact; 3 that differ only in the name of a result file or in one hidden starting amount, with the same right answer). With them, L1 to L3 go from 38% to 85%, L4 from 11% to 25% from the beginning and from 35% to 72% from halfway.
- For 8 of the 21 L4 tasks, training held tasks with the same wording and other right values. On the other 13 the model goes from 8% to 23% from the beginning and from 46% to 75% from halfway.
- The table at the top and these figures use different tasks: the table the public test sets, the figures 21 tasks of L1 to L3 and 21 of L4 that were kept aside to follow the training. 19 of these 21 L4 tasks are of kinds practised in training, and the untrained model, too, passes more of them (8% and 37%) than of the 190 in the table (5.5% and 31.3%).
- These 21 tasks are few, so the intervals are wide. They are of the same kinds as the training tasks.
- The grey line of figure 1 ends at step 60, because tasks already solved were then taken out of training.
- Figure 1 was measured on the shell the model was trained with. The shell has been improved since, and 2.0 ships the improved one: on it, with one try at each of the same 21 L1 to L3 tasks, the untrained model passes 16 and the model after 370 steps 20 (18 and 24 of 26 with the copies).
- "From halfway" in figure 3: a reference solution reaches half of the milestones, and the model carries on. By then the reference has usually given about 70% of its commands (25% to 91%, depending on the task), and the model can read them.
- From the beginning, about four of five tries in figure 3 still fail. 19 of the 21 kinds of experiment were practised in training. This is one training run; a test of the same final model a week earlier gave 31% and 70%.

**How it was trained**

- Model: Qwen3.5-9B as released, thinking mode off.
- Method: GRPO, which reinforces the tries that beat their group's average. The model tries each task 8 times (16 from step 61); 128 tries a step, 256 from step 101.
- Hardware: 4 NVIDIA H200 cards for steps 1 to 170 (43 hours, of which 14 for the first 100 steps), 8 cards for steps 171 to 370 (39 hours); tests and restarts not counted.
- Tasks: 768 tasks of levels L1 to L3 for 50 steps, then L4 as well, begun from the start or after 1/4, 1/2 or 3/4 of a reference solution, whose commands the model can then read; from step 121 L4 practice was narrowed to 30 kinds of experiment.
- Reward: about half for passing every check on the true state of the simulated lab, half for partial progress, less small penalties for invalid commands and unsafe acts.
- A try: one shell command a turn; typically 5 turns for L1, 20 for L2, 23 for L3 and about 190 for a whole experiment (limit 500).

## Robot model

<p align="center"><img src="media/figs/robot_exam.png" width="820" alt="One exam for the robot model, before and after training. All ten experiments: 75.1% to 90.4%. The seven it trained on: 76.9% to 92.3%. The three it never trained on: 69.3% to 78.8%"></p>
<p align="center"><sub>Qwen3.8-27B, untrained and trained, on the same 312 single actions in the same rooms: 1,596 and 1,551 tries, judged by the simulator. Thin bars: 95% intervals.</sub></p>

**Before and after, by kind of action**

<!-- results table -->
| Single actions | Actions | Before | After | Gain |
|---|--:|--:|--:|--:|
| All ten experiments | 312 | 75.1% (72.5 to 77.6) | 90.4% (88.1 to 92.6) | **+15.3** (12.7 to 17.8) |
| The seven experiments it trained on | 224 | 76.9% (74.3 to 79.6) | 92.3% (89.9 to 94.4) | **+15.4** (12.6 to 18.1) |
| The three experiments it never trained on | 88 | 69.3% (61.9 to 76.8) | 78.8% (70.6 to 88.4) | **+9.5** (4.5 to 14.5) |
| **By kind, all ten experiments** | | | | |
| Pick up | 114 | 69.7% (64.1 to 75.0) | 87.6% (82.5 to 92.2) | **+17.9** (13.0 to 22.9) |
| Open and close doors and lids | 42 | 55.8% (47.3 to 64.4) | 89.5% (81.0 to 96.4) | **+33.7** (23.8 to 43.2) |
| Take caps off | 20 | 45.2% (34.9 to 55.7) | 77.3% (67.3 to 86.7) | **+32.1** (20.4 to 43.7) |
| Put down | 105 | 85.5% (80.7 to 90.1) | 90.9% (86.5 to 94.8) | **+5.4** (1.4 to 9.6) |
| Press keys | 25 | 98.5% (96.3 to 100) | 100% | +1.5 (0 to 3.7) |
| Valves and regulators | 6 | 19 of 35 | 33 of 36 | too few to judge |
| **By kind, the seven it trained on** | | | | |
| Pick up | 81 | 77.7% (72.1 to 82.6) | 91.6% (86.3 to 95.9) | **+14.0** (8.2 to 19.8) |
| Put down | 76 | 85.2% (79.8 to 90.0) | 92.1% (87.1 to 96.2) | **+6.8** (1.8 to 12.1) |
| Doors and lids, keys, caps off, valves together | 67 | 71.4% (67.7 to 75.2) | 92.9% (89.8 to 95.6) | **+21.5** (17.6 to 25.3) |
| **By kind, the three it never trained on** | | | | |
| Pick up | 33 | 50.1% (38.7 to 60.9) | 77.8% (66.2 to 88.9) | **+27.7** (19.2 to 37.0) |
| Put down | 29 | 86.2% (75.3 to 94.8) | 87.9% (77.6 to 96.0) | +1.7 (−4.3 to 8.0) |
| Doors and lids, keys, caps off, valves together | 26 | 70.7% (58.0 to 84.7) | 73.8% (60.1 to 94.9) | +3.2 (−6.9 to 12.4) |
<!-- end of table -->

Share of single actions done, in brackets the 95% interval. A gain in bold has an interval above zero. The gain in putting things down rests on the four actions asked again (see below).

<p align="center"><img src="media/figs/robot_training.png" width="820" alt="Twelve hours of training. The model in training goes from 68% to 74%; the untouched copy ends at 59%"></p>
<p align="center"><sub>Twelve hours of training: 14,927 tries of the model, 1,665 of the copy, with 95% intervals.</sub></p>

**How it was measured**

- After training the model does 15.3 more actions in every 100 than before (95% interval 12.7 to 17.8). On the seven experiments it trained on it does 15.4 more (12.6 to 18.1), on the three it never trained on 9.5 more (4.5 to 14.5). Differences are computed before rounding.
- The axis of the exam figure begins at 30%, that of the training figure at 40%.
- Both models were asked the same 312 actions at the same time, in the same simulated rooms, 60 in all and 16 for the four actions asked again: 1,596 tries before, 1,551 after. Four more tries got no answer and are left out. Every action counts the same within its kind, and the kinds count as often as they occur in the ten experiments.
- The plan and the measure were fixed before the first answer. Two counting programs, written apart, give the same numbers.
- Four actions were asked again on the same day. In the first count neither model could set a flask into an ice bath, because one rule of the judge was wrong: a flask stands 12 mm up on the packed ice, and the rule allowed 10. The rule was mended, the new plan was written down first, and both models then tried each of the four actions 8 times: 12 of 32 tries succeeded before training, 27 of 32 after. These tries replace the old ones. The first count was 74.7% and 89.5%; without the four actions it is 75.6% and 90.4%.
- The exam was held on 28 December 2026 with the Unitree G1-D, on a version of the labs newer than the one in 2.1.0.
- The prompt holds two camera pictures. The trained model knew this kind of prompt from its training, the untrained one met it for the first time, so a part of the gain can come from there.
- The exam's actions were not kept out of training: the model had practised 218 of the 224 actions in the seven experiments it trained on, and none of the 88 in the three others (a water analysis, copper oxide, spray-dried mannitol). Those three are the test on new experiments. They take place in labs that the training also used.
- In the picture of the training, about one action in ten, drawn by lot, goes to a copy of the model this training began with, which had already been updated 47 times. The actions change a little from round to round, so the copy's line moves too, partly by chance. The gap opens from both sides: the model gains 6.6 points, the copy loses 9.9. Over the whole training the gap is 9.9 points (95% interval 7.4 to 12.5), in the last eleven rounds 15.6 (10.3 to 20.9). Rounds 1 and 2 are left out, because the model had not changed yet.

**The last 64 of the 171 updates** brought no measurable gain while training. In the last ten hours, with seven experiments and a repaired lab, the model and the untouched copy both complete 85% (difference −0.3 points, 95% interval −2.0 to +1.3; 12,278 against 2,912 tries). The actions differ from those of the picture above, so the two heights must not be compared. The 3.4 hours before them gave no measurable gain either (difference +0.4 points, 95% interval −3.0 to +4.0; 5,038 against 561 tries).

<p align="center"><img src="media/figs/robot_training_flat.png" width="780" alt="Ten later hours of training: the model and the untouched copy both stay at about 85%"></p>

**What did not improve**

- In the exam, pressing keys (98.5% before, 100% after) did not change measurably. The gain in putting things down can be measured only with the four actions that were asked again; without them it is 3.8 (−0.2 to 7.8).
- Six of the 312 actions were done by neither model.
- The screw caps of 2 mL vials were never opened or closed: 0 of 131 tries in the first night; they were not trained after that.
- Whole experiments are out of reach: begun at the first action and without help, the model after 107 updates got 4.5 actions far on average (69 tries); before the twelve hours above it was 2.1.

**How it was trained**

- Model: Qwen3.8-27B, open weights. Only a small added part (LoRA, rank 32) was trained.
- What it does: it reads the action asked for as text and two camera pictures (three in the first 47 updates), answers with a few robot moves, sees the result and answers again. Walking is done by the program.
- Method: policy gradient with a learned estimate of each answer's share in the result. No imitation.
- Reward: finishing the action counts most, partial progress counts half, less what the robot knocks over, drops or spills. The simulator measures it.
- Size: 171 updates in about 39 hours, about 42,000 tries and 329,000 answers of the model, on four H200 cards that also ran 40 to 60 simulators.
- Length of a try: half of them end within 5 answers, nine in ten within 18; on average 45 seconds of lab time.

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
- The training ground for robots has run on Linux with H200 cards, on no other machine so far. On 26 December 2026 its quick start was run as a stranger would: from the public repository and the public dataset, with a freshly installed Isaac Sim. All models were trained with the Unitree G1-D; on the Unitree H2 Plus only a few kinds of action were tried.
- VR has been worn in one lab (analysis), with an earlier copy of its files; the published files of all five labs passed the file check. It runs in Isaac Sim on Windows.
- The Unreal renderer draws glass opaque and has no Lumen lighting. The published copy of its code has been tested without Unreal; the original ran with Unreal Engine 5.8.
- Some decorations in the showcase pictures of the labs come from other people's libraries and are not in the download; each is named in the [credits](media/labs/CREDITS.md).
- The full list of the training ground for robots is in [KNOWN_LIMITS.md](../training_ground/KNOWN_LIMITS.md).
