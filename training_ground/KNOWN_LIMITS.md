# Known limits

What this package does not do, or does differently from a real lab. The numbers are ours, from our own simulators; nobody else has repeated them yet.

## What training has shown, and what not
- One gain was measured, on 28 December 2026: the trained model did 90.4 of 100 single hand steps, the untrained one 75.1 (312 steps from all ten jobs, 1,551 and 1,596 tries; the gain is 15.3, 95 % range 12.7 to 17.8). On the three jobs that model had never trained on it was 9.5 (4.5 to 14.5).
- **You cannot repeat this number from the package:** the trained model, the exam's own program and the labs it was held in, newer than these, are not in it. A training of your own, and an exam by the program that is here, you can run.
- The gain is in picking things up, in doors and in taking caps off. For pressing keys no difference could be told, and for putting things down only a small one that rests on four steps asked again after a judge was mended; valves and gas regulators were too few to judge.
- The exam's actions were not kept out of training: the model had practised 218 of the 224 steps in the seven training jobs, and none of the 88 in the three exam jobs. A part of the gain can also come from the prompt with its two camera pictures, which only the trained model had learned with.
- The trained model had 171 updates in about 39 hours. The last 64 of them, in two trainings, showed no further gain over the model each training began with. Another training, on 27 December, was not kept: its model had got worse at gas regulators.
- No model has done a whole job alone. Planning is not asked: what to type at the instruments, and in which order, is a recorded list.
- No trained model is included.
- **The three exam jobs are new to the model, not to us.** No training has seen them. But we played their steps by hand to find what was broken, and mended their labs where a hand could not do a step: in the water job a clean tube was added, a blank is drawn from it instead of from the bottle, and the water for the ion chromatograph stands on another bench; the X-ray diffractometer's door opens to 88 degrees instead of 69 (copper oxide); the mannitol's feed bottle leaves the balance while it is filled, and two spatulas changed places. General repairs of texts, judges and settings were tried on their steps too.

## Steps that nobody has done yet
Of the 2,158 steps for the hands in the ten jobs, 2,147 have been done at least once: 1,714 of 1,721 in the seven training jobs (99.6 %), 433 of 437 in the three exam jobs (99.1 %). In the training jobs the model did 1,572 of them by itself at least once, in this or an older version, and 142 were done only by the test hand; in the exam jobs 200 and 233.

| job | steps | done | not done | use |
|---|---|---|---|---|
| `l6_lab1_gc_monitored_ester` | 237 | 237 | 0 | training |
| `l6_lab1_acetanilide_campaign` | 299 | 295 | 4 | training |
| `l6_lab2_icp_calibration` | 189 | 189 | 0 | training |
| `l6_lab3_calcination` | 291 | 291 | 0 | training |
| `l6_lab4_sensitiser_qc_photoox` | 264 | 262 | 2 | training |
| `l6_lab4_plga_np_size` | 283 | 283 | 0 | training |
| `l6_lab5_parr_hydrogenation` | 158 | 157 | 1 | training |
| `l6_lab2_water_panel` | 197 | 193 | 4 | exam |
| `l6_lab3_cuo_reduction` | 117 | 117 | 0 | exam |
| `l6_lab5_spray_dried_mannitol` | 123 | 123 | 0 | exam |

The 11 steps that are not done, by the number that `--start-verb` takes:
- Acetanilide 121, 123: draw 8 mL from a bottle and give it into the round flask in the hood. A reflux tube, 16 mm wide inside, stands on the flask, so the pipette has to come down from high above, and there the robot's head or shoulder meets the front of the hood.
- Acetanilide 360, 376: the melting point. The lab would accept what the hand does here, but it is not the real act (next section).
- Hydrogenation 174: the last draw from the reactor, out of a layer too thin for the lab (next section).
- Water panel 48, 131, 191, 206: filling the 2 mL syringes, whose plunger does not move yet (next section).
- Sensitiser 209, 320: put an NMR tube into its hole in the rack. When the hand makes another move while the foot of the tube is already in the hole, that move can be led round the rack, and it pulls the tube out again. Lost in all 12 tries up to our count (4 and 8), so they are not in it. Afterwards the test hand won each of them once: 320 in 1 of 7 plays in all, 209 in 1 of 3. The hold in which the helper hands the tube over is often too low on the tube. The model is asked for these steps.

The helper does 11 steps, and the model is not asked for them: Acetanilide 121, 123, 360, 376; Hydrogenation 174; Water panel 48, 131, 182, 191, 206; Copper oxide 81. Two of them, water panel 182 (a sample boat into the mercury analyser) and copper oxide 81 (the boat out of the tube furnace, with the hook), were won by hand only after our list was closed.

A step counts as done when it was done at least once from its own beginning, on this version or on one that does not differ for it, by the test hand (commands written by hand) or by the model, with places taken only from what the model is given, and the judge said done. Plays whose places were read out of the simulator do not count. **Once is not reliable.** We looked at 15 of the steps that failed most: by hand they had gone well in 75 of 311 tries. The moves that had won, played again without looking, won 27 of 46 times; four of the 15 never went that way, only when the hand was looked at after the grip and put right.
Steps marked impossible in `rua/rl_lab/doable/` are not asked of the model. The helper (a program of this package, not a person) does them: it puts things where the step would have left them. That is no robot's work and is never counted as such.

Won, but often lost:
- A pipette into an NMR tube: at the speed a move has when the model names none, 2 of 5 tries by hand went well; the tip swings by 2 mm, and that is all the room there is. At 0.03 to 0.04 m/s it went well. The text of the step does not say so.
- Pressing a key while the other hand holds a watch glass by its rim (acetanilide, step 319): 3 of 13 tries by hand went well. Pressed straight away, the glass was mostly lost; it went better with the hand brought over the key first or after a short wait. We have not found the cause.

## Acts that are not done as a person does them
At a bench the result would not come about this way. The model is not asked for these; the helper does them:
- **Melting point** (acetanilide, 2 steps): the glass or vial with the powder is set onto the instrument. A person fills a thin glass capillary and puts that in.
- **Filling a 2 mL syringe** (water panel, 4 steps). This syringe is one piece in our lab, its plunger does not move yet. The lab would count how far the pulling hand draws away from the barrel; it was done once that way, and we do not count it.
- Injecting with a 2 mL syringe (water panel, ion chromatograph) is judged by where the syringe sits in the port; the lab's records then move the volume. Nobody is asked to push the plunger, and nothing checks that it was pushed.
- **The last pipette draw of the reactor job** (1 step). The last 0.75 mL stand 1.5 mm deep in the vessel, and the lab refuses to draw from so thin a layer (the limit of 1.5 mm is our own number, no pipette maker's). The helper does the step, and the lab's account of amounts moves all of it. By our reckoning about 0.15 mL would really stay behind. A person sets the tip on the bottom or tilts the vessel.

A true part of the act is done by the hand, the lab takes the rest as done:
- Powder (21 steps): the spatula is filled and emptied by a command, and the amount is the one the step asks for. The powder has no body and does not flow. A load counts when the spoon is at the powder, up to 4 mm above it: of 263 loads in our last count, 127 were taken with the spoon's end still above the powder (thin layers, by 2.7 mm at most).
- Opening a screw cap (156 steps): the judge counts the turn of the hand while its thumb and one finger press on the cap with 0.3 N or more, and turns the cap by as much. A hand that slips round the cap would be counted too. Closing is counted by the cap's own turn.
- Closing a container: the judge asks whether the cap is on and the container stands upright at its place, let go. It does not ask whether the open container lay on its side in between, and what would have run out is still counted as there. This happened in 9 of 729 closings done with commands written by hand, and in none of 718 by the model in training.
- A flask in the ice bath (acetanilide, 4 steps): the opening of the bath is as wide as the flask, so the flask comes to rest on its ring, 12 to 13 mm above the place meant. It counts, 25 mm are allowed.
- Racks, drawers and shelves: a thing counts as placed up to 25 mm above its place and, where the places stand far enough apart, up to 40 mm beside it. An NMR tube that stood on the rack beside its hole was judged done once; among 469 placings that we looked at it was the only one of its kind.
- The crucible tongs (calcination) do not close: the crucible is fixed to them once they stand within 4 mm of their place on it.
- Emptying a syringe (nanoparticle job, 4 steps): the hand pushes the plunger in, and only the plunger's way counts. Its friction (5 N) and its weight (3 g) are our estimates.
- Filling the four 10 mL syringes (nanoparticle job): one hand holds the barrel, the other pulls the plunger, and the judge reads the plunger itself. Each of the four was done by commands written by hand, never by the model.
- The 12 cm needle of these 10 mL syringes is put on and taken off by a typed command. It has no body in the physics: it touches nothing and goes through whatever is in its way.
- Infrared (acetanilide): the hand puts a little powder on the crystal with the small spatula. The press is not screwed down on it, and the crystal is not wiped.
- Hoses and fittings are pushed on, without tightening a nut: the gas hose of the reactor, the syringes on the mixing cartridge, the vacuum hose of the filter flask (the flask only has to stand there). The reactor's head is lifted off without undoing its ring and screws. A gas cylinder's outlet has no body: when a tube is put between a cylinder and an instrument (7 steps), only the instrument's end is judged, the cylinder's end is taken as made.
- Narrow tubes and vials run empty when they are tilted. By our reckoning the liquid in a real NMR tube would stay in until it is shaken.
- Pipettes: no fresh tip for each liquid. Mixing after a dilution is taken as done. Caps of NMR tubes are turned, not pulled and pushed. Closed tubes are swirled, not turned over.
- Cells and tubes are not wiped, the desiccator's lid lies beside it all the time, filter paper is not wetted by hand.
- Set-points, instrument starts and waiting are typed, not done by the hands.

## Where a real lab does it otherwise
The jobs are material for training robots. **Do not use their lists as working instructions at a bench.** What we found when we read them through, the worst first; most of it is our own judgement:
- Calcination: the powders go into the surface measurement without being degassed first. Both surface areas hang on that.
- Calcination: the fresh calcium oxide stands open on the bench during the X-ray scan and takes up water and carbon dioxide from the air.
- Acetanilide and copper oxide: things are weighed while they are still warm from the oven or the furnace.
- Water panel: river water goes into the ion chromatograph unfiltered, carbonate is driven out for 5 seconds where minutes are usual, and the mercury boat is neither heated clean nor measured empty.
- Ester and hydrogenation: samples go into the gas chromatograph without being washed or filtered, with acid or catalyst still in them.
- Photo-oxidation: the NMR spectrometer measures at once, without being adjusted on a reference sample.
- Nanoparticles: a batch with acetonitrile in it goes into the waste for water.
- All ten jobs: nothing ever gets a label. A dye solution that failed its check goes back beside the good one.

The reaction chemistry of the four organic jobs (ester, acetanilide, photo-oxidation, hydrogenation) has not been read by a chemist.

## The hand is stronger than the real one
The maker gives at most 500 g for the Dex3-1 hand. In our simulation it held bottles of 2 kg and more. 37 of the picks are vessels over 500 g, 24 of them over 1 kg, the heaviest 1.5 kg (full litre bottles). A real hand of this kind may not hold them. Solve this before you carry anything over to a real robot.

## Robots
- **Walking is placed, not simulated, in training.** Between two stations the robot is set down at the next one, with what it holds. The G1-D's drive can be switched on, but we did not train with it. The H2 Plus' pelvis is held by the simulator: no walking, no balance.
- **One body was used in training: the Unitree G1-D with Dex3-1 hands.** The H2 Plus runs through the whole path, but only few kinds of its steps have been tried by hand, and no model was trained on it.
- Nothing here has been tried on a real robot.

## The simulation
- Liquids are amounts in a book-keeping with a simple rule for pouring (tilt, lip, opening), not a simulated fluid. Reactions and instrument readings are computed, not measured.
- **The acetanilide recipe is ours, not a published one; do not use it at a bench.** Aniline and acetic anhydride are stirred without water for about 10 minutes at room temperature; only then come 16 mL of water and 15 minutes at 50 °C. The procedures we read have water in the vessel from the start, or leave it out and heat under reflux ([King Saud University](https://faculty.ksu.edu.sa/sites/default/files/exp.05_preparation_of_acetanilide.pdf) gives both); the [University of Michigan](https://websites.umich.edu/~chem216/216%20S11-Expt%201.pdf) writes that "simply mixing them together does not result in the efficient formation of acetanilide". Our reaction model gives the same yield with and without stirring. The single hand steps are judged by the handling, not by the yield; the whole job asks for 70 % of theory as crude product, by the same model.
- Some sizes and weights are ours, where we found none from the maker: the lids of three instruments (infrared, photometer, Turbiscan) are made after pictures, the sample unit of the infrared spectrometer is a general sketch, and the weight and the spacing and depth of the holes of the rack for the reference vial are estimated.
- Screw caps of the 20 mL headspace and scintillation vials: the thread takes hold after 3 degrees of turn and up to 7 mm above the cap's seat. A real thread there is about 2.1 mm high and would catch later. The full turn of 360 degrees and the seat are asked all the same.
- The two jobs of room 4 need a simulator each. The rack of the light reactor is made for the job that is opened first; opened after the nanoparticle job in the same simulator, the sensitiser job gets holes of 17 mm, too narrow for its 20 mL vial.
- The NMR tubes in room 4 (sensitiser job) can turn about their own long axis while the room opens. The start check then prints `START CHECK FAILED` although the tubes stand in their holes. We saw it at most openings of our working copy and at none of the five openings from this package.
- Very light caps weigh 2 g in the sensitiser job, because the solver cannot hold a lighter one between two fingertips: NMR tube caps (0.15 g by our list), 15 mL tube caps (1.3 g) and cuvette caps (1.865 g).
- A vessel let go by the crucible tongs does not always come down: until something touches it, it can stay a few millimetres above what should carry it (measured: 7 mm above the furnace's floor), or lean by some degrees on the edge of its foot (2 and 7 seen). The simulator has put it to sleep.
- With the furnace hook in the hand, the state line can say "holding nothing", and a move in free air can stop before its end (9 of 15 moves in one trial). Mends for this and for the vessel in the air are ready for the next version.
- A bottle that is let go while it leans can go round on its rim for some seconds instead of coming to rest (6 of 476 plays in our last count).
- **If you change files of the lab, parts of the simulation can go off without a message.** Six repairs (of gripping, holding, pouring, and taking things out of instruments) and several time savers are on only while certain program files under `lab/snapshot/matterix_root` are exactly as we wrote them; one changed letter, also in a comment, is enough. For the repairs `grep 'phys1214.*NOT installed' $RL_ROOT/hosts/slot1/host.out` shows it; it prints nothing when all six are on. The time savers do not say it, the room is only slower. The next version will say it when a room is opened.
- **The written tasks here carry no labels.** The folders `snapshot/` and `textworld/` also hold the written tasks of the text ground as the robot's copy had them, without saying which are for training and which are test. Do not train or measure from these folders. The whole text ground, with a label for every task, is in `chemlab/` of this repository. `rl/registry.py` here needs a list that is not in this folder and stops with `FrozenSplitError`, and most of the 203 instruments' programs are not here, so most of these tasks can be listed but not played.
- Pictures are plain: flat colours, no shadows, dark instrument screens.
- Speed: 1.1 seconds of real time for a simulated second with one simulator on a processor core of its own; about 2 seconds when many of them run on one machine.

## Where it has been started
On one machine only, ours: Ubuntu 24.04, two processors with 48 cores each, NVIDIA H200 cards. Not on an RTX desktop card, not on another Linux, not by anybody but us. If the first start fails at your place, that is likely our fault: please tell us at the place where you got this package, with what stood in `start_slot1.json` and `start_slot1.err`.

What we tried from the package itself: every command of the quick start in room 1 (on 2026-12-26 also as a stranger would: the public repository, the public dataset without a login, and Isaac Sim freshly installed from `requirements_sim.txt`), opening each of the five rooms and playing its first commands, one simulator as an environment for another trainer (`env.py`), and all tests. A small training was run from it on one card of 141 GB: two simulators, Qwen3.5-9B, two rounds and one update (`rua/GUIDE.md`, section 3). It shows that the parts work together, nothing about a gain. Our own trainings ran the same programs from our own folders.
