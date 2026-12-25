# host2 speed settings

The measurements told below were made while this was built; records, scripts and folders they name (runs, logs, `checks/..`, `rua/results/..`) are not part of the package. What counts for you are the settings and what each of them does.

Host2 reads these settings at startup in `rua/host2/fastpaths.py`. Check them in `/rua/health`, `/rua/info` (`speed`) or the episode reset record (`reset.speed`). Start pinned hosts with `python -m rua.host2.start_host2`. The launcher also pins by default to two cores of node 0 unless `RUA_PIN_CPUS` is set or `RUA_PIN_DEFAULT=0` disables pinning.

| environment variable | default | off | what it does |
|---|---|---|---|
| `HOST2_IDLE_BATCH` | `1` | `0` | Reuse current rigid body rows for cap and slot checks, avoid recomputing the room follow rule at rest and cache contact paths within one session. Use `shadow` to compare the rule checks with the original computations. |
| `HOST2_DRIVE_SLEEP` | `0` | `0` | Experimental. Let stationary fixed instruments sleep by omitting identical drive writes. Both `1` and `strict` changed recorded states. See [Lab-1 idle work](#lab-1-idle-work). |
| `HOST2_IDLE_SKIP` | `1` | `0` | Items no hand is on are not worked through again: one joined idle test for all caps before a physics step (an idle cap skips the lab's hold code); the slot rule keeps its answer for an item that has not moved against slots that have not moved; a body's grip questions are worked out once per contact reading. |
| `HOST2_LAB_EVERY` | `auto` | `1` | Physics steps per write of the instruments' joint targets and per sensor time mark. `auto` = the lab's own 60 Hz (2 at 120 Hz physics, 3 at 200 Hz), and always the first and last physics step of an env step. |
| `HOST2_HAND_READ_NEAR_M` | `0.30` | `0` | A cap nothing grips reads the hands at a physics step only while a hand is within this distance; farther away, when the lab's cap rule reads it (every env step). |
| `HOST2_REACH_CACHE` | `1` | `0` | The lab's reach memo is kept in `host2/` under `RUA_CACHE` (or `HOST2_CACHE_DIR`) between hosts; the file name carries a hash of the lab code that fills it. |
| `HOST2_REST_SKIP` | `1` | `0` | Lab rules, once per env step (needs a build with the overlay part `restskip`: `pt1214_c16d_balfront_s1`; on another build there is nothing to switch). The slot rule does not work through an item that is exactly where it was when the rule last found nothing to do with it (pose, velocity and the slots' poses bit-equal; not held, attached, blocked or refused); the cap rule does not work through a cap that is on, quiet and that no closed hand is at. |
| `HOST2_WHERE_CACHE` | `1` | `0` | Reset: two questions the lab's `where()` asks of the task's spec for each of about 1000 places of every container are answered once per scene. |
| `HOST2_REST_WATCH` | `1` | `0` | an earlier check, `rua/host2/fastpaths_rest.py`. Per physics step, the cap parts are not worked through again for caps whose inputs did not change: the cap rest rule's turn angle of a seated cap (every 5th step, for every cap) is kept while the cap's and its container's raw pose bits - read for all bodies in ONE call - are the same; the cap hold's joined idle test reads the same flags through NumPy views of the same tensors instead of joining ~470 tensors. |
| `HOST2_BATCH` | `1` | `0` | an earlier check, `rua/host2/fastpaths_rest.py`. One call per kind instead of one per asset: sensor time marks (~2260 frame transformers) are put once on a list and applied, in order and by the same function, when a sensor is read, updated or reset (dropped at a reset of every env, which overwrites them); rigid objects with nothing to apply are left out of the scene write (a force composer that changes a flag puts its object back); rigid object clocks advance once and are replayed when read; an articulation whose actuator groups are all implicit computes its reported efforts and copies its targets in one NumPy pass (same float32 operations, same order). |
| `HOST2_RULE_BATCH` | `1` | `0` | an earlier check, `rua/host2/fastpaths_rules.py`. Slot rule, once per env step: the rest skip's "has this item moved since this rule last looked" test (two lazy data reads and two `torch.equal` per item, ~1250 items per env step) is answered for all items of a rule by one bit compare of their raw transform + velocity rows (one raw read of every rigid object, kept while no physics step and no rigid write happened); the rest of the test is the lab's code. An instrument's slot poses (`SlotAttach._all_slot_poses`) are given again while its root / link poses, slot offsets and local poses are the same bits. |
| `HOST2_CAP_TOUCH_ONCE` | `1` | `0` | perf4. Per physics step, an idle cap's stand-in arm and hand frame are one hand reader (host2 `CapHand`): it is read once, not twice (the second read changes nothing). |
| `HOST2_SNAP_REUSE` | `1` | `0` | perf4. A verb's container snapshot (`rua/isaac/checks.snapshot`: where() + pose + tilt of every container; verb start = collateral baseline, and again in the read-out) gives an entry again while one fingerprint of the whole scene is the same bits (raw transforms + velocities of every rigid object, root pose + joints of every articulation, every slot rule's tables, every hold flag, `held()` of every container, the container list). Any bit different: every entry anew; an entry that raised is never kept; the contact tracker is started as before. `HOST2_SNAP_SHADOW=1` = proof mode for this part only. |
| `HOST2_CAP_TURN_MEMO` | `1` | `0` | an earlier check, `rua/host2/session.py` CapHand._turn. The cap hand's turn angle is worked out on the hand rotation this read already has from `grasp_pose_w` at the same physics step - the same lines as the hand interface's default `turn_angle`, which reads `grasp_pose_w` again for every cap; a body with its own `turn_angle` is asked as before. Off with `HOST2_IDLE_SKIP=0` too. |
| `HOST2_WHERE_FILTER` | `1` | `0` | an earlier check, `rua/host2/fastpaths_rules.py`. `executor.where()` of an upright (tilt under 15 deg), not held container walks only the candidate targets on its level (under 0.025 m) and within max(0.30 m, their tolerance): the only ones its answer can come from (same order, the lab's own walk and arithmetic on them). `HOST2_WHERE_SHADOW=1` = proof mode for this part only. `HOST2_SNAP_LOG=1` prints the snapshot's time split. |
| `HOST2_ASSET_SLEEP` | `1` | `0` | Select cap and slot work for every action in the two-hand session. `shadow` runs the previous path and compares. See [Asset activity](#asset-activity). |
| `HOST2_CAP_DEFER` | `1` | `0` | 12-21, `rua/host2/capdefer.py`. Cap rule, once per env step: an idle cap far from both hands that has not moved since its last hand read is answered without reading the hands; the reads are owed and made later, by the same code in the same order, only if something reads that cap's hand. `shadow` = proof mode. See [Owed cap hand reads](#owed-cap-hand-reads). |
| `HOST2_CAP_WRITE` | `1` | `0` | 12-21, `rua/host2/capwrite.py`. Scene write, every physics step: the lab's cap thread-joint / cap-hold bookkeeping (three walks over every jointed cap) only for caps it can change; a cap that is on, not held, with its stored joint / hold state as it would be now is left out of that write's walks. `shadow` = proof mode. Off for another lab build |
| `HOST2_ACT_FAST` | `1` | `0` | 12-21, `rua/host2/fastpaths_rest.py` (`install_actuators`). Scene write: the instruments' drive step from a plan kept per articulation (buffers found once and checked at each call, whole-array arithmetic in joint order, runs written as slices). `shadow` = proof mode against the code before. An articulation with a joint outside every group, or buffers of another kind: the path before |
| `HOST2_SNAP_DELTA` | `0` | `0` | an earlier check, `rua/host2/fastpaths_perf6.py`. A verb's container snapshot (start baseline and the read-out after the settle) gives a container's entry again when nothing its where() reads can have changed since the last snapshot: the scene-wide inputs are the same bits (hold flags and held() of every container, slot tables, container list, the lab's target cache size, the text world's container locations and places, current locations, pins), its own pose is the same bits, and no container whose pose changed was within 0.12 m of it horizontally before or after (the lab's carrier test is 0.08 m). `HOST2_SNAP_SHADOW=1` = proof mode for this part too. See [an earlier check](#perf6-12-21-night-fixed-costs-of-the-lab-task-path). |
| `HOST2_ROOM_KEEP` | `0` | `0` | an earlier check, `rua/host2/fastpaths_perf6.py` (installed by `room/port.py` at a lab-task open). The carrier task's text pre-pass (`embodied_gold.prepass`, about 54 s of a lab-1 open) runs once per host; a later open of the same carrier puts the gold plug-ins' run state after it back (as `rua/isaac/step_reset.py` already does for snapshot resets). `shadow` = proof mode: the real pre-pass runs every time and the plug-ins' state after it is compared with the kept one. The room scene build itself is not kept. |
| `HOST2_SLOT_BATCH` | `0` | `0` | an earlier check, `rua/host2/fastpaths_perf6.py` (used in `activity.SlotActivity.held`). Slot rule, once per env step: each of the 25 rules read the stand-in hand twice (its frame sensor - value unused, the read keeps the sensor's lazy update - and its gripper joints for the closed test). All rules name the same stand-in hand and no physics step or articulation state write happens between two rules of one pass, so the pair is read once per physics state (physics steps and articulation `write_*_to_sim*` calls other than `write_data_to_sim` counted) and the closed answer given again. `shadow` = proof mode (reads every time, compares). |
| `HOST2_FAST` | `1` | `0` | `0` = every setting at its off value (host2 as before 12-19). |
| `HOST2_FAST_SHADOW` | unset | | `1` = proof mode: the lab's code runs every time, each kept answer is compared with it (counters in the record). Slow. |

Still at every physics step: PhysX, the body's controller with its own write and read, the contact stop, the lab's hold / clamp / cap parts for anything gripped or held, forces on any item or instrument, every asset's state read. Rules: once per env step, as before, for everything that moved or is handled.

## Measured (lab scene, host pinned to 2 cores, CPU PhysX, six hosts at once; A = 120 Hz body, B = 200 Hz body)
| | A all off | A part 1 | A round 2 | A now | B all off | B part 1 | B round 2 | B now |
|---|---|---|---|---|---|---|---|---|
| ms per physics step, standing | 311.6 | 76.9 | 46.6 | 31.9 | 174.9 | 55.2 | 38.3 | 24.7 |
| wall seconds per simulated second | 37.4 | 9.2 | 5.6 | 3.8 | 35.0 | 11.0 | 7.7 | 4.9 |
| 1 m base move along a bench, wall s | 633 | 120 | 73 | 49.6 | 183 | 58 | 41 | 26.7 |
| first key press of an instrument, wall s | not run | 61.2 | 40.1 | 28.3 | 197.9 | 71.8 | 53.5 | 36.7 |
| first reset of a host, wall s | 508 | 290 | 236 | 228 | 464 | 299 | 257 | 243 |

"Part 1" = the old build with the first four settings. "Round 2" = 12-19 (`HOST2_REST_WATCH=0 HOST2_BATCH=0` gives it again: 44.9 / 5.4 / 71.2 / 40.2 / 231 (A), 38.7 / 7.7 / 39.4 / 51.3 / 245 (B), measured 12-20). "Now" = 12-20, all settings on.
Each of the two new settings alone (A, ms per physics step standing / 1 m base move wall s): `HOST2_REST_WATCH` only 44.7 / 67.2; `HOST2_BATCH` only 32.5 / 53.2; both 31.9 / 49.6.
A physics step now (A / B, ms): scene write, sensor marks and state read 8.8 / 4.8 (was 22.1 / 14.4); PhysX 9.3 / 7.4; lab rules and the other env-step work 10.9 / 7.5; body controller with its write 1.5 / 3.8; contact reading 1.4 / 1.2.
How a step depends on the number of resting assets (A, standing): a resting rigid object or frame sensor now costs nothing per physics step (left out of the write, clock and sensor marks replayed only when read); an articulation (38 in the lab) still costs about 0.1 ms per physics step (PhysX target writes and state read, kept on purpose, plus its actuator pass); a cap (94) about 0.04 ms (cap hold and clamp parts); the lab rules once per env step still go asset by asset.
## Verified
- Offline, `rua/tests/test_host2_fastpaths_1219.py` (part 1's paths; the two spec questions against the lab's own functions) and `rua/tests/test_rest_skip_1219.py`: the build's own slot rule and cap rule, with the lab's real wrappers, run a scripted scene (hands closing, holds, API attach / detach, pins, a cap unscrewed and screwed, resets, 1 and 2 envs) with the skip off, on and in proof mode against the build without the part: every state tensor, every write and every printed line equal at every step; proof mode reports a forged memo; a cap with an unknown wrapper, or a lab file with another text, is never skipped.
- Simulator, both bodies, three sequences in separate hosts (1 m base move; two instrument keys pressed; a base move ended by a contact stop), new settings on / off / proof mode: same status and step count of every action, same step check, same end state (every item pose and joint to 1e-5, slot tables, cap states: hash-equal, and equal to part 1's). Proof mode over the three sequences, both bodies: 5,541,349 slot-rule answers, 137,268 skipped cap-rule calls (0 simulator writes in them) and 5,371,230 kept spec answers compared with the lab's code, 0 differences; part 1's counters again 0 of 1,803,320 cap-hold calls and 1,731,765 slot answers.
- offline `rua/tests/test_perf3_1220.py` (sensor marks against eager updates with random reads and full / partial resets, rigid clocks, cap rest memo, composer touch, fused actuators against the per-group torch code, no robot names). Simulator, both bodies, the three sequences with the new settings on / off / proof mode: same status and step count of every action, same check, same end-state hashes as round 2. Proof-mode counts are in `rua/host2/checks/SUMMARY.json` section `perf3`, 0 differences.
- Four hosts at once on pinned cores keep a host's timing (part 1: base move 73.3 ms per physics step with four, 73.6 by itself).
## Known limits
- `HOST2_IDLE_SKIP`, `HOST2_REST_SKIP`, `HOST2_WHERE_CACHE` give the lab's own answers (bit-equal inputs, or the lab's code runs). `HOST2_LAB_EVERY` and `HOST2_HAND_READ_NEAR_M` are not bit-identical by construction: an instrument's new joint target reaches the simulator up to N-1 physics steps later (at most 1/60 s); a sensor read between two marks returns the last mark's reading; the hand frame's summed turn for a cap nobody holds differs by an offset the rule does not read.
- Not run in the simulator: a place, a pour, a cap being turned (no task starts with one; these checks start at a first step).
- Not batched, on the old path (by design or not bit-identical): PhysX target writes of every articulation (a write wakes a body; kept), the articulations' state read (joint acceleration is a difference of two reads), the contact sensors (5, read every step), actuator groups that are not implicit or share a joint, any non-CPU device.
- Largest part of a step now (A): the lab rules once per env step (~11 ms per physics step), PhysX (~9 ms), then the articulations' and caps' per-step parts. Of a first reset: the scene build, then the start snapshot.

## lab rules batched, verb snapshot kept
Measured the same way as round 3 (lab scene, pinned 2 cores, CPU PhysX; two of my hosts at once while other people's jobs ran), round 3 -> now:

| | G1-D round 3 | G1-D now | H2 Plus round 3 | H2 Plus now |
|---|---|---|---|---|
| ms per physics step, standing (hold) | 31.9 | 30.8 | 24.7 | 25.6 |
| ms per physics step, driving (1 m base move) | 31.9 | 31.6 | 25.1 | 25.8 |
| wall seconds per simulated second | 3.8 | 3.7 | 4.9 | 5.1 |
| 1 m base move along a bench, wall s | 49.6 | 49.1 | 26.7 | 27.4 |
| first key press of an instrument, wall s | 28.3 | 28.6 | 36.7 | 36.8 |

The step-level gain is small: G1-D about 1 ms of 32; H2 Plus no gain (this run 0.6-0.9 ms per step slower than round 3, other
people's jobs were running on the machine). Where a physics step goes now
(ms; standing / driving): G1-D PhysX 9.2 / 9.2, scene write + sensor marks + state read 8.3 / 8.0, lab rules and the rest of the env
step 10.5 / 11.4, body controller 1.4 / 1.5, contact reading 1.4 / 1.5; H2 Plus 7.7 / 7.7, 4.7 / 4.5, 7.8 / 7.9, 4.1 / 4.5, 1.3 / 1.3.
Driving adds no bookkeeping of its own: the split is the standing one (cProfile of both, `checks/perf4_tools/probe_cp.py`).
Inside the lab rules (G1-D, ms per env step = 10 physics steps, `checks/perf4_tools/probe_slot.py`): slot rule 47 -> 34 (its moved test
16 -> 4, slot poses 5 -> 2; left, about 28 ms: the per-item hold loop and the full rule body for the item steps that are not idle -
10 % of them: attached items, items over a slot, items whose bits change - plus the attached-item writes, all per item in the build's
attachments.py);
cap rule 45 -> 44 (left: host2's cap hand bookkeeping, `session.CapHand.update`, 27 ms = about 0.3 ms of small NumPy work per cap,
and the rule's idle test of small torch calls, 17 ms).  Both are the lab's / the bridge's own per-item arithmetic: making them cheaper
needs a batched rewrite of those functions (a new overlay part for attachments.py; a vectorised CapHand), not a skip.
PhysX (9.2 / 7.7 ms) includes the build's ccdfollow callback (ours, 0.4 ms per step: one view read of 292 free bodies).
What PhysX works on (G1-D lab scene, `checks/perf4_tools/probe_sleep.py`, after reset, after a 120-step hold, after 240 more steps and
after the 1 m move - the same all four times): of 439 rigid objects 425 are at exact rest (all six velocity numbers 0, i.e. asleep) and 14 move; of 38
articulations only the robot moves. 8 of the 14 are the slot rule's attached ring items (evaporating / round-bottom flasks in their
cork rings): the rule writes their pose and zero velocity every env step, which wakes them - that is ours keeping bodies awake (a
change of the rule's physics, not approved here). The other 6 (4 needle packs - two sizes at two stations -, a filter-paper box, a protein ladder) move
on their own. So the PhysX share is the robot articulation plus about 14 awake bodies plus collision filtering of the whole room;
a finer split needs the PhysX profiler (not done).

### fixed cost per robot verb (room lab task, setting `HOST2_SNAP_REUSE`)
lab1 `l6_lab1_gc_monitored_ester`, G1-D, the first 12 gold commands (7 robot verbs: 3 base moves, 4 answered with done() only), same
host twice, `HOST2_SNAP_REUSE=0` then `1` (`checks/perf4_tools/lt4.sh`):

| | off | on |
|---|---|---|
| opening a verb session (host, `session_s`; verbs 2-7) | 5.0-10.2 s | 0.13-0.20 s |
| done() settle + read-out (host, `_final`) | 6.9-7.9 s | 6.8-7.1 s |
| a done()-only verb as the driver sees it | 14.1 / 15.4 / 15.2 / 19.6 s | 9.2 / 9.2 / 9.5 / 9.3 s |
| the 6 verbs after the first, sum (driver) | 331.8 s | 293.7 s |

The start snapshot of verb k+1 is the end read-out of verb k whenever the whole-scene fingerprint is the same bits (text commands
and instrument runs between the verbs change it -> taken fresh). The read-out after the 0.5 s settle is always fresh: the settle moves
bits. Not done: a per-container (incremental) snapshot - where() reads a container's pose against every station, slot and neighbour
(the build's code), so a per-container key cannot be shown complete; only the whole-scene key is provable.
Proof (`HOST2_SNAP_SHADOW=1`, same 12 commands): every kept entry compared with the lab's fresh one - see SUMMARY.json `perf4`.
Lab-task open (253 s = carrier pre-pass about 54 s + room scene build about 199 s, this run 54 s + 199 s): nothing changed. What
could be cached, none of it measured inside: the pre-pass result per (build, carrier task); the built room stage per (build, lab) -
asset load, layout packing, the build's spawn/seat passes and the settle all repeat identically each open; or keep one host open and
reset in place between episodes.

## the verb read-out, the cap hand's turn
What a done()-only verb costs in the room (lab1, G1-D, the same 12 gold commands as an earlier check, `checks/perf4_tools/lt4.sh`), an earlier check -> an earlier check:

| | an earlier check | an earlier check |
|---|---|---|
| a done()-only verb as the driver sees it | 9.2 / 9.2 / 9.5 / 9.3 s | 6.8 / 6.6 / 6.6 / 6.7 s |
| done() settle + read-out (host `_final`) | 6.8-7.1 s | 4.2-4.3 s |
| one fresh 159-container snapshot (after the first; HOST2_SNAP_LOG) | 5.0-5.1 s (an earlier check session open, reuse off) | 3.4 s |
| the first snapshot of an episode (session open of verb 1) | 78.7 s | 76.1 s |

Where the snapshot's time went: building each container's candidate list (`executor._candidate_targets`: every pad, clamp and
instrument slot through `scene.target`, the start target, a walk over all 159 other containers for 'on <carrier>' targets - held?,
pose, distance -, the cap pads, holder seats, world places) and walking about 1000 targets per container.  Now (setting
`HOST2_WHERE_FILTER`): the layout + instrument part of the list is kept per container id while the lab's target cache is the same
dict of the same size; every container's pose is read once per physics state for the carrier walk; where() walks only the targets on
the container's level within max(0.30 m, tolerance).  The sync part's wrapper around the list (phys1214_sync: seat order and live
seats) runs as before on the full list - it is most of the 3.4 s left (with it skipped by mistake in a first try the snapshot took
0.8 s; that try's proof counted every list different and it was not kept).
The first snapshot of an episode is the lab resolving every target for every container id for the first time (its cache is cold;
about 160 ids x 1000 places): not changed - a cache of resolved targets kept across episodes of the same build and lab would remove it.
Proof (`HOST2_WHERE_SHADOW=1`, the same 12 commands): where() 5600 answers and 18224 candidate lists compared, 0 different.
Room step (G1-D base moves, host wall minus the read-out, over simulated s, 120 Hz): 34.4-35.2 ms per physics step before, 34.2-34.6 after - the
room's per-step split (sampled stacks, `checks/perf4_tools/stacks.py`, a base verb): scene write chain 30 % (the robot's own write,
the clamps / cap hold / grip force writes per physics step), cap rule 22 %, PhysX 18 %, slot rule 12 %, stack hold 5 %, verb checks
hook 4 %, joint coupling 2 %.  Nothing room-only showed up: the same rules as the lab scene, more of them.
Cap hand (`HOST2_CAP_TURN_MEMO`): proof 0 different over 554683 turns (G1-D).  Lab scene, an earlier check -> an earlier check (ms per physics step,
standing / driving): G1-D 30.8 / 31.6 -> 30.1 / 31.6, H2 Plus 25.6 / 25.8 -> 25.4 / 25.0 - within run-to-run spread; the step-level
per-item loops (slot rule body, cap rule idle test + cap hand frame) are not rewritten (no build _s2).
Verified: G1-D on run = round 3 on all three sequences (end hashes and steps); H2 Plus on run = a perf5-off run of the same code on
all three (the body side changed H2 Plus files at 03:38 / 03:59, so its hashes moved from round 3 for reasons not of an earlier check); proof runs
of both bodies 0 different on every counter (candidate counters there came from the first try, see above; the room proof covers them).

## fixed costs of the lab-task path
Three settings, all DEFAULT 0 (a training run started on the earlier defaults); code `rua/host2/fastpaths_perf6.py`, tests
`rua/tests/test_snap_delta_1221s2.py`, `test_slot_batch_1221s2.py`, `test_room_keep_1221s2.py`; runs, tools and raw numbers in
`rua/host2/checks/perf6/` (`lt6.sh` = the 12-command lab-task run of `walkplace/lt.sh`, two episodes back to back on one host;
`summary6.py` -> `perf6_result.json`).  Lab-1 room, G1-D, `l6_lab1_gc_monitored_ester`, first 12 gold commands (7 verbs: 3 base
moves, door / pick / place / uncap answered done()), spool responder, no model; hosts on card 6, pinned, several side by side, other
people's jobs on the machine.

1. Verb read-out (`HOST2_SNAP_DELTA`).  Where the fixed cost went (host timers per verb): `_final` = the 0.5 s settle (60 physics
   steps, unchanged) + the read-out, whose fresh 159-container snapshot (where() of every container) was most of it; at a verb start
   after a text command the whole-scene memo missed too (session open 2.4-3.2 s).  The scene-wide fingerprint changed at every
   read-out because the instruments' drives move their joints by float noise each step and a few bodies are awake; a container's
   where() reads neither (instrument / holder places come from the lab's target cache).  Now an entry is kept per container (see the
   table row).  Per read-out about 5 of 159 entries are worked out again (the moved ones and their neighbours within 0.12 m).

   | (host timers, same commands) | off (3 runs x 2 episodes) | on (`s2_on`, 2 episodes) |
   |---|---|---|
   | done() settle + read-out (`_final`), done()-only verbs | 3.56-3.92 s | 1.41-1.66 s |
   | done() settle + read-out, base verbs 2-3 | 3.46-3.86 s | 1.79-3.59 s |
   | a done()-only verb, host wall from verb open to its end | 5.80-6.16 s | 3.66-3.89 s |
   | verb session open after a text command (verbs 5, 7) | 2.38-3.23 s | 0.23-0.29 s |
   | driver wall of the 12 commands, episode 1 / 2 | 648.9-657.3 / 607.1-634.6 s | 635.2 / 606.2 s |

   Not changed: the first snapshot of an episode (verb 1's session open, 71-76 s: the lab resolving every target of every container
   for the first time in a new scene) and the 0.5 s settle itself.
   Proof (`s2_proof`: `HOST2_SNAP_SHADOW=1`, the lab's snapshot every time): 3964 kept entries compared with the lab's, 0 different
   (an earlier check memo in the same run: 1584 compared, 0; again 3964 / 0 in `s2_allproof` with the other two settings in proof mode); every verb's verdict and read-out (timing fields left out) the same as the off runs
   in both episodes (7 of 7 each).

2. Slot rule hand reads (`HOST2_SLOT_BATCH`).  The slot rule by direct timers (room, base move of 1417 physics steps, per env step):
   about 32 ms = the rules' hold bridge 10.3 (of it the stand-in hand's frame read 3.3, its gripper joint read 1.25, the GraspAttach
   column stack 1.06), attached ring-flask writes 5.4 (physics: kept), rest-skip begin 4.2 + plan 2.9, slot poses 2.2, the rest 6.
   Done: the two stand-in hand reads once per physics state instead of once per rule (25 per env step).  Same base move, two hosts
   at once: slot rule 3.10 -> 2.68 ms per physics step, move 31.09 -> 30.45 s wall; item / joint / slot-table hashes after each of
   4 moves identical off / on / proof.  Proof (`HOST2_SLOT_BATCH=shadow`): 3864 kept answers compared, 0 different; in the lab-task
   proof run (`s2_allproof`, 2 episodes) 65502 compared, 0 different.
   Not done: the GraspAttach column stack, the rest-skip begin / plan per rule, `ses.hits` and the verb checks hook.

3. Lab-task open (`HOST2_ROOM_KEEP`).  An open = the host's reset at the carrier task (the whole Isaac scene is cleared and built
   again: `SimulationContext cleared` in the log) + body swap.  Measured: open #1 250-260 s, open #2 on the same host 203-211 s
   without the setting (the pre-pass alone: 36-47 s), 170.5 s with it (`s2_all`, the pre-pass state put back; all three settings on).
   Proof (`HOST2_ROOM_KEEP=shadow`, open #2, `s2_allproof`): the real pre-pass ran and the plug-ins' state after it (4 state dicts)
   equals the kept one (1 comparison, 0 different); the episode after the kept pre-pass (`s2_all` episode 2) gave the same verdicts and
   read-outs as the off runs (7 of 7).  The memo is put on when the build imports `embodied_gold` (an import watcher), so the first
   open of a host is the one kept.
   All three on (`s2_all`): driver wall of the 12 commands 644.6 s (episode 1) / 560.9 s (episode 2) against 648.9-657.3 / 607.1-634.6 s off (`s2_off2` ran beside it: 657.3 / 607.1 s, open #2 202.6 s).
   Not done: keeping the built room between episodes (reset in place).  The whole scene, PhysX included, is rebuilt by the build's
   reset; reusing it would start the next episode from a scene that is not bit-identical to a fresh build (PhysX contact / sleep /
   solver state), which the proof rule does not allow without more work.

## Room scene (`HOST2_SCENE=room:lab1`; default `lab` unchanged)
Code: `rua/host2/room/` (setting, room tables, aisle planner, placement, walk, lab-task scene port). The L6 lab-1 room is loaded WHOLE
(1182 bodies, 44922 collision shapes) into the env at its own frame; the build's task scene is placed into it (instruments / furniture
onto their room units, inventory records onto their room bodies, the rest parked or riding a unit anchor), the room's own copies of
what the build hosts are switched off, the room's free bodies are put to sleep at the first physics step (PhysX put_to_sleep, as the
lab's own tools do), and the lab's `l6_runtime` (rockers, follow) is connected. A base action walks through the aisles (A* on a
2.5 cm grid of the room's items and colliders, clearance = the body's measured radius), one body base move per way-point.
G1-D, card 4, pinned 2 cores, task `l4_hood_dilution_1/1/base`, start `pads_storage`:

| | lab (default) | room:lab1 |
|---|---|---|
| first reset of a host, wall s (curl) | 222.5 | 275.8 (reset part 194.2) |
| ms per physics step, standing (hold 24) | 31.1 / 33.8 | 35.9 / 38.0 |
| ms per physics step, walking | - | 34.8 (5295 steps / 184.5 s) |
| storage -> fume hood walk (task step 1) | - | 16.8 m, 7 legs, 184.5 s wall, 44 s sim |

Longest walk the GC-ester task needs (offline, same planner): `pads_bench` -> `esco_efa5uduvw` 19.2 m; the task's 117 base moves
add up to 736 m on the aisles (`checks/room/gc_ester_walks_offline.json`). `BASE_TIMEOUT_S` (60 s) applies per base primitive = per
leg; the longest leg measured was 13.5 sim s; the threshold is unchanged.

## Room round 2: continuous walking, oriented footprint, whole GC-ester timing run
| walk (lab task, G1-D) | before wall s | now wall s | now sim s |
|---|---|---|---|
| pads_bench -> esco (19.3 m) | 258.5 | 141.5 | 30.9 |
| esco -> pads_storage (16.6 m) | 232.2 | 140.5 | 31.3 |
| pads_storage -> pads_fume_hood (16.6 m) | contact stop (237.4) | 121.5 | 26.8 (0.62 m/s; was 0.38) |
| all 117 base moves | - | 10043 (2.8 h) | 2156 |
Whole task (364 verbs, no model, non-base verbs = done()): episode 15061 s wall (4.2 h); verbs 12399 s wall / 2279 s sim.
Floor of a rollout only: no manipulation time. Files: checks/room/room2/timing_run/.

## Room round 3: what changed for walks and holds (no new speed setting)
- `ws_gc`: the body-level station table moves the line's u 0 +0.30 m along the same line (`room/nav.py free_u0`: the nearest position
  where the oriented footprint is free at the default standoff; a stool stands in the room's standing spot). The walk then ends at the
  standing position itself (approach standoff = default), so the body's own final move along the line meets nothing.
- Carrier hold: the carrier's held gold call sits in one shell command of the embodied host, limited by its `--cmd_timeout_s`
  (7200 s): the round-2 timing run lost the carrier at 7444.5 s wall. The room port now raises that limit to the host's own
  `--task_timeout` (28800 s) for the lab-task episode and restores it at close (`room/port.py _carrier_hold_on/_off`).
- Walk ends: a walk whose approach is shifted ends at the nearest point where the body can turn in place (turn-clear) and
  the followed path's last 0.5 m runs straight along the station's normal (`room/route.py FINAL_LEG_M`), so the body arrives facing
  the station; the first move out of a station is the body's own straight back-out to the free standoff (`route.back_out`); the
  walking footprint is the Spec box joined with the box measured on the body now, a held item included (`route.measure_radius`).
- Task pads: the task's pads (inventory `pads`) are put where they are free and in the body's reach box from the pads
  station; when that needs it the pads station's u 0 moves along its line (`nav.STATION_U0`: pads_analysis +1.55 m, pads_bench -0.30 m).
- Contact sensing follows the body: at a verb whose start station differs from the watched one, the body's session is made
  again for the objects near that station + what a hand holds (`room/port.py _rewatch`, about 2 s, only on a station change).
- Results: `checks/room/room3/` and SUMMARY.json section `room3`.


## Asset activity

Host-only change, 2026-12-21. The whole room stays loaded. The same paths run on walks, holds and manipulation.
PhysX, contact stops, attached-object writes, instrument processes, settling time, snapshots and the action budget keep their cadence.

- `rua/host2/activity.py` indexes the last cap grasp points from `CapHand` in horizontal cells twice the hand radius wide.
  Each physics step with idle reads queries the cells around both hands. A distant idle cap skips its individual distance
  calculation. The original 3D test decides for candidates, and a closed hand or a missing position still forces a read.
  Full rule reads refresh moved cells at the existing environment-step cadence. A cap can share the hand rotation calculation
  only for identical inputs and histories in one step, using the default hand turn implementation. The rule still records
  yaw and grip. The index belongs to one verb and is released on unbridge.
- `SlotAttach` uses the open gripper's hold bits in a batch and then adds the robot's actual grip. For changed
  loose objects, a conservative box around the instrument's slots excludes impossible captures. Slot movement, changes in
  capture radii and object motion invalidate the corresponding decisions. The existing rest counter uses the current
  linear and angular speeds. Held, attached, blocked and refused items take the existing rule. The shortcut checks the
  identities of the two build files it relies on and falls back on other builds or unsupported inputs.
- Some work still scales with scene size, including scanning flags, reading poses, keeping cap histories and evaluating
  the active constraints. There is no global freeze or change to the default lab build.

Set `HOST2_ASSET_SLEEP=0` on a fresh host to disable only this change, or `HOST2_FAST=0` to turn off all host speed settings.
`HOST2_ASSET_SLEEP=shadow` compares against the immediately preceding fast paths. `HOST2_FAST_SHADOW=1` also enables the
build's full reference checks, which force hand reads and therefore bypass some idle paths. Check the per-session bridge
fields `slot_activity` and `cap_activity`, and the cumulative `fastpaths.report()["asset_sleep"]` counters.
Check the build's `rest_skip` counters separately when using full reference checks.

### CPU measurements with synthetic poses

Measured with build `pt1214_c16d_balfront_s1`. Each row is an independent timing per pass. Off/on order alternates
and both paths use the same poses. The full cap row includes the hand refresh. The rows cannot be summed.

| Work | Previous ms | Enabled ms | Time saved |
|---|---:|---:|---:|
| 94 idle cap hand checks | 0.386 | 0.119 | 69.1% |
| 94 complete cap rules, parallel axes | 35.93 | 27.56 | 23.3% |
| 94 complete cap rules, different axes | 37.06 | 33.53 | 9.5% |
| Slot rule, 160 stationary distant objects | 1.30 | 0.58 | 55.0% |
| Slot rule, 160 distant objects with 12 moving | 5.18 | 1.04 | 79.9% |

Raw results are in [activity_1221.json](checks/activity_1221.json). The benchmark runs the build's actual slot and cap
rules on CPU fixtures. It excludes the simulator, an end-to-end walk and any model. A room walk still needs live timing.
Reproduce from the repository root in the lab Python environment described in the guide.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m rua.host2.diag.bench_activity
python -B -m pytest -p no:cacheprovider -q rua/tests/test_activity_1221.py
```

## Owed cap hand reads

Host-only change, 2026-12-21 (`HOST2_CAP_DEFER`, `rua/host2/capdefer.py`). The whole room stays loaded; no build file, rule,
threshold or physics setting changes. Default `1` since the room proof run of 12-21 (below).

- Before: at every env step the cap rule is asked for every cap. For an idle cap the build's rest skip already leaves the rule's
  body out, but to say "idle" it reads the cap's stand-in arm (a full hand read with its turn sum and frame), works the hand
  frame's angle out and re-asks a dozen small tensor questions, cap by cap: 94 caps = 33 ms per env step, nearly all of it
  Python call overhead on 3-number vectors (about 350 small calls per cap).
- Now: while a cap is idle, on its container, far from both hands (`HOST2_HAND_READ_NEAR_M`), named by no hand's grip, and neither
  it nor its container has moved a bit since its last hand read, its step is answered from the same idle conditions asked on the
  same objects at the cap's own turn (NumPy views of the same tensors, pose rows compared as bytes). The hand read is put on a
  list; the hands as they were at that physics step are kept once for all caps.
- The moment anything would read that cap's hand (a hand comes within the near distance, the cap or its container moves, a grip
  names it, an API request, any idle condition fails) the owed reads are made first, in order, by the same `CapHand._read` on the
  kept hands and the unchanged cap pose, and the fields the lab's skip stores (`_was_closed`, `_last_yaw`, the zero grip) are set
  as after the last one. Then the step before runs. A read nothing ever needs (the verb ends) is not made.
- Anything unexpected (another lab build - the two build files are identified by hash -, a hand interface with its own
  `turn_angle`, tensors not on the CPU, `HOST2_CAP_TURN_MEMO=0`, `HOST2_HAND_READ_NEAR_M=0`, full proof mode
  `HOST2_FAST_SHADOW=1`): the code before, for that cap or for all.

Proof mode `HOST2_CAP_DEFER=shadow`: the code before runs at every step and is kept; the deferral runs on a copy of each cap's
hand reader and is compared with it (the idle answer at every step; the copy's replayed state and the stored values bit for bit
every 1 to 8 steps and when the cap wakes). Counters: `fastpaths.report()["cap_defer"]` (`started`, `deferred`, `woken`,
`replayed`, `dropped`, `compared`, `mismatches`) and the session bridge field `cap_defer`.

### CPU measurements (fixture of `bench_activity`: the build's cap rule and rest skip, the host's hand bridge, a hand far from every cap)

| Cap rule, one env step | Before ms | With `HOST2_ASSET_SLEEP` | With both |
|---|---:|---:|---:|
| 94 caps, parallel axes | 33.2 | 24.4 | 2.26 |
| 94 caps, different axes | 33.0 | 30.3 | 2.24 |
| 376 caps, different axes | 133.1 | not run | 9.12 |

Raw results: [capdefer_1221.json](checks/capdefer_1221.json). End states are compared bit for bit after the owed reads are made.
Tests: `rua/tests/test_capdefer_1221.py` (scripted scene with a grip and unscrew, pins, a knocked container, API open / close, a
reset, a hand sweeping past every cap: equal at every step and after the owed reads; proof mode 0 mismatches; a bent kept hand is
seen; the host's order - an idle read at the step number of the rule pass before it - does not wake a cap).

### Room run (`rua/host2/checks/capdefer/lt.sh`, raw `checks/capdefer/room_run2.json`)

Lab-1 room, G1-D, the first 12 gold commands of `l6_lab1_gc_monitored_ester` with the no-model responder (3 walks = 99.08 simulated
seconds, 4 other verbs answered `done()`), four hosts side by side on cards 4-7, pinned:

| Host | Walking, host wall s | wall s per simulated s | ms per physics step |
|---|---:|---:|---:|
| both off | 407.1 | 4.11 | 34.2 |
| `HOST2_ASSET_SLEEP=1` only | 385.2 | 3.89 | 32.4 |
| both on | 325.7 | 3.29 | 27.4 |
| both `shadow` (proof mode, slower by design) | 476.9 | 4.81 | 40.1 |

Proof mode: `cap_defer` 26,608 compares, 0 mismatches (116,483 owed reads replayed on the copies); `asset_sleep` 2,278,070
compares, 0 mismatches. Every verb's verdict code and simulated time is the same in the four runs; the build's own idle counter is
the same (122,990 cap steps, 119,462 idle). With both on, 118,188 of the 119,462 idle cap steps made no hand read; none was needed
later (no hand came near a cap in this run - walks and `done()` only - so the wake path ran in the offline tests and, as the
replay on the copies, in proof mode, not as a live wake). The first room run of the day (`checks/capdefer/run1`) showed the
deferral woken at once by the hold code's idle read at the same step number; fixed in `CapHand.idle_update`, test added.

## Scene write

Host-only, 2026-12-21 (`HOST2_CAP_WRITE`, `HOST2_ACT_FAST`). The whole room stays loaded; no build file, rule, threshold, rate or
physics setting changes; only work whose result is known is left out or done with less overhead.

What the scene write is in the lab-1 room (profile of the write alone during a walk, 98 jointed caps, 38 articulations; the
sampled stacks used before attribute the first lazy state read of a step to whoever asks first and overstated the cap walks):

| Part of the write | Share of the write | What was done |
|---|---:|---|
| instruments' drive step (38 articulations on whole steps, the body on every step), ~100 us each | ~45 % | `HOST2_ACT_FAST`: ~half |
| PhysX target / force writes of those articulations (3 calls each) | ~15 % | not touched (a target write is part of the physics: it keeps an articulation awake) |
| lab's cap bookkeeping, three walks over the caps | ~15 % | `HOST2_CAP_WRITE`: left out for unchanged caps |
| cap-hold idle test and per-cap idle step (host fast path of 12-19 / 12-20) | ~25 % | not touched this round |

`HOST2_CAP_WRITE`: before the lab's write wrapper runs, each cap is asked on the lab's own objects (its `on` / `held` flags, its
container's hold, the clamp pins, the wrapper's stored joint / hold state) whether the three walks would do anything for it; the
caps for which they would not are left out of the wrapper's list for that one call. The cap rest part still gets every cap.

`HOST2_ACT_FAST`: the same float32 element operations in the same order per element as before; the difference is where the
arrays come from (kept and checked, not looked up) and that gathers / scatters by index array became whole-array copies and
slices. Stand-in instruments, per call: six groups 67.9 -> 37.2 us, two scattered groups 39.7 -> 24.8 us, one group 27.5 -> 12.0 us.

### Room run (`rua/host2/checks/capwrite/lt.sh`, raw `checks/capwrite/room_runs.json`)

G1-D, lab task `l6_lab1_gc_monitored_ester`, first 12 gold commands = 7 verbs (3 walks, 99.08 simulated s; door / pick / place /
uncap answered `done()`), four hosts side by side on cards 4-7, all other settings at their defaults.

| Settings | Walking, host wall s | Wall s per simulated s | ms per physics step |
|---|---:|---:|---:|
| both off | 318.0 | 3.21 | 26.74 |
| `HOST2_ACT_FAST=1` only | 308.6 | 3.12 | 25.95 |
| both on (default) | 294.8 | 2.98 | 24.79 |
| both `shadow` (proof) | 423.6 | 4.28 | 35.63 |

Proof mode: cap write 1,229,900 cap decisions compared, 0 mismatches (no stored state changed and no simulator setter called for
a cap that would have been left out); drive step 312,495 calls compared with the code before, 0 mismatches. Verdict codes,
simulated seconds, the end read-out and the build's cap counters (122,990 / 119,462) are the same in all four runs. An earlier
run of the cap part alone: 330.2 -> 315.8 s (-4.4 %).

Not exercised in the room: a write with a cap that is off / held / in a gripped or pinned container (offline test only: the
lab's code runs for that cap, same calls and state as without the setting).

## Whole step by direct timers (all settings at their defaults)

Lab-1 room, G1-D, one base move (1,409 physics steps), the perf host's nested timers plus `checks/perf4_tools/probe_step.py` (lab rules
by class, PhysX view reads / writes, sensor updates); no sampled stacks. Raw: `checks/stepsplit/split_1221.json`. One run, other
people's jobs on the machine; the total (23.9 ms) agrees with the room runs above (24.8 ms).

| Part of a physics step | ms | Share |
|---|---:|---:|
| PhysX (`sim.step`, with the build's ccdfollow callback) | 9.7 | 40 % |
| scene write (of it 0.7 PhysX target writes) | 4.6 | 19 % |
| slot rule (25 `SlotAttach`, once per env step) | 2.9 | 12 % |
| scene update / state read marks | 1.2 | 5 % |
| verb's contact hits (`ses.hits`, once per env step) | 1.2 | 5 % |
| cap rule (94 `ScrewCap`) | 1.1 | 4.5 % |
| verb checks hook | 0.8 | 3.5 % |
| body controller, its write and reads, frame sensor | 1.5 | 6 % |
| divergence test, joint sync, the rest | 0.9 | 4 % |

The sampled split of 12-21 morning gave PhysX 18 %; it is 40 %. Everything outside PhysX is now 14 ms.

## Lab-1 idle work

On 12-21, a pinned G1-D host ran a 120-step hold, a tuck and two moves along the bench.
The first move reached its target after 1,470 physics steps. The second stopped on contact after 1,409.
The table covers the moves alone, one run per setting on shared hardware, with CPU PhysX at 120 Hz.
See [the measured times and state comparisons](checks/idle_1221.json).

| Configuration | Wall s | ms per physics step | sim.step ms | Scene write ms | Slot rule ms | Cap rule ms | Contact summary ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before these changes | 67.758 | 23.54 | 9.68 | 4.40 | 2.94 | 1.04 | 1.16 |
| New code, both switches off | 64.138 | 22.28 | 9.61 | 3.99 | 2.86 | 0.85 | 0.76 |
| Default | 61.056 | 21.21 | 8.96 | 4.03 | 2.92 | 0.23 | 0.49 |
| Experimental drive sleep | 49.929 | 17.34 | 5.25 | 4.32 | 2.58 | 0.23 | 0.47 |

The new code always reads single-element cap flags directly and decodes collider paths only for relevant contacts.
With `HOST2_IDLE_BATCH=1`, the session also caches path strings while reading fresh impulses and positions each time.
The cap and slot rules reuse the rigid body rows from `HOST2_RULE_BATCH`. A physics step or rigid write invalidates the shared read.
The room follow optimization applies only to the two audited runtime files. It checks all transforms each tick and advances the
still counters only when the previous full pass changed nothing else, all flags are clear and the inputs match.
The follow callback inside `sim.step` fell from 0.67 to 0.07 ms. The default still spent 8.62 ms in `fetch_results`,
which includes waiting for asynchronous physics and callbacks. These timers do not separate collision detection and the solver.

After each action, the default matched the pre-change hashes of poses, joints, slot assignments and cap states.
Against the new code with both switches off, the recorded rigid poses, joint positions, slot rest counts and top six
contact summaries matched exactly. The shadow run compared 28,106 cap checks, 6,300 slot reads and 3,060 follow decisions
with zero mismatches. That run also enabled strict drive sleep, so these counts check individual rules only.
This simulator comparison did not exercise grasping, opening a cap or pouring.

Keep `HOST2_DRIVE_SLEEP=0` for reproducibility. The experiment requires CPU, implicit fixed-base drives, no external wrench
and a lab write interval above one. It checks the current PhysX targets, zero velocity commands and zero effort.
`strict` also requires exact measured position and zero measured velocity. Even this changed some final poses.
With `1`, 36 of 38 articulations were asleep at one check. Changing a cabinet target woke it immediately,
but 15 rigid poses, six joint groups, contact summaries and rest counts differed in the motion comparison.

To repeat the test, use two fresh guarded diagnostic hosts with `RH_ENV=$PWD/rua/host2/diag/env_perf.sh`,
`PERF_SAMPLER=0` and `HOST2_SCENE=room:lab1`. Open `l4_acid_assay_ph_1/1/base` on each.
Run the first command from the repository root once per host with different output filenames, then compare both files.
Keep each adjacent `.states.json` file for comparison.

```bash
"$PY" -B -m rua.host2.diag.bench_step "$PORT" "$EP" "$OUTPUT"
"$PY" -B -m rua.host2.diag.bench_step --compare off.json default.json
```

## Training setting: walks placed, not driven (`HOST2_WALK_PLACE`)
in training a walk / carry is not simulated; the body is put at the station. `HOST2_WALK_PLACE=1` (default `0`;
`rua/rl_lab/host_up.sh` sets it together with `HOST2_DRIVE_SLEEP=1`). Room scene only (`rua/host2/room/route.py` `_placed`): the route
planner still has to find a path; the body is placed at the station's approach point facing it, what the hands hold (with its cap and
what sits in its slots) is moved by the same rigid motion (`room/carry.py`), then the body's own short driven move in to the bench runs
with its contact stop. Falls back to the driven walk when no path is found, a held thing is not a rigid object, or the body pack has no
placed mode. Both bodies have it (G1-D `_place`, H2 Plus `_place_base`).

Lab-1 room, `l6_lab1_gc_monitored_ester`, first 12 gold commands (3 walks, empty hands), no model (`checks/walkplace/walkplace_1221.json`):

| | G1-D driven | G1-D placed | H2 Plus driven | H2 Plus placed |
|---|---|---|---|---|
| 3 walks, simulated s | 99.1 | 11.2 | 107.8 | 11.3 |
| 3 walks, host wall s | 272.1 | 46.0 | 415.6 | 58.0 |
| walk verdicts | OK OK OK | OK OK OK | OK, 2 x NOT_AT_STATION | OK OK OK |
| end read-out | same as placed | | same as placed | |

What a placed walk gives up: contact stops on the way through the aisles and whatever the motion of a walk does to a carried thing.
Not checked in a simulator: a placed walk with something in the hand (offline test only, `rua/tests/test_walk_place_1221.py`).
