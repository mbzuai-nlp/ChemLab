# rua/rl_lab: the RL training ground - the interfaces its parts share

One **episode** is one whole lab task in the whole lab room. The task's commands are typed at the lab terminal; every command that needs hands
becomes robot **verbs**; the model does each verb in a session of several **turns** (a turn = one reply with one block of Python code; the newest
message holds the camera pictures); the verb's skill pack judges it. Never a single-bench scene, never an isolated short task.
Reinforcement learning only: every trained row is a call of the policy itself.

This file fixes what the parts exchange. How a part works is written in its module docstring, how to run it all in `README.md`, what works and
what does not in `rua/GUIDE.md` section 11.

## 1. The signal of a turn: `POST /rua/x/reward {ep}`
Read at the start of a verb and after every turn, also after `done()` (before `end_verb`). No physics step.

    {"ep", "n", "verb_class", "phi": 0..1, "stage", "terms": {name: number (m, deg, N, ...)}, "success", "code": "OK" | "DOOR_SHORT" | ...,
     "events": [{"kind", "item", ...}], "now": {plain values}}

- `phi` is the verb's progress. Each class computes it in `rua/skills/<class>/reward.py: phi(inner, ctx)`, beside its judge; the shared parts are in
  `rua/skills/_reward.py`. It measures the objects and where the nearest hand is to them. It names no robot, and no term pays for one way of
  doing a verb over another way that works.
- `phi` is 1 exactly when the judge (`judge.py`) says success, and at most 0.95 before that. Only the judge decides success.
- `events`: `dropped`, `knocked_over`, `spilled`, `pushed_away`, `wrong_key`, `wrong_port`.
- `now` is what the model is told: the session writes it as one line `[target] ...` at the end of each turn's feedback (where the thing the verb
  works on is, what is asked). `rua/skills/_now.py` measures it. Phi, stage and verdict are never shown to the model.
- The session keeps the readings in the verb's record: `"reward": [{"turn": 0, "phi", "stage", "terms", "success", "code", "events", "now"}, {"turn": 1, ...}]`
  (turn 0 = the start). A turn whose reading failed has `lost`.
- Start cases. `phi` 1 at the start: the verb is already done, no turn is asked, it ends as `given`. Stage `not_available` (the thing has no
  body in the scene): no turn is asked, the helper does it. Neither gives a training row.

What each class pays for. A number is the value of phi when that stage is complete; "0-0.16" grows continuously.

| class | stages | what lowers it |
|---|---|---|
| pick | hand comes to the item 0-0.16 (half of it over the last 12 cm); item between thumb and a finger 0.22; touched from two sides 0.30; gripped 0.50; lifted 0.50-0.95 over 3 cm | done = gripped, carried by more than half of its weight for the greater part of the last 0.5 s and 5 mm clear of what it stood on, live and at done() alike (HOST2_HELD_STEADY=1); nothing but the robot touches it (less than 0.05 N from anything else) for the greater part of that time (HOST2_HELD_ALONE=1); and nothing has run out (HOST2_PICK_SPILL=1): an open vessel tilted at any time of the step so far that what it holds runs out (the judge's SPILLS): in the hand 0.30-0.50 by the share that stays in, no success; knocked over while no hand has it: half of what it was, 0.15 at most, and coming back to it counts again; on the floor: 0 |
| place | item to its spot 0-0.60 while held (half over the last 12 cm); within the place's tolerance 0.70-0.78; stands there, still gripped 0.80; let go there 0.90 | out of an open vessel something ran out in this step (SPILLS; HOST2_PICK_SPILL=1): 0.60 at most, x 0.5-1 by the share that stays in, no success; held 45 deg or more askew: x 0.4; let go elsewhere: less than in the hand; lying: about a fifth; floor: 0 |
| uncap | hand to the cap 0-0.12; cap between two digits 0.15, closed round it -0.20; gripped 0.30, counted by the thread rule 0.35; turned 0.35-0.75; off 0.80; brought down 0.80-0.90 | container knocked over or cap on the floor: x 0.4; with HOST2_HELD_STEADY_ALL=1 (off in this version; needs HOST2_HELD_STEADY=1) "in the hand" (cap and container; also recap, pour, swirl) is the pick's one reading: gripped (carried) for the greater part of the last 0.5 s |
| recap | hand to the loose cap 0-0.08; between two digits 0.10, closed round it -0.14; gripped 0.26; cap to the mouth 0.26-0.60; on the thread 0.65; turned 0.65-0.85; on 0.90 | as uncap |
| pour | lip over the opening 0-0.35; tilt + 0-0.20 (only within 6 cm); amount poured 0.55-0.95 | spilled: half; source out of the hand: a fifth, on the floor 0 |
| pipette, scrape | hand to the tool 0-0.16; between two digits 0.20; touched from two sides 0.24; in the hand 0.30; out of its stand 0.40; every planned stroke an equal share of 0.40-0.85 (loaded = half a stroke); tool back in the stand 0.85-0.95 | the load lost elsewhere: half |
| press | fingertip to the key 0-0.60 (half of it over the last 6 cm); touches the panel there 0.70; key down 0.70-0.95; several keys: the mean | another key pressed: half |
| door, part, knob | hand to a face that can be pushed 0-0.17; robot's body out of the leaf's way + 0-0.05; finger at that face + 0-0.08; force the right way + 0-0.10; the joint's own way 0.40-0.90, kept | - |
| valve, regulator | hand to the wheel 0-0.22; contact + 0.05; turning moment the right way + 0-0.13; the wheel's own turn 0.40-0.90, kept | - |
| swirl | container in the hand 0-0.30; width and number of turns 0.30-0.85; back where it belongs 0.85-0.95 | tilted past the limit once: half; strokes out and back add up to no turns, and width alone is worth nothing (RUA_SWIRL_STROKES=1 with RUA_SWIRL_COUNT=1) |
| connect | per port: hand to the tube 0-0.2; has it 0.3; nut to the port 0.3-0.85; seated 1; the mean over the ports | on a wrong port: half |
| disconnect | per tube: hand to it 0-0.2; has it 0.3; drawn out 0.3-0.6; back at its rest place 0.6-0.85; let go there 1 | - |
| base | not trained (section 2a) | |

A cap being screwed on counts by what the cap itself turns against its container while a hand grips it on its thread: the closing way adds, the opening way takes off, a hand that slips and a container that turns along count nothing (`HOST2_CAP_TRUE_TURN=2`). Turning to and fro earns nothing.

## 2. What a turn, a verb and an episode earn (`reward.py`, the only place with weights)
| what | value |
|---|---|
| a turn | the change of phi (weight 1 for every hand verb, 0 for walks): going to and fro earns nothing |
| the verb, at its end | 1 when judged done, else 0.5 x max(0, phi at the end - phi at the start) |
| the next hand verbs of the same command | half of what the next verb got, a quarter of the one after it, ...; only behind a verb the model did itself |
| the task's own final score, in the round in which an episode ends | x 0.2 x the share of the hand verbs the model did itself; goes to every verb of that round the model did |

Costs. Each counts for its own call only and is not passed back to earlier turns:

| cost | value |
|---|---|
| a turn that ran nothing (no code, refused code, an error before the first control) | 0.05; 0.10 when the reply was cut by the token cap |
| `done()` on a verb that is not done | 0.15 x (1 - phi) |
| a verb that ended, not done, without one hand control | 0.10 on each of its calls |
| harm: `dropped`, `knocked_over`, `spilled` | 0.15 each |
| `pushed_away`, `wrong_key`, `wrong_port` | 0.05 each; all harm of one verb at most 0.30 |

Harm to the verb's own thing that its phi already falls by is not charged a second time (`IN_PHI`). An honest failed try must return more than giving
up at once; `stats.json / shortcuts` has both numbers and the loop stops a policy that finds giving up better (`GUARD` in `loop.py`).

These values can be changed for a run (`loop.py`, `control.json`; the defaults are the tables above):

| name | default | what |
|---|---|---|
| `next_gamma` | 0.5 | the share of what the next hand verb of the command got; 0 = nothing |
| `lying_pick` | 1 | what a done pick pays whose thing ends up 45 deg or more tilted in the hand |
| `cap_up` | 1 | what a done uncap pays whose cap lies open side up at the end; the rest is taken from the answer that let it go. Not together with `next_thing`: that counts the same loss through the recap |
| `lost_pay` | none | the most a try adds up to (way and end; a done one: 2) that ends where its task cannot go on: spilled, thing or cap on the floor, open vessel lying, a done pick whose thing falls on the walk right after it. What is over it is taken from the answer that lost it. 0 = nothing. Closed things on the bench, fallen neighbours, dropped tools do not count |
| `way_pay` | 0 | so many times what the way an answer moves the hand (hand, turn and tilt, palm, height, order, shape) earned in this thing in the last 25 rounds, beyond what it earned in the whole kind, is added to the answer's credit (`waypay.py`). The row's meta says how much; `round_XXXX/ways.jsonl` keeps the ways and the credits without it; `stats.json` `way_pay` sums it up. Before a run that goes on from another: `python -m rua.rl_lab.waypay gather OLD NEW` |
| `next_thing` | 0 | share a done pick (uncap) gets of the place (recap) of the same thing that the model does next: done or not, less how often that step is done; to the answer that made it done. A place counts only when its own first text says that the hold does not fit there and another hold was read to fit there in this run; key presses in between do not matter. Not without `lost_pay` (0 will do) |
| `blocked_grip` | 0 | how much less a done pick pays when the next step sets the thing down and its own first text says that the hand, as it holds it, stands clear there at no turn and nowhere above (never below 0.5) |
| `wrong_done` | 1 | what is left of the half paid for progress when the verb ends by a wrong `done()` |
| `turn_clock` | `turns` | `actions`: a later turn is discounted by the robot calls made before it, not by their turns (`reward.units`), so that a longer block saves nothing |

**S**, the score: `S = sum(w R) / sum(w)` over the fixed list of the task's hand verbs (in a round: the hand verbs the simulators passed). R of a verb that was skipped,
refused, never reached, done by the helper, `given` or not available is 0, and the verb stays in the sum below: skipping never pays.

**Advantage** of a call. `CREDIT=gae` (the training's default, `advantage.py`): `d_t = r_t + 0.95 V(s_t+1) - V(s_t)`, `A_t = d_t + 0.95 LAM A_t+1`, minus the call's own cost.
V is a ridge regression per verb class on phi (now, best so far, at the start, last change) and the turns left, with a level per task and per verb on top. It is fitted on
this round's other tries and the last four rounds, never on the try itself. `CREDIT=gae2` = gae with a value that knows a verb already done. `CREDIT=gae3` = gae2 and what the words of the start's facts and of the last outcome say beyond it (`textvalue.py`; the words of a round lie in its `words.npz`). `CREDIT=returns`: the discounted return minus the mean of the other tries of the
same verb at the same turn. In both, A is divided by the scale of its class and cut at +-3.

No training row: a verb the simulator failed on (`infra`, `DIVERGED`), a verb with a lost reading, `given`, not available, done by the helper. If the judge
passed a verb with a lost reading, it still counts in S.

## 2a. Walking is not trained
Verbs of class `base` ("Move the robot to X") are done by the driver (`--walk auto`, the default in training and exam). They are placed, not driven
(`HOST2_WALK_PLACE=1`), judged as any verb, marked `"by": "auto"`, and have no weight, no row and no place in S. A failed one is put right by the helper and noted
as `"event": "walk_failed"`. `--walk model` with `HOST2_WALK_PLACE=0` is the driven walk.

- The robot arrives **ready**: each empty hand open in front of the chest above bench height, a carried item upright in front. An arm that would touch or move
  something stays lower, at last tucked (`arrival`, `arrival_hands` in the row; `HOST2_ARRIVE=tucked` = always tucked).
- For a door or a gas valve it stands where the leaf's way is free of the body and the grip is within reach (`rua/host2/labtask/stand_clear.py`, computed from the part's
  shape and hinge, the floor plan and the body's reach table; `HOST2_STAND_CLEAR=0` = always at the usual place).
- The `base` **control** inside a hand verb (a step to the side, back while a leaf swings) stays with the model.

## 3. Verb key
`key = "<command index>|<instruction>"`: the same verb of the same command in every episode. The task's verb list also numbers them (`n`; `k` in the list file).
Tries are compared by (task, key, how it began).

## 4. After a failed verb: `on_fail`
| mode | meaning | used for |
|---|---|---|
| `refuse` | the text world refuses the command, and so what depends on it | the strict exam |
| `stop` | the episode ends | debugging, the exam `--alone N --then stop` |
| `assist` | the verb stays failed, the helper puts the scene into the verb's finished state, the task goes on | training, the skill exam |

`POST /rua/labtask/assist {ep, spec | specs, holding, hand_over, mirror}`, only while no verb is open -> `{"done", "how" | "why_not", ...}`: a joint at its target, an item at its
place, a cap on or off, the robot at the station. A helped verb is always marked `"assisted": true` with `"because"`. A score made with help is never
reported as a task success.

**Hand-over** (`--hand-over on`, the default). After a failed pick the helper sets the item into one of the robot's hands by a recorded grip for that kind of
item (`rua/bodies/<body>/grips.json`). From the next physics step on only the fingers hold it. The pick stays failed; its place, pour, press ... are asked of the
model. No recorded grip, or the hand does not hold it, or `--hand-over off`: the item stays with the helper and the verbs that need it in the hand are helped
too. Numbers made with and without the hand-over are not compared.

## 5. Rounds without closing the episode: the gate
One driver per simulator runs for the whole training:
`python -m rua.host2.wholetask labtask --port P --task T --model rl:OUT --out OUT --gate GATE_DIR --on-fail assist [--start-command C | --start-verb N]`.
It works off a quota of verbs per round and goes on in the same scene. When the task ends it opens it again from the first command. The verbs before its start
place are done by the helper and belong to no round, so the simulators of a run are spread over the whole task.

| file | written by | content |
|---|---|---|
| `GATE_DIR/gate.json` | loop | `{"round": k, "quota_verbs": q, "state": "run" / "stop"}`; optional `quota_calls` (the round also ends after so many model calls), `ahead` (a driver that is done goes on with so many verbs of round k+1; they count as round k+1), `frozen` `{"policy", "share"}` (this share of the tries, by lot, is played by that older policy), `pool` (one number of calls for all drivers, nobody waits) |
| `GATE_DIR/rest.json` | `curriculum.py` | per round and task: the verbs that rest; the helper does them. Only with `--chains`: `chains` {round: {task: [[n, ..], ..]}} and `chain_fail` (`end` / `go`), below |
| `GATE_DIR/near.json` | `nearstart.py` | per round and class: the share of tries that begin near (off: no file) |
| `OUT/progress.json` | driver | `round`, `state` (`opening`, `running`, `waiting`, `no_host`, `stopped`, `done`, `failed`), `verbs_in_round`, `calls_in_round`, ... |
| `OUT/verbs.jsonl` | driver | one row per judged verb: `round`, `key`, `n`, `verb_class`, `instruction`, `item`, `target`, `verdict`, `reward` (section 1), `turns`, `turn_cap` (turns it was given), `old_turns` (`whole` / `cut`, section 6), `controls`, `timing`, `start`, `near` (what was asked when a near start did not come about), `cap_along` (where the helper laid the open cap of a recap, and why), `began` (the round it began in, when that one was closed before its verdict), `assisted`, `assist`, `because`, `by`, `arrival` and `arrival_hands` (how the robot stood after the walk), `in_hands`; times: `t0`, `wall_s`, `sim_s` (seconds in the lab), `model_waited_s`; at an episode's end a row `"kind": "episode"` |
| `OUT/samples_rNNNN.jsonl` | `policy.py` | the model calls of round N (section 6, still without `adv`) |

Only verbs asked of the model use up the quota. A verb the simulator failed on is not counted and is done again.

**Chains** (`loop.py --chains S [--chain-len 5] [--chain-fail end|go]` or `chains`, `chain_len`, `chain_fail` in `control.json`; off unless said; the rule: top of `rua/rl_lab/chains.py`). The share S of the
same number of model calls goes to hand verbs that belong together (take, open, pour, close, put back; found from the task's verb list by the things they share), asked one after the other, so that a verb
begins from what the model itself left. After a verb it did not do the rest of the chain is the helper's (`end`) or is asked all the same (`go`). A row of a chain in `verbs.jsonl` has
`"chain": {"head": n, "at": i, "of": L}`. `chains.py show RUN` reads what the verbs of any run began from.
`loop.py --chain-plan PLAN` (`chain_plan` in `control.json`, a dict; off unless said, then the three above hold; the rule: top of `rua/rl_lab/chainplan.py`) lets share and length grow with the run, by the
round or by how often each task's own steps are done: `{"share": [0.4, 0.8], "len": [5, 20], "by": "own", "at": [0.65, 0.85], "step": 0.1}`. The chains then run on from one thing to the next, and a task's
first steps are always asked. The number of model calls stays the same. `chainplan.py show RUN [PLAN]` says what the coming round would ask; `loop.log` has one line a round; `rest.json` has `"chain_plan"`.
A plan not understood is said in `loop.log` and the round is planned with the three above.
`loop.py --step-worth PLAN` (`step_worth` in `control.json`, a dict; off unless said; the rule: top of `rua/rl_lab/stepworth.py`) lets the number of asks of a step follow what one point more there gives a row
of own steps, half from the task's first step, half from any step of the task: `{"top": 4, "every": 10, "first": 0.5}`: at most four times the planner's own share, floors kept, model calls the same, set anew
every ten rounds from the policy's own success (`gate/stepworth.json`; `stepworth.py show RUN`). A step nobody has done yet gets no more than before.
`carry.py show RUN` says how far own steps carry: of 100 own steps that were done, how many are followed by 1, 2, 3, 5 more in a row, a verb the helper does ending the watching and not the row; by lab, by
rounds, by kind of chain. `loop.py --carry-base FILE` (`carry_base`; FILE from `carry.py base RUN`) writes it as one line a round into `loop.log`, beside the same verbs of RUN.
`habits.py show RUN` says what a policy DOES differently since the run began: ten behaviours read from the code of its answers (reaches and closes at once, names the hinge, asks after a stop, robot calls an answer ..),
every version beside the start policy on the same kinds of verb. An answer counts for the policy that wrote it (`meta.policy`), not for its round. `loop.py --habits 1` (`"habits": 1` in `control.json`; off unless said)
writes it as one line a round into `loop.log` and keeps what it has read in `RUN/habits_rows.json`.

`ask.py` asks every new version the SAME recorded questions the policy the run began with has answered (no simulator): 200 messages of this run with their pictures, chosen once after two trained rounds from tries no update
learned from, 100 more kept aside. `loop.py --ask N` (`"ask": N` in `control.json`; 0 = off; needs `--frozen-share`) starts it after every Nth update as a child nobody waits for. It asks one question at a time per server,
gives way while the server has a queue, rests when answers take over 8 s, asks only for policies `/v1/models` shows, ends when the next version serves, and after one HTTP 500 never asks again in that run (`RUN/ask/off`).
Everything stands in `RUN/ask` (`questions.jsonl`, `aside.jsonl`, `answers.jsonl`, `shares.jsonl`); the line comes into `loop.log` one round later. `ask.py show RUN`, `ask.py null RUN` (the start policy against itself).

**Near starts** (off without a share; our last trainings began with recap at `near1`, pour and pipette at `held`, swirl, connect and disconnect at `near2`, and moved them outward as they succeeded). A share of the tries of a class can begin where a later stage of the verb begins:

| start | where the verb begins | classes |
|---|---|---|
| `held` | the first grip is already made, with the body's own controls: the cap gripped, the loose cap over its thread (with HOST2_HELD_WIND=1 the wrist wound up for about 100 deg of screwing on), the tool over its source, the door's bar between the fingers, the full vessel over the receiver's mouth (nothing has flowed), the empty spatula over its source (`rua/host2/labtask/heldstart.py`, `heldpour.py`) | uncap, recap, pipette, door; pour, scrape, swirl, connect, disconnect only when named (`pour=held`), and they have no other near start |
| `near2` | the hand open around the item, the cap or the tool, at the door's edge or handle, a finger before the key (`rua/host2/labtask/nearstart.py`) | pick, uncap, recap, door, valve, press, pipette |
| `near1` | the same hand 8 cm further back | as `near2` |
| `far` | as every verb begins: hands in front of the chest | all |

Only on a body with a `nearstart.py` (both have one; training has used the G1-D's only). On with `loop.py --near-share P [--near-stage S] [--near-classes a,b]` or the same names in `control.json`; S is one stage for all, or by class
(`uncap=held,pick=near2`). A posture is searched and checked free; when none is found, or the grip does not hold, the try begins far and the row says why (`start`, `near`). The share goes back
stage by stage as the class succeeds (the rule: top of `rua/rl_lab/nearstart.py`). S and all rates speak of far tries only; `by_start` in `stats.json` has the others. Exams always begin far. A class with a near share gets at least 40 % of its verbs asked (`curriculum.NEAR_FLOOR`; others 15 %), or a class whose far tries all fail would hardly be asked at all.

**The comparison inside a run** (`loop.py --frozen-share`). A share of the tries is played by the policy the run began with, same verbs, starts, rounds and code. Their rows in `verbs.jsonl` say `"frozen": <policy>`, their calls `meta.frozen`; they give no training row and
count neither in S nor in the rates. `lead.py` sets them against the others (`RUN/lead.json`).

**Two robots in one run** (`fleet.py plan --bodies unitree_g1d_dex3=3,unitree_h2plus=1` or `RL_BODIES`; off unless said; not used by a training yet; the whole text: top of `rua/rl_lab/bodybook.py`). One policy learns from both; what is counted is kept per robot.
Without it every file is as before; with it these fields are new, each only for a robot other than the run's own:

| file | field |
|---|---|
| `fleet.json` | `bodies` (shares asked for), `body` (the run's own), `body` in every slot |
| `verbs.jsonl` | `body` |
| `gate/rest.json` | entries `<task>@<body>` beside `<task>` |
| `gate/near.json` | `bodies`: its own way from the held start to the far one |
| `stats.json` | `by_body` |
| an exam's `result.json` | `bodies`: its own result; never one number of two robots |

## 6. Training row (`round_NNNN/samples.jsonl`): one model call
`{"messages": [... pictures as files], "reply", "reply_ids", "reply_lp": [log-prob of each token under the policy that sampled it], "adv", "ret", "meta": {"round", "ep", "key",
"command", "k", "item", "target", "step_task", "verb_class", "turn", "call_id", "policy", "sampling", "finish", "cut", "tokens_in", "tokens_out", "n_images", "driver", "phi_before", "phi_after",
"verb_ok", "verb_code", "verb_return", "baseline"}}`.

- `adv` is the advantage of section 2, already scaled; the trainer does not normalise it again.
- `verbs.jsonl` says how a try began (`start`: `held`, `near2`, `near1`; nothing = far).
- `turn_cap` and `old_turns` are in the verb's row of `verbs.jsonl`, not in `meta`.
- `RUA_OLD_TURNS`: `whole` (the default everywhere: training, exam, `env.py`, a driver started by hand) = the earlier turns stay in the prompt as they were, so a turn's prompt begins with the whole of the
  one before. `cut` = older feedback and replies are shortened. In both only the newest message holds pictures.
- `RUA_TURNS`: turns per verb, `12` or by class, e.g. `12,pipette=24,uncap=20,recap=20`. The model reads the number it gets.

## 7. What a body can do: `rua/rl_lab/doable/<body>.json`
`{"<class>|<object or part>|<target kind>[|<task>]": {"state", "evidence", "note", ...}}`. Each part may be `*` or a shell pattern; the fourth part keeps a row to the tasks it names.
Matching: `rua/host2/labtask/doable.py`.

| state | meaning |
|---|---|
| `shown` | done at least once in the lab room by hand-written calls of the session's own functions, judged OK |
| `not_shown` | tried without success, or not tried; `note` says which |
| `impossible` | a measured or computed physical reason against it, in `note` |

In training only `impossible` verbs are left to the helper; everything else, also a kind without a row, is asked of the model. The counts per task: `KNOWN_LIMITS.md`.

## 8. Evaluation (`evaluate.py run | report`)
| number | how |
|---|---|
| `skill` | on_fail `assist`, the whole list of hand verbs, each asked once (`--tries` times); `S` and done / asked per class. `--verbs-each M`: every simulator does one stretch of about M hand verbs, the stretches spread evenly over the task |
| `strict` | on_fail `refuse`, from the first command, nobody helps: S over the same list, verbs done, where it first failed, the task's own score. `--strict N` simulators per task (default 2, 0 = none) |
| `alone` | `--alone N` (default 0): how many hand verbs in a row the policy does itself before the first one it does not finish within its turns, from the task's first verb and from starts spread evenly over the task. After it the task ends (`--then stop`, on_fail `stop`) or goes on after a counted rescue (`--then rescue`, on_fail `assist`; the N simulators then play the whole task once). A verb the body is known not to do, a thing lost on a walk and put back into the hand: also the end of a row. `rl_lab/alone.py EVAL/NAME` reads the same from any exam |

- Same lab seed (101), verb list, budgets and judge for every policy; replies are sampled as in training. No focus, no near starts.
- `--task A,B,...` shares the simulators out; `result.json` has every task on its own (`tasks`) and all together. `--model nothing` (`done()` at once) and `--model random` are the baselines;
  walks are the driver's, so `nothing` is also the walk-only baseline.
- Compare only exams with the same `--slots`, `--task`, `--strict`, `--verbs-each`, `--hand-over` and `RUA_TURNS` / `RUA_OLD_TURNS` (`stretches`, `hand_over` in `result.json`; the rest in the exam's `fleet.json`).
- `environment` in `result.json` counts what was not the policy's doing (failed walks, dropped items, broken simulators, lost verbs); `not_finished` lists the simulators that did not get through their part.
