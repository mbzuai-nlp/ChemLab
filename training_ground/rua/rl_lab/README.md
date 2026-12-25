# rua/rl_lab - the RL training ground of RUA

Simulators run whole lab tasks, every model call is one training row, a LoRA adapter on a local Qwen model is updated by policy gradient. Reinforcement
learning only. Two models are supported: Qwen3.5-9B (the default) and Qwen3.8-27B.

What the parts exchange: `CONTRACT.md`. What works and what does not yet: `rua/GUIDE.md` section 11. Folders: `rua/where.py`.

Two Python environments: `RL_SIM_PY` (in the scripts `MAT`; `$PY` in `README.md`, the guide and below) and `RL_TRAIN_PY` (in the scripts `TPY`). `MAT` for simulators, drivers, `fleet.py`, `evaluate.py`, `curriculum.py`, `progress.py`; `TPY` for `loop.py`,
`train_ppo.py`, the servers and `serving.py`. Every command below runs from the repo root.

| part | files |
|---|---|
| start and stop | `start_run.sh`, `stop_run.sh`, `keep_loop.sh`; a fixed copy of the code per run: `freeze_code.sh`; do plan and drivers number the verbs alike: `lists_agree.py` |
| simulators and drivers | `fleet.py`, `host_up.sh`, `host_down.sh`, `eyes_up.sh` (picture program); the driver: `rua/host2/labtask/gate.py` |
| the rounds | `loop.py`; which verbs a round asks for: `curriculum.py`; near starts (only with a share set): `nearstart.py` |
| the policy's calls | `policy.py` (client, keeps every call), `serve_policy.sh` (server), `serving.py` (hot swap, check), `server_adapter.py`, `sglang_plugin/` |
| what a call earned | `reward.py`; its advantage: `advantage.py` |
| the update | `train_ppo.py` (loss, data parallel), `tree_lm.py` (model over a prefix tree), `rows.py` (row -> tensors), `rl_model.py` (what depends on the model's size) |
| is it learning? | `lead.py` (against the policy the run began with), `progress.py`, `evaluate.py` (the exam) |
| one simulator as an environment for another trainer | `env.py`; example: `example_random.py` |
| checks | `check_parity.py`, `check_grad.py`, `reward_check.py`, `loop_dry.py` (the loop without simulators), `suite.sh` (the test suite) |

`collect.py` plays one round by itself, without the loop; a training does not use it. `merge_lora.py` writes an adapter into the model's own weights (`serve_policy.sh` with `ADAPTER`).

## Start, watch, stop
```bash
RUN=/path/to/run_folder
export RL_MODEL=/path/to/Qwen3.8-27B TASK=l6_lab1_gc_monitored_ester,l6_lab2_icp_calibration
export SLOTS=1-40 STARTS=20 SERVER_CARD=7,6 TRAIN_CARDS=4,5 RUA_TURNS="12,pipette=24,uncap=20,recap=20" UNTIL=07:45
rua/rl_lab/start_run.sh $RUN       # everything; run it again on the same RUN after any end
tail -f $RUN/loop.log
rua/rl_lab/stop_run.sh $RUN        # ends everything (--keep-sims: only the loop and the drivers)
```
`start_run.sh` does this, in this order: a fixed copy of the code (`RUN/code`; an edit in the live folder never reaches a running training), the policy servers and
one picture program per simulator card, the plan (`fleet.json`) and its check (`lists_agree.py`: a plan whose drivers would number the verbs by another list is not started), the simulators, the loop under `keep_loop.sh`. `NO_LOOP=1` stops before the loop.

A second start on the same `RUN` goes on where it was, with the settings kept in `RUN/run.env`; what is set in the environment now wins. Two things are made only
once: `RUN/code` and `RUN/fleet.json`. A second start with another `TASK`, `SLOTS`, `STARTS`, `RUA_TURNS`, `RUA_OLD_TURNS` or `RUA_THOUGHT` than the plan's is refused in one line; nothing is started. Take another run folder, or remove
`fleet.json` first. New `PLAN_ARGS` or `SIM_CARDS` do not reach an existing plan, and nothing says so.

| look at | for |
|---|---|
| `RUN/ALERT` | one line when somebody has to look; no file = nothing to look at |
| `RUN/loop.log` | what happened, round by round |
| `RUN/lead.json`, `lead.py RUN --round K` | the trained policies against the one the run began with (`--frozen-share`) |
| `RUN/rounds.jsonl`, `RUN/learning.json` | per round: score, success per class, reply figures, the update, times; the same verbs early and late |
| `RUN/round_NNNN/stats.json` | one round in detail: `by_class`, `by_task`, `reward_parts`, `events`, `shortcuts`, `signal_lost` |
| `RUN/it_NNNN/train_log.json`, `steps.jsonl` | one update |
| `RUN/drivers/slotN/verbs.jsonl`, `driver.log` | every verb of one simulator |
| `RUN/ensure.out`, `RUN/hosts/slotN/host.log` | repairs, one simulator |
| `fleet.py status --run RUN` | one line per simulator, now |

To change a setting between rounds write `RUN/control.json`, e.g. `{"lr": 1e-5, "quota_verbs": 6}`; `{"stop": true}` ends the run after the round. Killing the loop only makes it come back.

## Settings of `start_run.sh` (environment)
| name | default | meaning |
|---|---|---|
| `RL_MODEL` | none: `start_run.sh` asks for it | the model that is trained (folder); a run keeps the one it began with. We used Qwen3.5-9B and Qwen3.8-27B |
| `RL_SERVE_MODEL` | = `RL_MODEL` | other weights of the same model for the servers |
| `TASK` | `l6_lab1_gc_monitored_ester` | one or several of the ten whole-lab tasks (`fleet.py: VERBS`); simulators and start places are shared out evenly, a task named twice gets twice as many |
| `SLOTS` | 1-40 | the simulators |
| `STARTS` | 10 | different places of the tasks the simulators begin at; advice: half the number of simulators |
| `SIM_CARDS`, `SERVER_CARD`, `TRAIN_CARDS` | 4,5,6,7 · 7 · 4,5,6 | cards; `SERVER_CARD=7,6` = one server on each, every update is loaded into both |
| `SERVER_PORT`, `EYES_PORT0` | 18980, 18770 | servers on 18980, 18981, ...; the picture program of card c on 18770 + c |
| `SERVER_MEM`, `PER_CARD` | 0.35, 3 | share of the card for a 9B server; simulators started at a time per card |
| `QUOTA` | 4 | verbs asked of the model per simulator and round |
| `UNTIL` | none | HH:MM: no round is opened after it; the open one ends at most 15 minutes later |
| `RUA_TURNS` | as in `settings.env`: 12, and more for 12 kinds of verbs (scrape 36, door 27, pipette 24 ..) and for single steps | turns a verb may take, by class: `12,pipette=24,uncap=20,recap=20` |
| `RUA_OLD_TURNS` | whole | earlier turns stay in the prompt as they were; `cut` = shortened |
| `RUA_THOUGHT` | five | "at most five short lines" before the code block; `one` = one line |
| `CREDIT`, `LAM`, `KEEP_SHARE`, `PROMPT_GRAD`, `LR`, `KL_AIM`, `FADE`, `FOCUS`, `EXPLORE` | gae, 0.85, 0.5, 0, 1.5e-4 (27B 4e-5), 0.015, 0.01, 0.6, 0.2 | next section |
| `REF_FRAC` | 0.25 (27B 0.1) | share of the row groups on which the KL to the base model is computed |
| `FOCUS_FROM` | none | earlier runs whose tries count for the focus too |
| `PLAN_ARGS`, `LOOP_ARGS` | empty | more options for `fleet.py plan` and `loop.py`, e.g. `PLAN_ARGS="--host-env HOST2_PIN_CORES=1"` |

- More options of the loop, also in `control.json` with `_` for `-`: `--quota-calls`, `--ahead` (default: a whole quota), `--enough` 0.9, `--grace-s` 180, `--round-max-s` 3600, `--epochs` 1, `--clip` 0.2,
  `--target-kl` 0.05, `--ref-kl` 0.01, `--rows-per-step` 64, `--max-rows`, `--min-rows` 64 (fewer calls in a round: no update), `--lr-min` 5e-6, `--rounds`; the guard's limits: `"guard": {...}` (`GUARD` in `loop.py`).
- All off unless said; our last runs used those marked *: `--start-from` it_NNNN* (begin with another run's policy), `--frozen-share`* (this share of the tries is played by the policy the run began with, nothing is learned from
  them), `--pg weight`* (policy gradient with the importance ratio as weight, cut at `--weight-cap` 3, in place of PPO's clip), `--kl-rule tail`* and `--lr-max`* (which KL the rate follows, how high it may go), `--near-share`, `--near-stage`, `--near-classes`* (below),
  `--floors`* (share of a class asked in any case; below 0 = left to the helper), `--rows-rounds` (rows of so many rounds in an update), `--words-weight` (weight of the words before the code), `--next-gamma`, `--lying-pick`, `--wrong-done`, `--blocked-grip`, `--turn-clock` (what is paid: `CONTRACT.md` section 2), `--credit gae2` and `gae3` (what the value of a state knows), `--train-max-s` 5400 (an update that hangs is stopped).
- Also off by default, used by our last two runs: `--chains` 0.4 with `--chain-len` 5 (this share of the calls goes to verbs that belong together, asked one after the other), `--mishap-share` pick=0.07,place=0.09 (so many tries begin with the thing lying or beside its place), `--on-bad hold` and the absolute entropy limits
  `"guard": {"entropy_watch", "entropy_top", "entropy_low"}` (`rua/GUIDE.md` section 13); `--stop-hopeless shadow` only writes what it would have stopped.
- What a run really uses: `RUN/run.env`, then `RUN/control.json`, which wins (its `why` block says the reason); its simulators' switches: `RUN/code/rua/rl_lab/host_up.sh`, then `host_env` in `RUN/fleet.json`, which wins. The defaults above are those of `start_run.sh`.
- The drivers: at most 1,500 tokens a reply and 3,600 s a verb (`fleet.json`, `driver`).
- The simulators' settings are those of the version, `settings.env` and `host_up.sh`; a run's own go into its plan (`PLAN_ARGS="--host-env VAR=VALUE"`). Which are meant for you: `rua/docs/SWITCHES.md`.
  A switch the driver reads must stand in the plan, else only the simulator has it. The room of a task (`HOST2_ROOM_INVENTORY`) is always the plan's: plan and simulator are compared before a driver starts.
- The server: head of `serve_policy.sh` (`QWEN_*`, `RUA_SGLANG_SPEED`).
- `host_up.sh`, `eyes_up.sh` and `fleet.py` used by hand need `RL_ROOT` (`fleet.py` also takes `--run`), `serve_policy.sh` needs `RL_CKPT`: your run folder. Without it they stop with one line.

## One round
Open round k -> score round k-1 -> update -> swap -> wait for round k. The simulators work on round k while the update from round k-1 is computed. Calls made meanwhile
come from an older policy; each row holds the log-probs of the policy that sampled it, so the ratio in the loss is right for every row.

Nobody waits for the slowest. A driver that has done its quota goes on with round k+1 (`--ahead`), counted as round k+1. Round k closes when all live drivers have their quota,
or 90 % of them and 180 s more have passed (`--enough`, `--grace-s`).

With `--pool-calls N` (`pool_calls`; off by default) there is no quota of one driver: a round is N model calls of all drivers together, everybody goes on without a pause, and a verb counts in the round it ends in (`began` in its row says where it began).
The quotas, `--ahead`, `--enough` and `--grace-s` are not asked then.

The task stays whole and in its room. The driver does the walks, the helper does the verbs that rest, the ones the body cannot do and the end state of failed ones.

## What one round teaches
All of it is policy gradient on the policy's own calls. The figures come from the calls of one 9B run (10 rounds, 14,000 calls, one task) unless they say 27B.

| setting [default] (name in `control.json`) | what it does, and why |
|---|---|
| `CREDIT` [gae] (`credit`), `LAM` [0.85] (`lam`) | A call is credited with what it earned plus the change in the value of the state, and with a share `LAM` of the same for each call after it. The value is learned per verb class from the progress phi and the turns left, with a level per task and per verb (`advantage.py`). `returns` = the full return minus the mean of the other tries of the verb. On calls left out of the direction `returns` gained 0.000 +- 0.022 and `gae` 0.045 +- 0.022; a smaller `LAM` was better (1: 0.012, 0.3: 0.045, 0: 0.049). That was the 9B on short verbs, and 0.3 is still the number inside `advantage.py`; `start_run.sh` gives 0.85 and `loop.py` refuses less (`LAM_LEAST`): with 0.3 one of our trainings was paid for letting a thing go before looking. |
| `KEEP_SHARE` [0.5] (`keep_share`) | Only the half of the calls with the largest advantage is trained on. It holds 97 % of the squared advantage; the held-out gain is the same. |
| `PROMPT_GRAD` [0] (`prompt_grad`) | The gradient goes through the reply positions only; prompts are computed once without it. An approximation: 2.7 times faster, 32 GB instead of 51, and unseen replies move alike (correlation 0.97; 27B 0.87). |
| `FOCUS` [0.6] (`focus`), `EXPLORE` [0.2] (`explore`) | The model is asked for this share of a task's hand verbs: those whose tries came out most differently (all the same teaches nothing), at least 15 % of every class. Each of the others is asked with probability `EXPLORE`. The helper does the rest (1.4 s instead of about 2 min). With a focus the score S of a round is lower: compare S only between rounds with the same focus, or in the exam. |
| `LR` [1.5e-4; 27B 4e-5] (`lr`), `KL_AIM` [0.015] (`kl_aim`) | After an update lr is multiplied by sqrt(aim / `kl_last`), at most x 1.4 up and x 0.5 down, never up after an update with warm-up steps. 0 = lr stays. |
| `FADE` [0.01] (`fade`) | After every update the adapter is scaled by 0.99, so that the random part of many updates does not pile up. The KL to the base model grew by 0.006 per update without it; with it, it should level off (computed). |

**Which tasks?** `curriculum.py tasks --pick 5` prints, per task, how many hand verbs of each class the body has been shown to do, and the set with the most to learn. Its last line but one is the sum over all tasks.

**How many starts?** One per two simulators. The advantage gains more from different verbs than from many tries of the same one.

**Near starts** (`--near-share P --near-stage S --near-classes A,B`, or the same names in `control.json`; off without a share; `CONTRACT.md` section 5). For classes that never get to the part that matters: the try begins with the grip made (`held`) or
the hand near. `near2` helped the untrained 27B little (1 of 27 tries, from far 7 of 74). `held` is what our trainings used: in one of them recap was done 29 of 109 times from it and 5 of 362 from far, pour 7 of 24 against 2 of 111. Whether the far tries follow is open:
S, all rates and the exam speak of far tries only. `nearstart.py show --run RUN` prints both.
**Starts after a mishap** (`--mishap-share pick=0.08,place=0.15`, or `mishap_share` in `control.json`; default none; `host2/labtask/mishapstart.py`). A share of its own beside the near starts, drawn first: the thing lies on its side, stands off its
place, the cap lies on its side, the tool lies out of its stand. Only what a person could put right from there; what cannot be made begins as it would have. The row's start says "mishap"; no rule moves the share.

**Is it learning?** From the fastest sign to the slowest:
1. `learned` in every update's line: did replies the trainer has not used yet move along their advantage? `z` above 2 = yes. Then `calls that cost something` in the round's line.
2. `lead.py RUN --round K` (needs `--frozen-share`; after every round in `loop.log` and `RUN/lead.json`): trained against frozen policy on the same verbs, starts and rounds, with an error. The only figure of a running training that does not depend on which verbs were asked.
3. `learning.json` and one line per round in `loop.log`: every verb against its own earlier tries, with an error (`progress.py RUN`). A round's own score cannot show it: it depends on which verbs the round held.
4. The exam.

## The exam
```bash
$PY -B rua/rl_lab/evaluate.py run --run EVAL --name it_0007 --slots 1-40 --policy URL[,URL] --vision 4=URL,5=URL,... --task A,B,C --verbs-each 12
$PY -B rua/rl_lab/evaluate.py report --run EVAL
```
The simulators must be free: `fleet.py down --run RUN --drivers-only` first. `--verbs-each M` = a short exam (one stretch of about M hand verbs per simulator); without it every hand verb of every task is asked.
`--strict N` (default 2 per task) = so many whole tasks without help, slow (up to 2 hours). Baselines: `--model nothing`, `--model random`. What may be compared: `CONTRACT.md` section 8.

## When a simulator breaks
This is repaired by itself: `fleet.py ensure` runs every 30 s from the loop or the exam; `RUN/ensure.out` says what it did.

| what | what happens |
|---|---|
| It hangs | The host watches itself (`rua/host2/watchdog.py`): one physics step longer than 60 s, a control longer than 900 s or another job longer than 1,800 s ends the process; stacks in `hang_stacks.txt.last` and `hangs.jsonl`. |
| It is gone | The verb in flight is an infrastructure failure: no verdict, no reward, no row. The simulator starts again on its card, the driver opens the room at the same verb; after the second break at the same verb, at the next one. |
| It runs but does not answer | Left alone for 90 s, 900 s while its scene loads, then restarted. |
| Its physics blew up | Code `DIVERGED`: as if it were gone. |
| It drops contacts (`host.out`: "Reached maximum number of allocated blocks") | Restarted, because held things may fall through (`contacts_lost`). |
| Its driver is silent for 45 minutes | Driver and simulator start again (`hung`). |
| A picture program is gone or silent for 180 s | Restarted on its card; a verb waits up to 90 s for its pictures. |
| No free processor cores at a first start | It does not start; `why` in `ensure.out` says so, and every pass tries again. Cores of a run stay reserved while its loop or exam lives (`rua/host2/cores.py`). |
| The signal of a turn could not be read | The verb gives no row (`lost`; counted as `signal_lost`). |

## When the training breaks
| what | what happens |
|---|---|
| The loop crashes or is killed | Starts again after 60 s in the round it was in. After 5 starts that did not last an hour it gives up: `RUN/ALERT`. |
| An update fails twice | That round is left out. Three in a row: a new start of the loop. |
| A policy server is away | Started again on its card; the swap waits for it, 30 minutes at most. |
| The policy runs away (`GUARD` in `loop.py`: reply length, replies without code, verbs given up, entropy, KL) | Back to the last good policy with half the learning rate. A second time within 5 updates: halted, `HALTED.json` + `ALERT`, the last good policy stays loaded. Look, remove `HALTED.json`, start again. A round of fewer than 40 verbs is never judged. |
| No simulator works for 15 minutes | `RUN/ALERT`; the round ends after an hour with what is there. |

## The update
PPO's clipped ratio per token (veRL's loss; `--pg weight`: the plain gradient with the ratio as weight), good and bad calls alike, a small KL to the base model, Adam state carried on, LoRA rank 32.
- **Prefix tree.** The calls of a round share most of their prompt. Every shared piece is computed once, forwards and backwards; exact (`check_grad.py`).
- **The lowest quarter of the layers is not trained** (9B 0-7, 27B 0-15): their gradient is rounding noise.
- **Adapters are served beside the base weights.** A swap takes seconds, nobody waits, a call keeps the policy it began with. After each swap the server recomputes a few sequences and must match the trainer (`serving.py check`).
- **It stops by itself** when the KL passes 1.5 x `--target-kl` (0.075); the guard stops the run at 0.15 for one update and 0.5 to the base model.
- `kl_first_same` in every log is a standing test: the first step's KL on rows of the very policy it starts from must be bf16 noise, 0.001-0.003. Else trainer and server do not run the same model.

## The 27B
Set `RL_MODEL` to the folder of Qwen3.8-27B, `SERVER_CARD=7,6 TRAIN_CARDS=4,5`.
- **One model a run.** `start_run.sh` refuses another one on the same `RUN`; adapters, servers and rows name their model, and what does not fit is refused. By hand, set `RL_MODEL` for every program.
- **What `rl_model.py` sets by size:** memory of the trainer, untrained layers, and the server's pools: context 65,536, 20 requests at a time, 220,000 tokens of cache, 150 recurrent states.
- **Draft layer** (`QWEN_DRAFT=3`): the checkpoint's own extra layer proposes 3 tokens, one pass checks them; about 2.6 tokens a pass, the same distribution.
- **FP8 weights are not used:** 20 % quicker, but their log-probs are too far from the trainer's (0.069 a token; bf16 0.018) and `serving.py check` refuses them.
- **Servers and trainer need their own cards.** Beside a 27B server only simulators and the picture program fit.

## How long things take, how much they need
Measured on H200 cards that other programs used as well, unless marked *computed*.

| what | 9B | 27B |
|---|---|---|
| policy server start | 110 s | 357 s on a full machine |
| one call | 32 simulators: 9-10 s on one server, 5-6 s on two | one server: 4.0 s with 20 simulators, 11.1 s with 40; it gives at most 2.7 calls/s |
| update, steps only | 578 rows: 154 s, one card | 506 rows: 326 s on one card, 162 s on two; 800 rows with whole older turns: 245 s on two |
| update, all of it | + about 30 s | 294 s for the 800 rows on two cards |
| swap and check | about 1 s | 4.8 s |
| a round | 654 s (32 simulators, two servers) | 60 simulators, two servers, 2,200 calls: median 10 to 12 min |
| memory: server, trainer | 58 GB, 32 GB | 110-118 GB, 86-95 GB a card |

| what | time |
|---|---|
| a room opens | 2.5 min, at worst 9 min |
| from a hang to the next useful verb | 4 min 55 s |
| pictures of a turn | 0.01-0.03 s; 5-35 s for the first of a room |
| a verb by the model, by the helper | about 2 min, 1.4 s |
| a simulator | about 2 wall seconds per simulated second in verbs, also on one physical core; 0.6-0.7 GB of the card, two physical cores by default |
| a picture program | 5.6 GB with five rooms loaded |
