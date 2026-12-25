#!/bin/bash
# start_run.sh RUN : one training, from one command.  In this order: a fixed copy of the code (RUN/code), the policy server, one picture
# program per simulator card, the plan, the simulators and their drivers, the loop.  Again on the same RUN: goes on where it was.
# Settings by environment [default]:
#   RL_MODEL [Qwen3.5-9B; or the folder of Qwen3.8-27B: README "The 27B"; a run keeps the model it began with]   RL_SERVE_MODEL [the same; other weights of it for the policy servers, e.g. its FP8 copy]
#   TASK [l6_lab1_gc_monitored_ester; "A,B,C" = the simulators are shared out among several whole-lab tasks]   SLOTS [1-40]   SIM_CARDS [4,5,6,7]   STARTS [10]   PER_CARD [3 simulators started at a time]
#   SERVER_CARD [7; "7,6" = one policy server on each: ports SERVER_PORT, +1, ..]  SERVER_PORT [18980]  SERVER_MEM [0.35]   TRAIN_CARDS [4,5,6]   QUOTA [4 verbs per simulator and round]
#   RUA_TURNS [settings.env: 12, more for some kinds of step; "12,pipette=24,uncap=20" = the number by verb class, "12" = the same for all; the model reads the number it gets; a line of a driver's verbs.jsonl has it as turn_cap]
#   RUA_OLD_TURNS [whole: the earlier turns of a try stay in the prompt as they were, so a turn's prompt begins with all of the one before and the server computes only what is new;
#              "cut" = older feedback and replies shortened; a line of a driver's verbs.jsonl has it as old_turns]
#   RUA_THOUGHT [five: "at most five short lines" before the code block; one = "one short line" (rua/host2/step_session.py thought); part of the plan]
#   UNTIL [none; HH:MM: no round is opened after it]   EYES_PORT0 [18770: a card's picture program listens on this + card]
#   How it learns (README "What one round teaches"; all of them can be changed between rounds in RUN/control.json under the names in brackets):
#   CREDIT [gae: a state's value and a share of what follows; returns = the full return against the other tries of the verb] (credit)   LAM [0.85: that share; the loop refuses less (LAM_LEAST)] (lam)
#   KEEP_SHARE [0.5: the half of the calls with the largest advantage is trained on; they hold 97 % of its square] (keep_share)
#   PROMPT_GRAD [0: the gradient goes through the reply positions only, the prompts are computed once without it: a third of the time; 1 = through everything] (prompt_grad)
#   LR [1.5e-4; the 27B 4e-5: a step of it goes five times as far] (lr) and KL_AIM [0.015: after an update lr goes up or down toward this KL; 0 = lr stays] (kl_aim)
#   REF_FRAC [0.25; the 27B 0.1: share of the groups on which the KL to the base model is computed] (ref_frac)
#   FADE [0.01: after every update the adapter is scaled by 1 - FADE, so that the random part of a hundred updates does not pile up; 0 = not] (fade)
#   FOCUS [0.6: the share of a task's hand verbs the model is asked for, those whose tries differ most; the helper does the others; 1 = all] (focus)
#   EXPLORE [0.2: ... each of the others is asked all the same with this probability, drawn anew every round] (explore)   FOCUS_FROM [earlier runs whose tries count for it too]
#   PLAN_ARGS, LOOP_ARGS: more options for fleet.py plan / loop.py (e.g. LOOP_ARGS="--rows-rounds 2 --kl-rule tail --lr-max 1.5e-4")
# TASK, SLOTS, STARTS, RUA_TURNS, RUA_OLD_TURNS and RUA_THOUGHT are the plan's (RUN/fleet.json, made by the first start): said with another value on a second start = refused, nothing is started.
# stop_run.sh RUN ends all of it.  RUN/run.env keeps the settings (a second start reads them back; what is in the environment wins), RUN/logs the outputs.
# The loop runs under keep_loop.sh: it comes back a minute after a crash; RUN/ALERT = one line when somebody has to look.
set -uo pipefail
LIVE=$(cd "$(dirname "$(realpath "$0")")/../.." && pwd); RUN=$(realpath -m "${1:?RUN}"); mkdir -p "$RUN/logs" "$RUN/vision"
. "$LIVE/rua/where.sh"; MAT=$RL_SIM_PY; TPY=${RL_TRAIN_PY:-}; export RL_TRAIN_PY
# a second start on the same RUN: what was set then holds, unless it is said again now (environment over run.env over defaults)
NAMES="RL_MODEL RL_SERVE_MODEL TASK SLOTS SIM_CARDS STARTS PER_CARD SERVER_CARD SERVER_PORT SERVER_MEM TRAIN_CARDS QUOTA UNTIL EYES_PORT0 PLAN_ARGS LOOP_ARGS CREDIT LAM KEEP_SHARE PROMPT_GRAD LR KL_AIM REF_FRAC FADE FOCUS EXPLORE FOCUS_FROM RUA_TURNS RUA_OLD_TURNS RUA_THOUGHT"
. "$(dirname "$(realpath "$0")")/run_env.sh"; same_plan "$RUN" || exit 1; read_back "$RUN/run.env" $NAMES
HAD=$([ -f "$RUN/run.env" ] && ( . "$RUN/run.env"; echo "${RL_MODEL:-}" ))
[ -z "$HAD" ] || [ "${RL_MODEL:-$HAD}" = "$HAD" ] || { echo "$RUN trains $HAD, not $RL_MODEL: take another run folder"; exit 1; }
export RL_MODEL=${RL_MODEL:-$HAD}; export RL_SERVE_MODEL=${RL_SERVE_MODEL:-$RL_MODEL}
: "${TASK:=l6_lab1_gc_monitored_ester}" "${SLOTS:=1-40}" "${SIM_CARDS:=4,5,6,7}" "${STARTS:=10}" "${PER_CARD:=3}" "${SERVER_CARD:=7}" "${SERVER_PORT:=18980}" "${SERVER_MEM:=0.35}"
: "${TRAIN_CARDS:=4,5,6}" "${QUOTA:=4}" "${UNTIL:=}" "${EYES_PORT0:=18770}" "${PLAN_ARGS:=}" "${LOOP_ARGS:=}"
case "$RL_MODEL" in *27B*) : "${LR:=4e-5}" "${REF_FRAC:=0.1}";; esac
: "${REF_FRAC:=0.25}" "${CREDIT:=gae}" "${LAM:=0.85}" "${KEEP_SHARE:=0.5}" "${PROMPT_GRAD:=0}" "${LR:=1.5e-4}" "${KL_AIM:=0.015}" "${FADE:=0.01}" "${FOCUS:=0.6}" "${EXPLORE:=0.2}" "${FOCUS_FROM:=}" "${RUA_TURNS:=$(sed -n 's/^RUA_TURNS=//p' "$LIVE/rua/rl_lab/settings.env" 2>/dev/null)}" "${RUA_OLD_TURNS:=whole}" "${RUA_THOUGHT:=}"; export RUA_TURNS RUA_OLD_TURNS RUA_THOUGHT
say() { echo "[$(date +%T)] $*" | tee -a "$RUN/logs/start_run.log"; }
[ -z "${NO_LOOP:-}" ] && grep -qsE '"stop": *true' "$RUN/control.json" && { say "$RUN/control.json says \"stop\": true: the loop would end at once.  Take that out to go on; nothing was started"; exit 1; }
# slots are numbers that all runs share: with another folder's simulators on them (a run that still stands; an old run started by mistake) its drivers would close that one's episodes
W=$(cd "$LIVE" && PYTHONPATH=$LIVE PYTHONDONTWRITEBYTECODE=1 "$MAT" -B rua/rl_lab/fleet.py whose --run "$RUN" $([ -f "$RUN/fleet.json" ] || echo "--slots $SLOTS") 2>/dev/null); w=$?
[ $w = 3 ] && [ -d "$RUN/code" ] && ! grep -qs "^def another(" "$RUN/code/rua/rl_lab/fleet.py" && w=4       # its own copy of the code does not look
case $w in 3) say "$W: they get no driver until they are gone";; 4) say "$W: nothing was started"; exit 1;; esac
[ -n "$TPY" ] || { say "RL_TRAIN_PY = the Python of the policy server and the trainer (requirements_train.txt): it is not set; nothing was started"; exit 1; }
[ -d "$RL_MODEL" ] || { say "RL_MODEL = the folder of the model (got '$RL_MODEL'); nothing was started"; exit 1; }
nvidia_licence || exit 1
[ -d "$RUN/code" ] || "$LIVE/rua/rl_lab/freeze_code.sh" "$RUN" || exit 1
cd "$RUN/code" || exit 1
say "code $(cat CODE_ID)"
declare -p $NAMES > "$RUN/run.env"
export RL_ROOT=$RUN RL_CKPT=$RUN QWEN_MEM=$SERVER_MEM PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
URL=""; S=(); q=$SERVER_PORT
for c in ${SERVER_CARD//,/ }; do                                  # the servers of a run serve the same policy: the loop loads every update into each
  URL="$URL${URL:+,}http://127.0.0.1:$q/v1"
  ( grep -q "^running" <<< "$(QWEN_PORT=$q rua/rl_lab/serve_policy.sh status 2>/dev/null)" && curl -sf -m 20 "http://127.0.0.1:$q/health" > /dev/null ) \
    || QWEN_PORT=$q rua/rl_lab/serve_policy.sh start "$c" > "$RUN/logs/serve_start_$q.out" 2>&1 &
  S+=($!); q=$((q + 1))
done
VIS=""
for c in ${SIM_CARDS//,/ }; do
  p=$((EYES_PORT0 + c)); VIS="$VIS${VIS:+,}$c=http://127.0.0.1:$p"
  curl -sf -m 5 "http://127.0.0.1:$p/health" > /dev/null || rua/rl_lab/eyes_up.sh "$c" "$p" - >> "$RUN/logs/eyes_start.out" 2>&1 &
done
NEW_PLAN=; [ -f "$RUN/fleet.json" ] || NEW_PLAN=1
[ -f "$RUN/fleet.json" ] || "$MAT" -B rua/rl_lab/fleet.py plan --run "$RUN" --task "$TASK" --slots "$SLOTS" --cards "$SIM_CARDS" --starts "$STARTS" --policy "$URL" --vision "$VIS" $PLAN_ARGS \
  > "$RUN/logs/plan.out" 2>&1 || { say "plan: $(tail -n 1 "$RUN/logs/plan.out")"; exit 1; }
# SLOT_ENV="1,4,5:HOST2_VARY=1 7:VAR=V,VAR2=V": settings of single simulators and their drivers, written into the plan when it is made (fleet.py slot_env); a second start keeps the plan's
[ -z "$NEW_PLAN" ] || for x in ${SLOT_ENV:-}; do "$MAT" -B rua/rl_lab/fleet.py slot_env --run "$RUN" --slots "${x%%:*}" $(printf -- '--host-env %s ' ${x#*:} | sed 's/,\([A-Z]\)/ --host-env \1/g') >> "$RUN/logs/slot_env.out" 2>&1 \
  || { say "SLOT_ENV $x: $(tail -n 1 "$RUN/logs/slot_env.out")"; exit 1; }; done
# AFTER_PLAN="/path/tool.py": run once as `tool.py RUN --write` on a plan just made, before anything starts (run6: the safe_starts.py); a second start keeps the plan's
[ -z "$NEW_PLAN" ] || [ -z "${AFTER_PLAN:-}" ] || "$MAT" -I "$AFTER_PLAN" "$RUN" --write > "$RUN/logs/after_plan.out" 2>&1 || { say "AFTER_PLAN $AFTER_PLAN: $(tail -n 1 "$RUN/logs/after_plan.out")"; exit 1; }
"$MAT" -B rua/rl_lab/lists_agree.py "$RUN" > "$RUN/logs/lists_agree.out" 2>&1 || { say "a driver would number its verbs by another list than the plan: $(grep -v "by the plan's list" "$RUN/logs/lists_agree.out" | tail -n 1)"; exit 1; }
"$MAT" -B rua/rl_lab/fleet.py ensure --run "$RUN" --hosts-only --per-card "$PER_CARD" > "$RUN/logs/ensure_first.out" 2> "$RUN/logs/ensure_first.err" &      # beside the server's start
rc=0; for s in "${S[@]}"; do wait "$s" || rc=1; done; wait
say "simulators: $(tail -n 1 "$RUN/logs/ensure_first.out" | cut -c1-400)"
[ $rc = 0 ] || { e=$(grep -hE "^[A-Za-z_.]*(Error|Exception): " "$RUN"/logs/serve_start_*.out | tail -1 | cut -c1-500); say "a policy server did not start: ${e:-$(tail -qn 1 "$RUN"/logs/serve_start_*.out)}   (more: $RUN/logs/serve_start_*.out)"; exit 1; }
for c in ${SIM_CARDS//,/ }; do curl -sf -m 5 "http://127.0.0.1:$((EYES_PORT0 + c))/health" > /dev/null || { say "no picture program on card $c"; exit 1; }; done
say "policy server(s) $URL and picture programs are up"
[ -z "${NO_LOOP:-}" ] || { say "NO_LOOP: the loop is not started"; exit 0; }
cmdline() { tr '\0' ' ' 2>/dev/null < "/proc/$(cat "$1" 2>/dev/null)/cmdline"; }
if { cmdline "$RUN/loop.pid" | grep -q "loop.py --run $RUN "; } 2>/dev/null || { cmdline "$RUN/keep.pid" | grep -q "keep_loop.sh $RUN "; } 2>/dev/null; then say "the loop runs already, pid $(cat "$RUN/loop.pid")"; exit 0; fi
{ printf 'cd %q || exit 9\nexec ' "$PWD"; printf '%q ' "$TPY" -B rua/rl_lab/loop.py --run "$RUN" --policy "$URL" --train-cards "$TRAIN_CARDS" --quota-verbs "$QUOTA" ${UNTIL:+--until $UNTIL} \
  --credit "$CREDIT" --lam "$LAM" --keep-share "$KEEP_SHARE" --prompt-grad "$PROMPT_GRAD" --lr "$LR" --kl-aim "$KL_AIM" --ref-frac "$REF_FRAC" --fade "$FADE" --focus "$FOCUS" --explore "$EXPLORE" ${FOCUS_FROM:+--focus-from $FOCUS_FROM} $LOOP_ARGS; echo; } > "$RUN/loop_cmd.sh"
nohup setsid rua/rl_lab/keep_loop.sh "$RUN" > /dev/null 2>&1 < /dev/null &
sleep 9
if kill -0 "$(cat "$RUN/loop.pid" 2>/dev/null)" 2>/dev/null && cmdline "$RUN/loop.pid" | grep -q "loop.py"; then say "loop pid $(cat "$RUN/loop.pid") (keep_loop $(cat "$RUN/keep.pid")); watch $RUN/loop.log"
else say "the loop ended at once: $(tail -n 2 "$RUN/loop.out")"; [ -s "$RUN/keep.pid" ] && kill -TERM "$(cat "$RUN/keep.pid")"
  say "the simulators, policy servers and picture programs stay up: start again when it is mended, or end them with rua/rl_lab/stop_run.sh $RUN"; exit 1; fi
