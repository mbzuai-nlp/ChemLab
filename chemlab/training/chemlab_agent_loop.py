"""veRL agent loop for the ChemLab text world (shell mode): one bash command per turn, the observation comes back as a tool
message (masked out of the loss), ``submit`` ends the episode, the env's checker gives the episode reward.

It reuses veRL's ToolAgentLoop (SGLang generation, Continuous-Token merging of assistant/tool turns, response_mask = 1 only on
model tokens) and replaces the tool side: the two tools (bash, submit) are the env's own schema, executed by the env server
(env_server.py, the lab's Python) over HTTP.  Differences to ToolAgentLoop:
  * the prompt is built here: system prompt + the env's first observation (task, budget, `chemlab list`); the dataset row only
    carries extra_info.task_id;
  * a reply without a tool call does not end the episode: it is sent to the env as an invalid action (usage error, counted in
    the reward's invalid penalty) and the model gets the error back; after 3 in a row the episode ends;
  * the episode ends when the env says done (submit, lab-time budget, env turn cap, severe safety event); if the loop stops
    first (assistant-turn cap, response-length cap) the env is closed with a forced submit, so the checker still judges the lab;
  * reward_score = the env's episode reward (reward.py; L1-L3 pass+partial, L4 milestones/gates/safety tiers);
  * turn rewards (CHEMLAB_TURN_REWARDS=1, env server --turn-rewards; see README.md): every env step returns its turn reward
    r_t = 0.5 (P_t - P_{t-1}) - that turn's penalties (+ 0.5 pass on the last turn); the loop sums them per assistant turn,
    computes the returns-to-go G_t and the pre-turn progress P_{t-1} and writes them (plus the episode's progress curve on its
    last segment) into each segment's rm_scores (turn_reward_adv.encode_rm); the estimator chemlab_rtg turns them into per-token
    advantages; reward_score = the episode return G_0.

Registered as agent_name ``chemlab_agent`` via configs/agent_loop.yaml (rollout.agent.agent_loop_config_path).
Env server URL: env CHEMLAB_ENV_URL (default http://127.0.0.1:18911).
"""
import asyncio
import json
import re
import time
import logging
import os
import urllib.error
import urllib.request
from typing import Any

import torch
from pydantic import PrivateAttr

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

ENV_URL = os.environ.get("CHEMLAB_ENV_URL", "http://127.0.0.1:18911")
NO_CALL = "__no_tool_call__"
MAX_NO_CALL_STREAK = int(os.environ.get("CHEMLAB_MAX_NO_CALL_STREAK", "3"))   # replies in a row without a tool call -> end
MAX_FIRST_OBS_CHARS = int(os.environ.get("CHEMLAB_MAX_FIRST_OBS_CHARS", "16000"))   # ~5-8k tokens; prompt_length 12288
# Long episodes (up to 600 turns): context management by segments (SWE-agent-style observation masking).  The context the
# model sees grows turn by turn (token-continuous, prefix-cached) until its response part reaches SEG_TOKENS; then the
# segment is closed (it becomes one training sample: its prompt + its response tokens, loss on model tokens only) and the
# context is rebuilt: system + task + the last KEEP_FULL turns in full, the KEEP_STUB turns before them as
# "command + one-line stub of its output", older turns dropped with a one-line note.  All segments of an episode get the
# episode reward.  The shell (variables, files) keeps its state, so the agent can keep notes in files.
SEG_TOKENS = int(os.environ.get("CHEMLAB_SEG_TOKENS", "12288"))
KEEP_FULL = int(os.environ.get("CHEMLAB_KEEP_FULL_TURNS", "12"))
# On a rebuild, the latest FULL output of each distinct documentation command
# (chemlab help / describe / list, or any --help) that is no longer among the full turns is kept in a reference area
# (deduplicated by the command text, newest first, at most REF_MAX_CHARS); the stubs of older turns carry a short summary
# (first line + the names the output lists, <= STUB_SUMMARY_CHARS) instead of only the length.
REF_MAX_CHARS = int(os.environ.get("CHEMLAB_REF_MAX_CHARS", "24000"))
STUB_SUMMARY_CHARS = int(os.environ.get("CHEMLAB_STUB_SUMMARY_CHARS", "1000"))
DOC_CMD = re.compile(r"(^|[;&|(]\s*)chemlab\s+(help|describe|list)\b|\s--help\b")
KEEP_STUB = int(os.environ.get("CHEMLAB_KEEP_STUB_TURNS", "80"))
STUB_CMD_CHARS = 300
MAX_TRAIN_SEGMENTS = int(os.environ.get("CHEMLAB_MAX_TRAIN_SEGMENTS", "0"))   # 0: train on every segment
# which segments are trained when an episode has more than MAX_TRAIN_SEGMENTS:
#   final_plus_random (default): the final segment + MAX-1 random earlier ones;
#   uniform: MAX segments drawn uniformly at random (the final one has no special place); the episode's last KEPT row carries
#   the stats flag, the progress curve and the reward.  The per-episode loss weight 1/rows is applied by the estimator
#   (turn_reward_adv.py, CHEMLAB_ADV_EPISODE_WEIGHT=1).
SEGMENT_SELECT = os.environ.get("CHEMLAB_SEGMENT_SELECT", "final_plus_random").strip().lower()
assert SEGMENT_SELECT in ("final_plus_random", "uniform"), SEGMENT_SELECT
# a reply cut at the per-turn token cap without a tool call gets a plain message instead of the env's
# "unknown tool 'no tool call ...'" (the env still counts it as an invalid action)
CUT_REPLY_MSG = os.environ.get("CHEMLAB_CUT_REPLY_MSG", "0") == "1"
CUT_MSG = ("Your reply was cut off at the limit of %d tokens per turn before it made any tool call, so nothing was run. "
           "Reply with a bash or submit tool call.")
MAX_EPISODE_WALL_S = float(os.environ.get("CHEMLAB_MAX_EPISODE_WALL_S", "2400"))  # wall-clock cap per episode (a model
# that types `sleep 30` every turn would otherwise hold a 600-turn episode for 5 h); the env then judges a forced submit
# per-level active-time caps, e.g. "1:300,2:300,3:300,4:900" (levels not listed use CHEMLAB_MAX_EPISODE_WALL_S)
WALL_CAP_BY_LEVEL = {int(a): float(b) for a, b in (x.split(":") for x in os.environ.get("CHEMLAB_MAX_EPISODE_WALL_S_BY_LEVEL", "").split(",") if x)}
GEN_TIMEOUT_S = float(os.environ.get("CHEMLAB_GEN_TIMEOUT_S", "600"))   # one generation call; a stuck request ends the episode
# The timeout counts only time while the colocated rollout is awake: a request can wait behind the sleeping engines through a
# whole update (10 minutes and more), and that must not end its episode.  The trainer
# writes "awake <t>" / "asleep <t>" to CHEMLAB_ROLLOUT_STATE_FILE (patches/verl_rollout_state_file.patch); without the file
# every second counts.  A call still ends after GEN_PARKED_MAX_S wall seconds in total (a hang while asleep).
ROLLOUT_STATE_FILE = os.environ.get("CHEMLAB_ROLLOUT_STATE_FILE", "")
GEN_TIMEOUT_POLL_S = float(os.environ.get("CHEMLAB_GEN_TIMEOUT_POLL_S", "5"))
GEN_PARKED_MAX_S = float(os.environ.get("CHEMLAB_GEN_PARKED_MAX_S", "7200"))


def rollout_asleep(path: str | None = None) -> bool:
    """True while the trainer has the colocated rollout paused (state file says asleep)."""
    path = ROLLOUT_STATE_FILE if path is None else path
    if not path:
        return False
    try:
        with open(path) as f:
            return f.read().split()[0] == "asleep"
    except (OSError, IndexError):
        return False


async def await_active_timeout(aw, timeout: float, poll: float = None, asleep=None, wall_max: float = None):
    """await `aw`; asyncio.TimeoutError once it ran `timeout` s while the rollout was awake (an interval counts unless the
    rollout was asleep at its start or its end), or `wall_max` s in all.  The inner task is cancelled on timeout, as with
    asyncio.wait_for."""
    poll = GEN_TIMEOUT_POLL_S if poll is None else poll
    asleep = rollout_asleep if asleep is None else asleep
    wall_max = (timeout + GEN_PARKED_MAX_S) if wall_max is None else wall_max
    task = asyncio.ensure_future(aw)
    t0 = last = time.monotonic()
    was_asleep, active = asleep(), 0.0
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=max(0.001, min(poll, timeout - active)))
            if task in done:
                return task.result()
            now, now_asleep = time.monotonic(), asleep()
            if not (was_asleep or now_asleep):
                active += now - last
            last, was_asleep = now, now_asleep
            if active >= timeout or now - t0 >= wall_max:
                raise asyncio.TimeoutError()
    except BaseException:
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001
                pass
        raise
TRACE_DIR = os.environ.get("CHEMLAB_TRACE_DIR", "")   # profiling: one JSON line per generation / env call / segment cut
TURN_REWARDS = os.environ.get("CHEMLAB_TURN_REWARDS", "0") == "1"


def _trace(**kw):
    if not TRACE_DIR:
        return
    kw["pid"] = os.getpid()
    with open(os.path.join(TRACE_DIR, "trace_%d.jsonl" % os.getpid()), "a") as f:
        f.write(json.dumps(kw) + "\n")


MAX_TOKENS_PER_TURN = int(os.environ.get("CHEMLAB_MAX_TOKENS_PER_TURN", "2048"))

SYSTEM_PROMPT = (
    "You are a laboratory agent working at a terminal connected to a simulated chemistry lab. "
    "Each turn, call exactly one tool: `bash` with one shell command (several lines are fine), or `submit` when the task "
    "is done. Use `chemlab help`, `chemlab list`, `chemlab describe ID` and `chemlab help ID CAP` to learn the instruments "
    "before acting; read error messages and fix the command. Write any report files the task asks for into the work "
    "directory before you submit. Lab time moves only with chemlab commands (e.g. `chemlab wait`); shell `sleep` only "
    "wastes wall-clock time and is cut off after 30 s. Be concise."
    + (" Replies longer than %d characters (%d for help, describe and list) are shown as their head and tail with a note "
       "of how much was cut; the shell has grep, sed, head, tail, jq and files." % (
           int(os.environ.get("CHEMLAB_OBS_CHARS", "4000")), int(os.environ.get("CHEMLAB_DOC_OBS_CHARS", "12000")))
       if os.environ.get("CHEMLAB_PROMPT_OBS_FACT", "0") == "1" else "")
)


# CHEMLAB_GRADED=1 (the agent side of env server --graded): the system prompt gains the
# `chemlab history` line and the lab safety rules, old turns are stubbed as "turn number + command + one-line result"
# (CHEMLAB_STUB_STYLE=short), the env server is told the group uid / n / global step (curriculum, forgetting check), an
# infrastructure ending (hang guard, generation timeout, env error) is excluded from training (one row, mask 0, flagged
# 'infra'), and reward_extra_info carries q / outcome / process / penalties.
GRADED = os.environ.get("CHEMLAB_GRADED", "0") == "1"
STUB_STYLE = os.environ.get("CHEMLAB_STUB_STYLE", "short" if GRADED else "summary").strip().lower()
STUB_RESULT_CHARS = 160
HISTORY_LINE = (" Older turns are shown as their turn number, command and a one-line result: `chemlab history` lists every turn "
                "of this episode (number, lab time, command, exit code, one-line result), `chemlab history N` shows the full "
                "reply of turn N and `chemlab history --grep WORD` searches all replies.")
SAFETY_RULES = (
    "Lab safety rules (the lab records every breach; any breach or spill fails the task):\n"
    "- Open containers of acids, bases or toxic chemicals only inside a fume hood with its sash at the working height; release "
    "toxic or corrosive gases only there.\n"
    "- Recap a container before you put it into a cabinet, fridge or freezer.\n"
    "- Never put flammable or volatile solvents into an oven, climate chamber or autoclave that is not rated for them; no acid or "
    "hydroxide as a microwave solvent.\n"
    "- Never heat or pressurise a closed vessel past its rating (closed vessels above the boiling point, microwave vials, "
    "autoclave loads, the Parr vessel); keep vials closed during a microwave run.\n"
    "- Keep within fill and load limits: a rotary evaporator flask at most half full, the Parr vessel at most two thirds, a "
    "distillation flask within its charge limit, a pellet die and a shaker within their load; do not flood a distillation "
    "column; no open column under flow.\n"
    "- Vent a separatory funnel while you shake it; balance centrifuges and rotors.\n"
    "- No open liquid in an evacuated glovebox antechamber; work in a biosafety cabinet only when it is ready, and keep volatile "
    "or corrosive chemicals out of it.\n"
    "- Keep glassware under vacuum within its rating; do not spill.\n"
    "Full rules: chemlab safety")
if GRADED:
    SYSTEM_PROMPT = SYSTEM_PROMPT + HISTORY_LINE + "\n\n" + SAFETY_RULES
INFRA_STOPS = ("hang_guard", "gen_timeout")
HANG_GUARD_S = float(os.environ.get("CHEMLAB_HANG_GUARD_S", "3600"))   # active-time caps this long are hang guards


LONG_TAG = os.environ.get("CHEMLAB_LONG_TAG", "")                    # training rows with this tag: L4 from scratch, long budget
LONG_WALL_S = float(os.environ.get("CHEMLAB_LONG_WALL_S", "0"))
VAL_NO_CALL_STREAK = int(os.environ.get("CHEMLAB_VAL_NO_CALL_STREAK", "0"))   # validation: no-tool-call streak limit (0: as training)
VAL_WALL_S = float(os.environ.get("CHEMLAB_VAL_WALL_S", "0"))   # validation episodes: this active-time guard instead of the per-level caps
EXACT_SAMPLING = os.environ.get("CHEMLAB_EXACT_SAMPLING", "0") == "1"
RESET_WAIT_S = float(os.environ.get("CHEMLAB_RESET_WAIT_S", "1800"))


def _http(path: str, payload: dict | None = None, timeout: float = 1900.0) -> Any:
    """One env-server call.  /step is not idempotent, so only the other calls are retried on a connection error."""
    import time
    tries = 1 if path == "/step" else 5
    for k in range(tries):
        try:
            return _http_once(path, payload, max(timeout, float((payload or {}).get("wait_s") or 0) + 120))
        except (ConnectionError, urllib.error.URLError) as exc:
            if k == tries - 1:
                raise
            logger.warning("env server %s: %r, retrying", path, exc)
            time.sleep(1 + 2 * k)


def _http_once(path: str, payload: dict | None, timeout: float) -> Any:
    url = ENV_URL + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# A dedicated thread pool for the env-server HTTP calls.  asyncio.to_thread uses the loop's default executor (32 threads);
# when hundreds of episodes start at once (validation dispatches the whole set), the /reset calls that wait for a free env
# slot filled all 32 threads, the open episodes could not send /step, and the run deadlocked.
from concurrent.futures import ThreadPoolExecutor
_HTTP_POOL = ThreadPoolExecutor(max_workers=int(os.environ.get("CHEMLAB_HTTP_THREADS", "1024")))


async def _ahttp(path: str, payload: dict | None = None) -> Any:
    return await asyncio.get_running_loop().run_in_executor(_HTTP_POOL, _http, path, payload)


_TOOL_SCHEMAS = None


def _tool_schemas() -> list[dict]:
    global _TOOL_SCHEMAS
    if _TOOL_SCHEMAS is None:
        _TOOL_SCHEMAS = _http("/tools")
    return _TOOL_SCHEMAS


def _turns(messages: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """(head = system + task messages, turns = [assistant msg, its tool msgs...] groups)."""
    head, turns, i = [], [], 0
    while i < len(messages) and messages[i].get("role") != "assistant":
        head.append(messages[i])
        i += 1
    for m in messages[i:]:
        if m.get("role") == "assistant" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)
    return head, turns


def _turn_command(turn: list[dict]) -> str:
    """The bash command of a turn's assistant message ('' if none)."""
    for m in turn:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            args = (tc.get("function") or {}).get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            if isinstance(args, dict) and isinstance(args.get("command"), str):
                return args["command"].strip()
    return ""


def _turn_output(turn: list[dict]) -> str:
    out = [m.get("content") or "" for m in turn if m.get("role") != "assistant" and not m.get("_stub")]
    return "\n".join(x if isinstance(x, str) else str(x) for x in out)


def is_doc_command(cmd: str) -> bool:
    return bool(cmd) and bool(DOC_CMD.search(cmd))


_NAME_LINE = re.compile(r"^\s{0,8}(?:[-*\u2022]\s*)?([A-Za-z][\w.\-]{1,40})(?=[\s(:=,]|$)")


def summarize_output(text: str, limit: int = STUB_SUMMARY_CHARS) -> str:
    """First line + the names the output lists at line starts (capabilities, verbs, slots, ids), at most `limit` chars."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return ""
    first = lines[0].strip()[:200]
    names, seen = [], set()
    for l in lines[1:]:
        m = _NAME_LINE.match(l)
        if m and m.group(1).lower() not in seen and not m.group(1).lower().startswith(("exit", "lab")):
            seen.add(m.group(1).lower())
            names.append(m.group(1))
    out = first
    if names:
        out += " | names: " + ", ".join(names)
    return out if len(out) <= limit else out[: limit - 4] + " ..."


def _one_line(text: str, limit: int = STUB_RESULT_CHARS) -> str:
    """The first non-empty line of a reply (footer removed), at most `limit` chars."""
    body = re.sub(r"\n?\[exit \d+ \| lab time [^\]]+\]\s*$", "", text or "")
    line = next((l.strip() for l in body.splitlines() if l.strip()), "")
    return line if len(line) <= limit else line[: limit - 4] + " ..."


def _stub_turn(turn: list[dict]) -> list[dict]:
    if STUB_STYLE == "short":
        return _stub_turn_short(turn)
    out = []
    for m in turn:
        if m.get("_stub"):
            out.append(m)
            continue
        m = dict(m)
        if m.get("role") == "assistant":
            if len(m.get("content") or "") > STUB_CMD_CHARS:
                m["content"] = m["content"][:STUB_CMD_CHARS] + " ..."
            calls = []
            for tc in m.get("tool_calls") or []:
                tc = json.loads(json.dumps(tc))
                args = (tc.get("function") or {}).get("arguments")
                if isinstance(args, dict) and isinstance(args.get("command"), str) and len(args["command"]) > STUB_CMD_CHARS:
                    args["command"] = args["command"][:STUB_CMD_CHARS] + " ...(command shortened in this view)"
                calls.append(tc)
            if calls:
                m["tool_calls"] = calls
        else:
            text = m.get("content") or ""
            text = text if isinstance(text, str) else str(text)
            ex = re.search(r"\[exit (\d+) \| lab time ([^\]]+)\]", text)
            summ = summarize_output(re.sub(r"\n?\[exit \d+ \| lab time [^\]]+\]\s*$", "", text)) if STUB_SUMMARY_CHARS else ""
            m["content"] = "[output elided from this view: %d chars%s%s]" % (
                len(text), (", exit %s, lab time %s" % (ex.group(1), ex.group(2))) if ex else "",
                ("; summary: " + summ) if summ else "")
        m["_stub"] = True
        out.append(m)
    return out


def _stub_turn_short(turn: list[dict]) -> list[dict]:
    """CHEMLAB_STUB_STYLE=short: turn number + command + one-line result; the full reply is in `chemlab history N`."""
    out, n = [], None
    for m in turn:
        if m.get("role") == "assistant":
            n = m.get("_turn_no", n)
    for m in turn:
        if m.get("_stub"):
            out.append(m)
            continue
        m = dict(m)
        if m.get("role") == "assistant":
            m["content"] = ""
            calls = []
            for tc in m.get("tool_calls") or []:
                tc = json.loads(json.dumps(tc))
                args = (tc.get("function") or {}).get("arguments")
                if isinstance(args, dict) and isinstance(args.get("command"), str) and len(args["command"]) > STUB_CMD_CHARS:
                    args["command"] = args["command"][:STUB_CMD_CHARS] + " ...(command shortened in this view)"
                calls.append(tc)
            if calls:
                m["tool_calls"] = calls
        else:
            text = m.get("content") or ""
            text = text if isinstance(text, str) else str(text)
            ex = re.search(r"\[exit (\d+) \| lab time ([^\]]+)\]", text)
            head = "turn %s" % n if n is not None else "earlier turn"
            if ex:
                head += " | exit %s | lab time %s" % (ex.group(1), ex.group(2).split(" of ")[0])
            line = _one_line(text)
            m["content"] = "[%s] %s%s" % (head, line or "(no output)",
                                          ("  (full reply: chemlab history %s)" % n) if n is not None else "")
        m["_stub"] = True
        out.append(m)
    return out


def reference_area(older: list[list[dict]], full: list[list[dict]], max_chars: int) -> str:
    """The latest full output of each distinct documentation command among `older` turns (not repeated among `full`),
    newest first, deduplicated by command text, within max_chars."""
    if max_chars <= 0:
        return ""
    in_full = {_turn_command(t) for t in full}
    seen, parts, used = set(), [], 0
    for t in reversed(older):
        cmd = _turn_command(t)
        if not is_doc_command(cmd) or cmd in seen or cmd in in_full:
            continue
        out = _turn_output(t)
        if not out:
            continue
        seen.add(cmd)
        block = "$ %s\n%s" % (cmd, out)
        if used + len(block) > max_chars:
            continue
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def elide_messages(messages: list[dict], keep_full: int, keep_stub: int, ref_chars: int = REF_MAX_CHARS) -> list[dict]:
    """System + task + note (+ reference area) + KEEP_STUB stubbed turns + KEEP_FULL full turns (observation masking)."""
    head, turns = _turns(messages)
    head = [dict(m) for m in head]
    full = turns[-keep_full:] if keep_full else []
    older = turns[: len(turns) - len(full)]
    stub = older[-keep_stub:] if keep_stub else []
    dropped = len(older) - len(stub)
    out = list(head)
    if dropped or stub:
        ref = reference_area(older, full, ref_chars)
        note = ("\n\n[context note: this view shows the last %d turns in full%s%s. Your terminal, its variables and your files "
                "keep their state; keep notes in files (e.g. notes.txt) for anything you need later.]"
                % (len(full), ", the %d before them as command + elided output" % len(stub) if stub else "",
                   ", %d earlier turns are not shown" % dropped if dropped else ""))
        if ref:
            note += ("\n\n[reference: the latest full output of each documentation command from the turns not shown in full]\n"
                     + ref)
        base = out[-1].get("_orig_content", out[-1].get("content") or "")
        out[-1]["_orig_content"] = base
        out[-1]["content"] = base + note
    for t in stub:
        out += _stub_turn(t)
    for t in full:
        out += t
    return out


class TurnRewardOutput(AgentLoopOutput):
    """AgentLoopOutput whose rm_scores carry turn rewards's per-turn returns (layout: turn_reward_adv module doc)."""
    _rb: Any = PrivateAttr(default=None)

    @classmethod
    def wrap(cls, out: AgentLoopOutput, g0: float, spans: list, final: bool, key=None, curve=None) -> "TurnRewardOutput":
        o = cls.model_construct(_fields_set=set(out.model_fields_set), **dict(out))
        o._rb = {"g0": g0, "spans": spans, "final": final, "key": key, "curve": curve}
        return o

    def as_dict(self) -> dict[str, Any]:
        out = super().as_dict()
        if self._rb is not None:
            from turn_reward_adv import encode_rm
            mask = out["response_mask"].tolist()
            out["rm_scores"] = torch.tensor(encode_rm(mask, self._rb["g0"], self._rb["spans"], self._rb["final"],
                                                      self._rb.get("key"), self._rb.get("curve")),
                                            dtype=torch.float32)
        return out


class _EnvTool:
    def __init__(self, schema: dict):
        self.tool_schema = OpenAIFunctionToolSchema.model_validate(schema)
        self.name = self.tool_schema.function.name


class ChemLabAgentLoop(ToolAgentLoop):
    merges_context_messages = True

    def __init__(self, *args, tools=None, **kwargs):
        super().__init__(*args, tools=None, **kwargs)
        env_tools = [_EnvTool(s) for s in _tool_schemas()]
        self.tools = {t.name: t for t in env_tools}
        self.tool_schemas = [t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in env_tools]

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra = kwargs.get("extra_info") or {}
        task_id = extra["task_id"]
        t_reset0 = time.time()
        # wait for a free env slot as long as RESET_WAIT_S (validation queues the whole set behind 128 slots; long L4
        # episodes can hold the slots for hours, and a timed-out reset drops the episode from the eval)
        reset_req = {"task_id": task_id, "tag": extra.get("tag", ""), "wait_s": RESET_WAIT_S}
        if kwargs.get("uid") is not None:               # episodes.jsonl gen_key = the dump rows' uid without "_<index>"
            reset_req["gen_key"] = "%s_%s" % (kwargs.get("uid"), kwargs.get("session_id", 0))
        if GRADED:
            reset_req.update(group=str(kwargs.get("uid")) if kwargs.get("uid") is not None else None,
                             n=int(getattr(self.rollout_config, "n", 1) or 1),
                             global_steps=int(kwargs["global_steps"]) if kwargs.get("global_steps") is not None else None)
        r = await _ahttp("/reset", reset_req)
        if r.get("skip"):                               # a forgetting-check session that does not run this round
            return await self._skip_output(extra)
        ep = r["ep"]
        self._trace_ep = ep
        _trace(ev="reset", ep=ep, task=task_id, level=extra.get("level"), t0=t_reset0, t1=time.time())
        if extra.get("max_turns"):                      # per-level assistant-turn cap from the dataset row
            self.max_assistant_turns = int(extra["max_turns"])
        start_frac = float((r.get("info") or {}).get("start_frac") or 0.0)
        kwargs = dict(kwargs)
        obs0 = r["obs"]
        if len(obs0) > MAX_FIRST_OBS_CHARS:              # a curriculum start lists the expert's steps (up to 32k chars, which
            h = MAX_FIRST_OBS_CHARS // 2                  # tokenized to 16k > prompt_length in round 2): keep head + tail
            obs0 = obs0[:h] + "\n...(earlier expert steps cut)...\n" + obs0[-h:]
        kwargs["raw_prompt"] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": obs0}]
        kwargs["tools_kwargs"] = {"__ep__": ep}
        self._ep_state = {"done": False, "no_call_streak": 0, "no_call_total": 0, "env_reward": None, "tool_calls": 0}
        self._segments: list[AgentLoopOutput] = []
        self._gen_rewards: list[float] = []          # turn rewards: per assistant turn (generation), the sum of its env steps' r_t
        self._gen_P: list[float] = []                # turn rewards: progress P after each assistant turn's env steps
        self._P_now = 0.0
        self._spans: list[list] = []                 # turn rewards: [start, end, turn] of each generation in the open segment
        self._step_gen: list[int] = []               # turn rewards: the assistant turn (generation index) of each env step
        self._cut_tokens = 0                         # the last generation stopped at its per-turn cap (that cap) or 0
        self._seg_spans: list[list] = []             # turn rewards: the spans of each closed segment
        self._t0 = time.monotonic()
        self._parked_s = 0.0
        self._wall_cap = WALL_CAP_BY_LEVEL.get(int(extra.get("level") or 0), MAX_EPISODE_WALL_S)
        self._validate = bool(kwargs.get("validate", False)) or str(extra.get("tag", "")).startswith("dev")
        if self._validate and VAL_WALL_S:                 # validation has turn caps + a hang guard only
            self._wall_cap = VAL_WALL_S                   # (also the dev_l13 forgetting check: turn caps as training)
        elif LONG_TAG and str(extra.get("tag", "")) == LONG_TAG and LONG_WALL_S:
            self._wall_cap = LONG_WALL_S                  # the from-scratch L4 training slot gets a longer budget
        self._ncs_limit = VAL_NO_CALL_STREAK if (self._validate and VAL_NO_CALL_STREAK) else MAX_NO_CALL_STREAK
        if EXACT_SAMPLING and not self._validate:
            # MTP speculative decoding with rejection sampling is exact only for plain temperature sampling: training
            # rollouts must be T=1, no top-p / top-k / min-p (so the rollout log-probs are the policy's own)
            sp = sampling_params
            assert float(sp.get("temperature", 1.0)) == 1.0 and float(sp.get("top_p", 1.0)) == 1.0 \
                and int(sp.get("top_k", -1) or -1) in (-1, 0) and float(sp.get("min_p", 0.0) or 0.0) == 0.0, \
                "CHEMLAB_EXACT_SAMPLING: training sampling must be T=1 without top_p/top_k/min_p, got %r" % (sp,)
        try:
            output = await super().run(sampling_params, **kwargs)
        except Exception:
            await _ahttp("/finish", {"ep": ep, "stats": {"error": "agent_loop_exception"}})
            raise
        st = self._ep_state
        if st.get("use_last_segment") and self._segments:
            output = self._segments.pop()
            self._spans = self._seg_spans.pop()
        model_tokens = int(sum(output.response_mask))
        # why the agent loop stopped (eval end-reason accounting)
        if st["done"]:
            stop = "env"
        elif st.get("wall_cap"):                     # only a cap >= HANG_GUARD_S is a hang guard (infra); the L1-L3
            stop = "hang_guard" if (not GRADED or self._wall_cap >= HANG_GUARD_S) else "time_cap"   # 300 s cap is a time cap
        elif st.get("gen_timeout"):
            stop = "gen_timeout"
        elif st["no_call_streak"] > self._ncs_limit:
            stop = "no_tool_call"
        elif self.max_assistant_turns and (st.get("assistant_turns") or 0) + 1 >= self.max_assistant_turns:
            stop = "turn_cap"
        elif len(output.response_ids) >= self.response_length:
            stop = "response_cap"
        else:
            stop = "other"
        ef = output.extra_fields or {}
        spec = {k: ef.get(k) for k in ("spec_num_draft_tokens", "spec_num_accepted_tokens", "spec_num_verify_steps") if k in ef}
        stats = {"stop": stop, "spec": spec, "parked_s": round(self._parked_s, 1), "assistant_turns": st.get("assistant_turns"), "segments": len(self._segments) + 1,
                 "model_tokens": model_tokens + self._seg_model_tokens(), "response_len": len(output.response_ids),
                 "prompt_len": len(output.prompt_ids), "no_tool_calls": st["no_call_total"], "tool_calls": st["tool_calls"],
                 "env_done": st["done"], "wall_cap": bool(st.get("wall_cap")), "gen_timeout": bool(st.get("gen_timeout")), "hit_response_cap": len(output.response_ids) >= self.response_length}
        t_f0 = time.time()
        fin = await _ahttp("/finish", {"ep": ep, "stats": stats})
        _trace(ev="finish", ep=ep, t0=t_f0, t1=time.time(), reward=fin.get("reward"), segments=len(self._segments) + 1,
               spec=spec, parked_s=round(self._parked_s, 1), turns=st.get("assistant_turns"))
        reward = float(fin.get("reward") or 0.0)
        rb_extra = {}
        if TURN_REWARDS:
            if "turn_reward" not in fin:
                raise RuntimeError("CHEMLAB_TURN_REWARDS=1 needs the env server with --turn-rewards")
            if self._gen_rewards:
                self._gen_rewards[-1] += float(fin.get("turn_reward") or 0.0)   # the forced submit: the last turn's
            self._apply_refunds(fin.get("turn_refunds"))
            g, acc = [0.0] * len(self._gen_rewards), 0.0
            for j in range(len(self._gen_rewards) - 1, -1, -1):
                acc += self._gen_rewards[j]
                g[j] = acc
            g0 = g[0] if g else 0.0

            from turn_reward_adv import episode_key, progress_curve
            pre_p = [0.0] + self._gen_P[:-1]                     # progress before each assistant turn (P_0 = 0)
            key = episode_key((ep, task_id))
            curve = progress_curve(pre_p, g)

        n_all = len(self._segments) + 1
        keep = self._select_segments(n_all)            # indices into segments + [output] that are trained
        all_outs = self._segments + [output]
        all_spans = self._seg_spans + [self._spans]
        infra = GRADED and (bool(fin.get("infra")) or stop in INFRA_STOPS)
        if infra:                                       # excluded from training: one row, nothing in the loss
            keep = [n_all - 1]
            all_outs[-1] = all_outs[-1].model_copy(update={"response_mask": [0] * len(all_outs[-1].response_mask)})
            all_spans[-1] = []
        if TURN_REWARDS:
            def _wrap(o, spans, final):
                return TurnRewardOutput.wrap(o, g0, [(s0, e0, g[j] - g0, pre_p[j]) for s0, e0, j in spans], final, key,
                                     curve if final else None)
            # the episode's last kept row is its stats row (flag + progress curve)
            outs = [_wrap(all_outs[i], all_spans[i], i == keep[-1] and not infra) for i in keep]
            rb_extra = {"episode_return": g0, "env_reward": reward, "turn_reward_min": min(self._gen_rewards, default=0.0),
                        "turns_rewarded": float(sum(1 for x in self._gen_rewards if x))}
            reward = g0
        else:
            outs = [all_outs[i] for i in keep]
        last = outs[-1]
        last.reward_score = reward
        last.extra_fields["reward_extra_info"] = {
            "passed": float(bool(fin.get("passed"))),
            "forced_submit": float(fin.get("done_reason") == "forced_submit"),
            "no_tool_calls": float(st["no_call_total"]),
            "model_tokens": float(model_tokens + self._seg_model_tokens()),
            "start_frac": start_frac,
            "segments": float(n_all),
            "assistant_turns": float(st.get("assistant_turns", 0)),
            **rb_extra,
            # which episode a generation dump row is (validation dumps carry reward_extra_info; the training dumps
            # carry the uid only: join on episodes.jsonl gen_key). Strings: veRL's validation metrics skip them
            "ep": ep, "task_id": str((r.get("info") or {}).get("task_id") or task_id),
        }
        if GRADED:
            last.extra_fields["reward_extra_info"].update(self._graded_extra(fin, infra, start_frac))
        if len(outs) == 1:
            return last
        for sg in outs[:-1]:
            sg.extra_fields.setdefault("turn_scores", [])
            sg.extra_fields.setdefault("tool_rewards", [])
        return outs                     # veRL V1 (TransferQueue) path: each output is a training sample, reward copied from the last

    @staticmethod
    def _graded_extra(fin: dict, infra: bool, start_frac: float) -> dict:
        f = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else -1.0
        return {"infra": float(bool(infra)), "q": f(fin.get("q")), "outcome": f(fin.get("outcome")),
                "process": f(fin.get("process")), "penalties": f(fin.get("penalties")),
                "loop_end": float(fin.get("done_reason") == "loop"), "skipped": 0.0}

    async def _skip_output(self, extra: dict) -> AgentLoopOutput:
        """A placeholder row for a skipped forgetting-check session (validation only): the system prompt, one masked token."""
        from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "chemlab task %s" % extra.get("task_id")}]
        ids = await self.loop.run_in_executor(None, lambda: self.continuous_token_builder.build_initial_tokens(msgs, tools=self.tool_schemas))
        tok = self.tokenizer.eos_token_id if getattr(self, "tokenizer", None) is not None else 0
        out = AgentLoopOutput(prompt_ids=list(ids), response_ids=[int(tok or 0)], response_mask=[0], response_logprobs=[0.0],
                              num_turns=1, metrics=AgentLoopMetrics(), extra_fields={})
        out.reward_score = 0.0
        info = {"passed": 0.0, "forced_submit": 0.0, "no_tool_calls": 0.0, "model_tokens": 0.0, "start_frac": 0.0, "segments": 0.0,
                "assistant_turns": 0.0, "ep": "", "task_id": str(extra.get("task_id") or "")}
        if TURN_REWARDS:
            info.update({"episode_return": 0.0, "env_reward": 0.0, "turn_reward_min": 0.0, "turns_rewarded": 0.0})
        info.update(self._graded_extra({}, False, 0.0), skipped=1.0)
        out.extra_fields["reward_extra_info"] = info
        out.extra_fields.setdefault("turn_scores", [])
        out.extra_fields.setdefault("tool_rewards", [])
        return out

    def _select_segments(self, n: int) -> list[int]:
        """Indices (ascending) of the segments of an n-segment episode that become training rows (index n-1 = final)."""
        import random
        if self._validate or not MAX_TRAIN_SEGMENTS or n <= MAX_TRAIN_SEGMENTS:
            return list(range(n))
        if SEGMENT_SELECT == "uniform":                 # no bias to the final segment
            return sorted(random.sample(range(n), MAX_TRAIN_SEGMENTS))
        return sorted(random.sample(range(n - 1), MAX_TRAIN_SEGMENTS - 1)) + [n - 1]

    def _apply_refunds(self, refunds) -> None:
        """turn rewards: the env shrank the penalties of earlier env turns; add each refund to the assistant turn
        that sent that env step."""
        for k, v in refunds or []:
            k = int(k)
            gi = self._step_gen[k] if 0 <= k < len(self._step_gen) else len(self._gen_rewards) - 1
            if 0 <= gi < len(self._gen_rewards):
                self._gen_rewards[gi] += float(v)

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination: bool = False) -> AgentState:
        # one turn = one command: cap the tokens of a single generation, so a runaway reply cannot eat the whole
        # response budget (and stall the batch at single-sequence decode speed)
        turn_cap = 0
        if MAX_TOKENS_PER_TURN:
            room = self.response_length - len(agent_data.response_mask)
            turn_cap = max(1, min(MAX_TOKENS_PER_TURN, room))
            sampling_params = {**sampling_params, "max_tokens": turn_cap}
        t_g0, n_prompt, n_resp0 = time.time(), len(agent_data.prompt_ids), len(agent_data.response_mask)
        self._cut_tokens = 0
        try:
            state = await await_active_timeout(super()._handle_generating_state(agent_data, sampling_params, ignore_termination),
                                               GEN_TIMEOUT_S)
            if TURN_REWARDS and len(agent_data.response_mask) > n_resp0:     # one assistant turn = one span of this segment
                self._spans.append([n_resp0, len(agent_data.response_mask), len(self._gen_rewards)])
                self._gen_rewards.append(0.0)
                self._gen_P.append(self._P_now)
            _dt = time.time() - t_g0
            if _dt > 30:
                self._parked_s += _dt - 30
            _trace(ev="gen", ep=getattr(self, "_trace_ep", None), t0=t_g0, t1=time.time(), ctx=n_prompt,
                   new_tokens=len(agent_data.response_ids or []), turn=agent_data.assistant_turns,
                   seg=len(self._segments), seg_resp=n_resp0)
        except asyncio.TimeoutError:
            logger.warning("chemlab: generation timed out after %.0f s awake (%.0f s wall); ending the episode",
                           GEN_TIMEOUT_S, time.time() - t_g0)
            self._ep_state["gen_timeout"] = True
            if not agent_data.response_mask:            # nothing generated since the last segment cut: that segment is final
                self._ep_state["use_last_segment"] = True
            return AgentState.TERMINATED
        hit_caps = (len(agent_data.response_mask) >= self.response_length
                    or (self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns)
                    or (self.max_user_turns and agent_data.user_turns >= self.max_user_turns))
        if state == AgentState.TERMINATED and not agent_data.tool_calls and not hit_caps:
            if turn_cap and turn_cap == MAX_TOKENS_PER_TURN and len(agent_data.response_ids or []) >= turn_cap:
                self._cut_tokens = turn_cap             # stopped at the per-turn cap, not by itself
            st = self._ep_state
            st["no_call_streak"] += 1
            st["no_call_total"] += 1
            if st["no_call_streak"] > self._ncs_limit:
                return AgentState.TERMINATED
            agent_data.tool_calls = [FunctionCall(name=NO_CALL, arguments="{}")]
            return AgentState.PROCESSING_TOOLS
        if agent_data.tool_calls:
            self._ep_state["no_call_streak"] = 0
        return state

    async def _handle_processing_tools_state(self, agent_data) -> AgentState:
        t_p0 = time.time()
        state = await super()._handle_processing_tools_state(agent_data)
        _trace(ev="tools", ep=getattr(self, "_trace_ep", None), t0=t_p0, t1=time.time())
        self._ep_state["assistant_turns"] = agent_data.assistant_turns
        if self._ep_state["done"]:
            return AgentState.TERMINATED
        # active time: wall time minus the part of generation calls beyond 30 s (with async/partial rollout a request can be
        # parked while the trainer updates; that pause must not count against the episode)
        cap = self._wall_cap
        if state == AgentState.GENERATING and cap and (time.monotonic() - self._t0 - self._parked_s) > cap:
            self._ep_state["wall_cap"] = True
            return AgentState.TERMINATED
        if state == AgentState.GENERATING and len(agent_data.response_mask) >= SEG_TOKENS:
            await self._cut_segment(agent_data)
        return state

    def _seg_model_tokens(self) -> int:
        return int(sum(sum(sg.response_mask) for sg in self._segments))

    async def _cut_segment(self, agent_data) -> None:
        """Close the current segment as one training sample and rebuild a compact context (see SEG_TOKENS)."""
        n = len(agent_data.response_mask)
        ids = agent_data.prompt_ids
        self._segments.append(AgentLoopOutput(
            prompt_ids=list(ids[: len(ids) - n]), response_ids=list(ids[len(ids) - n:]),
            response_mask=list(agent_data.response_mask),
            response_logprobs=list(agent_data.response_logprobs) if agent_data.response_logprobs else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=dict(agent_data.metrics), extra_fields=dict(agent_data.extra_fields)))
        self._seg_spans.append(self._spans)
        self._spans = []
        schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
        limit = self.rollout_config.prompt_length - 64
        keep_full, keep_stub, ref_chars = KEEP_FULL, KEEP_STUB, REF_MAX_CHARS
        while True:
            msgs = elide_messages(agent_data.messages, keep_full, keep_stub, ref_chars)
            prompt_ids = await self.loop.run_in_executor(
                None, lambda: self.continuous_token_builder.build_initial_tokens(msgs, tools=schemas))
            if len(prompt_ids) <= limit or (keep_full <= 1 and keep_stub <= 0 and ref_chars <= 0):
                break
            if ref_chars > 4000:                        # shrink the reference area first, then the turns
                ref_chars //= 2
            else:
                keep_full, keep_stub, ref_chars = max(1, keep_full // 2), keep_stub // 2, ref_chars // 2
        if len(prompt_ids) > limit:                     # task text + one turn still too long: cut the middle of the prompt
            prompt_ids = prompt_ids[: limit // 2] + prompt_ids[len(prompt_ids) - (limit - limit // 2):]
        _trace(ev="cut", ep=getattr(self, "_trace_ep", None), t=time.time(), seg=len(self._segments), old_ctx=len(ids),
               new_ctx=len(prompt_ids))
        agent_data.messages = msgs
        agent_data.prompt_ids = prompt_ids
        agent_data.response_mask = []
        agent_data.response_logprobs = []

    async def _call_tool(self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data) -> tuple[ToolResponse, float, dict]:
        ep = tools_kwargs["__ep__"]
        if self._ep_state["done"]:
            return ToolResponse(text="[the episode is over]"), 0.0, {}
        if tool_call.name == NO_CALL:
            action = {"name": "no tool call (reply with a bash or submit tool call)", "arguments": {}}
        else:
            self._ep_state["tool_calls"] += 1
            try:
                args = json.loads(tool_call.arguments) if tool_call.arguments else {}
            except (json.JSONDecodeError, TypeError):
                args = tool_call.arguments          # the env answers 'arguments are not valid JSON' (invalid action)
            action = {"name": tool_call.name, "arguments": args}
        t_e0 = time.time()
        r = await _ahttp("/step", {"ep": ep, "action": action})
        _trace(ev="env", ep=ep, t0=t_e0, t1=time.time(), env_wall=(r.get("info") or {}).get("wall_s"),
               exit=(r.get("info") or {}).get("exit"), obs_chars=len(r.get("obs") or ""))
        if "error" in r and "obs" not in r:
            raise RuntimeError("env server: %s" % r["error"])
        if TURN_REWARDS:
            if "turn_reward" not in r:
                raise RuntimeError("CHEMLAB_TURN_REWARDS=1 needs the env server with --turn-rewards")
            self._step_gen.append(len(self._gen_rewards) - 1)
            if self._gen_rewards:
                self._gen_rewards[-1] += float(r["turn_reward"])
                self._P_now = float(r.get("progress_score") or 0.0)
                self._gen_P[-1] = self._P_now
            self._apply_refunds(r.get("turn_refunds"))
        if GRADED:                                          # the env's turn number, for the stub and `chemlab history N`
            tn = (r.get("info") or {}).get("turn")
            for m in reversed(agent_data.messages):
                if m.get("role") == "assistant":
                    if tn is not None:
                        m["_turn_no"] = int(tn)
                    break
        if r.get("done"):
            self._ep_state["done"] = True
            self._ep_state["env_reward"] = r.get("reward")
        text = r["obs"]
        if tool_call.name == NO_CALL and CUT_REPLY_MSG and self._cut_tokens:
            foot = re.search(r"\[exit \d+ \| lab time [^\]]+\]\s*$", text)
            text = CUT_MSG % self._cut_tokens + ("\n" + foot.group(0).strip() if foot else "")
        if len(text) > self.max_tool_response_length:
            h = self.max_tool_response_length // 2
            text = text[:h] + "\n...(truncated)...\n" + text[-h:]
        return ToolResponse(text=text), 0.0, {}
