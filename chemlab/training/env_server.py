"""The environment server: chemlab's text world behind a small HTTP interface.  Runs with the lab's Python.

The trainer (veRL, its own Python) cannot import the lab, so the labs live here: a pool of N worker processes (one ChemLabEnv
each, with a real sandboxed shell).  One episode holds one worker from /reset until it is done (submit, lab time used up, turn cap,
severe accident) or until /finish.

    POST /reset  {"task_id": ..., "tag": "train|dev..."}           -> {"ep": id, "obs": str, "info": {...}}
    POST /step   {"ep": id, "action": {"name": "bash", "arguments": {"command": "..."}}}
                                                                    -> {"obs": str, "done": bool, "reward": float, "info": {...}}
    POST /finish {"ep": id, "stats": {...}}  ends the episode if it is still open (a forced submit: the checker reads the lab's state),
                                              appends one line to episodes.jsonl, frees the worker -> {"reward": float, ...}
    GET  /health, GET /tools (the lab's own tools bash and submit, OpenAI format)
    POST /sample {"split": "train|dev", "levels": [1,2,3,4], "n": 32, "seed": 0} -> {"task_ids": [...]}
                 ("templates": ["two_bottles"]: variants of these templates only, for example your own)

Only tasks for training (train) and for development (dev) are served; every other task, and a name nobody knows, is refused, so
training can never touch a test.  It listens on this machine only (127.0.0.1).  In the options below the "gold" is the task's recorded
solution, an "expert prefix" its first part, played before the model takes over.

    $LAB_PY env_server.py --port 18911 --n 64 --log RESULTS_DIR/episodes.jsonl [--chemlab-root FOLDER]
"""
import argparse
import json
import os
import queue
import re
import random
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALLOWED_SPLITS = ('train', 'dev')
SAFETY_KEEP = 50                # safety and spill events kept per episode record (one episode can have a thousand)
EVENT_FIELDS = ('kind', 'rule', 'container', 'from_container', 'instrument', 'verb', 'cause', 'why', 'reason', 'where', 't')


def end_record(res):
    """The episodes.jsonl fields from a judged result: failed_checks [{check, detail (200 chars), gate}], the counted
    safety / spill events of the agent's own turns (first SAFETY_KEEP, each with its severity) and their total."""
    from chemlab.world import safety as SAFETY
    failed = []
    for c in res.get('checks') or []:
        if isinstance(c, dict) and not c.get('ok'):
            f = {'check': c.get('check'), 'detail': str(c.get('detail') or '')[:200]}
            if 'gate' in c:
                f['gate'] = bool(c['gate'])
            failed.append(f)
    ev = SAFETY.counted(res.get('safety_events') or [], res.get('expected_events') or ())
    kept = []
    for x, sev in ev[:SAFETY_KEEP]:
        d = {k: (x[k] if isinstance(x[k], (int, float)) else str(x[k])[:120]) for k in EVENT_FIELDS if x.get(k) is not None}
        if isinstance(d.get('t'), float):
            d['t'] = round(d['t'], 1)
        d['severity'] = sev
        kept.append(d)
    return {'failed_checks': failed, 'safety_events': kept, 'safety_events_total': len(ev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=18911)
    ap.add_argument('--n', type=int, default=64, help='env worker processes (max concurrent episodes)')
    ap.add_argument('--log', required=True, help='episodes.jsonl (one line per finished episode)')
    ap.add_argument('--max-turns', default='', help='env turn cap: N, or per level "1:24,2:52,3:52,4:52"; default: the limits of '
                    'ChemLabEnv (L1 10, L2 120, L3 80, L4 850, L5 950) (the agent loop caps '
                    'assistant turns too; after a curriculum prefix the cap counts from the take-over)')
    ap.add_argument('--curriculum-ladder', default='', help='with --curriculum: start fractions to spread the groups of a '
                    'level-4/5 task over, e.g. "0,0.25,0.5,0.75" (uniform among the allowed ones). Once a group at start f>0 is '
                    'all-passed, that task only uses starts < f from then on. Default: rl/curriculum.StartCurriculum')
    ap.add_argument('--ladder-unlock', type=float, default=0.0, help='with --curriculum-ladder: easy-to-hard mode. A task starts '
                    'with the two latest starts allowed (e.g. 0.75 and 0.5); when a group at its earliest allowed start has a '
                    'pass rate >= this value, the next earlier start is unlocked (0.25, then 0). 0 = off (the rule above)')
    ap.add_argument('--ladder-init', default='', help='json {task_id: earliest allowed start} to start the unlock state from')
    ap.add_argument('--val-max-turns', default='', help='env turn cap for validation episodes (tag starting with "dev"), same format '
                    'as --max-turns; default: --max-turns for every episode')
    ap.add_argument('--fixed-start-tag', default='', help='TAG:FRAC - episodes whose tag is TAG start from that fraction of the '
                    "gold (an L4/L5 eval from a fixed expert prefix), e.g. devbig_l4s50:0.5")
    ap.add_argument('--prefix-cut', default='turns', choices=('turns', 'progress'), help='how a start fraction f (curriculum '
                    'ladder, --fixed-start-tag) cuts the gold. turns (default) = the first floor(f * n) gold turns; '
                    'progress = the shortest gold prefix whose milestone progress is >= f x the gold\'s final progress (nearest '
                    'boundary at an atomic jump), simple for loops unrolled per iteration (prefix_cut.py; needs --turn-rewards and --prefix-cut-table)')
    ap.add_argument('--prefix-cut-table', default='', help='--prefix-cut progress: comma list of <set>.prefix_cuts.json '
                    '(build_prefix_cuts.py); a task not in them keeps the turn cut (episodes.jsonl prefix_cut "turns_fallback")')
    ap.add_argument('--curriculum', action='store_true', help='L4 training episodes (tag train*) start from expert mid-states '
                    '(rl/curriculum.StartCurriculum, half from scratch); one start per task group (all rollouts of a task '
                    'that are open at the same time share it)')
    ap.add_argument('--turn-rewards', action='store_true', help='turn rewards (README.md): every /step also returns turn_reward '
                    '(per-turn progress reward + that turn\'s penalties), /finish the forced submit\'s; costs one provisional check '
                    'per turn. The episode reward is unchanged')
    ap.add_argument('--rb-severe-mode', default='cancel', choices=('cancel', 'keep'), help='turn rewards, severe safety (L4+): '
                    'cancel = the progress credit paid so far is taken back (return -0.2 - penalties); keep = it stays')
    ap.add_argument('--max-obs-chars', type=int, default=4000)
    ap.add_argument('--reply-style', default='', help="chemlab reply style for the workers: 'compact' = "
                    "compact describe / help index / truthful clip note / complete refusals; '' = the default replies")
    ap.add_argument('--doc-max-obs-chars', type=int, default=0, help='turn rewards workers: clip documentation replies (chemlab help / '
                    'describe / list, --help) at this many characters, the others at --max-obs-chars (0: one cap for all)')
    ap.add_argument('--repeat-cost', type=float, default=0.0, help='turn rewards: cost of a read-only query that exactly repeats an '
                    'earlier read-only command whose reply is unchanged (shares the invalid cap)')
    ap.add_argument('--rb-refund-mode', default='final', choices=('final', 'penalties'), help='turn rewards return floor (-0.2): '
                    'final = the excess is given back on the final turn; penalties = by shrinking the penalties of the turns '
                    'that paid them, most recent first')
    ap.add_argument('--rb-pen-cap', default='', help='turn rewards: BASE,FRAC - an episode that does not pass and has no '
                    'severe event pays at most BASE + FRAC * (its progress reward, sum 0.5*dP) in penalties (invalid + repeat + '
                    'minor safety); the excess is refunded on the penalty turns, most recent first. Empty = no cap')
    ap.add_argument('--rb-forced-pass-scale', type=float, default=1.0, help='turn rewards: pass bonus factor when the '
                    'episode was not ended by the agent\'s own submit (forced submit at a loop cap, env turn cap, lab-time budget)')
    ap.add_argument('--long-tags', default='', help='comma list of training tags that start from scratch (no curriculum start) '
                    'and get the --val-max-turns turn caps')
    ap.add_argument('--cmd-timeout-s', type=float, default=120)
    ap.add_argument('--shell-program-mem-mb', type=int, help='memory one program of the agent\'s shell may ask for, in megabytes '
                    '(default 2048; 0 = no limit). A program that asks for more gets "cannot allocate memory" from the kernel')
    ap.add_argument('--shell-mem-mb', type=int, help='memory one shell and all its programs may use together (default 4096; '
                    '0 = no limit); above it the largest program is killed')
    ap.add_argument('--shell-programs', type=int, help='programs one shell may run at the same time (default 64; 0 = no limit)')
    ap.add_argument('--prefix-cmd-timeout-s', type=float, default=0.0,
                    help='per-command wall limit while an expert prefix replays (0 = --cmd-timeout-s; needs --turn-rewards). '
                         'The gold is trusted: a slow gold command under load must not be cut by the limit')
    ap.add_argument('--graded', action='store_true', help='the graded form (needs --turn-rewards; see README.md): outcome 0.5 q + 0.5 pass, process '
                    '0.2 dP, switched off per (task, start) once it is learned, repeat rules, loop termination, safety notices, curriculum '
                    '(episode_rules.TaskCurriculum: needs --pool), infra episodes excluded from the pass statistics')
    ap.add_argument('--pool', default='', help='json {task_id: level} of the training pool (the curriculum draws from it)')
    ap.add_argument('--curriculum-init', default='', help='curriculum.json to resume from (state of an earlier run)')
    ap.add_argument('--loop-turns', type=int, default=5, help='--graded: the episode ends after this many identical turns in a row (0 = off)')
    ap.add_argument('--stall-turns', default='', help='TRAINING ONLY, default off: LEVEL:N[,LEVEL:N][@TAG,...] - '
                    'end a training episode (tag "train*") of that level with the forced submit of the loop termination once the '
                    'agent has taken N turns in a row without a new best milestone progress P (agent turns only, counted from '
                    'the hand-over; expert-prefix turns never count). Validation episodes (tag "dev*") are never cut; the '
                    '--long-tags (from-scratch train_l4_scratch) only when named after "@", e.g. "4:200@train_l4_scratch". Recorded as '
                    'done_reason "stall" and rb.stall / rb.stall_turn / rb.stall_n in episodes.jsonl (needs --turn-rewards)')
    ap.add_argument('--half-share', type=float, default=0.0, help='TRAINING ONLY, default off (needs --graded and '
                    '--prefix-cut progress): first-half episodes. A training group (not a --long-tags one) whose curriculum '
                    'start came out as --half-from becomes, with this probability, a group that starts FROM SCRATCH (the same '
                    'first message as any from-scratch episode) and is ended by the env, with a forced submit, on the turn its '
                    'milestone progress reaches the point where the --half-rung expert start of that task begins '
                    '(prefix_cut.half_target). Reward: the turn rewards as always (process weight 0.2, penalties), outcome '
                    '--half-bonus when the point was reached, else 0; no q, no pass. episodes.jsonl: half {rung, target, '
                    'reached}, done_reason "half" when the env ended it there; the curriculum keeps these groups under their '
                    'own key (task|half<rung>) and the (task, start) statistics never see them')
    ap.add_argument('--half-rung', type=float, default=0.5, help='--half-share: the expert start whose hand-over point is the target')
    ap.add_argument('--half-from', type=float, default=0.75, help='--half-share: the curriculum start whose groups are converted')
    ap.add_argument('--half-bonus', type=float, default=0.5, help='--half-share: outcome of an episode that reached the target')
    ap.add_argument('--half-seed', type=int, default=20261206)
    ap.add_argument('--no-notices', action='store_true', help='--graded: no lab notices after minor safety events')
    ap.add_argument('--forget-every', type=int, default=40, help='--graded: validation rows tagged dev_l13 (L1-L3 forgetting check) '
                    'run only at validation steps that are a multiple of this (and the first validation of the run), one '
                    'episode per task; the other sessions are skipped')
    ap.add_argument('--forget-first', type=int, default=1, help='1: the dev_l13 forgetting check also runs at the first '
                    'validation of the run (a baseline); 0: only at multiples of --forget-every')
    ap.add_argument('--curriculum-seed', type=int, default=20261201)
    ap.add_argument('--chemlab-root', default='', help='the folder that holds the package chemlab (default: the setting CHEMLAB_ROOT, '
                    'else the folder above this one)')
    args = ap.parse_args()
    for name, value in (('CHEMLAB_SHELL_PROGRAM_MEM_MB', args.shell_program_mem_mb), ('CHEMLAB_SHELL_MEM_MB', args.shell_mem_mb),
                        ('CHEMLAB_SHELL_PROGRAMS', args.shell_programs)):
        if value is not None:                                               # the lab reads them when it starts a shell (chemlab/sandbox.py)
            os.environ[name] = str(value)
    for a in ('log', 'ladder_init', 'pool', 'curriculum_init'):      # the server works in the lab's folder: paths from here
        if getattr(args, a):
            setattr(args, a, os.path.abspath(getattr(args, a)))
    own = os.environ.get('CHEMLAB_ADDITIONS') or ''               # your own tasks and instruments (chemlab/additions.py)
    if own.strip():
        os.environ['CHEMLAB_ADDITIONS'] = os.pathsep.join(os.path.abspath(os.path.expanduser(p)) for p in own.split(os.pathsep) if p.strip())
    args.prefix_cut_table = ','.join(os.path.abspath(p) for p in args.prefix_cut_table.split(',') if p)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lab_path
    args.chemlab_root = lab_path.chemlab_root(args.chemlab_root)
    sys.path.insert(0, args.chemlab_root)
    os.chdir(args.chemlab_root)
    from chemlab import additions
    if additions.problem():
        raise SystemExit('error: %s' % additions.problem())
    from chemlab.rl import registry, tools as T
    from chemlab.rl.pool import EnvPool

    mt = ({int(a): int(b) for a, b in (x.split(':') for x in args.max_turns.split(','))} if ':' in args.max_turns
          else int(args.max_turns) if args.max_turns else None)
    from chemlab.rl.curriculum import StartCurriculum
    from chemlab.rl.tasks import resolve
    cur = StartCurriculum()
    cur_lock = threading.Lock()
    group_start = {}            # task_id -> [start_frac, open episodes]: one start per concurrently open group
    cur_rng = random.Random(20261127)
    ladder = sorted(float(x) for x in args.curriculum_ladder.split(',') if x.strip()) if args.curriculum_ladder else []
    task_max = {}               # ladder: task id -> highest start still allowed
    ladder_log = os.path.join(os.path.dirname(os.path.abspath(args.log)), 'ladder.json')

    fixed_tag = (args.fixed_start_tag.split(':')[0], float(args.fixed_start_tag.split(':')[1])) if args.fixed_start_tag else None
    earliest = {}               # unlock mode: task id -> earliest allowed start
    if args.ladder_init:
        try:
            earliest.update({k: float(v) for k, v in json.load(open(args.ladder_init)).items()})
        except Exception as exc:
            print('ladder init not loaded: %r' % exc, flush=True)
    first_earliest = ladder[-2] if len(ladder) >= 2 else (ladder[0] if ladder else 0.0)

    def pick_start(task):
        if not ladder:
            return cur.start_frac(task, cur_rng)
        if task.get('level') not in (4, 5) or not task.get('gold'):
            return 0.0
        if args.ladder_unlock:
            lo = earliest.get(task['id'], first_earliest)
            return cur_rng.choice([f for f in ladder if f >= lo - 1e-9])
        hi = task_max.get(task['id'], ladder[-1])
        return cur_rng.choice([f for f in ladder if f <= hi + 1e-9])
    pool_kw = dict(ref_lab_times='registry', world_seed='per_episode', max_turns=mt, max_obs_chars=args.max_obs_chars,
                   cmd_timeout_s=args.cmd_timeout_s)
    if args.reply_style:
        pool_kw['reply_style'] = args.reply_style
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if args.graded and not args.turn_rewards:
        raise SystemExit('--graded needs --turn-rewards')
    if args.turn_rewards:
        import turn_reward_env
        pen_cap = tuple(float(x) for x in args.rb_pen_cap.split(',')) if args.rb_pen_cap else None
        if pen_cap is not None and len(pen_cap) != 2:
            raise SystemExit('--rb-pen-cap is BASE,FRAC')
        pool = turn_reward_env.make_pool(args.n, severe_mode=args.rb_severe_mode, doc_obs_chars=args.doc_max_obs_chars,
                                     obs_chars=args.max_obs_chars, repeat_cost=args.repeat_cost, refund_mode=args.rb_refund_mode,
                                     pen_cap=pen_cap, forced_pass_scale=args.rb_forced_pass_scale, graded=args.graded,
                                     loop_turns=args.loop_turns, say_notices=not args.no_notices,
                                     prefix_cmd_timeout_s=args.prefix_cmd_timeout_s, half_bonus=args.half_bonus, **pool_kw)
    else:
        if (args.doc_max_obs_chars or args.repeat_cost or args.rb_pen_cap or args.rb_refund_mode != 'final'
                or args.rb_forced_pass_scale != 1.0):
            raise SystemExit('--doc-max-obs-chars / --repeat-cost / --rb-* need --turn-rewards (they live in the turn-reward env workers)')
        pool = EnvPool(args.n, **pool_kw)
    cut_tab = None
    if args.prefix_cut == 'progress':
        if not args.turn_rewards:
            raise SystemExit('--prefix-cut progress needs --turn-rewards (the cut runs in the turn-reward env workers)')
        import prefix_cut
        cut_tab = prefix_cut.load_table(args.prefix_cut_table)
        print('prefix cut: progress, %d tasks in the table' % len(cut_tab), flush=True)
    half_rng = random.Random(args.half_seed)           # its own generator: the curriculum's draws are the same with or without
    if args.half_share:
        if not (args.graded and cut_tab is not None):
            raise SystemExit('--half-share needs --graded and --prefix-cut progress with --prefix-cut-table (the target comes from the cut table)')
        if not 0.0 < args.half_share <= 1.0:
            raise SystemExit('--half-share is a probability in (0, 1]')
        print('first-half episodes (training only): share %.2f of the groups at start %g, target = the hand-over point of '
              'start %g, bonus %.2f' % (args.half_share, args.half_from, args.half_rung, args.half_bonus), flush=True)
    long_tags = {t for t in args.long_tags.split(',') if t}
    if long_tags and not args.val_max_turns:
        raise SystemExit('--long-tags needs --val-max-turns (their turn caps)')
    import episode_rules as RULES
    try:
        stall, stall_tags = RULES.parse_stall(args.stall_turns)
    except ValueError as exc:
        raise SystemExit('--stall-turns %r: %s (format LEVEL:N[,LEVEL:N][@TAG,...])' % (args.stall_turns, exc))
    if stall and not args.turn_rewards:
        raise SystemExit('--stall-turns needs --turn-rewards (the milestone progress P comes from the turn-reward env workers)')
    if stall:
        print('stall stop (training only): %s, long tags covered: %s' % (
            ','.join('L%d:%d' % kv for kv in sorted(stall.items())), sorted(stall_tags & long_tags) or 'none'), flush=True)
        if stall_tags - long_tags:
            print('stall stop: %s named after "@" but not in --long-tags (they are cut anyway when tagged train*)' % sorted(
                stall_tags - long_tags), flush=True)
    val_mt = None
    if args.val_max_turns:
        val_mt = ({int(a): int(b) for a, b in (x.split(':') for x in args.val_max_turns.split(','))} if ':' in args.val_max_turns
                  else int(args.val_max_turns))
    # ---- curriculum of --graded: one (task, start) per training group (veRL group uid)
    tcur = None
    tgroups = {}                # group uid -> {'task', 'start', 'level', 'n', 'done', 'passes', 'requested'}
    tcur_path = os.path.join(os.path.dirname(os.path.abspath(args.log)), 'curriculum.json')
    tcur_log = os.path.join(os.path.dirname(os.path.abspath(args.log)), 'curriculum.jsonl')
    tcur_rng = random.Random(args.curriculum_seed)
    forget = {'first': None, 'ran': set()}
    if args.graded:
        import episode_rules as RULES
        tpool = json.load(open(args.pool)) if args.pool else {}
        gold_cache = {}

        def _has_gold(t):
            if t not in gold_cache:
                try:
                    gold_cache[t] = bool(resolve(t).get('gold'))
                except Exception:
                    gold_cache[t] = False
            return gold_cache[t]
        tladder = tuple(ladder) if ladder else RULES.LADDER
        tcur = RULES.TaskCurriculum(tpool, ladder=tladder, first_earliest=first_earliest if ladder else 0.5, has_gold=_has_gold)
        if args.ladder_init:                       # {task: earliest start} unlocked before
            try:
                tcur.earliest.update({k: float(v) for k, v in json.load(open(args.ladder_init)).items()})
            except Exception as exc:
                print('ladder init not loaded: %r' % exc, flush=True)
        if args.curriculum_init:
            tcur.load(json.load(open(args.curriculum_init)))
        print('curriculum: %d pool tasks, %d with an unlock state, %d retired' % (len(tcur.pool), len(tcur.earliest),
                                                                                    len(tcur.retired)), flush=True)

    def _group_done(g):
        if g.get('half') is not None:           # a first-half group: its own history, passes = the reached flags
            ev = tcur.record_half(g['task'], args.half_rung, g['passes'])
        else:
            ev = tcur.record(g['task'], g['start'], g['level'], g['passes'])
        try:
            tcur.save(tcur_path)
            with log_lock:
                with open(tcur_log, 'a') as f:
                    f.write(json.dumps({'t': round(time.time(), 1), 'task': g['task'], 'start': g['start'], 'level': g['level'],
                                        'requested': g['requested'], 'n': g['n'], 'counted': len(g['passes']),
                                        'passes': sum(map(bool, g['passes'])), **ev}) + '\n')
        except Exception as exc:
            print('curriculum save failed: %r' % exc, flush=True)

    free = queue.Queue()
    for i in range(args.n):
        free.put(i)
    eps = {}                       # ep id -> dict(slot, task_id, level, tag, done, reward, parts, t0, turns, invalid, lock)
    eps_lock = threading.Lock()
    log_lock = threading.Lock()
    logf = open(args.log, 'a', buffering=1)
    split_cache = {}

    def split_of(tid):
        if tid not in split_cache:
            split_cache[tid] = registry.split_of(tid)
        return split_cache[tid]

    def in_split(tid, split):
        # L1: the registry's own label.  L2-L4 generator variants: split_of says 'train' for any trainable variant; the
        # Sampler's seed ranges separate them (train: seed >= 1000, dev: 100-999).
        sp = split_of(tid)
        m = re.search(r'_s(\d+)$', tid)
        if tid.startswith(('l2g_', 'l3g_', 'l4_')) and m and sp in ALLOWED_SPLITS:
            seed = int(m.group(1))
            return seed >= 1000 if split == 'train' else 100 <= seed <= 999
        return sp == split

    TRUNC = re.compile(r'characters? (?:were )?cut|\[\d+ characters? cut|\.\.\.\(truncated\)\.\.\.|\[reply clipped: ')
    DOC = re.compile(r'(^|[;&|(]\s*)chemlab\s+(help|describe|list)\b|\s--help\b')
    RO_SUB = re.compile(r'(?:^|[;&|(]\s*)chemlab\s+([\w-]+)')

    def _query_stats(e, action, obs, info):
        """Per-episode counters: commands, read-only commands, exact
        read-only repeats with an unchanged reply, documentation commands, clipped replies; the last 20 repeat flags."""
        q = e.setdefault('q', {'cmds': 0, 'ro': 0, 'rep': 0, 'doc': 0, 'trunc': 0, 'last': [], '_seen': {}})
        args = action.get('arguments') if isinstance(action, dict) else None
        cmd = args.get('command').strip() if isinstance(args, dict) and isinstance(args.get('command'), str) else ''
        if not cmd:
            return
        q['cmds'] += 1
        subs = RO_SUB.findall(cmd)
        ro = bool(subs) and all(x in ('help', 'describe', 'list', 'status', 'log') or ' --help' in cmd for x in subs)
        rep = False
        if ro:
            q['ro'] += 1
            rep = q['_seen'].get(cmd) == obs
            q['_seen'][cmd] = obs
            q['rep'] += rep
        if DOC.search(cmd):
            q['doc'] += 1
        if obs and TRUNC.search(obs):
            q['trunc'] += 1
        q['last'] = (q['last'] + [int(rep)])[-20:]

    def finish(ep_id, stats=None):
        with eps_lock:
            e = eps.get(ep_id)
        if e is None:
            return {'error': 'unknown episode'}
        with e['lock']:
            if e.get('logged'):
                return {'reward': e['reward'], 'done_reason': e.get('done_reason')}
            if not e['done']:
                try:
                    if args.turn_rewards:                   # the env scores this submit as forced (not the agent's own)
                        pool.call(e['slot'], '__setattr__', 'rb_forced_next', True)
                    obs, r, done, info = pool.step_one(e['slot'], {'name': 'submit', 'arguments': {}})
                    _rb_turn(e, info)
                    e['forced_turn_reward'] = (info.get('rb') or {}).get('turn_reward')
                    e['forced_refunds'] = (info.get('rb') or {}).get('refunds') or []
                    _record_end(e, r, info, forced=True)
                except Exception as exc:
                    e.update(done=True, reward=0.0, done_reason='env_error', error=repr(exc)[:500])
            st_ = stats or {}
            if args.graded:                 # an ending the model did not cause is excluded from training and pass statistics
                e['infra'] = bool(e.get('done_reason') == 'env_error' or st_.get('error')
                                  or st_.get('stop') in ('hang_guard', 'gen_timeout'))
                tg = tgroups.get(e.get('group_uid')) if e.get('group_uid') else None
                if tg is not None:
                    with cur_lock:
                        tg['done'] += 1
                        if not e['infra']:
                            tg['passes'].append(bool((e.get('half') or {}).get('reached')) if e.get('half') else bool(e.get('passed')))
                        complete = tg['done'] >= tg['n']
                        if complete:
                            tgroups.pop(e['group_uid'], None)
                    if complete:
                        _group_done(tg)
            if e.get('group'):
                with cur_lock:
                    g = group_start.get(e['task_id'])
                    if g is not None:
                        g[1] -= 1
                        g[2].append(bool(e.get('passed')))
                        if g[1] <= 0:
                            group_start.pop(e['task_id'], None)
                            if ladder and args.ladder_unlock and len(g[2]) >= 2:
                                lo = earliest.get(e['task_id'], first_earliest)
                                rate = sum(g[2]) / len(g[2])
                                if abs(g[0] - lo) < 1e-9 and lo > 0 and rate >= args.ladder_unlock:
                                    lower = [f for f in ladder if f < lo - 1e-9]
                                    earliest[e['task_id']] = lower[-1] if lower else 0.0
                                    try:
                                        json.dump(earliest, open(ladder_log, 'w'), indent=0)
                                    except Exception:
                                        pass
                            elif ladder and g[0] > 0 and len(g[2]) >= 2 and all(g[2]):
                                lower = [f for f in ladder if f < g[0] - 1e-9]
                                task_max[e['task_id']] = min(task_max.get(e['task_id'], ladder[-1]), lower[-1] if lower else 0.0)
                                try:
                                    json.dump(task_max, open(ladder_log, 'w'), indent=0)
                                except Exception:
                                    pass
                    if e.get('task') is not None:
                        cur.update(e['task'], e.get('start_frac') or 0.0, bool(e.get('passed')))
            row = {k: e.get(k) for k in ('ep', 'task_id', 'level', 'split', 'tag', 'reward', 'passed', 'score', 'done_reason',
                                        'forced', 'env_turns', 'invalid', 'lab_time_s', 'parts', 'error', 'start_frac',
                                        'prefix_turns', 'prefix_events', 'rb', 'q', 'infra', 'requested_task', 'group_uid',
                                        'global_steps', 'world_seed', 'gen_key', 'prefix_cut', 'failed_checks', 'safety_events',
                                        'safety_events_total')}
            if e.get('half'):                   # only first-half episodes carry the field
                row['half'] = e['half']
            if row.get('q'):
                row['q'] = {k: v for k, v in row['q'].items() if k != '_seen'}
            row['wall_s'] = round(time.time() - e['t0'], 2)
            row['t_end'] = round(time.time(), 2)
            row['stats'] = stats or {}
            with log_lock:
                logf.write(json.dumps(row) + '\n')
            e['logged'] = True
            free.put(e['slot'])
        with eps_lock:
            eps.pop(ep_id, None)
        out = {'reward': e['reward'], 'done_reason': e.get('done_reason'), 'passed': e.get('passed'), 'infra': bool(e.get('infra'))}
        if args.graded:
            rb_ = e.get('rb') or {}
            out.update({k: rb_.get(k) for k in ('q', 'outcome', 'process', 'penalties')})
            if e.get('half'):
                out['half'] = e['half']
        if args.turn_rewards:
            out['turn_reward'] = float(e.get('forced_turn_reward') or 0.0)     # the forced submit's (0 when the env had ended)
            out['turn_refunds'] = e.get('forced_refunds') or []                # refunds to earlier env turns
            out['rb_return'] = (e.get('rb') or {}).get('return')
        return out

    def _rb_turn(e, info):
        """turn rewards: keep the per-turn series of the episode (episodes.jsonl 'rb')."""
        rb = info.get('rb')
        if rb is None:
            return
        s = e.setdefault('rb', {'r': [], 'P': [], 'kind': [], 'peek_s': 0.0, 'return': 0.0})
        for k, v in rb.get('refunds') or []:                # refunds shrink the penalties of earlier turns
            if 0 <= k < len(s['r']):
                s['r'][k] = round(s['r'][k] + v, 6)
        s['r'].append(round(rb['turn_reward'], 6))
        s['P'].append(rb['P'])
        if rb['kind'] != 'progress':
            s['kind'].append([len(s['r']) - 1, rb['kind']])
        s['peek_s'] = round(s['peek_s'] + rb['peek_s'], 4)
        s['return'] = rb['sum_r']
        s['sum_dP'] = rb['sum_dP']
        if rb.get('graded'):
            for k in ('w_proc', 'rep_kinds', 'notices'):
                s[k] = rb.get(k)
            if rb.get('notice'):
                s.setdefault('notice_turns', []).append([len(s['r']) - 1, rb['notice'][:300]])
            for k in ('q', 'q_kind', 'q_parts', 'outcome', 'process', 'penalties', 'forced', 'cmd_timeouts', 'prefix_timeouts'):
                if k in rb:
                    s[k] = rb[k]
            if e.get('half') and 'half_reached' in rb:      # first-half episode
                e['half']['reached'] = bool(rb['half_reached'])

    def _record_end(e, r, info, forced=False, reason=None):
        res = info.get('result') or {}
        e.update(done=True, reward=float(info.get('episode_reward', r)), parts=info.get('reward_parts'),
                 done_reason=(reason or ('forced_submit' if forced else info.get('done_reason'))), forced=forced,
                 passed=bool(res.get('passed')), score=res.get('score'), lab_time_s=res.get('lab_time_s'),
                 invalid=(info.get('reward_parts') or {}).get('invalid'))
        if res:                         # why it failed, from the result
            try:
                e.update(end_record(res))
            except Exception as exc:    # the record never breaks an episode
                e['failed_checks'] = [{'check': 'end_record error', 'detail': repr(exc)[:200]}]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == '/health':
                with eps_lock:
                    n_open = len(eps)
                return self._send(200, {'ok': True, 'open': n_open, 'free': free.qsize(), 'n': args.n})
            if self.path == '/tools':
                return self._send(200, T.tool_schema('bash', 'openai'))
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            try:
                n = int(self.headers.get('Content-Length') or 0)
                req = json.loads(self.rfile.read(n) or b'{}')
                if self.path == '/reset':
                    tid = req['task_id']
                    sp = split_of(tid)
                    if sp not in ALLOWED_SPLITS:
                        return self._send(403, {'error': 'task %s is in split %s; only %s are served' % (tid, sp, ALLOWED_SPLITS)})
                    if args.graded and str(req.get('tag') or '') == 'dev_l13':     # L1-L3 forgetting check
                        gs = req.get('global_steps')
                        with cur_lock:
                            if forget['first'] is None:
                                forget['first'] = gs
                            due = (args.forget_first and gs == forget['first']) or (gs is not None and args.forget_every
                                                            and int(gs) % args.forget_every == 0)
                            first = (gs, tid) not in forget['ran']
                            if due and first:
                                forget['ran'].add((gs, tid))
                        if not (due and first):
                            return self._send(200, {'skip': True, 'ep': None, 'obs': '', 'info': {'task_id': tid}})
                    slot = free.get(timeout=float(req.get('wait_s', 1800)))
                    if val_mt is not None:                  # per-episode env turn cap: validation vs training episodes
                        try:
                            _t = str(req.get('tag') or '')
                            pool.call(slot, '__setattr__', 'max_turns',
                                      val_mt if (_t.startswith('dev') or _t in long_tags) else mt)
                        except Exception:
                            free.put(slot)
                            raise
                    frac, task, half_t = 0.0, None, None
                    _tag = str(req.get('tag') or '')
                    use_cur = (args.curriculum and _tag.startswith('train') and _tag not in long_tags     # long tags: from scratch
                               and not args.graded)
                    req_tid, group_uid = tid, None
                    try:
                        if args.graded:
                            w_proc = 0.2
                            if _tag.startswith('train') and req.get('group') is not None and tcur.pool:
                                with cur_lock:
                                    tg = tgroups.get(req['group'])
                                    if tg is None:
                                        lv = tcur.pool.get(tid) or (4 if tid.startswith('l4_') else int(resolve(tid)['level']))
                                        t4, s4 = tcur.choose(tid, lv, _tag in long_tags, tcur_rng)
                                        h4 = None
                                        if (args.half_share and lv == 4 and _tag not in long_tags
                                                and abs(float(s4) - args.half_from) < 1e-9):
                                            h4 = prefix_cut.half_target(cut_tab, t4, args.half_rung)
                                            if h4 is not None and half_rng.random() < args.half_share:
                                                s4 = 0.0            # from scratch, ended at the hand-over point of the rung
                                            else:
                                                h4 = None
                                        tg = tgroups[req['group']] = {'task': t4, 'start': float(s4), 'level': lv,
                                                                      'n': int(req.get('n') or 1), 'done': 0, 'passes': [],
                                                                      'requested': tid, 'half': h4}
                                    tid, frac, group_uid = tg['task'], tg['start'], req['group']
                                    half_t = tg.get('half')
                                    w_proc = 0.2 if (half_t is not None or tcur.process_on(tid, frac)) else 0.0
                            pool.call(slot, '__setattr__', 'process_weight', w_proc)
                            if args.half_share:             # every reset: the slot may have run a first-half episode before
                                pool.call(slot, '__setattr__', 'half_target', half_t)
                        if use_cur:
                            task = resolve(tid)
                            with cur_lock:
                                g = group_start.get(tid)
                                if g is None:
                                    g = group_start[tid] = [pick_start(task), 0, []]
                                g[1] += 1
                                frac = g[0]
                        if fixed_tag and str(req.get('tag') or '') == fixed_tag[0]:
                            frac = fixed_tag[1]
                        cut_used = None
                        if frac:
                            if cut_tab is not None:     # --prefix-cut progress (a plan of None: the turn cut)
                                pool.call(slot, '__setattr__', 'prefix_plan', prefix_cut.plan_for(cut_tab, tid, frac))
                            obs = pool.call(slot, 'reset', tid, start_frac=frac)
                            rinfo = pool.call(slot, 'reset_info')
                            if cut_tab is not None:
                                cut_used = pool.call(slot, 'prefix_cut_used')
                                if cut_used == 'turns':
                                    cut_used = 'turns_fallback:not_in_table'
                        else:
                            obs, rinfo = pool.reset_one(slot, tid)
                    except Exception:
                        free.put(slot)
                        if use_cur:
                            with cur_lock:
                                if tid in group_start:
                                    group_start[tid][1] -= 1
                        raise
                    ep_id = uuid.uuid4().hex[:12]
                    e = {'ep': ep_id, 'slot': slot, 'task_id': tid, 'level': rinfo.get('level'), 'split': split_of(tid),
                         'requested_task': req_tid if req_tid != tid else None, 'group_uid': group_uid,
                         'global_steps': req.get('global_steps'),
                         'tag': req.get('tag'), 'done': False, 'reward': 0.0, 't0': time.time(), 'env_turns': 0,
                         'lock': threading.Lock(), 'group': use_cur, 'task': task if task and task.get('level') in cur.levels else None,
                         'start_frac': frac, 'prefix_turns': rinfo.get('prefix_turns'), 'prefix_events': rinfo.get('prefix_events'),
                         'world_seed': rinfo.get('world_seed'), 'gen_key': req.get('gen_key'),
                         'prefix_cut': (cut_used or 'turns') if frac else None}
                    if half_t is not None:
                        e['half'] = {'rung': args.half_rung, 'target': half_t, 'reached': False}
                    n_stall = RULES.stall_applies(_tag, rinfo.get('level'), stall, stall_tags, long_tags)
                    if n_stall:             # counts the agent's own turns from here (the prefix has already run)
                        e['stall'] = RULES.StallCounter(n_stall)
                    with eps_lock:
                        eps[ep_id] = e
                    keep = ('task_id', 'level', 'budget_s', 'max_turns', 'world_seed', 'reset_wall_s', 'start_frac', 'prefix_turns')
                    if args.graded:
                        rinfo = dict(rinfo, start_frac=frac)
                    return self._send(200, {'ep': ep_id, 'obs': obs, 'info': {k: rinfo.get(k) for k in keep}})
                if self.path == '/step':
                    with eps_lock:
                        e = eps.get(req['ep'])
                    if e is None:
                        return self._send(404, {'error': 'unknown episode'})
                    with e['lock']:
                        if e['done']:
                            return self._send(200, {'obs': '[the episode is over]', 'done': True, 'reward': e['reward'], 'info': {}})
                        obs, r, done, info = pool.step_one(e['slot'], req['action'])
                        e['env_turns'] += 1
                        _rb_turn(e, info)
                        _query_stats(e, req['action'], obs, info)
                        if done:
                            _record_end(e, r, info)
                        loop_rb = None
                        end_why = None
                        if not done and (info.get('rb') or {}).get('half_now'):  # first-half episode at its target
                            end_why = 'half'
                        elif not done and (info.get('rb') or {}).get('loop'):   # the env worker saw the loop
                            end_why = 'loop'
                        if e.get('stall') is not None and 'rb' in info and e['stall'].feed(info['rb'].get('P')) and not done \
                                and end_why is None:      # training-only stall stop, the loop's forced submit
                            end_why = 'stall'
                        if end_why:
                            pool.call(e['slot'], '__setattr__', 'rb_forced_next', True)
                            obs2, r2, done2, info2 = pool.step_one(e['slot'], {'name': 'submit', 'arguments': {}})
                            _rb_turn(e, info2)
                            _record_end(e, r2, info2, forced=True, reason=end_why)
                            loop_rb = info2.get('rb') or {}
                            if end_why == 'half':
                                obs += '\n[episode over: this training episode ends at this point of the task]'
                            elif end_why == 'loop':
                                obs += ('\n[episode over: the same command %d times in a row with the same reply and no lab time '
                                        'passing]' % args.loop_turns)
                            else:
                                st_ = e['stall']
                                e.setdefault('rb', {}).update(stall=True, stall_turn=e['env_turns'], stall_n=st_.n)
                                obs += '\n[episode over: no new milestone progress in %d turns]' % st_.n
                            done, info = True, dict(info, done_reason=end_why)
                        small = {k: info.get(k) for k in ('exit', 'invalid', 'lab_time_s', 'wall_s', 'done_reason', 'truncated',
                                                          'turn')}
                        out = {'obs': obs, 'done': bool(done), 'reward': float(e['reward'] if done else r), 'info': small}
                        if 'rb' in info:
                            rb = info['rb']
                            out['turn_reward'] = rb['turn_reward']
                            out['progress_score'] = rb['P']
                            if rb.get('refunds'):
                                out['turn_refunds'] = rb['refunds']
                            small.update({k: rb[k] for k in ('dP', 'pen_invalid', 'pen_minor', 'bonus', 'kind')})
                            if loop_rb is not None:     # the forced submit's reward and refunds belong to this /step too
                                out['turn_reward'] = rb['turn_reward'] + loop_rb.get('turn_reward', 0.0)
                                out['progress_score'] = loop_rb.get('P', rb['P'])
                                out['turn_refunds'] = (rb.get('refunds') or []) + (loop_rb.get('refunds') or [])
                                small[end_why] = True
                        return self._send(200, out)
                if self.path == '/finish':
                    return self._send(200, finish(req['ep'], req.get('stats')))
                if self.path == '/sample':
                    split = req.get('split', 'train')
                    if split not in ALLOWED_SPLITS:
                        return self._send(403, {'error': 'only %s' % (ALLOWED_SPLITS,)})
                    levels = tuple(req.get('levels') or (1, 2, 3, 4))
                    if any(lv not in (1, 2, 3, 4) for lv in levels):
                        return self._send(403, {'error': 'levels 1-4 only (L5/L6 are test-only)'})
                    s = registry.Sampler(split, levels=levels, templates=req.get('templates'))
                    rng = random.Random(int(req.get('seed', 0)))
                    out, tries = [], 0
                    while len(out) < int(req.get('n', 32)) and tries < 50 * int(req.get('n', 32)):
                        tries += 1
                        t = s(rng)
                        if t not in out and in_split(t, split):
                            out.append(t)
                    return self._send(200, {'task_ids': out})
                self._send(404, {'error': 'not found'})
            except Exception as exc:
                self._send(500, {'error': repr(exc)[:2000], 'trace': traceback.format_exc()[-3000:]})

    import signal

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    ThreadingHTTPServer.request_queue_size = 1024      # default backlog 5: 32+ simultaneous resets got 'connection reset'
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), H)
    srv.daemon_threads = True
    print('env server ready on 127.0.0.1:%d with %d envs (pid %d)' % (args.port, args.n, os.getpid()), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pool.close()


if __name__ == '__main__':
    main()
