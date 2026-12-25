"""Turn rewards: every turn of an episode earns the progress it made.  Runs in the environment server's worker processes
(the lab's Python; nothing in chemlab is changed).  Two forms: the plain one below, and the graded one (env server --graded,
_step_graded), which configs/train.yaml uses and which README.md explains.

The plain form:

    r_t = w_partial * (P_t - P_{t-1})                  P_0 = 0, P_t = the task checker's gated partial score on the world after turn t
          - (invalid penalty paid at this turn)        exit 2 / no tool call / refused polling; same size + per-episode cap as reward.py
          - (minor safety penalty paid at this turn)   staged levels (L4+): same size + cap as reward.py
    final turn additionally: + w_pass * passed - time penalty (reward.py's, only when passed); P_T is the episode's own P
          (reward.py compute(): 'partial_blend' for L4+, 'partial' for L1-L3), so sum_t (P_t - P_{t-1}) == P_T exactly.
    severe safety (L4+; the env ends the episode at that turn): r_T = severe_reward (-0.2) - w_partial * P_{T-1} - penalties of that
          turn, i.e. the progress credit paid so far is taken back and the return is -0.2 - earlier penalties
          (severe_mode='keep': r_T = -0.2 - penalties, progress kept).
    L1-L3 safety event or spill (reward.py safety_zero: such an episode scores 0): at the first such turn the progress credit paid
          so far is taken back, later turns earn no progress and the final turn no pass bonus / time penalty; invalid penalties
          stay where they happened (the return is -invalid penalties, not exactly 0).
    return floor: an episode without a severe safety event never returns below severe_reward (-0.2); the turn
          penalties stay on their turns and the final turn gets back the excess, r_T += max(0, -0.2 - G_0), so the turn rewards
          still sum to G_0 = max(G_0, -0.2).  Severe episodes are unchanged (-0.2 minus the earlier penalties).

Three switches (class attributes, set by the env server; their defaults are the behaviour above):
    refund_mode 'penalties': the floor's give-back is paid by shrinking the penalties of the turns that incurred them, most
          recent first (only what is left goes on the final turn), so the return-to-go of the turns after the penalties is not
          raised; 'final' (default) = the final turn as above.
    pen_cap = (base, frac): an episode that does not pass (no pass bonus paid) and has no severe event pays at most
          base + frac * (its progress reward, sum_t w_partial * dP_t, >= 0) in penalties (invalid + repeat + minor safety); the
          excess is refunded the same way (most recent penalty turns first); None (default) = no cap.
    forced_pass_scale: the pass bonus is w_pass * this factor when the episode was not ended by the agent's own submit (a
          forced submit at the agent-loop caps: turn cap, wall cap, no-call limit, response cap; or the env's own turn cap or
          lab-time budget); 1.0 (default) = always the full bonus.
    Refunds to earlier turns come back in info['rb']['refunds'] as [[env turn index (0-based), amount], ...]; the agent loop adds
    each to the assistant turn of that env step, so the turn rewards still sum to G_0.

P_t uses the same functions as reward.compute (partial_credit / score_gain / progress_gain / gates_failed) on a provisional check
of the running lab (the checker, task['score'] and task['milestones'] - what common.judge runs - but no files written).
"""
import os
import re
import sys
import time

from chemlab.compile.tasks.common import Check, progress
from chemlab.rl import reward as R
from chemlab.rl.env import ChemLabEnv
from chemlab.world import safety as SAFETY


RETURN_FLOOR = float(R.RewardConfig().severe_reward)         # -0.2: the lowest return of an episode without a severe event


def blended_p(res, cfg, level):
    """P of a check result exactly as reward.compute derives it (before the pass bonus and the penalties)."""
    partial = R.partial_credit(res)
    if level not in tuple(cfg.staged_levels or ()):
        return partial
    gain = R.progress_gain(res)
    s_gain = R.score_gain(res, partial)
    g = cfg.gate_kappa ** R.gates_failed(res, s_gain)
    return g * (s_gain if gain is None else (1.0 - cfg.beta) * s_gain + cfg.beta * gain)


def peek_result(ep):
    """common.judge without the files and without stopping the lab: the checker, the score and the milestones on the lab as it
    stands, plus the start fields Episode.judge adds."""
    task, lab = ep.task, ep.lab
    c = Check(task, lab)
    try:
        task['check'](c)
    except Exception as exc:                                                 # noqa: BLE001 - as common.judge: a crash fails
        c.add('checker ran', False, '%s: %s' % (type(exc).__name__, exc))
    res = c.result()
    if task.get('score'):
        try:
            res['score'] = round(float(task['score'](c)), 6)
        except Exception:                                                    # noqa: BLE001
            res['score'] = 0.0
    if task.get('milestones'):
        try:
            res['progress'], res['milestones'] = progress(task['milestones'](c))
        except Exception:                                                    # noqa: BLE001
            res['progress'], res['milestones'] = 0.0, []
    res['level'] = task.get('level')
    res['progress_start'] = ep.progress_start
    res['score_start'] = ep.score_start
    return res


DOC_CMD = re.compile(r"(^|[;&|(]\s*)chemlab\s+(help|describe|list)\b|\s--help\b")
_CHEMLAB_SUB = re.compile(r"(?:^|[;&|(]\s*)chemlab\s+([\w-]+)")
READ_ONLY_SUBS = {'help', 'describe', 'list', 'status', 'log'}


def action_command(action):
    """The bash command text of an action ('' for anything else)."""
    if isinstance(action, dict):
        args = action.get('arguments', action.get('input'))
        if isinstance(args, dict) and isinstance(args.get('command'), str):
            return args['command'].strip()
    return ''


def is_doc_command(cmd):
    return bool(cmd) and bool(DOC_CMD.search(cmd))


def is_read_only_command(cmd):
    """Every chemlab call in the command is help / describe / list / status / log (or --help), and there is at least one."""
    if not cmd:
        return False
    subs = _CHEMLAB_SUB.findall(cmd)
    return bool(subs) and all(x in READ_ONLY_SUBS or ' --help' in cmd for x in subs)


TIMEOUT_NOTE = '[timed out after'      # Episode.step's note on a bash command stopped by the wall limit


class TurnRewardEnv(ChemLabEnv):
    """ChemLabEnv + turn rewards per turn: step() info gets 'rb' = {P, dP, turn_reward, pen_invalid, pen_minor, ...}.  The env's own
    episode reward (info['episode_reward']) is unchanged.
    Documentation replies (chemlab help / describe / list, --help) are clipped at
    doc_obs_chars, all other replies at obs_chars (when set); a read-only query that exactly repeats an earlier read-only command
    whose reply is unchanged costs repeat_cost (inside the invalid penalty's per-episode cap, never counted as invalid)."""
    severe_mode = 'cancel'
    doc_obs_chars = 0          # 0: the env's max_obs_chars for every reply
    obs_chars = 0
    repeat_cost = 0.0
    refund_mode = 'final'      # 'final' | 'penalties'
    pen_cap = None             # (base, frac) or None
    forced_pass_scale = 1.0
    rb_forced_next = False     # set by the env server right before its forced submit (/finish)
    graded = False             # True: _step_graded
    process_weight = 0.2       # graded: process reward weight of this episode (the env server sets 0 for an annealed (task, start))
    loop_turns = 5             # graded: the episode ends after this many identical turns (0 = off)
    say_notices = True         # graded: 'lab notice: ...' after a minor safety / spill event
    prefix_plan = None         # --prefix-cut progress: the env server's cut plan for the next reset (prefix_cut.py)
    prefix_cut_used = 'turns'

    half_target = None         # --half-share: the env server sets it before every reset; a number = this episode is a
    half_bonus = 0.5           # first-half episode (see _step_graded), None = a normal episode

    prefix_cmd_timeout_s = 0.0  # per-command wall limit while the expert prefix replays (0 = the env's cmd_timeout_s);
    prefix_timeouts = 0         # the gold is trusted, a slow gold command under load must not be cut

    def _run_prefix(self, task, frac):
        import prefix_cut
        old = self.ep.cmd_timeout_s
        if self.prefix_cmd_timeout_s:
            self.ep.cmd_timeout_s = float(self.prefix_cmd_timeout_s)
        try:
            turns, text = prefix_cut.run_prefix(self, task, frac, super()._run_prefix)
        finally:
            self.ep.cmd_timeout_s = old
        self.prefix_timeouts = sum(1 for t in turns if TIMEOUT_NOTE in (t.get('stderr') or ''))
        return turns, text

    def _cmd_timeouts(self):
        """Commands of the agent (after the prefix) that the per-command wall limit stopped."""
        try:
            turns = list(self.ep.turns)[int(getattr(self.ep, 'prefix_turns', 0) or 0):]
            return sum(1 for t in turns if TIMEOUT_NOTE in (t.get('stderr') or ''))
        except Exception:
            return None

    def reset(self, *a, **kw):
        self.prefix_timeouts = 0
        obs = super().reset(*a, **kw)
        self.rb_forced_next = False
        self._rb = {'P': 0.0, 'paid_inv': 0.0, 'paid_minor': 0.0, 'frozen': False, 'turns': 0, 'sum_r': 0.0, 'sum_dP': 0.0,
                    'peek_s': 0.0, 'n_repeat': 0, 'ro_seen': {}, 'paid_repeat': 0.0, 'pens': []}
        if self.graded:
            import episode_rules as RULES
            self._rb.update(rep=RULES.RepeatTracker(), loop=RULES.LoopDetector(self.loop_turns), rep_kinds={'ro': 0, 'refused': 0},
                            notices=0, q=None, w_proc=float(self.process_weight))
            if self.half_target is not None:        # a first-half episode (staged levels, from scratch)
                self._rb.update(half=float(self.half_target), half_reached=False)
        return obs

    def _counts(self):
        ev = SAFETY.counted(self.ep.events(), self.ep.task.get('expected_events') or ())
        severe = sum(1 for _, s in ev if s == 'severe')
        return self.ep.invalid_count(), len(ev) - severe, severe, len(ev)

    def step(self, action):
        if self.graded:
            return self._step_graded(action)
        cmd = action_command(action)
        if (self.doc_obs_chars or self.obs_chars) and self.ep is not None:
            cap = self.doc_obs_chars if (self.doc_obs_chars and is_doc_command(cmd)) else (self.obs_chars or self.max_obs_chars)
            self.ep.max_obs_chars = cap
        obs, reward, done, info = super().step(action)
        cfg, st, level = self.reward_cfg, self._rb, self.ep.task['level']
        for k, v in (('n_repeat', 0), ('ro_seen', {}), ('paid_repeat', 0.0), ('pens', [])):
            st.setdefault(k, v)
        repeat = False
        if cmd and is_read_only_command(cmd):
            prev = st['ro_seen'].get(cmd)
            repeat = prev is not None and prev == obs
            st['ro_seen'][cmd] = obs
        staged = level in tuple(cfg.staged_levels or ())
        n_inv, n_minor, n_severe, n_ev = self._counts()
        if repeat:
            st['n_repeat'] += 1
        # invalid commands and repeated read-only queries share one per-episode cap: total = min(cap, w_inv * n_inv +
        # repeat_cost * n_repeat); this turn pays the increase of the total (split for the logs: repeat part first)
        rep_raw = self.repeat_cost * st['n_repeat']
        total = min(cfg.invalid_cap, cfg.invalid_weight * n_inv + rep_raw)
        prev_total = st['paid_inv'] + st['paid_repeat']
        step_pen = max(0.0, total - prev_total)
        paid_rep_now = min(rep_raw, total)
        pen_rep = min(step_pen, max(0.0, paid_rep_now - st['paid_repeat']))
        pen_inv = step_pen - pen_rep
        st['paid_repeat'] += pen_rep
        st['paid_inv'] += pen_inv
        pen_minor = 0.0
        if staged:
            paid_minor = min(cfg.minor_cap, cfg.minor_weight * n_minor)
            pen_minor, st['paid_minor'] = paid_minor - st['paid_minor'], paid_minor
        t0 = time.monotonic()
        parts = info.get('reward_parts') if done else None
        if parts is not None:                                   # the episode's own P (after the task's 'after' hook)
            p_now = float(parts['partial_blend'] if parts.get('profile') == 'staged' else parts['partial'])
        else:
            p_now = blended_p(peek_result(self.ep), cfg, level)
        peek_s = time.monotonic() - t0
        st['peek_s'] += peek_s
        dP, bonus, kind = p_now - st['P'], 0.0, 'progress'
        if not staged and n_ev and cfg.safety_zero:            # L1-L3: an episode with a safety event or spill scores 0
            if not st['frozen']:
                dP, st['frozen'], kind = -st['P'], True, 'safety_zero'
            else:
                dP = 0.0
        elif staged and n_severe:                               # L4+: terminal severe reward (the env ends the episode here)
            kind = 'severe'
            bonus = float(cfg.severe_reward)
            if self.severe_mode == 'cancel':
                dP = -st['P']
        elif done and parts is not None:
            forced = bool(self.rb_forced_next) or info.get('done_reason') in ('turn_cap', 'time_budget')
            scale = float(self.forced_pass_scale) if forced else 1.0
            bonus = cfg.w_pass * float(parts['passed']) * scale - float(parts.get('time_penalty') or 0.0)
        st['P'] = p_now
        turn = st['turns']
        pen_now = pen_inv + pen_minor + pen_rep
        if pen_now > 0:
            st['pens'].append([turn, pen_now])                 # what each turn paid (refundable, most recent first)
        r = cfg.w_partial * dP + bonus - pen_now
        floor_add, refunds, cap_refund = 0.0, {}, 0.0
        severe_end = staged and n_severe

        def refund(amount):
            """Shrink the penalties of the turns that paid them, most recent first; returns what could not be placed."""
            for rec in reversed(st['pens']):
                if amount <= 1e-12:
                    break
                take = min(rec[1], amount)
                if take > 0:
                    rec[1] -= take
                    refunds[rec[0]] = refunds.get(rec[0], 0.0) + take
                    amount -= take
            return max(0.0, amount)

        if done and not severe_end and self.pen_cap is not None:   # penalty cap for episodes that do not pass
            passed_bonus = parts is not None and bool(parts.get('passed')) and kind == 'progress' and not st['frozen']
            if not passed_bonus:
                prog = max(0.0, cfg.w_partial * (st['sum_dP'] + dP))
                cap = float(self.pen_cap[0]) + float(self.pen_cap[1]) * prog
                paid = sum(x[1] for x in st['pens'])
                if paid > cap + 1e-12:
                    cap_refund = paid - cap
                    left = refund(cap_refund)
                    cap_refund -= left
                    kind = 'pen_cap'
        if done and not severe_end:                             # without a severe event G_0 >= severe_reward (-0.2)
            g_before = st['sum_r'] + r + sum(refunds.values())
            if g_before < RETURN_FLOOR:
                need = RETURN_FLOOR - g_before
                if self.refund_mode == 'penalties':             # shrink the penalties where they were paid
                    floor_add = refund(need)                    # (only a remainder goes on the final turn)
                else:                                           # the excess is given back on the final turn
                    floor_add = need
                r += floor_add
                kind = 'floor'
        r += refunds.pop(turn, 0.0)                             # this turn's own refund is part of its reward
        earlier = sorted([k, v] for k, v in refunds.items() if v > 0)
        st['turns'] += 1
        st['sum_r'] += r + sum(v for _, v in earlier)
        st['sum_dP'] += dP
        info['rb'] = {'P': p_now, 'dP': dP, 'turn_reward': r, 'pen_invalid': round(pen_inv, 6),
                      'pen_minor': round(pen_minor, 6), 'pen_repeat': round(pen_rep, 6), 'repeat': repeat,
                      'n_repeat': st['n_repeat'], 'paid_repeat': round(st['paid_repeat'], 6),
                      'bonus': round(bonus, 6), 'floor_add': round(floor_add, 6), 'kind': kind, 'peek_s': round(peek_s, 5),
                      'sum_r': st['sum_r'], 'sum_dP': st['sum_dP'], 'frozen': st['frozen'], 'n_invalid': n_inv,
                      'n_minor': n_minor, 'n_severe': n_severe, 'refunds': earlier, 'cap_refund': round(cap_refund, 6),
                      'turn': turn}
        return obs, reward, done, info

    # ------------------------------------------------------------------ the graded form
    def _step_graded(self, action):
        """Turn reward of the graded form:
            r_t = w_proc * (P_t - P_{t-1}) - penalties of the turn
            final turn: + 0.5 q + 0.5 pass (x forced_pass_scale on a forced ending) - time penalty (only when passed)
        L4+ only: P = milestone progress gain (the score gain when the task has no milestones), w_proc = 0.2 or 0 when the
        env server annealed this (task, start); q = quality.grade on the world's truth.  Severe event: -0.2, the process
        credit taken back.  L1-L3: the plain form (0.5 partial as dP + 0.5 pass; safety -> 0).
        Penalties: invalid 0.01 (cap 0.1 shared with repeats), repeat 0.005 for two kinds only (episode_rules.RepeatTracker),
        minor safety 0.05 (cap 0.15); failed episodes capped (pen_cap) and the floor refunded on the penalty turns (refund_mode).
        Minor safety / spill events of the turn append a 'lab notice' line to the reply; LoopDetector sets rb['loop'] (the env
        server then ends the episode with a forced submit).
        First-half episode (env server --half-share) (half_target set before the reset, L4+, from scratch): the
        turn rewards are the same, rb['half_now'] is set on the turn whose P reaches the target (the env server then ends the
        episode with a forced submit) and the final turn pays half_bonus when the target was reached, else 0, in place of
        0.5 q + 0.5 pass and the time penalty (the task is not finished: nothing is graded).  An episode that reached the
        target pays its penalties in full, like one that passed (no pen_cap).  A severe event is as in a normal episode."""
        import episode_rules as RULES
        cmd = action_command(action)
        if (self.doc_obs_chars or self.obs_chars) and self.ep is not None:
            cap = self.doc_obs_chars if (self.doc_obs_chars and is_doc_command(cmd)) else (self.obs_chars or self.max_obs_chars)
            self.ep.max_obs_chars = cap
        n_ev0 = len(self.ep.events()) if self.ep is not None else 0
        obs, reward, done, info = ChemLabEnv.step(self, action)
        cfg, st, level = self.reward_cfg, self._rb, self.ep.task['level']
        staged = level in tuple(cfg.staged_levels or ())
        expected = self.ep.task.get('expected_events') or ()
        rk = st['rep'].repeat_kind(cmd, obs, info.get('exit'))
        loop = (not done) and st['loop'].feed(cmd, obs, info.get('dt_lab_s'))
        new_minor = [e for e, sev in SAFETY.counted(self.ep.events()[n_ev0:], expected) if sev == 'minor']
        notice = ''
        if new_minor and self.say_notices:
            notice = RULES.safety_notice(new_minor, SAFETY.MINOR)
            obs = obs.rstrip('\n') + '\n' + notice
            st['notices'] += len(new_minor)
        n_inv, n_minor, n_severe, n_ev = self._counts()
        if rk:
            st['n_repeat'] += 1
            st['rep_kinds'][rk] += 1
        rep_raw = self.repeat_cost * st['n_repeat']
        total = min(cfg.invalid_cap, cfg.invalid_weight * n_inv + rep_raw)
        step_pen = max(0.0, total - (st['paid_inv'] + st['paid_repeat']))
        pen_rep = min(step_pen, max(0.0, min(rep_raw, total) - st['paid_repeat']))
        pen_inv = step_pen - pen_rep
        st['paid_repeat'] += pen_rep
        st['paid_inv'] += pen_inv
        pen_minor = 0.0
        if staged:
            paid_minor = min(cfg.minor_cap, cfg.minor_weight * n_minor)
            pen_minor, st['paid_minor'] = paid_minor - st['paid_minor'], paid_minor
        t0 = time.monotonic()
        parts = info.get('reward_parts') if done else None
        if staged:
            w = st['w_proc']
            if parts is not None:
                g = parts.get('progress_gain')
                p_now = float(g if g is not None else parts.get('score_gain') or 0.0)
            else:
                res = peek_result(self.ep)
                g = R.progress_gain(res)
                p_now = float(g if g is not None else R.score_gain(res, R.partial_credit(res)))
        else:
            w = cfg.w_partial
            p_now = float(parts['partial']) if parts is not None else blended_p(peek_result(self.ep), cfg, level)
        peek_s = time.monotonic() - t0
        st['peek_s'] += peek_s
        dP, bonus, kind, out_q = p_now - st['P'], 0.0, 'progress', None
        forced = False
        half = st.get('half') if staged else None
        half_now = False
        if half is not None and not st['half_reached'] and p_now >= half - 1e-9 and not n_severe:
            st['half_reached'] = half_now = True
        if not staged and n_ev and cfg.safety_zero:
            if not st['frozen']:
                dP, st['frozen'], kind = -st['P'], True, 'safety_zero'
            else:
                dP = 0.0
        elif staged and n_severe:
            kind, bonus = 'severe', float(cfg.severe_reward)
            if self.severe_mode == 'cancel':
                dP = -st['P']
        elif done and parts is not None:
            forced = bool(self.rb_forced_next) or info.get('done_reason') in ('turn_cap', 'time_budget')
            scale = float(self.forced_pass_scale) if forced else 1.0
            if half is not None:                                             # reached the hand-over point or not
                st['q'] = {'q': None, 'kind': 'half', 'parts': {'target': half, 'reached': bool(st['half_reached'])}}
                out_q = bonus = float(self.half_bonus) if st['half_reached'] else 0.0
            elif staged:
                try:
                    import quality
                    qg = quality.grade(self.ep.task, self.ep.lab)
                except Exception as exc:                                     # noqa: BLE001
                    qg = {'q': None, 'kind': 'error', 'parts': {'error': repr(exc)[:200]}}
                if qg is None:                                               # no adapter: the task's own score
                    qg = {'q': float(parts.get('partial') or 0.0), 'kind': 'score_fallback', 'parts': {}}
                st['q'] = qg
                out_q = RULES.outcome(qg.get('q'), bool(parts['passed']), forced, scale)
                bonus = out_q - float(parts.get('time_penalty') or 0.0)
            else:
                bonus = cfg.w_pass * float(parts['passed']) * scale - float(parts.get('time_penalty') or 0.0)
        st['P'] = p_now
        turn = st['turns']
        pen_now = pen_inv + pen_minor + pen_rep
        if pen_now > 0:
            st['pens'].append([turn, pen_now])
        r = w * dP + bonus - pen_now
        floor_add, refunds, cap_refund = 0.0, {}, 0.0
        severe_end = staged and n_severe

        def refund(amount):
            for rec in reversed(st['pens']):
                if amount <= 1e-12:
                    break
                take = min(rec[1], amount)
                if take > 0:
                    rec[1] -= take
                    refunds[rec[0]] = refunds.get(rec[0], 0.0) + take
                    amount -= take
            return max(0.0, amount)

        if done and not severe_end and self.pen_cap is not None:
            ok_end = bool(st['half_reached']) if half is not None else (parts is not None and bool(parts.get('passed')))
            if not (ok_end and kind == 'progress' and not st['frozen']):
                prog = max(0.0, w * (st['sum_dP'] + dP))
                cap = float(self.pen_cap[0]) + float(self.pen_cap[1]) * prog
                paid = sum(x[1] for x in st['pens'])
                if paid > cap + 1e-12:
                    cap_refund = paid - cap
                    cap_refund -= refund(cap_refund)
                    kind = 'pen_cap'
        if done and not severe_end:
            g_before = st['sum_r'] + r + sum(refunds.values())
            if g_before < RETURN_FLOOR:
                need = RETURN_FLOOR - g_before
                floor_add = refund(need) if self.refund_mode == 'penalties' else need
                r += floor_add
                kind = 'floor'
        r += refunds.pop(turn, 0.0)
        earlier = sorted([k, v] for k, v in refunds.items() if v > 0)
        st['turns'] += 1
        st['sum_r'] += r + sum(v for _, v in earlier)
        st['sum_dP'] += dP
        info['rb'] = {'P': p_now, 'dP': dP, 'turn_reward': r, 'pen_invalid': round(pen_inv, 6),
                      'pen_minor': round(pen_minor, 6), 'pen_repeat': round(pen_rep, 6), 'repeat': rk,
                      'n_repeat': st['n_repeat'], 'paid_repeat': round(st['paid_repeat'], 6),
                      'bonus': round(bonus, 6), 'floor_add': round(floor_add, 6), 'kind': kind, 'peek_s': round(peek_s, 5),
                      'sum_r': st['sum_r'], 'sum_dP': st['sum_dP'], 'frozen': st['frozen'], 'n_invalid': n_inv,
                      'n_minor': n_minor, 'n_severe': n_severe, 'refunds': earlier, 'cap_refund': round(cap_refund, 6),
                      'turn': turn, 'graded': True, 'w_proc': w, 'loop': bool(loop), 'notice': notice,
                      'rep_kinds': dict(st['rep_kinds']), 'notices': st['notices']}
        if half is not None:
            info['rb'].update(half_target=half, half_reached=bool(st['half_reached']), half_now=bool(half_now and not done))
        if done:
            info['rb'].update(cmd_timeouts=self._cmd_timeouts(), prefix_timeouts=int(self.prefix_timeouts or 0))
            info['rb'].update(q=(st.get('q') or {}).get('q'), q_kind=(st.get('q') or {}).get('kind'),
                              q_parts=(st.get('q') or {}).get('parts'), outcome=out_q, forced=forced,
                              process=round(w * st['sum_dP'], 6) if staged else None,
                              penalties=round(st['paid_inv'] + st['paid_repeat'] + st['paid_minor'], 6))
        return obs, reward, done, info


def episode_return_of(parts, cfg=None, severe_mode='cancel', repeat_paid=0.0, pen_cap=None, forced=False, forced_pass_scale=1.0):
    """What sum_t r_t must equal for an episode judged with `parts` (reward.compute's parts): the reference of the tests.
    repeat_paid: the repeat-query costs the episode paid (info['rb']['paid_repeat']), which share the invalid cap.
    pen_cap / forced / forced_pass_scale: as in the module doc."""
    cfg = cfg or R.RewardConfig()
    i_pen, m_pen = float(parts['invalid_penalty']), float(parts.get('minor_penalty') or 0.0)
    i_pen = min(cfg.invalid_cap, i_pen + float(repeat_paid))
    floor = float(cfg.severe_reward)                           # no severe event -> G_0 >= -0.2
    w_pass = cfg.w_pass * (forced_pass_scale if forced else 1.0)

    def capped(pen, prog, passed):
        return pen if (pen_cap is None or passed) else min(pen, pen_cap[0] + pen_cap[1] * max(0.0, prog))
    if parts['profile'] == 'simple':
        if parts['safety'] and cfg.safety_zero:
            return max(floor, -capped(i_pen, 0.0, False))
        prog = cfg.w_partial * parts['partial']
        return max(floor, w_pass * parts['passed'] + prog - parts['time_penalty'] - capped(i_pen, prog, bool(parts['passed'])))
    if parts['severe']:
        return cfg.severe_reward - i_pen - m_pen + (cfg.w_partial * parts['partial_blend'] if severe_mode == 'keep' else 0.0)
    prog = cfg.w_partial * parts['partial_blend']
    return max(floor, w_pass * parts['passed'] + prog - parts['time_penalty'] - capped(i_pen + m_pen, prog, bool(parts['passed'])))


def _worker(conn, env_kwargs):
    """chemlab.rl.pool._worker with TurnRewardEnv in place of ChemLabEnv (patched in this worker process only)."""
    severe_mode = env_kwargs.pop('rb_severe_mode', 'cancel')
    TurnRewardEnv.doc_obs_chars = int(env_kwargs.pop('rb_doc_obs_chars', 0) or 0)
    TurnRewardEnv.obs_chars = int(env_kwargs.pop('rb_obs_chars', 0) or 0)
    TurnRewardEnv.repeat_cost = float(env_kwargs.pop('rb_repeat_cost', 0.0) or 0.0)
    TurnRewardEnv.refund_mode = env_kwargs.pop('rb_refund_mode', 'final') or 'final'
    TurnRewardEnv.pen_cap = env_kwargs.pop('rb_pen_cap', None)
    TurnRewardEnv.forced_pass_scale = float(env_kwargs.pop('rb_forced_pass_scale', 1.0) or 1.0)
    TurnRewardEnv.graded = bool(env_kwargs.pop('rb_graded', False))
    TurnRewardEnv.loop_turns = int(env_kwargs.pop('rb_loop_turns', 5))
    TurnRewardEnv.say_notices = bool(env_kwargs.pop('rb_say_notices', True))
    TurnRewardEnv.prefix_cmd_timeout_s = float(env_kwargs.pop('rb_prefix_cmd_timeout_s', 0.0) or 0.0)
    TurnRewardEnv.half_bonus = float(env_kwargs.pop('rb_half_bonus', 0.5))
    if TurnRewardEnv.graded:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import chemlab.rl.env as E
    TurnRewardEnv.severe_mode = severe_mode
    E.ChemLabEnv = TurnRewardEnv
    from chemlab.rl import pool as P
    P._worker(conn, env_kwargs)


def make_pool(n, severe_mode='cancel', doc_obs_chars=0, obs_chars=0, repeat_cost=0.0, refund_mode='final', pen_cap=None,
              forced_pass_scale=1.0, graded=False, loop_turns=5, say_notices=True, prefix_cmd_timeout_s=0.0, half_bonus=0.5,
              **env_kwargs):
    """An EnvPool whose workers run TurnRewardEnv."""
    from chemlab.rl.pool import EnvPool

    class TurnRewardPool(EnvPool):
        def _spawn(self, i, wait=True):
            parent, child = self.ctx.Pipe()
            kw = dict(self.env_kwargs, rb_severe_mode=severe_mode, rb_doc_obs_chars=doc_obs_chars, rb_obs_chars=obs_chars,
                      rb_repeat_cost=repeat_cost, rb_refund_mode=refund_mode, rb_pen_cap=pen_cap,
                      rb_forced_pass_scale=forced_pass_scale, rb_graded=graded, rb_loop_turns=loop_turns, rb_say_notices=say_notices,
                      rb_prefix_cmd_timeout_s=prefix_cmd_timeout_s, rb_half_bonus=half_bonus)
            if kw.get('world_seed') == 'per_episode':
                kw['world_seed_base'] = '%s:%d' % (kw.get('world_seed_base'), i)
            p = self.ctx.Process(target=_worker, args=(child, kw), daemon=True, name='chemlab-env-%d' % i)
            p.start()
            child.close()
            self.procs[i], self.conns[i] = p, parent
            if wait:
                self._wait_ready(i)

    return TurnRewardPool(n, **env_kwargs)
