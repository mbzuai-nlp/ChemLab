"""Turn rewards, trainer side: per-turn returns-to-go carried in rm_scores, and the advantage estimator
``chemlab_rtg`` that turns them into per-token advantages.

How the per-turn information reaches the estimator without a veRL change.  veRL's V1 trainer gives a custom estimator only
token_level_rewards (= rm_scores of each row; a row = one segment of an episode), response_mask and the group uid.  So the agent
loop writes rm_scores itself (TurnRewardOutput.as_dict in chemlab_agent_loop.py).  Layout of one row (every pair sums to zero):

  model-token runs (response_mask == 1) of turn t, s = first token, e = last token:
    * length >= 2: +d_t at s, -d_t at e                    d_t = G_t - G_0 (G_t = sum_{k>=t} r_k, G_0 = the episode return)
    * length >= 5: +(p_t + 1) at s+1, -(p_t + 1) at e-1    p_t = the progress P before the turn (P_{t-1}, P_0 = 0)
    * the episode's final row, first run of length >= 6: +FLAG at s+2, -FLAG at s+3 (the one row per episode in the group stats);
      if it has none, the first run of length 4-5 carries +FLAG at s+1, -FLAG at s+2 instead of its p
  observation tokens (mask 0) of the row, in order, Z[0], Z[1], ... (the last one is kept for G_0):
    * every row with >= 3 of them: +KEY, -KEY at Z[0], Z[1]       KEY in [16, 32): the episode's id (to leave itself out)
    * the final row, room permitting: +MAGIC, -MAGIC at Z[2], Z[3]; +K, -K at Z[4], Z[5]; then per record k:
      +(m_k + 1), -(m_k + 1), +G_k, -G_k                    the episode's progress curve (see aligned)
    * +G_0 on the last observation token (or the last token when the row has none)
So a row's rm_scores sum is G_0 (what veRL's score metrics and DAPO's group filter read).

Progress curve of an episode: its turns' pre-turn progress p_t; records (m_k, G_k) are the turns where the running maximum of p_t
rises (the first turn included): tau(p) = the first turn whose pre-turn progress >= p is the first record with m_k >= p, and
G(tau(p)) = its G_k.

Estimator (algorithm.adv_estimator: chemlab_rtg; env vars, set in configs/train.yaml):
    CHEMLAB_ADV_MODE   loo (configs/train.yaml) | aligned (default without a setting) | rtg | episode | mix
    CHEMLAB_ADV_LAMBDA mix weight lambda (default 1.0)
    CHEMLAB_ADV_EPS    1e-6;  CHEMLAB_ADV_TURN_STD_FLOOR 0.1;  CHEMLAB_ADV_P_TOL 1e-6
    mean, std over the group's episodes (one G_0 per episode: the flagged rows; a group without flags uses its rows)
    A_ep = (G_0 - mean) / (std + eps)                               (GRPO; 0 when std < 1e-6)
    scale = max(std + eps, floor)
    aligned: for turn t of episode i at pre-turn progress p:
             b_t = mean over the OTHER episodes j of the group with a turn at pre-turn progress >= p (within tol) of G_j(tau_j(p));
             A_t = (G_t - b_t) / scale; fewer than 2 such episodes (or no p / no episode id): A_t = A_ep (counted as fallback)
    rtg:     A_t = A_ep + (G_t - G_0) / scale       (= (G_t - mean) / (std + eps) when std >= floor)
    mix:     A_t = A_ep + lambda * (G_t - G_0) / scale
    episode: A_t = A_ep
    algorithm.norm_adv_by_std_in_grpo = false: no division anywhere.
    CHEMLAB_ADV_FALLBACK_SCALE: 'std' (default) - an aligned turn that falls back uses A_ep, divided by
             std + eps; 'turn' - it uses (G_0 - mean) / scale, the same scale as the aligned turns (no jump between the two).
    CHEMLAB_ADV_EPISODE_WEIGHT: '1' - every row's advantages are multiplied by 1 / (rows of its episode in this batch;
             episode = group uid + episode key), so an episode weighs the same in the token-mean loss however many segments it
             was cut into; default '0' (weight 1).  With no KL / entropy loss the PPO-clip loss is homogeneous of degree 1 in A
             (also its dual clip), so this is exactly a per-row loss weight.  A row without a key counts as its own episode.
    loo (configs/train.yaml): episode-level, leave-one-out baseline, batch-level std:
             d_i = G_0,i - mean of G_0 over the OTHER episodes of its group (0 for a group of one episode),
             A = d_i / max(std of d over every episode of the batch, CHEMLAB_ADV_TURN_STD_FLOOR) on every model token of
             every row of episode i (no progress alignment).  Episodes = the flagged rows (one per episode); a row without
             a flag takes the d of its episode (group uid + episode key) or, without a key, G_0 - group mean.
The last call's counts are in LAST_STATS (and printed once per call).
"""
import os
from collections import defaultdict

import torch

FLAG = 64.0          # powers of two / small exact values: the pairs cancel exactly in float sums
MAGIC = 7.5
ZERO_STD = 1e-6
LAST_STATS = {}


def runs(mask):
    """[(start, end_inclusive)] of the maximal runs of 1s in a 0/1 sequence."""
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def episode_key(seed):
    """A float32-exact id in [16, 32) from any hashable seed."""
    import zlib
    return 16.0 + (zlib.crc32(repr(seed).encode()) % (1 << 23)) / float(1 << 19)


def progress_curve(pre_p, g, tol=1e-6):
    """Records (m_k, G_k) from the turns' pre-turn progress and returns-to-go (see the module doc)."""
    out, top = [], None
    for p, x in zip(pre_p, g):
        if top is None or p > top + tol:
            out.append((float(p), float(x)))
            top = p
    return out


def encode_rm(response_mask, g0, spans, final, key=None, curve=None):
    """rm_scores (list of floats, len(response_mask)) of one row.  spans: [(start, end_exclusive, d[, p_pre])] per generated turn
    in this row's response coordinates; final: the episode's last row; key: episode_key(); curve: progress_curve() (final row)."""
    n = len(response_mask)
    rm = [0.0] * n
    if n == 0:
        return rm
    todo = []
    for sp in spans:
        s0, e0 = max(0, sp[0]), min(n, sp[1])
        for s, e in runs(response_mask[s0:e0]):
            todo.append((s + s0, e + s0, sp[2], sp[3] if len(sp) > 3 else None))
    flag_at = None                       # the final row's flag: the first run of >= 6 tokens, else one of 4-5 (that turn: no p)
    if final:
        flag_at = next((k for k, (s, e, _, _) in enumerate(todo) if e - s + 1 >= 6), None)
        if flag_at is None:
            flag_at = next((k for k, (s, e, _, _) in enumerate(todo) if e - s + 1 >= 4), None)
    for k, (s, e, d, p) in enumerate(todo):
        L = e - s + 1
        if L >= 2 and d:
            rm[s] += d
            rm[e] -= d
        if k == flag_at and L < 6:
            rm[s + 1] += FLAG
            rm[s + 2] -= FLAG
            continue
        if L >= 5 and p is not None:
            rm[s + 1] += p + 1.0
            rm[e - 1] -= p + 1.0
        if k == flag_at:
            rm[s + 2] += FLAG
            rm[s + 3] -= FLAG
    zeros = [i for i in range(n) if not response_mask[i]]
    if key is not None and len(zeros) >= 3:
        vals = [key]
        if final and curve is not None and len(zeros) >= 7 + 4 * len(curve):
            vals += [MAGIC, float(len(curve))]
            for m, gk in curve:
                vals += [m + 1.0, gk]
        for k, v in enumerate(vals):
            rm[zeros[2 * k]] += v
            rm[zeros[2 * k + 1]] -= v
    rm[zeros[-1] if zeros else n - 1] += g0
    return rm


def runs_t(mask):
    """runs() of a 1-d 0/1 tensor, vectorized."""
    m = (mask != 0).to(torch.int8)
    if m.numel() == 0:
        return []
    z = torch.zeros(1, dtype=torch.int8)
    starts = torch.nonzero((m - torch.cat([z, m[:-1]])) == 1).flatten().tolist()
    ends = torch.nonzero((m - torch.cat([m[1:], z])) == 1).flatten().tolist()
    return list(zip(starts, ends))


def _f32(x):
    return float(torch.tensor(x, dtype=torch.float32))


def decode_row(rm, mask):
    """dict(g0, final, key, curve, turns=[(s, e, G_t, p_pre or None)]) of one (possibly right-padded) row."""
    rm64 = rm.detach().double().cpu()
    mask = mask.detach().cpu()
    g0 = round(float(rm64.sum()), 6)
    final, turns = False, []
    for s, e in runs_t(mask):
        L = e - s + 1
        d = float(rm64[s]) if L >= 2 else 0.0
        p = None
        if L >= 5:
            v = float(rm64[s + 1]) - 1.0
            if -0.5 <= v <= 1.5:
                p = v
        if L >= 6 and abs(float(rm64[s + 2]) - FLAG) < 1e-3:
            final = True
        elif L >= 4 and abs(float(rm64[s + 1]) - FLAG) < 1e-3:
            final, p = True, None
        turns.append((s, e, g0 + d, p))
    zeros = torch.nonzero(mask == 0).flatten()
    key, curve = None, None
    if len(zeros) >= 3:
        z = rm64[zeros[: min(len(zeros), 4096)]]
        if 16.0 <= float(z[0]) < 32.0 and float(z[1]) == -float(z[0]):
            key = float(z[0])
            if len(z) >= 7 and float(z[2]) == MAGIC and float(z[3]) == -MAGIC:
                K = int(round(float(z[4])))
                if len(z) >= 6 + 4 * K:
                    curve = [(float(z[6 + 4 * k]) - 1.0, float(z[8 + 4 * k])) for k in range(K)]
    return {'g0': g0, 'final': final or curve is not None, 'key': key, 'curve': curve, 'turns': turns}


def settings(config=None):
    mode = os.environ.get('CHEMLAB_ADV_MODE', 'aligned').strip().lower()
    if mode not in ('aligned', 'rtg', 'episode', 'mix', 'loo'):
        raise ValueError('CHEMLAB_ADV_MODE must be aligned, rtg, episode, mix or loo, not %r' % mode)
    lam = {'rtg': 1.0, 'episode': 0.0, 'aligned': 1.0}.get(mode, float(os.environ.get('CHEMLAB_ADV_LAMBDA', '1.0')))
    eps = float(os.environ.get('CHEMLAB_ADV_EPS', '1e-6'))
    floor = float(os.environ.get('CHEMLAB_ADV_TURN_STD_FLOOR', '0.1'))
    tol = float(os.environ.get('CHEMLAB_ADV_P_TOL', '1e-6'))
    norm = True
    if config is not None:
        try:
            norm = bool(config.get('norm_adv_by_std_in_grpo', True))
        except Exception:                                                    # noqa: BLE001
            pass
    return mode, lam, eps, norm, floor, tol


def options():
    """(fallback_scale, episode_weight) from the env: see the module doc."""
    fb = os.environ.get('CHEMLAB_ADV_FALLBACK_SCALE', 'std').strip().lower()
    if fb not in ('std', 'turn'):
        raise ValueError('CHEMLAB_ADV_FALLBACK_SCALE must be std or turn, not %r' % fb)
    return fb, os.environ.get('CHEMLAB_ADV_EPISODE_WEIGHT', '0').strip() == '1'


def curve_value(curve, p, tol):
    """G_j(tau_j(p)) or None when the episode never stood at progress >= p."""
    for m, gk in curve:
        if m >= p - tol:
            return gk
    return None


def compute_rtg_advantage(token_level_rewards, response_mask, index, config=None, lam=None, eps=None, norm=None, floor=None,
                          mode=None, tol=None, fallback_scale=None, episode_weight=None, **_):
    """(advantages, returns), both [batch, response_len]; see the module doc."""
    mode0, lam0, eps0, norm0, floor0, tol0 = settings(config)
    fb0, ew0 = options()
    fallback_scale = fb0 if fallback_scale is None else fallback_scale
    episode_weight = ew0 if episode_weight is None else episode_weight
    mode = mode0 if mode is None else mode
    lam = ({'rtg': 1.0, 'episode': 0.0, 'aligned': 1.0}.get(mode, lam0)) if lam is None else lam
    eps = eps0 if eps is None else eps
    norm = norm0 if norm is None else norm
    floor = floor0 if floor is None else floor
    tol = tol0 if tol is None else tol
    bsz = token_level_rewards.shape[0]
    rows = [decode_row(token_level_rewards[i], response_mask[i]) for i in range(bsz)]
    if mode == 'loo':
        return _loo_advantage(rows, token_level_rewards, response_mask, index, floor, episode_weight)
    by_uid_final, by_uid_all, curves = defaultdict(list), defaultdict(list), defaultdict(dict)
    for i in range(bsz):
        r = rows[i]
        by_uid_all[index[i]].append(r['g0'])
        if r['final']:
            by_uid_final[index[i]].append(r['g0'])
        if r['curve'] is not None and r['key'] is not None:
            curves[index[i]][r['key']] = r['curve']
    stats = {}
    for uid, vals in by_uid_all.items():
        v = torch.tensor(by_uid_final.get(uid) or vals, dtype=torch.float64)
        mean = float(v.mean())
        std = float(v.std(unbiased=True)) if len(v) > 1 else 0.0       # torch.std as veRL's GRPO (unbiased)
        stats[uid] = (mean, std)
    adv = torch.zeros(token_level_rewards.shape, dtype=torch.float64)
    n_turns = n_fb = 0
    ep_rows = defaultdict(int)                       # rows of each episode (group uid, episode key) in this batch
    for i in range(bsz):
        if rows[i]['key'] is not None:
            ep_rows[(index[i], rows[i]['key'])] += 1
    weights = [1.0] * bsz
    for i in range(bsz):
        r = rows[i]
        if episode_weight and r['key'] is not None:
            weights[i] = 1.0 / ep_rows[(index[i], r['key'])]
        mean, std = stats[index[i]]
        if not norm:
            a_ep, scale = r['g0'] - mean, 1.0
        elif std < ZERO_STD:
            a_ep, scale = 0.0, (floor if floor > 0 else 1.0)
        else:
            a_ep, scale = (r['g0'] - mean) / (std + eps), max(std + eps, floor)
        a_fb = (r['g0'] - mean) / scale if (fallback_scale == 'turn' and norm and std >= ZERO_STD) else a_ep
        others = [c for k, c in curves[index[i]].items() if k != r['key']] if r['key'] is not None else None
        for s, e, g, p in r['turns']:
            n_turns += 1
            if mode == 'aligned':
                vals = [] if (others is None or p is None) else [x for x in (curve_value(c, p, tol) for c in others) if x is not None]
                if len(vals) >= 2:
                    a = (g - sum(vals) / len(vals)) / scale
                else:
                    a = a_fb
                    n_fb += 1
            else:
                a = a_ep + lam * (g - r['g0']) / scale
            adv[i, s:e + 1] = a * weights[i]
    LAST_STATS.clear()
    real = [w for i, w in enumerate(weights) if bool(response_mask[i].any())]
    LAST_STATS.update({'mode': mode, 'turns': n_turns, 'fallback': n_fb, 'rows': bsz,
                       'rows_with_curve': sum(1 for r in rows if r['curve'] is not None),
                       'fallback_scale': fallback_scale, 'episode_weight': bool(episode_weight), 'episodes': len(ep_rows),
                       'weight_min': min(real, default=1.0), 'weight_mean': sum(real) / max(1, len(real)),
                       'weight_sum': sum(real)})
    if mode == 'aligned':
        print('chemlab_rtg aligned: %d turns, %d fall back to the episode advantage (%.1f%%), %d rows, %d curves'
              % (n_turns, n_fb, 100.0 * n_fb / max(1, n_turns), bsz, LAST_STATS['rows_with_curve']), flush=True)
    if episode_weight:
        print('chemlab_rtg episode weights: %d rows with tokens, %d episodes, weight min %.4f mean %.4f sum %.2f (fallback scale %s)'
              % (len(real), len(ep_rows), LAST_STATS['weight_min'], LAST_STATS['weight_mean'], LAST_STATS['weight_sum'],
                 fallback_scale), flush=True)
    adv = adv.to(dtype=token_level_rewards.dtype, device=token_level_rewards.device)
    return adv, adv


def loo_scores(groups, floor):
    """groups: {uid: [G_0 of each episode]} -> ({uid: [d_i]}, scale) of the 'loo' estimator (see the module doc)."""
    d = {}
    for uid, v in groups.items():
        n = len(v)
        tot = sum(v)
        d[uid] = [(x - (tot - x) / (n - 1)) if n > 1 else 0.0 for x in v]
    allv = [x for v in d.values() for x in v]
    if len(allv) > 1:
        m = sum(allv) / len(allv)
        std = (sum((x - m) ** 2 for x in allv) / (len(allv) - 1)) ** 0.5
    else:
        std = 0.0
    return d, max(std, floor if floor > 0 else 1e-6)


def _loo_advantage(rows, token_level_rewards, response_mask, index, floor, episode_weight):
    bsz = len(rows)
    groups, owners = defaultdict(list), defaultdict(list)       # uid -> G_0 per episode; uid -> episode key per entry
    for i, r in enumerate(rows):
        if r['final']:
            groups[index[i]].append(r['g0'])
            owners[index[i]].append(r['key'])
    d, scale = loo_scores(groups, floor)
    by_key, gmean = {}, {}
    for uid, ks in owners.items():
        for k, x in zip(ks, d[uid]):
            if k is not None:
                by_key[(uid, k)] = x
        gmean[uid] = sum(groups[uid]) / len(groups[uid])
    ep_rows = defaultdict(int)
    for i in range(bsz):
        if rows[i]['key'] is not None:
            ep_rows[(index[i], rows[i]['key'])] += 1
    adv = torch.zeros(token_level_rewards.shape, dtype=torch.float64)
    n_turns = 0
    for i, r in enumerate(rows):
        if not r['turns']:
            continue
        x = by_key.get((index[i], r['key'])) if r['key'] is not None else None
        if x is None:
            x = (r['g0'] - gmean[index[i]]) if index[i] in gmean else 0.0
        w = 1.0 / ep_rows[(index[i], r['key'])] if (episode_weight and r['key'] is not None) else 1.0
        for s, e, _, _ in r['turns']:
            n_turns += 1
            adv[i, s:e + 1] = x / scale * w
    LAST_STATS.clear()
    LAST_STATS.update({'mode': 'loo', 'turns': n_turns, 'rows': bsz, 'episodes': sum(len(v) for v in groups.values()),
                       'groups': len(groups), 'scale': scale, 'episode_weight': bool(episode_weight)})
    print('chemlab_rtg loo: %d episodes in %d groups, %d rows, batch std scale %.4f' % (
        LAST_STATS['episodes'], len(groups), bsz, scale), flush=True)
    adv = adv.to(dtype=token_level_rewards.dtype, device=token_level_rewards.device)
    return adv, adv


def _register():
    try:
        from verl.trainer.ppo.core_algos import register_adv_est
    except Exception:                                                        # noqa: BLE001 - not in a veRL process
        return False
    register_adv_est('chemlab_rtg')(compute_rtg_advantage)
    return True


REGISTERED = _register()
