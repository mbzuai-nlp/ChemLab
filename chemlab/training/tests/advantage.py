"""The estimator chemlab_rtg on made-up groups, through veRL's own entry point, with rm_scores written by the agent loop's class.   $VERL_PY tests/advantage.py"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('VERL_USE_EXTERNAL_MODULES', 'turn_reward_adv'); os.environ['CHEMLAB_ADV_TURN_STD_FLOOR'] = os.environ.get('FLOOR', '0')
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
import turn_reward_adv as RA
from chemlab_agent_loop import TurnRewardOutput
assert 'chemlab_rtg' in core_algos.ADV_ESTIMATOR_REGISTRY
ok = True

def seg(turn_lens, obs_len=3, trailing_obs=True):
    """response_mask of a segment: runs of model tokens with obs tokens between; spans per turn."""
    mask, spans = [], []
    for k, L in enumerate(turn_lens):
        s = len(mask); mask += [1] * L; spans.append((s, len(mask)))
        if k < len(turn_lens) - 1 or trailing_obs:
            mask += [0] * obs_len
    return mask, spans

def episode_rows(turn_rewards, seg_turns, trailing_last=True, lens=None):
    """rows (AgentLoopOutput -> as_dict) of one episode: turn_rewards per turn, seg_turns = turns per segment."""
    g = np.cumsum(np.array(turn_rewards)[::-1])[::-1]
    g0 = float(g[0])
    rows, t = [], 0
    for si, n in enumerate(seg_turns):
        final = si == len(seg_turns) - 1
        L = lens[t:t + n] if lens else [5] * n
        mask, spans = seg(L, trailing_obs=(not final) or trailing_last)
        out = AgentLoopOutput(prompt_ids=[1, 2], response_ids=[7] * len(mask), response_mask=mask, metrics={}, reward_score=g0)
        o = TurnRewardOutput.wrap(out, g0, [(s, e, float(g[t + j]) - g0) for j, (s, e) in enumerate(spans)], final)
        d = o.as_dict()
        rows.append((d['rm_scores'], d['response_mask'], [float(g[t + j]) for j in range(n)], [s for s, _ in spans], L))
        t += n
    return rows, g0

def run(groups, mode='rtg', lam=None, norm=True):
    os.environ['CHEMLAB_ADV_MODE'] = mode
    if lam is not None:
        os.environ['CHEMLAB_ADV_LAMBDA'] = str(lam)
    rms, masks, keys, uids, meta = [], [], [], [], []
    for gi, eps in enumerate(groups):
        for si, rows in enumerate(eps):
            for ri, (rm, m, gs, starts, L) in enumerate(rows):
                rms.append(rm); masks.append(m); keys.append('u%d_%d_%d' % (gi, si, ri)); uids.append('u%d' % gi); meta.append((gs, starts, L))
    n = max(len(x) for x in rms)
    pad = lambda x: torch.cat([x.float(), torch.zeros(n - len(x))])
    data = DataProto.from_dict(tensors={'rm_scores': torch.stack([pad(x) for x in rms]), 'response_mask': torch.stack([pad(x) for x in masks]).long(),
                                        'token_level_rewards': torch.stack([pad(x) for x in rms])},
                               non_tensors={'uid': np.array(uids, dtype=object)})
    cfg = OmegaConf.create({'norm_adv_by_std_in_grpo': norm})
    out = compute_advantage_for_multi_trajectories(data, batch_keys=keys, adv_estimator='chemlab_rtg', config=cfg)
    return out.batch['advantages'], meta, rms

def expect(groups_g0, gs, g0, uid_i, mode, lam):
    v = torch.tensor(groups_g0[uid_i], dtype=torch.float64); mean, std = float(v.mean()), float(v.std())
    lam = {'rtg': 1.0, 'episode': 0.0}.get(mode, lam)
    fl = float(os.environ['CHEMLAB_ADV_TURN_STD_FLOOR'])
    if std < 1e-6:
        return [lam * (x - g0) / (fl if fl > 0 else 1.0) for x in gs]
    return [(g0 - mean) / (std + 1e-6) + lam * (x - g0) / max(std + 1e-6, fl) for x in gs]

def check(name, groups_spec, mode='rtg', lam=None):
    global ok
    groups, g0s = [], []
    for eps in groups_spec:
        rows_g, gg = [], []
        for (tr, segs, trailing) in eps:
            rows, g0 = episode_rows(tr, segs, trailing)
            rows_g.append(rows); gg.append(g0)
        groups.append(rows_g); g0s.append(gg)
    adv, meta, rms = run(groups, mode, lam)
    k, err = 0, 0.0
    for gi, eps in enumerate(groups):
        for si, rows in enumerate(eps):
            for (rm, m, gs, starts, L) in rows:
                want = expect(g0s, gs, g0s[gi][si], gi, mode, lam)
                for j, s in enumerate(starts):
                    got = adv[k, s:s + L[j]]
                    err = max(err, float((got - want[j]).abs().max()))
                # zero advantage off the model tokens
                err = max(err, float(adv[k][torch.cat([m, torch.zeros(adv.shape[1] - len(m))]) == 0].abs().max()) if (m == 0).any() else 0.0)
                # rm_scores row sum == G_0 (metrics / DAPO 'reward')
                err = max(err, abs(float(rm.double().sum()) - g0s[gi][si]) - 1e-5 if abs(float(rm.double().sum()) - g0s[gi][si]) > 1e-5 else 0.0)
                k += 1
    good = err < 1e-4
    ok &= good
    print('%-46s max err %.2e %s' % (name, err, 'OK' if good else 'FAIL'))
    return adv

# group A: 4 episodes; ep0 progress early then nothing (fail), ep1 pass at the end, ep2 nothing, ep3 two segments
A = [([0.05, 0.0, 0.0, 0.0], [4], True), ([0.0, 0.1, 0.2, 0.7], [4], False), ([0.0, -0.01, 0.0], [3], True), ([0.1, 0.0, 0.0, 0.0, 0.3, 0.0], [3, 3], False)]
B = [([0.0, 0.0], [2], True), ([0.0, 0.0], [2], False)]                          # zero-std group (all 0)
C = [([0.2, -0.2, 0.0], [1, 1, 1], True), ([0.5, 0.5], [2], False), ([0.0], [1], False)]
Dn = [([0.3, 0.2, 0.5], [3], False), ([0.3, 0.2, 0.4999], [2, 1], False), ([0.5, 0.5], [2], False)]   # near-equal returns
check('rtg: 3 groups, multi-segment, padding', [A, B, C])
check('rtg: near-equal group (std 6e-5)', [Dn])
check('episode mode', [A, C], 'episode')
check('mix lambda=0.5', [A, C], 'mix', 0.5)
# episode mode == veRL GRPO on the episode returns
os.environ['CHEMLAB_ADV_MODE'] = 'episode'
rows = [episode_rows(tr, s, t)[0] for tr, s, t in A]
g0 = [sum(tr) for tr, _, _ in A]
sc = torch.zeros(4, 3); sc[:, -1] = torch.tensor(g0)
ref, _ = core_algos.compute_grpo_outcome_advantage(sc, torch.ones(4, 3), np.array(['a'] * 4, dtype=object))
adv, meta, rms = run([rows], 'episode')
final_rows = [0, 1, 2, 4]
d = max(abs(float(adv[i][rms[i].new_ones(1).long() * 0]) - float(ref[e, 0])) for e, i in enumerate(final_rows))
print('episode mode == veRL GRPO (first token)          max diff %.2e %s' % (d, 'OK' if d < 1e-5 else 'FAIL')); ok &= d < 1e-5
# signs on group A (rtg): ep0 (failed, progress at turn 0) -> turns 1..3 negative, ep1 turns all positive incl. early ones
adv, meta, rms = run([[episode_rows(tr, s, t)[0] for tr, s, t in A]], 'rtg')
print('ep0 (fails): turn advantages', [round(float(adv[0, s]), 3) for s in meta[0][1]])
print('ep1 (passes): turn advantages', [round(float(adv[1, s]), 3) for s in meta[1][1]])
print('ALL OK' if ok else 'SOME FAILED')
adv, meta, rms = run([[episode_rows(tr, s, t)[0] for tr, s, t in Dn]], 'rtg')
print('near-equal group, floor=%s: turn advantages' % os.environ['CHEMLAB_ADV_TURN_STD_FLOOR'], [[round(float(adv[i, s]), 2) for s in meta[i][1]] for i in range(len(meta))])
