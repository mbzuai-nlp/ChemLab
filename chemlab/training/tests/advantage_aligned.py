"""The form "aligned" on made-up groups (several segments, padding, ties, short turns) against a direct calculation.   $VERL_PY tests/advantage_aligned.py"""
import os, random, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('VERL_USE_EXTERNAL_MODULES', 'turn_reward_adv'); os.environ['CHEMLAB_ADV_MODE'] = 'aligned'
from verl import DataProto
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
import turn_reward_adv as RA
from chemlab_agent_loop import TurnRewardOutput

def rows_of(name, r, postP, segs, rng, short=()):
    g = list(np.cumsum(np.array(r)[::-1])[::-1]); g0 = float(g[0]); pre = [0.0] + list(postP[:-1])
    key = RA.episode_key(name); curve = RA.progress_curve(pre, g)
    out, t = [], 0
    for si, n in enumerate(segs):
        mask, spans = [], []
        for j in range(t, t + n):
            s = len(mask); L = 3 if j in short else rng.randint(6, 20); mask += [1] * L; spans.append((s, len(mask), g[j] - g0, pre[j])); mask += [0] * rng.randint(4, 30)
        final = si == len(segs) - 1
        o = TurnRewardOutput.wrap(AgentLoopOutput(prompt_ids=[1], response_ids=[0] * len(mask), response_mask=mask, metrics={}), g0, spans, final, key, curve if final else None)
        d = o.as_dict()
        out.append((d['rm_scores'], d['response_mask'], list(range(t, t + n)), [s for s, _, _, _ in spans]))
        t += n
    return out, g, pre

def direct(eps_, i, t, floor=0.1, tol=1e-6):
    """the definition on the raw episode data."""
    g0s = torch.tensor([e['g'][0] for e in eps_], dtype=torch.float64); mean, std = float(g0s.mean()), float(g0s.std())
    scale = max(std + 1e-6, floor); a_ep = (eps_[i]['g'][0] - mean) / (std + 1e-6) if std >= 1e-6 else 0.0
    p = eps_[i]['pre'][t]
    if t in eps_[i]['short']:
        return a_ep, True
    vals = []
    for j, e in enumerate(eps_):
        if j == i:
            continue
        for k, q in enumerate(e['pre']):
            if q >= p - tol:
                vals.append(e['g'][k]); break
    if len(vals) < 2:
        return a_ep, True
    return (eps_[i]['g'][t] - np.mean(vals)) / scale, False

rng = random.Random(1)
groups = {
  # group A: 4 episodes; ties at P=0.25, one never gets beyond 0, one passes
  'A': [dict(r=[0.125, 0.0, 0.0, 0.0], P=[0.25, 0.25, 0.25, 0.25], segs=[4]),
        dict(r=[0.125, 0.0, 0.25, 0.625], P=[0.25, 0.25, 0.75, 1.0], segs=[2, 2]),
        dict(r=[0.0, -0.01, 0.0], P=[0.0, 0.0, 0.0], segs=[3]),
        dict(r=[0.0, 0.125, 0.0, 0.25, 0.0, 0.0], P=[0.0, 0.25, 0.25, 0.75, 0.75, 0.75], segs=[2, 2, 2], short=(4,))],
  # group B: all pass with near-equal returns (time penalty): the submit turns
  'B': [dict(r=[0.25, 0.25, 0.5], P=[0.5, 1.0, 1.0], segs=[3]), dict(r=[0.25, 0.25, 0.4999], P=[0.5, 1.0, 1.0], segs=[1, 2]),
        dict(r=[0.0, 0.25, 0.25, 0.5], P=[0.0, 0.5, 1.0, 1.0], segs=[4])],
  # group C: only 2 episodes -> every turn falls back
  'C': [dict(r=[0.5], P=[1.0], segs=[1]), dict(r=[0.0, 0.0], P=[0.0, 0.0], segs=[2])],
}
rms, masks, keys, uids, where = [], [], [], [], []
eps_by = {}
for gname, eps_ in groups.items():
    for si, e in enumerate(eps_):
        e['short'] = e.get('short', ())
        rows, e['g'], e['pre'] = rows_of(gname + str(si), e['r'], e['P'], e['segs'], rng, e['short'])
        for ri, (rm, m, ts, starts) in enumerate(rows):
            rms.append(rm); masks.append(m); keys.append('%s_%d_%d' % (gname, si, ri)); uids.append(gname); where.append((gname, si, ts, starts))
    eps_by[gname] = eps_
order = list(range(len(rms))); rng.shuffle(order)            # rows in any order
n = max(len(x) for x in rms)
pad = lambda x: torch.cat([x.float(), torch.zeros(n - len(x))])
data = DataProto.from_dict(tensors={'rm_scores': torch.stack([pad(rms[i]) for i in order]), 'response_mask': torch.stack([pad(masks[i]) for i in order]).long(),
                                    'token_level_rewards': torch.stack([pad(rms[i]) for i in order])},
                           non_tensors={'uid': np.array([uids[i] for i in order], dtype=object)})
adv = compute_advantage_for_multi_trajectories(data, batch_keys=[keys[i] for i in order], adv_estimator='chemlab_rtg', config={'norm_adv_by_std_in_grpo': True}).batch['advantages']
err, nfb = 0.0, 0
for k, i in enumerate(order):
    gname, si, ts, starts = where[i]
    for t, s in zip(ts, starts):
        want, fb = direct(eps_by[gname], si, t)
        nfb += fb
        err = max(err, abs(float(adv[k, s]) - want))
        eps_by[gname][si].setdefault('A', {})[t] = round(float(adv[k, s]), 3)
print('aligned vs direct definition: max err %.2e; fallback turns %d (estimator says %d of %d)' % (err, nfb, RA.LAST_STATS['fallback'], RA.LAST_STATS['turns']))
for gname, eps_ in eps_by.items():
    for si, e in enumerate(eps_):
        print('  %s%d r=%s pre-P=%s A=%s' % (gname, si, e['r'], e['pre'], [e['A'][t] for t in range(len(e['r']))]))
print('OK' if err < 1e-5 and nfb == RA.LAST_STATS['fallback'] else 'FAIL')
