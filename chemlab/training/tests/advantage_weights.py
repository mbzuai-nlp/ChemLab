"""Options of the estimator and the patched small batches, without a graphics card:   $VERL_PY tests/advantage_weights.py
  the scale of turns that fall back (CHEMLAB_ADV_FALLBACK_SCALE); one weight per episode (CHEMLAB_ADV_EPISODE_WEIGHT), and that veRL's
  own loss then is the weighted one exactly; CHEMLAB_PPO_NUM_MINI_BATCHES=2: two equal batches, little padding, shuffled each step
"""
import os, random, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('VERL_USE_EXTERNAL_MODULES', 'turn_reward_adv'); os.environ['CHEMLAB_ADV_MODE'] = 'aligned'
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
import turn_reward_adv as RA
from chemlab_agent_loop import TurnRewardOutput

ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-76s %s %s' % (name, 'OK' if cond else 'FAIL', extra))


def rows_of(name, r, postP, segs, rng):
    g = list(np.cumsum(np.array(r)[::-1])[::-1]); g0 = float(g[0]); pre = [0.0] + list(postP[:-1])
    key = RA.episode_key(name); curve = RA.progress_curve(pre, g)
    out, t = [], 0
    for si, n in enumerate(segs):
        mask, spans = [], []
        for j in range(t, t + n):
            s = len(mask); L = rng.randint(6, 20); mask += [1] * L; spans.append((s, len(mask), g[j] - g0, pre[j])); mask += [0] * rng.randint(30, 60)
        final = si == len(segs) - 1
        o = TurnRewardOutput.wrap(AgentLoopOutput(prompt_ids=[1], response_ids=[0] * len(mask), response_mask=mask, metrics={}), g0, spans, final, key, curve if final else None)
        d = o.as_dict()
        out.append((d['rm_scores'], d['response_mask'], list(range(t, t + n)), [s for s, _, _, _ in spans]))
        t += n
    return out, g, pre


def direct(eps_, i, t, fb_scale, floor=0.1, tol=1e-6):
    g0s = torch.tensor([e['g'][0] for e in eps_], dtype=torch.float64); mean, std = float(g0s.mean()), float(g0s.std())
    scale = max(std + 1e-6, floor)
    if std < 1e-6:
        a_ep = a_fb = 0.0
    else:
        a_ep = (eps_[i]['g'][0] - mean) / (std + 1e-6)
        a_fb = (eps_[i]['g'][0] - mean) / scale if fb_scale == 'turn' else a_ep
    p = eps_[i]['pre'][t]
    vals = []
    for j, e in enumerate(eps_):
        if j == i:
            continue
        for k, q in enumerate(e['pre']):
            if q >= p - tol:
                vals.append(e['g'][k]); break
    if len(vals) < 2:
        return a_fb, True
    return (eps_[i]['g'][t] - np.mean(vals)) / scale, False


groups = {
    'A': [dict(r=[0.125, 0.0, 0.0, 0.0], P=[0.25, 0.25, 0.25, 0.25], segs=[4]),
          dict(r=[0.125, 0.0, 0.25, 0.625], P=[0.25, 0.25, 0.75, 1.0], segs=[2, 2]),
          dict(r=[0.0, -0.01, 0.0], P=[0.0, 0.0, 0.0], segs=[3]),
          dict(r=[0.0, 0.125, 0.0, 0.25, 0.0, 0.0], P=[0.0, 0.25, 0.25, 0.75, 0.75, 0.75], segs=[1, 2, 1, 1, 1])],
    # D: two episodes, std 0.035 < floor 0.1 -> every turn falls back; without the option +-0.707, with it +-0.25
    'D': [dict(r=[0.05], P=[0.1], segs=[1]), dict(r=[0.0, 0.0], P=[0.0, 0.0], segs=[1, 1])],
}
rng = random.Random(3)
rms, masks, keys, uids, where, eps_by = [], [], [], [], [], {}
for gname, eps_ in groups.items():
    for si, e in enumerate(eps_):
        rows, e['g'], e['pre'] = rows_of(gname + str(si), e['r'], e['P'], e['segs'], rng)
        for ri, (rm, m, ts, starts) in enumerate(rows):
            rms.append(rm); masks.append(m); keys.append('%s_%d_%d' % (gname, si, ri)); uids.append(gname)
            where.append((gname, si, ts, starts, len(e['segs'])))
    eps_by[gname] = eps_
order = list(range(len(rms))); rng.shuffle(order)
n = max(len(x) for x in rms)
pad = lambda x: torch.cat([x.float(), torch.zeros(n - len(x))])
data = DataProto.from_dict(tensors={'rm_scores': torch.stack([pad(rms[i]) for i in order]),
                                    'response_mask': torch.stack([pad(masks[i]) for i in order]).long(),
                                    'token_level_rewards': torch.stack([pad(rms[i]) for i in order])},
                           non_tensors={'uid': np.array([uids[i] for i in order], dtype=object)})


def run(fb, ew):
    os.environ['CHEMLAB_ADV_FALLBACK_SCALE'] = fb; os.environ['CHEMLAB_ADV_EPISODE_WEIGHT'] = '1' if ew else '0'
    d = DataProto.from_dict(tensors={k: v.clone() for k, v in data.batch.items()}, non_tensors={'uid': data.non_tensor_batch['uid'].copy()})
    return compute_advantage_for_multi_trajectories(d, batch_keys=[keys[i] for i in order], adv_estimator='chemlab_rtg',
                                                    config={'norm_adv_by_std_in_grpo': True}).batch['advantages']


for fb, ew in (('std', False), ('turn', False), ('turn', True)):
    adv = run(fb, ew)
    err, nfb, dvals = 0.0, 0, []
    for k, i in enumerate(order):
        gname, si, ts, starts, nseg = where[i]
        w = 1.0 / nseg if ew else 1.0
        for t, s in zip(ts, starts):
            want, isfb = direct(eps_by[gname], si, t, fb)
            nfb += isfb
            err = max(err, abs(float(adv[k, s]) - w * want))
            if gname == 'D':
                dvals.append(round(float(adv[k, s]) / w, 3))
    check('fallback=%s weight=%s: estimator == definition (max err %.1e), fallback %d' % (fb, ew, err, nfb),
          err < 1e-5 and nfb == RA.LAST_STATS['fallback'], 'group D A/w %s' % sorted(set(dvals)))
    if fb == 'std':
        check('off: group D fallback turns +-0.707 (/ (std + eps))', sorted(set(dvals)) == [-0.707, 0.707])
    elif not ew:
        check('on: group D fallback turns +-0.25 (/ max(std + eps, 0.1))', sorted(set(dvals)) == [-0.25, 0.25])
    else:
        st = RA.LAST_STATS
        check('weights: per episode they sum to 1 (sum = number of episodes)', abs(st['weight_sum'] - st['episodes']) < 1e-9
              and st['episodes'] == 6, st)

# ---- the weight enters veRL's loss exactly (bypass mode, ppo_clip, token-mean over the mini-batch) ----
from hydra import compose, initialize_config_dir
from verl.utils.config import omega_conf_to_dataclass
from verl.trainer.ppo.core_algos import get_policy_loss_fn
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with initialize_config_dir(config_dir=HERE + '/configs', version_base=None):
    cfg = compose('train', overrides=['hydra.searchpath=[pkg://verl.trainer.config]'])
ac = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
loss_fn = get_policy_loss_fn(cfg.actor_rollout_ref.actor.policy_loss.loss_mode)
g = torch.Generator().manual_seed(0)
B, T = 6, 40
mask = torch.zeros(B, T, dtype=torch.bool)
for b, L in enumerate([40, 25, 33, 12, 40, 7]):
    mask[b, :L] = True
old = -torch.rand(B, T, generator=g) * 2
d = (torch.rand(B, T, generator=g) - 0.5) * 0.06
d[0, 3] = 0.3; d[1, 5] = -0.3; d[4, 9] = 0.28                     # a few clipped tokens (ratio outside 0.8..1.2)
logp = (old + d).requires_grad_(False)
A = torch.randn(B, 1, generator=g).expand(B, T).clone(); A[2] = -A[2].abs()
w = torch.tensor([1.0, 0.5, 0.5, 1 / 3, 1 / 3, 1 / 3]).unsqueeze(1)
N = int(mask.sum())


def loss_of(adv, rows=None):
    sel = slice(None) if rows is None else rows
    ac.global_batch_info.update({'dp_size': 1, 'batch_num_tokens': N, 'global_batch_size': None, 'loss_scale_factor': None})
    out, _ = loss_fn(old_log_prob=old[sel], log_prob=logp[sel], advantages=adv[sel], response_mask=mask[sel],
                     loss_agg_mode='token-mean', config=ac, rollout_is_weights=None)
    return float(out)


lw = loss_of(A * w)
per_row = [loss_of(A, slice(b, b + 1)) for b in range(B)]
manual = sum(float(w[b]) * per_row[b] for b in range(B))
check('veRL loss with w x A == sum_i w_i (sum_t l_it) / N_tokens (loss mode %s)' % cfg.actor_rollout_ref.actor.policy_loss.loss_mode,
      abs(lw - manual) < 1e-6, '%.6f vs %.6f' % (lw, manual))

# ---- patched trainer helpers ----
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils import tensordict_utils as tu
from tensordict import TensorDict


class Stub:
    use_critic = False
    global_steps = 101
    config = OmegaConf.create({'trainer': {'critic_warmup': 0}, 'actor_rollout_ref': {'actor': {'ppo_mini_batch_size': 4},
                                                                                     'rollout': {'n': 16}}})


os.environ.pop('CHEMLAB_PPO_NUM_MINI_BATCHES', None)
m_old = PPOTrainer._get_required_batch_multiple(Stub(), 2)
os.environ['CHEMLAB_PPO_NUM_MINI_BATCHES'] = '2'
m_new = PPOTrainer._get_required_batch_multiple(Stub(), 2)
check('batch multiple: 64 rows before (4 x 16), dp 2 x K 2 = 4 with the switch', (m_old, m_new) == (64, 4), (m_old, m_new))
rows = 230
padded_old, padded_new = -(-rows // m_old) * m_old, -(-rows // m_new) * m_new
check('230 rows: before 256 (4 mini-batches of 64 incl. 26 padding rows); now 232 -> 2 x 116',
      padded_old == 256 and padded_new == 232 and padded_new // 2 == 116)
# per dp rank: 116 rows -> 2 mini-batches of 58 (train_mini_batch: mini_batch_size // dp), shuffled with the per-step seed
grp = torch.arange(116) // 16                                    # rows of 8 groups in order (as without shuffling)
td = TensorDict({'grp': grp}, batch_size=[116])
mb = [x['grp'] for x in tu.make_iterator(td, mini_batch_size=58, epochs=1, seed=42 + 101, dataloader_kwargs={'shuffle': True})]
mb_ns = [x['grp'] for x in tu.make_iterator(td, mini_batch_size=58, epochs=1, seed=42 + 101, dataloader_kwargs={'shuffle': False})]
mb2 = [x['grp'] for x in tu.make_iterator(td, mini_batch_size=58, epochs=1, seed=42 + 102, dataloader_kwargs={'shuffle': True})]
check('2 mini-batches of 58 per rank; shuffled: each holds rows of all 8 groups (unshuffled: 4-5 each)',
      len(mb) == 2 and all(len(x) == 58 for x in mb) and all(len(set(x.tolist())) == 8 for x in mb)
      and all(len(set(x.tolist())) <= 5 for x in mb_ns), [len(set(x.tolist())) for x in mb] + [len(set(x.tolist())) for x in mb_ns])
check('the permutation changes with the step', not torch.equal(mb[0], mb2[0]))
print('ALL OK' if ok else 'SOME FAILED')
