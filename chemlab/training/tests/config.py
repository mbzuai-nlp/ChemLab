"""The settings files as veRL reads them (configs/train.yaml, evaluate.yaml, small.yaml) and what must fit together.   $VERL_PY tests/config.py"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update(TRAINING_DIR=HERE, MODEL=os.environ.get('MODEL') or '/no/model')
from hydra import compose, initialize_config_dir                             # noqa: E402
from hydra.core.global_hydra import GlobalHydra                              # noqa: E402
from omegaconf import OmegaConf                                              # noqa: E402

ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-100s %s %s' % (name, 'OK' if cond else 'FAIL', '' if cond else extra))


def cfg_of(name):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=HERE + '/configs', version_base=None):
        return compose(name, overrides=['hydra.searchpath=[pkg://verl.trainer.config]'])


def flat(x, p=()):
    if isinstance(x, dict) and x:
        return {k2: v2 for k, v in x.items() for k2, v2 in flat(v, p + (str(k),)).items()}
    return {'.'.join(p): x}


c = cfg_of('train')
a, sk, env = c.actor_rollout_ref, c.trainer.v1.sampler.sampler_kwargs, c.ray_kwargs.ray_init.runtime_env.env_vars
row = c.data.max_prompt_length + c.data.max_response_length
check('train: a full row (prompt + answer) fits in one small batch', row <= a.actor.ppo_max_token_len_per_gpu
      and row <= a.ref.log_prob_max_token_len_per_gpu and row <= a.rollout.log_prob_max_token_len_per_gpu)
check('train: 16 groups of 16 episodes, 8 of them L4; 16 L4 + 8 other in flight', c.data.train_batch_size == 16 and a.rollout.n == 16
      and sk.l4_groups == 8 and (sk.inflight_l4, sk.inflight_other) == (16, 8))
check('train: the refill fetches single rows (gen_batch_size unset or 1)', c.data.get('gen_batch_size') in (None, 1))
check('train: the estimator is ours, in the form loo, and every process loads it', c.algorithm.adv_estimator == 'chemlab_rtg'
      and env.CHEMLAB_ADV_MODE == 'loo' and env.VERL_USE_EXTERNAL_MODULES == 'turn_reward_adv')
check('train: turn rewards and the graded form are on for the agent loop', env.CHEMLAB_TURN_REWARDS == '1' and env.CHEMLAB_GRADED == '1')
check('train: the correction under the loss is the one under algorithm',
      all(c.algorithm.rollout_correction[k] == v for k, v in a.actor.policy_loss.rollout_correction.items()))
check('train: groups that are too old wait, none is dropped', c.trainer.v1.sampler.max_off_policy_strategy == 'wait')
check('train: the sampler and the agent loop are files of this folder', os.path.isfile(c.trainer.v1.sampler.custom_sampler.path)
      and os.path.isfile(a.rollout.agent.agent_loop_config_path))
e = cfg_of('evaluate')
x, y = (flat(OmegaConf.to_container(z, resolve=True)) for z in (c, e))
differ = {k for k in set(x) | set(y) if x.get(k) != y.get(k)}
allowed = ('fsdp_config.param_offload', 'fsdp_config.optimizer_offload', 'ulysses_sequence_parallel_size', 'gpu_memory_utilization', 'max_mamba_cache_size',
           'cuda_graph_max_bs_decode', 'n_gpus_per_node', 'val_only', 'val_before_train', 'save_freq', 'resume_mode', 'nnodes', 'n_gpus_per_node')
check('evaluate: differs from train only in place and memory', all(k.endswith(allowed) for k in differ), sorted(k for k in differ if not k.endswith(allowed)))
check('evaluate: drawn like training, 4 episodes a task', (e.actor_rollout_ref.rollout.val_kwargs.temperature, e.actor_rollout_ref.rollout.val_kwargs.n)
      == (a.rollout.temperature, 4))
s = cfg_of('small')
check('small: one card, veRL\'s own estimator, no turn rewards', s.trainer.n_gpus_per_node == 1 and s.algorithm.adv_estimator == 'grpo'
      and 'CHEMLAB_TURN_REWARDS' not in str(s.ray_kwargs))
print('ALL OK' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
