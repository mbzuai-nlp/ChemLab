"""EnvPool: N ChemLabEnv instances in worker processes (one lab each), stepped in parallel.

    pool = EnvPool(32)                                   # env keyword arguments go to every ChemLabEnv (default: bash, persistent shell)
    obs = pool.reset(['l1_...', 'l4_identify_solid_s123', ...])   # one task per env (None: the env's sampler, with seeds)
    out = pool.step(actions)                             # [(obs, reward, done, info)] in env order
    pool.reset_one(3, 'l5_aspirin'); pool.step_one(3, 'chemlab list --inventory | grep -c bottle')
    pool.memory()                                        # RSS / USS / PSS per worker (MB)
    pool.close()

Each worker is a separate process (forkserver), so labs never share state and a crashed lab costs one worker (its reply carries
the error; the pool restarts that worker on the next reset).  BLAS thread pools are limited to one thread per worker.  Calls on
several envs are sent first and collected after, so they run concurrently.
"""
import multiprocessing as mp
import os
import time
import traceback

_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def _worker(conn, env_kwargs):
    for k in _THREAD_VARS:
        os.environ.setdefault(k, '1')
    from .env import ChemLabEnv
    env = ChemLabEnv(**env_kwargs)
    conn.send(('ready', os.getpid()))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        op = msg[0]
        t0 = time.monotonic()
        try:
            if op == 'reset':
                _, task, seed, world_seed = msg
                obs = env.reset(task, seed, world_seed=world_seed)
                conn.send(('ok', (obs, dict(env.reset_info, reset_wall_s=round(time.monotonic() - t0, 4)))))
            elif op == 'step':
                obs, r, done, info = env.step(msg[1])
                info['step_wall_s'] = round(time.monotonic() - t0, 5)
                conn.send(('ok', (obs, r, done, info)))
            elif op == 'steps':                                             # several actions in one round trip (replay, benchmarks)
                out = []
                for a in msg[1]:
                    t1 = time.monotonic()
                    obs, r, done, info = env.step(a)
                    info['step_wall_s'] = round(time.monotonic() - t1, 5)
                    out.append((obs, r, done, info))
                    if done:
                        break
                conn.send(('ok', out))
            elif op == 'call':                                              # env attribute / method (tools, reset_info ...)
                v = getattr(env, msg[1])
                conn.send(('ok', v(*msg[2], **msg[3]) if callable(v) else v))
            elif op == 'close':
                env.close()
                conn.send(('ok', None))
                break
            else:
                conn.send(('error', 'unknown op %r' % op))
        except Exception as exc:                                             # noqa: BLE001 - report, keep the worker
            conn.send(('error', '%s: %s\n%s' % (type(exc).__name__, exc, traceback.format_exc()[-1500:])))
    conn.close()


class EnvError(RuntimeError):
    pass


class EnvPool:
    def __init__(self, n, *, start_method='forkserver', **env_kwargs):
        self.n = int(n)
        self.env_kwargs = env_kwargs
        self.ctx = mp.get_context(start_method)
        self.procs, self.conns, self.pids = [None] * self.n, [None] * self.n, [None] * self.n
        t0 = time.monotonic()
        for i in range(self.n):
            self._spawn(i, wait=False)
        for i in range(self.n):
            self._wait_ready(i)
        self.start_wall_s = time.monotonic() - t0

    def _spawn(self, i, wait=True):
        parent, child = self.ctx.Pipe()
        kw = dict(self.env_kwargs)
        if kw.get('world_seed') == 'per_episode':      # each worker its own world-seed stream
            kw['world_seed_base'] = '%s:%d' % (kw.get('world_seed_base'), i)
        p = self.ctx.Process(target=_worker, args=(child, kw), daemon=True, name='chemlab-env-%d' % i)
        p.start()
        child.close()
        self.procs[i], self.conns[i] = p, parent
        if wait:
            self._wait_ready(i)

    def _wait_ready(self, i):
        tag, pid = self.conns[i].recv()
        assert tag == 'ready'
        self.pids[i] = pid

    def _send(self, i, msg):
        if not self.procs[i].is_alive():
            self._spawn(i)
        self.conns[i].send(msg)

    def _recv(self, i):
        try:
            tag, v = self.conns[i].recv()
        except EOFError:
            raise EnvError('env %d (pid %s) died' % (i, self.pids[i])) from None
        if tag != 'ok':
            raise EnvError('env %d: %s' % (i, v))
        return v

    def _many(self, msgs, errors='raise'):
        """msgs: {i: msg}; sent to all first, then collected.  errors='return' puts the EnvError in place of the reply."""
        for i, m in msgs.items():
            self._send(i, m)
        out = {}
        for i in msgs:
            try:
                out[i] = self._recv(i)
            except EnvError as exc:
                if errors == 'raise':
                    raise
                out[i] = exc
        return out

    # ------------------------------------------------------------------
    def reset(self, tasks, seeds=None, world_seeds=None, errors='raise'):
        """One reset per env (tasks[i] for env i; None: the sampler).  Returns [(obs, reset_info)]."""
        tasks = list(tasks)
        seeds = list(seeds) if seeds is not None else [None] * len(tasks)
        ws = list(world_seeds) if world_seeds is not None else [None] * len(tasks)
        r = self._many({i: ('reset', tasks[i], seeds[i], ws[i]) for i in range(len(tasks))}, errors)
        return [r[i] for i in range(len(tasks))]

    def step(self, actions, errors='raise'):
        """actions[i] for env i (None: skip that env).  Returns [(obs, reward, done, info) or None]."""
        msgs = {i: ('step', a) for i, a in enumerate(actions) if a is not None}
        r = self._many(msgs, errors)
        return [r.get(i) for i in range(len(actions))]

    def steps(self, action_lists, errors='raise'):
        """Several actions per env in one round trip (stops at done).  Returns [[(obs, reward, done, info)...]]."""
        msgs = {i: ('steps', a) for i, a in enumerate(action_lists) if a}
        r = self._many(msgs, errors)
        return [r.get(i) for i in range(len(action_lists))]

    def reset_one(self, i, task, seed=None, world_seed=None):
        return self._many({i: ('reset', task, seed, world_seed)})[i]

    def step_one(self, i, action):
        return self._many({i: ('step', action)})[i]

    def call(self, i, name, *args, **kwargs):
        return self._many({i: ('call', name, args, kwargs)})[i]

    def memory(self):
        """[{pid, rss_mb, uss_mb, pss_mb}] per worker (psutil)."""
        import psutil
        out = []
        for pid in self.pids:
            try:
                m = psutil.Process(pid).memory_full_info()
                out.append({'pid': pid, 'rss_mb': m.rss / 2 ** 20, 'uss_mb': m.uss / 2 ** 20, 'pss_mb': getattr(m, 'pss', 0) / 2 ** 20})
            except (psutil.Error, OSError):
                out.append({'pid': pid})
        return out

    def close(self):
        for i, c in enumerate(self.conns):
            try:
                if self.procs[i].is_alive():
                    c.send(('close',))
            except (OSError, BrokenPipeError):
                pass
        for i, p in enumerate(self.procs):
            try:
                if self.procs[i].is_alive():
                    self.conns[i].poll(10) and self.conns[i].recv()
            except (EOFError, OSError):
                pass
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
