"""Client of the embodied env host (host.py): ChemLabEnv-like reset / step over HTTP, so the harness core and agents can drive an
Isaac-backed episode from any Python (no Isaac import here).

    env = EmbodiedEnvClient('http://127.0.0.1:18960')
    obs = env.reset('l4_ed_desalt_1', gold_shim=True)      # gold runs: the embodied-gold plug-ins on; agents: False (default)
    obs, reward, done, info = env.step({'name': 'bash', 'arguments': {'command': 'chemlab robot goto bench'}})
    ...  env.finish() -> {'reward', 'result', 'summary'}
    env.look('beaker_1') -> frames;  env.lowlevel('move_robot', {...}) (host started with --executor lowlevel)
"""
from __future__ import annotations

import json
import time
import urllib.request


class EmbodiedEnvClient:
    def __init__(self, url='http://127.0.0.1:18960', timeout_s=36000.0):
        self.url = url.rstrip('/')
        self.timeout_s = timeout_s
        self.ep = None
        self.reset_info = {}
        self.done = True

    def _call(self, path, body=None, timeout=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={'Content-Type': 'application/json'},
                                     method='GET' if body is None else 'POST')
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            out = json.loads(e.read() or b'{}')
            raise RuntimeError('%s %s: %s' % (path, e.code, out.get('error'))) from None

    def health(self):
        return self._call('/health', timeout=10)

    def wait_up(self, timeout_s=1800.0):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            try:
                return self.health()
            except Exception:  # noqa: BLE001
                time.sleep(5)
        raise TimeoutError('embodied host not up at %s' % self.url)

    def tools(self):
        return self._call('/tools', timeout=30)['tools']

    def reset(self, task_id, gold_shim=False, **kw):
        out = self._call('/reset', dict(task_id=task_id, gold_shim=gold_shim, **kw))
        self.ep, self.reset_info, self.done = out['ep'], out['info'], False
        return out['obs']

    def step(self, action):
        if isinstance(action, str):
            action = {'name': 'bash', 'arguments': {'command': action}}
        out = self._call('/step', {'ep': self.ep, 'action': action})
        self.done = out['done']
        return out['obs'], out['reward'], out['done'], out['info']

    def finish(self):
        return self._call('/finish', {'ep': self.ep})

    def look(self, target=None):
        return self._call('/look', {'ep': self.ep, 'target': target})

    def lowlevel(self, tool, args=None):
        return self._call('/lowlevel', {'ep': self.ep, 'tool': tool, 'args': args or {}})

    def shutdown(self):
        try:
            return self._call('/shutdown', {}, timeout=30)
        except Exception:  # noqa: BLE001
            return None
