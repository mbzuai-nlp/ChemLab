"""A small HTTP client of a host2 host (standard library only): post(path, body) / get(path) -> dict; raises HostError on an error
reply."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class HostError(RuntimeError):
    def __init__(self, status, body):
        super().__init__(f"{status}: {str(body)[:600]}")
        self.status, self.body = status, body


class Client:
    def __init__(self, port: int, host: str = "127.0.0.1", timeout: float = 7200.0):
        self.url, self.timeout = f"http://{host}:{port}", timeout

    def _do(self, req):
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read() or b"{}")
            except ValueError:
                body = {}
            raise HostError(e.code, body) from None

    def get(self, path):
        return self._do(urllib.request.Request(self.url + path))

    def post(self, path, body=None):
        data = json.dumps(body or {}).encode()
        return self._do(urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"}))
