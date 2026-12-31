"""How the thermometer behaves: a probe that follows its surroundings with a delay, and a display with 0.1 °C steps.

An invented instrument for the ChemLab handbook, not a product. The numbers below are assumptions and stand in the contract as such.
"""
import json
import math
from pathlib import Path

CONTRACT = json.loads((Path(__file__).resolve().parent / 'asset.contract.json').read_text(encoding='utf-8'))
TAU_LIQUID_S, TAU_AIR_S = 4.0, 40.0         # after this time 63 % of a temperature step is shown
OFFSET_K = 0.3                              # this copy reads a little high (the data sheet allows 0.5 K)
ROOM_K = 295.15                             # the lab's room temperature


class DipThermometerRuntime:
    def __init__(self, instance_id):
        self.instance_id = instance_id
        self.time_s, self.revision = 0.0, 0
        self.powered = False
        self.probe_K = self.medium_K = ROOM_K
        self.in_liquid = False
        self.principals = {}

    # ---- who asks: 'agent' sees what a user of the device sees, 'evaluator' also sees the truth
    def register_principal(self, name, visibility='agent'):
        self.principals[name] = visibility

    def session(self, name):
        return Session(self, self.principals[name])

    # ---- the lab's side
    def step(self, dt_s):
        """The lab clock moved on by dt_s."""
        self.time_s += dt_s
        tau = TAU_LIQUID_S if self.in_liquid else TAU_AIR_S
        self.probe_K += (self.medium_K - self.probe_K) * (1.0 - math.exp(-dt_s / tau))

    def set_medium(self, temperature_K, in_liquid):
        """What the probe hangs in now (called by bridge.py)."""
        self.medium_K, self.in_liquid = float(temperature_K), bool(in_liquid)

    # ---- the device's side
    def values(self):
        shown = round(self.probe_K - 273.15 + OFFSET_K, 1) + 273.15
        return {'power.enabled': self.powered,
                'display.temperature_k': shown if self.powered else None,
                'probe.temperature_k': self.probe_K}

    def set_power(self, enabled):
        self.powered = enabled
        self.revision += 1
        return {'enabled': enabled}


class Session:
    """The calls every instrument answers: describe, read, invoke, write."""

    def __init__(self, runtime, visibility):
        self.rt, self.visibility = runtime, visibility

    def _slots(self):
        return {k: s for k, s in CONTRACT['state_slots'].items() if s['visibility'] == 'agent' or self.visibility != 'agent'}

    def _reply(self, status, request_id=None, result=None, observations=None, error=None):
        return {'protocol_version': '1.0.0', 'instance_id': self.rt.instance_id, 'request_id': request_id, 'operation_id': None,
                'status': status, 'state_revision': self.rt.revision, 'clock': {'domain': 'simulation', 'time_s': self.rt.time_s},
                'result': result or {}, 'observations': observations or {}, 'error': error}

    def _reject(self, request_id, code, message):
        return self._reply('rejected', request_id, error={'code': code, 'message': message, 'retryable': False, 'side_effects': 'none'})

    def describe(self, instance_id=None):
        return {'asset_type_id': CONTRACT['asset_type_id'], 'asset_version': CONTRACT['asset_version'], 'instance_id': self.rt.instance_id,
                'capabilities': CONTRACT['capabilities'], 'state_slots': self._slots()}

    def read(self, instance_id=None, state_ids=None):
        slots, now = self._slots(), self.rt.values()
        out = {}
        for k in state_ids or slots:
            if k not in slots:
                return self._reject(None, 'ACCESS_DENIED', 'no such state: %s' % k)
            out[k] = {'value': now[k], 'unit': slots[k]['unit'], 'quality': 'valid' if now[k] is not None else 'unavailable',
                      'sample_time_s': self.rt.time_s, 'sample_window_s': None}
        return self._reply('succeeded', observations=out)

    def invoke(self, instance_id=None, capability_id=None, arguments=None, request_id=None):
        if capability_id == 'power.set' and isinstance((arguments or {}).get('enabled'), bool):
            return self._reply('succeeded', request_id, self.rt.set_power(arguments['enabled']))
        return self._reject(request_id, 'INVALID_ARGUMENT', 'power.set takes enabled: true or false')

    def write(self, instance_id=None, state_id=None, value=None, request_id=None):
        if state_id == 'power.enabled':                     # the contract: this state is written via power.set
            return self.invoke(capability_id='power.set', arguments={'enabled': value}, request_id=request_id)
        return self._reject(request_id, 'ACCESS_DENIED', 'read only: %s' % state_id)
