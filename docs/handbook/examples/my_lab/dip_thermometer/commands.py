"""The thermometer's own commands: chemlab run dip_thermometer on | off | measure."""
from chemlab.adapters import InstrumentAdapter
from chemlab.generic import CmdError

STABLE_K, STABLE_S, MAX_S = 0.2, 5.0, 120.0     # stands still = moves less than 0.2 K in 5 s


class DipThermometerCommands(InstrumentAdapter):
    def verbs(self):
        return {'on': 'switch it on', 'off': 'switch it off',
                'measure': 'wait until the display stands still (at most 2 min) and give the temperature'}

    def run(self, core, req, verb, args):
        lab, iid = core.backend, self.instrument_id
        if verb in ('on', 'off'):
            lab.invoke(req.caller, iid, 'power.set', {'enabled': verb == 'on'}, req.request_id)
            return {'text': 'ok: %s is %s\n' % (iid, verb), 'json': {'enabled': verb == 'on'}}

        def shown():
            return lab.read(req.caller, iid, ['display.temperature_k'])['observations']['display.temperature_k']['value']
        before = shown()
        if before is None:
            raise CmdError('refused', 'OFF', 'the display is dark.', fix='`chemlab run %s on` first.' % iid)
        t0 = lab.now()
        while lab.now() - t0 < MAX_S:
            lab.advance(STABLE_S)
            now = shown()
            if abs(now - before) < STABLE_K - 0.01:
                break
            before = now
        else:
            raise CmdError('refused', 'UNSTABLE', 'the display still changes after %.0f s.' % MAX_S, fix='wait and measure again.')
        return {'text': '%.1f °C (stable after %.0f s)\n' % (now - 273.15, lab.now() - t0),
                'json': {'temperature_c': round(now - 273.15, 1), 'waited_s': lab.now() - t0}}
