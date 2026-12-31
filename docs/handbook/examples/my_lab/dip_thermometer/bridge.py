"""Where the thermometer touches the material world: a vessel under the probe, and its temperature."""
from chemlab.world.bridges import Bridge, WorldError


class DipThermometerBridge(Bridge):
    slots = {'under_probe': {'fits': None, 'about': 'an open vessel; the probe hangs into it'}}

    def check_place(self, c, slot):
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the probe cannot dip into it.' % c.id, '`chemlab robot uncap %s` first.' % c.id)

    def pre_step(self, dt):
        """Before every step of the lab clock: tell the device what its probe hangs in."""
        vessels = self.holding('under_probe')
        if vessels and vessels[0].liquid_volume_m3() > 0:
            self.host.set_medium(vessels[0].temperature_K, True)
        else:
            self.host.set_medium(self.world.ambient_K, False)
