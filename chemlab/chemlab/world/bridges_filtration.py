"""The vacuum line for filtration: the VACUUBRAND PC 3001 VARIO select in the fume hood pumps a suction flask through a hose
(via the cold trap the default lab already connects to it: default_world 'flask_2l').  A filter flask stands at the pump's
``filter_flask`` slot; a Büchner funnel set on it (``place FUNNEL at FLASK:top``) filters under the line's pressure
(world/workup.filter_step).  The runtime is not changed: the line pressure is the pump's own ``vacuum.pressure_pa`` (a stopped
pump leaves the line under vacuum until it is vented).

Assumption, stated: the filter flask joins the pump's 2 L cold-trap volume, so the runtime's chamber stands for flask + trap; the
air a dry cake lets through is not fed back to the pump (its chamber has no leak input), so the line holds its pressure while
the cake is drawn dry.
"""
from .bridges import BRIDGES, Bridge, _num
from .world import WorldError

P_ATM = 101325.0


class FiltrationLineBridge(Bridge):
    slots = {'filter_flask': {'fits': ('filter_flask',), 'about': 'vacuum hose to the side arm of a suction flask (filtration)'}}

    def line_pressure_pa(self):
        """The pump's chamber pressure (the runtime's truth): a stopped pump leaves the line under vacuum until it is vented."""
        return min(P_ATM, _num(self.ev('vacuum.pressure_pa').get('vacuum.pressure_pa'), P_ATM))

    def check_remove(self, c, slot):
        top = self.world.occupant({'on': c.id})
        if top is not None:
            raise WorldError('SOMETHING_ON_TOP', '%s carries %s.' % (c.id, top.id), 'take %s off first.' % top.id)

    def on_place(self, c, slot):
        return 'the vacuum hose is on the side arm of %s; set a Büchner funnel on it (%s:top) and run the pump to filter' % (c.id, c.id)

    def active(self):
        return any(f.family == 'buchner_funnel' and f.location.get('on') == c.id and f.masses
                   for c in self.holding() for f in self.world.containers.values())


BRIDGES['vacuubrand_pc3001_vario_select'] = FiltrationLineBridge
