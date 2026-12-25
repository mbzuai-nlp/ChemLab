"""The lab's material world: containers with a ledger of what is in them, where they are, and the processes that change them.

The instruments (Chemistry-Sim runtimes) model their own machines; this package models the matter that moves between them:

* substances.py - the shared substance table (assets/reactions/substances.json) plus the material properties the unit
  operations need (assets/reactions/material_properties.json), with sources;
* ledger.py     - ``Container``: mass per substance id (kg, float64), temperature, cap, location, agent-visible label;
* kinetics.py   - reaction kinetics of one container from the shared reaction templates (a scalar port of Matterix
  ``ReactionKinetics``, same five rate levels and the same conditions, so the fast lab and Isaac agree);
* world.py      - ``LabWorld``: the container registry, places and instrument slots, the robot, the bridges to the
  instruments and the step that runs every process on the lab clock.

Everything here is trusted host side: the agent sees the world only through ``chemlab robot ...`` and ``chemlab list
--inventory`` (labels, places, caps, a by-eye fill level), never the ledger.
"""
