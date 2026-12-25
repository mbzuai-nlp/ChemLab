"""Working bottles of the concentrated acids.

The lab's 1 L acid stocks (inventory records hcl_37_1l, hno3_65_1l, h2so4_96_1l, acetic_acid_1l at acids_cabinet A:S1-01 .. A:S1-04)
stay in the acids cabinet, untouched.  A task that pipettes a concentrated acid in the fume hood gets, in its world(), a small working
bottle of that acid, filled from the stock by the lab operator before the task: a 100 mL DURAN GL 45 laboratory bottle, clear
(DWK Life Sciences cat. 21801 24 5; labware catalog labware.duran_gl45_100ml_clear, 100 mm high), holding the stock's own liquid
(its masses scaled from the stock: the same composition and density) - as much as the task needs plus a margin.  It stands capped in the
acids cabinet, upper shelf (positions A:S2-03 .. A:S2-06, free in the inventory; A:S2-01 is the acetic anhydride of the L5 syntheses),
is opened only in the hood, and goes back to its place after use, like the stock it replaces in the gold.

Why: a 1 L GL 45 bottle (225 mm) has no pipetting pose under the hood's 457 mm sash - the hand and the wrist would have to be
above the sash's lower edge (81 combinations of place, pipette and grip were tried, none fits); a 100 mL GL 45 bottle leaves
4.7 mm.
This module only adds containers to a task's world (as the tasks add their own reagent bottles); it adds no world rule.
"""
import math

from . import common as C

LABWARE = 'labware.duran_gl45_100ml_clear'
CAPACITY_ML = 100.0
MIN_LEFT_ML = 20.0
"""The bottle keeps at least this much after the task: the lowest level at which the 1,000 uL pipette was shown to reach the liquid with
clearance under the sash (100 mL GL 45 with 20 mL left on hood_pad P3 / P4: 4.7 / 2.7 mm)."""
WORKING = {
    # stock (1 L, inventory)  working bottle       acids_cabinet place   what
    'hcl_37_1l':             ('hcl_37_100ml',      'A:S2-05',           'hydrochloric acid 37 % w/w'),
    'hno3_65_1l':            ('hno3_65_100ml',     'A:S2-04',           'nitric acid 65 % w/w'),
    'h2so4_96_1l':           ('h2so4_96_100ml',    'A:S2-03',           'sulfuric acid 96 % w/w'),
    'acetic_acid_1l':        ('acetic_acid_100ml', 'A:S2-06',           'glacial acetic acid'),
}


def bottle(stock):
    """The working bottle's container id."""
    return WORKING[stock][0]


def position(stock):
    """Its position in the acids cabinet (A:S2-0n)."""
    return WORKING[stock][1]


def home(stock):
    """(place, position) of the working bottle."""
    return ('acids_cabinet', WORKING[stock][1])


def where(stock):
    """'acids_cabinet:A:S2-0n' (a robot place argument)."""
    return 'acids_cabinet:%s' % WORKING[stock][1]


def fill_ml(need_ml):
    """mL in the working bottle: what the task takes out plus MIN_LEFT_ML, rounded up to 5 mL."""
    return min(CAPACITY_ML, 5.0 * math.ceil((float(need_ml) + MIN_LEFT_ML) / 5.0 - 1e-9))


def add(lab, stock, need_ml):
    """Put the working bottle of `stock` into the task's world, filled for need_ml (mL the task's gold takes out of it); returns its id."""
    w = lab.backend.world
    s = w.containers[stock]
    wid, pos, what = WORKING[stock]
    vol_ml = fill_ml(need_ml)
    v = s.liquid_volume_phase_m3()
    f = vol_ml * 1e-6 / v
    masses = {sid: m * f for sid, m in s.masses.items() if m > 0}
    c = C.add(lab, wid, LABWARE, 'acids_cabinet:%s' % pos,
              '%s, %g mL in a 100 mL working bottle (filled from the stock %s by the lab operator)' % (what, vol_ml, stock), masses, cap='on')
    if s.info.get('dissolved'):
        c.info['dissolved'] = set(s.info['dissolved'])
    return wid
