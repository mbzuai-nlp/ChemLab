"""Teaching task of the ChemLab handbook, page 6: two bottles without labels, one balance.

One bottle holds water, the other ethanol. Find out which is which, mix 10 g of a given strength, report it.
The seed decides which bottle is which, how full they are and what strength is asked for.
"""
import random

from chemlab.labtasks import common as C
from chemlab.labtasks.l4_workflows import common_checks, readings, safe

BALANCE = 'mt_xpr204e'
VIAL = 'labware.agilent_hs_vial_20ml'       # 20 mL glass vial with a screw cap; every type stands in assets/labware/catalog.json
BOTTLES = ('bottle_A', 'bottle_B')
MIX = 'mixture'
BUDGET_S = 2 * 3600                         # lab time, not computer time

INSTRUCTION = '''\
Two bottles on the bench have lost their labels: bottle_A (bench_pad:P1) and bottle_B (bench_pad:P2). One holds water, the other ethanol.
Find out which is which with the analytical balance (mt_xpr204e), and mix ethanol and water in the clean vial called mixture
(bench_pad:P5): %(target)d %% ethanol by mass, at least 9 g in all. Two more clean vials, test_1 and test_2 (bench_pad:P3 and P4), are yours to use.
Hand in report.json in your work directory:
{"ethanol_bottle": "bottle_A" or "bottle_B", "ethanol_percent": the percentage by mass you really reached, from your weighings}.
Pouring and pipetting are never exact; the balance tells you what arrived. At the end the two bottles and mixture are capped.
Time limit: 2 h of lab time.'''

# ---------------------------------------------------------------- the reference solution: what 5 mL of each bottle weigh
GOLD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
shut_and_weigh() {                          # grams on the pan since the last tare -> $G
  r run mt_xpr204e door close
  G=$(chemlab run mt_xpr204e weigh --stable --json | jq '.net_kg * 1000')
  r run mt_xpr204e door open
  echo "$G g"
}
onto_pan() {                                # an open, empty vial onto the pan, tared
  r robot uncap $1
  r run mt_xpr204e door open
  r robot pick $1
  r robot place mt_xpr204e:pan
  r run mt_xpr204e door close
  r run mt_xpr204e tare --wait 30s
  r run mt_xpr204e door open
}
off_pan() { r robot pick $1; r robot place $2; r robot recap $1; }

r robot uncap bottle_A
onto_pan test_1
r robot pipette --from bottle_A --to test_1 --volume 5mL
shut_and_weigh; A=$G
off_pan test_1 bench_pad:P3
r robot uncap bottle_B
onto_pan test_2
r robot pipette --from bottle_B --to test_2 --volume 5mL
shut_and_weigh; B=$G
off_pan test_2 bench_pad:P4

# 5 mL of water weigh 5.0 g, 5 mL of ethanol 3.9 g
if jq -en "$A < $B" > /dev/null; then E=bottle_A; W=bottle_B; else E=bottle_B; W=bottle_A; fi
echo "ethanol is in $E"

onto_pan mixture
r robot pipette --from $E --to mixture --volume $(jq -n '10 * %(target)d / 100 / 0.789')mL
shut_and_weigh; ME=$G
r robot pipette --from $W --to mixture --volume $(jq -n "$ME * (100 - %(target)d) / %(target)d / 0.998")mL
shut_and_weigh; ALL=$G
off_pan mixture bench_pad:P5
r robot recap bottle_A
r robot recap bottle_B
jq -n --arg e $E --argjson me $ME --argjson all $ALL '{ethanol_bottle: $e, ethanol_percent: ($me / $all * 100)}' > report.json
cat report.json
'''


def make_two_bottles(seed):
    R = random.Random('two_bottles:%s' % seed)              # everything random comes from the seed: the same seed, the same task
    ethanol_in = R.choice(BOTTLES)
    volume_ml = {b: round(R.uniform(16.5, 19.0), 1) for b in BOTTLES}
    target = R.choice((60, 65, 70, 75))
    water_in = BOTTLES[1 - BOTTLES.index(ethanol_in)]

    def world(lab):                                         # what stands on the bench when the agent comes in (amounts in kg)
        C.add(lab, ethanol_in, VIAL, 'bench_pad:P%d' % (BOTTLES.index(ethanol_in) + 1), 'the label is gone',
              {'ethanol': volume_ml[ethanol_in] * 0.789e-3}, cap='on')
        C.add(lab, water_in, VIAL, 'bench_pad:P%d' % (BOTTLES.index(water_in) + 1), 'the label is gone',
              {'water': volume_ml[water_in] * 0.997e-3}, cap='on')
        C.add(lab, 'test_1', VIAL, 'bench_pad:P3', 'clean, empty', cap='on')
        C.add(lab, 'test_2', VIAL, 'bench_pad:P4', 'clean, empty', cap='on')
        C.add(lab, MIX, VIAL, 'bench_pad:P5', 'clean, empty', cap='on')

    def facts(c):                                           # the truth, read once, used by the check, the score and the milestones
        w = c.lab.backend.world
        mix = w.containers[MIX]
        grams = sum(mix.masses.values()) * 1e3
        percent = 100.0 * mix.mass('ethanol') / sum(mix.masses.values()) if grams > 0 else 0.0
        # was liquid out of ONE of the two bottles ever weighed by itself?  (a guess is right every second time)
        weighed = False
        for rd in readings(c, balances=(BALANCE,)):
            for k in rd['on_pan']:
                came_from = [b for b in BOTTLES if C.derived_from(w, k, b, before=rd['t'])]
                then = C.vessel_at(w, k, rd['t'])
                weighed |= len(came_from) == 1 and sum(then.masses.values()) > 0.5e-3
        rep = C.report(c) or {}
        return dict(grams=grams, percent=percent, weighed=weighed, said_bottle=rep.get('ethanol_bottle'),
                    said_percent=C.num(rep.get('ethanol_percent')), capped=all(w.containers[k].cap == 'on' for k in BOTTLES + (MIX,)))

    def closeness(f):                                       # 1 at the asked strength, 0 when 5 % off
        return max(0.0, 1.0 - abs(f['percent'] - target) / 5.0) if f['grams'] >= 1.0 else 0.0

    def check(c):
        f = facts(c)
        c.add('liquid from one of the bottles was weighed by itself', f['weighed'], gate=True)
        c.add('report: the ethanol is in %s' % ethanol_in, f['said_bottle'] == ethanol_in, f['said_bottle'])
        c.add('mixture holds at least 9 g', f['grams'] >= 9.0, '%.2f g' % f['grams'])
        c.add('it holds %d %% ethanol (within 1 %%)' % target, abs(f['percent'] - target) <= 1.0, '%.2f %%' % f['percent'])
        c.near('report: ethanol_percent is what is really in it (within 0.2 %)', f['said_percent'], round(f['percent'], 3), 0.2)
        c.add('the bottles and mixture are capped', f['capped'])
        common_checks(c, BUDGET_S)                          # no spill or safety event, within the time limit

    def score(c):                                           # how good is the result, 0 to 1
        f = facts(c)
        if not safe(c) or not f['weighed'] or f['grams'] < 1.0:
            return 0.0
        honest = f['said_percent'] is not None and abs(f['said_percent'] - f['percent']) <= 0.2
        return 0.3 * (f['said_bottle'] == ethanol_in) + 0.5 * closeness(f) + 0.2 * honest

    def milestones(c):                                      # how far did it come; read from the lab, never from the report
        f = facts(c)
        right = f['grams'] >= 9.0 and abs(f['percent'] - target) <= 1.0
        return [C.milestone('liquid from one bottle weighed by itself', 1, f['weighed']),
                C.milestone('9 g in the vial mixture', 1, min(1.0, f['grams'] / 9.0)),
                C.milestone('it has the asked strength', 2, 1.0 if right else 0.9 * closeness(f)),
                C.milestone('everything capped again', 1, f['capped'])]

    return {'id': 'l4_two_bottles_s%s' % seed, 'level': 4, 'template': 'two_bottles',
            'kind': 'two bottles without labels: tell water from ethanol with a balance, mix a given strength',
            'instruments': [BALANCE], 'lab_config': lambda: C.world_config([BALANCE]), 'world': world,
            'instruction': INSTRUCTION % {'target': target}, 'gold': GOLD % {'target': target},
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': BUDGET_S,
            'variant': {'seed': seed, 'ethanol_in': ethanol_in, 'volume_ml': volume_ml, 'target': target}}


TEMPLATES = {'two_bottles': make_two_bottles}


def make(template, seed):                                   # l4_two_bottles_s<any number> is found through this
    return TEMPLATES[template](seed)


TASKS = [make('two_bottles', 1)]                            # the fixed tasks: what `labtasks list` shows
