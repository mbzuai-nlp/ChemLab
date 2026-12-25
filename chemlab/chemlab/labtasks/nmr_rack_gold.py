"""row 266, EB_NMR_RACK=1: the text golds of the tasks that use the Norell 5 mm NMR tube.  A capped tube on its 2 mm base tips over (motion-1, pb_est1 #73), so it never
stands free: the clean tube is fetched from its rack (world place nmr_tube_rack, bench row left of the hood) instead of the glassware cabinet, worked in the hood's decapping clamp instead of on a hood pad, and
goes back to the rack after the measurement instead of onto a pad.  The Spinsolve is switched on while the hand is free, at the fetch.  Applied once to the gold text; a gold without these lines stays as it is."""
import re

SUBS = (
    # fetch: the rack stands at the fume hood; the spectrometer switched on before, with a free hand
    (re.compile(r'r robot goto storage(\n\s*)r robot pick (nmr_tube_\d+|\$TUBE)\b'), r'r robot goto analysis\1r run magritek_spinsolve80 power on\1r robot goto fume_hood\1r robot pick \2'),
    (re.compile(r'(r run magritek_spinsolve80 power on\n)(r robot pick nmr_tube_1\b)'), r'\1r robot goto fume_hood\n\2'),
    (re.compile(r'(r robot goto analysis\n)r run magritek_spinsolve80 power on\n(r robot place magritek_spinsolve80:probe)'), r'\1\2'),
    # in the hood: in the decapping clamp
    (re.compile(r'(r robot pick (?:nmr_tube_\d+|\$TUBE)\n\s*r robot goto fume_hood\n\s*)r robot place hood_pad:P\d+\b'), r'\1r robot place hood_clamp:C1'),
    # back: after the measurement, into its own seat
    (re.compile(r'(r robot pick \$TUBE)(\n\s*)r robot place analysis_pad:P\$i\b'), r'\1\2r robot goto fume_hood\2r robot place nmr_tube_rack:R$i'),
    (re.compile(r'(r robot pick nmr_tube_1)(\n\s*)r robot place analysis_pad:P\d+\b'), r'\1\2r robot goto fume_hood\2r robot place nmr_tube_rack:R1'),
    (re.compile(r'(r robot pick \$TUBE)(\n\s*)r robot place analysis_pad:P1\b'), r'\1\2r robot goto fume_hood\2r robot place nmr_tube_rack:R1'),
    (re.compile(r'if \[ \$k -le 5 \]; then aliquot \$TUBE analysis analysis_pad:P\$\(\(k\+1\)\); else aliquot \$TUBE storage storage_pad:P\$\(\(k-5\)\); fi'),
     'aliquot $TUBE fume_hood nmr_tube_rack:R$((k+1))'),
)


def rewrite(gold):
    if not gold or 'nmr_tube_' not in gold:
        return gold
    for rx, rep in SUBS:
        gold = rx.sub(rep, gold)
    return gold
