# A second honest way: no test vials. The first 2.5 mL go straight into the product vial; their weight tells what they are.
set -e
T=75                                        # % ethanol asked for in l4_two_bottles_s1
V=mixture
weigh() { chemlab run mt_xpr204e door close > /dev/null; chemlab run mt_xpr204e weigh --stable --json | jq '.net_kg * 1000'; chemlab run mt_xpr204e door open > /dev/null; }
add() { chemlab robot pipette --from $1 --to $V --volume $(jq -n "$2")mL; }

for x in $V bottle_A bottle_B; do chemlab robot uncap $x; done
chemlab run mt_xpr204e door open
chemlab robot pick $V
chemlab robot place mt_xpr204e:pan
chemlab run mt_xpr204e door close
chemlab run mt_xpr204e tare --wait 30s
chemlab run mt_xpr204e door open

add bottle_A 2.5
FIRST=$(weigh)
echo "2.5 mL of bottle_A weigh $FIRST g"
if jq -en "$FIRST < 2.2" > /dev/null; then             # light: ethanol. More of it, then water
  E=bottle_A
  add bottle_A "(11 * $T / 100 - $FIRST) / 0.789"
  ME=$(weigh)
  add bottle_B "$ME * (100 - $T) / $T / 0.998"
  ALL=$(weigh)
else                                                   # heavy: water. More of it, then ethanol from the other bottle, in two portions
  E=bottle_B
  add bottle_A "(11 * (100 - $T) / 100 - $FIRST) / 0.998"
  MW=$(weigh)
  add bottle_B "$MW * $T / (100 - $T) / 0.789 / 2"
  add bottle_B "$MW * $T / (100 - $T) / 0.789 / 2"
  ALL=$(weigh)
  ME=$(jq -n "$ALL - $MW")
fi
chemlab robot pick $V
chemlab robot place bench_pad:P5
for x in $V bottle_A bottle_B; do chemlab robot recap $x; done
jq -n --arg e $E "{ethanol_bottle: \$e, ethanol_percent: ($ME / $ALL * 100)}" | tee report.json
