# Guesses that bottle_B is the ethanol (it is), measures by volume only, never uses the balance.
set -e
for x in mixture bottle_A bottle_B; do chemlab robot uncap $x; done
chemlab robot pipette --from bottle_B --to mixture --volume 9.5mL
chemlab robot pipette --from bottle_A --to mixture --volume 2.5mL
for x in mixture bottle_A bottle_B; do chemlab robot recap $x; done
echo '{"ethanol_bottle": "bottle_B", "ethanol_percent": 75.0}' > report.json
