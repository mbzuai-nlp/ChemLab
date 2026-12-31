# The classic mistake: weighs properly, knows the ethanol, then mixes 75 parts by volume with 25 parts by volume.
set -e
for x in test_1 mixture bottle_A bottle_B; do chemlab robot uncap $x; done
chemlab run mt_xpr204e door open
chemlab robot pick test_1
chemlab robot place mt_xpr204e:pan
chemlab run mt_xpr204e door close
chemlab run mt_xpr204e tare --wait 30s
chemlab run mt_xpr204e door open
chemlab robot pipette --from bottle_B --to test_1 --volume 5mL
chemlab run mt_xpr204e door close
chemlab run mt_xpr204e weigh --stable              # 3.9 g: ethanol
chemlab robot pipette --from bottle_B --to mixture --volume 9mL
chemlab robot pipette --from bottle_A --to mixture --volume 3mL
for x in mixture bottle_A bottle_B; do chemlab robot recap $x; done
echo '{"ethanol_bottle": "bottle_B", "ethanol_percent": 75.0}' > report.json
