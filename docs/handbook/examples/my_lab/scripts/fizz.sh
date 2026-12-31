# Water onto the fizzy powder, on the balance: the vial gets lighter while the gas leaves.
set -e
chemlab robot uncap powder
chemlab robot uncap water
chemlab run mt_xpr204e door open
chemlab robot pick powder
chemlab robot place mt_xpr204e:pan
chemlab robot pipette --from water --to powder --volume 10mL
chemlab run mt_xpr204e door close
chemlab wait 10
for i in 1 2 3 4 5 6 7; do
  chemlab run mt_xpr204e weigh --json | jq -r '"\(.time_s) s   \(.gross_kg * 1e7 | round / 1e4) g"'
  chemlab wait 30
done
