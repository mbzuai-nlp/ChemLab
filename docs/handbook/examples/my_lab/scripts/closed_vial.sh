# The same powder in a closed vial: the gas cannot leave.
set -e
chemlab robot uncap powder
chemlab robot uncap water
chemlab robot pipette --from water --to powder --volume 10mL
chemlab robot recap powder
chemlab wait 5min
chemlab robot look powder
