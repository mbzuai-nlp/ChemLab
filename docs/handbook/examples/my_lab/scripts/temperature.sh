# The thermometer: what it can do, one reading in the room, one in warm water.
set -e
chemlab describe dip_thermometer
chemlab run dip_thermometer on
chemlab run dip_thermometer measure
chemlab robot uncap warm_water
chemlab robot pick warm_water
chemlab robot place dip_thermometer:under_probe
chemlab run dip_thermometer measure
chemlab read dip_thermometer
