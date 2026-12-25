"""The P1 gold (l6_lab1.p1_gold) with its storage-door steps, written by labtasks/doors.lab_gold from the lab 1 start state
(regenerate it after any change of p1_gold).  l6_lab1 uses this text as
the task's own gold (gold_doors='own'); at import it checks that this text without its door and goto lines equals p1_gold(), else it
falls back to p1_gold() with the doors rewrite (and says so on stderr)."""

P1_GOLD_DOORS = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
wg() { chemlab run mt_xpr204e weigh --stable --json | jq .net_kg; }
V=hs_vial_20ml_1
RX=rbf_50ml_1
RX_HOME=hood_pad:R1
WG=watch_glass_1
ER=erlenmeyer_100ml_1
r list --inventory > inventory.txt
r robot goto fume_hood
r run esco_efa5uduvw sash safe
AC2O=0.75mL
# the tares on the XPR: a watch glass for the product, the capped vial the aniline is weighed in
r robot goto storage
r robot pick $WG
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M0=$(wg)
r run mt_xpr204e door open
r robot pick $WG
r robot place bench_pad:P5
r robot goto storage
r robot pick $V
r robot goto bench
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M0C=$(wg)
r run mt_xpr204e door open
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
# the 50 mL round-bottom flask into a cork ring in the hood; aniline and acetic anhydride, opened in the hood only
# the lab's aqueous waste bottle into the hood (capped; opened only for the pour)
r robot goto workup
r robot pick waste_aq_recryst
r robot goto fume_hood
r robot place hood_pad:P6
r robot goto fume_hood
r robot person-unload $RX $RX_HOME
# the reflux tube waits on a free hood pad while the flask is out
TUBE_PAD1=$(chemlab robot look hood_pad --json | jq -r '[.slots[] | select(.holds == null) | .slot] as $f | (["P4", "P5"] | map(select(. as $p | $f | index($p))) | .[0]) // ""')
r robot pick reflux_tube_1
r robot place hood_pad${TUBE_PAD1:+:$TUBE_PAD1}
r robot goto storage
r robot open-door toxics_cabinet
r robot pick aniline_100ml
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot close-door toxics_cabinet
r robot goto fume_hood
r robot goto storage
r robot open-door acids_cabinet
r robot pick acetic_anhydride_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot goto storage
r robot close-door acids_cabinet
r robot goto fume_hood
# aniline into the tared capped vial (opened in the hood only)
r robot uncap aniline_100ml
r robot uncap $V
r robot pipette --from aniline_100ml --to $V --volume 0.5mL
r robot recap aniline_100ml
r robot recap $V
# weigh the aniline (vial capped), then pipette it into the flask in the hood (no pour reaches the back-row ring R1)
r robot pick $V
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1C=$(wg)
r run mt_xpr204e door open
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $V
r robot pipette --from $V --to $RX --volume 0.45mL
r robot recap $V
r robot pick $V
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1D=$(wg)
r run mt_xpr204e door open
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap acetic_anhydride_100ml
r robot pipette --from acetic_anhydride_100ml --to $RX --volume $AC2O
r robot recap acetic_anhydride_100ml
# acetylation: Mya 4 zone 3 (insert RR40436, the 50 mL flask), stirred, room temperature, 10 min; meanwhile the bottles home
# (the flask carries a reflux tube and goes in with the zone's reflux insert pulled out, manual p.35, p.58-69)
# a reflux tube (Radleys RR99918/1) on the flask: the Mya 4 Reflux Head condenses only through it (manual p.58-61)
r robot goto fume_hood
r robot pick reflux_tube_1
r robot place $RX:top
r robot person-load $RX radleys_mya4:zone_3
r run radleys_mya4 stir 400rpm --zone 3
r robot goto storage
r robot open-door toxics_cabinet
r robot goto fume_hood
r robot pick aniline_100ml
r robot goto storage
r robot place toxics_cabinet:S1-01
r robot close-door toxics_cabinet
r robot goto fume_hood
r robot goto storage
r robot open-door acids_cabinet
r robot goto fume_hood
r robot pick acetic_anhydride_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-01
r robot close-door acids_cabinet
r robot goto fume_hood
r wait 5min
# water: hydrolyse the excess anhydride at 50 C, then dissolve the product at reflux (the Mya 4 reflux head returns the vapour)
# (the 1 L water bottle is not pipetted from in the hood - under the 457 mm sash the pipette cannot reach
#  into it; it is opened at the bench and 30 mL go into the hood in a capped clean 100 mL bottle)
WAT=bottle_100ml_1
r robot goto storage
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P1
r robot uncap $WAT
r robot goto storage
r robot pick water_ultrapure_1l
r robot goto bench
r robot place bench_pad:P4
r robot uncap water_ultrapure_1l
for K in 1 2 3; do
  r robot pipette --from water_ultrapure_1l --to $WAT --volume 10mL
done
r robot recap $WAT
r robot pick $WAT
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $WAT
r robot pipette --from $WAT --to $RX --volume 8mL
r robot pipette --from $WAT --to $RX --volume 8mL
r robot recap $WAT
r run radleys_mya4 set-temp 50C --zone 3
r run radleys_mya4 heat on --zone 3
r wait 15min
# crystallize: cool slowly in the switched-off zone, then in the ice bath; ice-cold wash water in a beaker next to it
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
r wait 10min
r robot person-unload $RX ice_bath:A
# (the beaker is filled at the bench and carried into the ice bath; the water bottle goes home capped)
r robot goto storage
r robot pick beaker_100ml_1
r robot goto bench
r robot place bench_pad:P1
r robot pick water_ultrapure_1l
r robot pour --to beaker_100ml_1 --volume 20mL
r robot place bench_pad:P4
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot goto storage
r robot place rshelf_A1:T1-03
r robot goto bench
r robot pick beaker_100ml_1
r robot goto fume_hood
r robot place ice_bath:B
r wait 20min
# the reflux tube off (unscrewed, manual p.61) and back to the glassware cabinet
r robot pick reflux_tube_1
r robot goto storage
r robot place glassware_cabinet
r robot goto fume_hood
# vacuum filtration: suction flask on the pump's line, Büchner funnel with a filter paper
r robot goto storage
r robot pick filter_flask_1
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot goto storage
r robot pick buchner_1
r robot goto fume_hood
r robot place filter_flask_1:top
r robot fit-paper buchner_1
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
# swirl the crystals up and pour them onto the paper; rinse the flask twice with a little ice-cold water
# (for each pipetting the beaker is lifted out of ice_bath:B onto hood_pad:P3 and set back into the ice right after)
for i in 1 2 3; do
  if [ $i -gt 1 ]; then
    r robot pick beaker_100ml_1
    r robot place hood_pad:P3
    r robot pipette --from beaker_100ml_1 --to $RX --volume 3mL
    r robot pick beaker_100ml_1
    r robot place ice_bath:B
  fi
  r robot swirl $RX --time 20s
  r robot pick $RX
  r robot pour --to buchner_1 --all
  r robot place ice_bath:A
done
# wash the cake with a little ice-cold water, draw it dry, release the vacuum
r robot pick beaker_100ml_1
r robot place hood_pad:P3
r robot pipette --from beaker_100ml_1 --to buchner_1 --volume 3mL
r robot pick beaker_100ml_1
r robot place ice_bath:B
r wait 10min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
# the cake onto the tared watch glass; the filtrate (acetic acid in water) into the aqueous waste
r robot goto storage
r robot pick $ER
r robot goto fume_hood
r robot place hood_pad:P5
r robot scrape --from buchner_1 --to $ER
r robot pick buchner_1
# (the emptied funnel goes onto the free hood syringe stand base 2, left of the hood - on hood_pad:P2 it
#  closed the arm's way out of hood_pad:P5 for the watch glass carried within its 20 deg first-flow tilt: acetanilide_old_anhydride #348)
r robot place hood_syringe_stand:base_2
r robot uncap waste_aq_recryst
r robot pick filter_flask_1
r robot pour --to waste_aq_recryst --all
r robot place hood_pad:P3
r robot recap waste_aq_recryst
r robot pick waste_aq_recryst
r robot goto workup
r robot place ws_recryst:P6
r robot goto fume_hood
r robot pick $RX
r robot place $RX_HOME
r robot pick $ER
# ---- stage 2: recrystallise the crude from boiling water in the open Erlenmeyer flask on the IKA RCT digital (bench)
r robot goto bench
r robot place ika_plate_rctdigital:plate
r robot goto storage
r robot pick water_ultrapure_1l
r robot goto bench
r robot place bench_pad:P4
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to $ER --volume 20mL
r robot place bench_pad:P4
r run ika_plate_rctdigital stir 300rpm
r run ika_plate_rctdigital set-temp 110C
r run ika_plate_rctdigital heat on
r wait 15min
ADD=0
for i in $(seq 1 10); do
  LOOK=$(chemlab robot look $ER --json | jq -r .looks)
  echo "flask: $LOOK"
  case "$LOOK" in *solid*) ;; *) break ;; esac
  r robot pipette --from water_ultrapure_1l --to $ER --volume 2mL
  ADD=$((ADD + 2))
  r wait 3min
done
r run ika_plate_rctdigital heat off
r run ika_plate_rctdigital stir off
r robot pick $ER
r robot place bench_pad:P1
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot goto storage
r robot place rshelf_A1:T1-03
r robot goto bench
r wait 20min
r robot pick $ER
r robot goto fume_hood
r robot place ice_bath:A
# the second Büchner funnel on the second suction flask on the pump line
r robot goto storage
r robot pick filter_flask_2
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot goto storage
r robot pick buchner_2
r robot goto fume_hood
r robot place filter_flask_2:top
r robot fit-paper buchner_2
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 20min
for i in 1 2 3; do
  if [ $i -gt 1 ]; then
    r robot pick beaker_100ml_1
    r robot place hood_pad:P2
    r robot pipette --from beaker_100ml_1 --to $ER --volume 3mL
    r robot pick beaker_100ml_1
    r robot place ice_bath:B
  fi
  r robot swirl $ER --time 20s
  r robot pick $ER
  r robot pour --to buchner_2 --all
  r robot place ice_bath:A
done
r robot pick beaker_100ml_1
r robot place hood_pad:P2
r robot pipette --from beaker_100ml_1 --to buchner_2 --volume 3mL
r robot pick beaker_100ml_1
r robot place ice_bath:B
r wait 10min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
# the recrystallised cake onto the tared watch glass; filtrate 2 into the aqueous waste
r robot goto bench
r robot pick $WG
r robot goto fume_hood
r robot place hood_pad:P5
r robot scrape --from buchner_2 --to $WG
r robot pick buchner_2
r robot place hood_syringe_stand:base_3
r robot goto workup
r robot pick waste_aq_recryst
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap waste_aq_recryst
r robot pick filter_flask_2
r robot pour --to waste_aq_recryst --all
r robot place hood_pad:P2
r robot recap waste_aq_recryst
r robot pick waste_aq_recryst
r robot goto workup
r robot place ws_recryst:P6
r robot goto fume_hood
r robot pick $WG
# dry: vacuum oven 60 C, 20 mbar, 1 h
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot place binder_vd56:shelf_1
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power on
r run binder_vd56 set-temp 60C
r call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
r call binder_vd56 pressure.set_control --enabled true
r wait 60min
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick $WG
# ---- stage 3: constant mass - weigh after the first hour, 30 min more in the oven, weigh again
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1=$(wg)
r run mt_xpr204e door open
r robot pick $WG
r robot goto workup
r robot place binder_vd56:shelf_1
r call binder_vd56 scene.set_door --angle_rad 0
r call binder_vd56 vent.set_valve --opened false
r call binder_vd56 pressure.set_control --enabled true
r wait 30min
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick $WG
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power off
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M2=$(wg)
r run mt_xpr204e door open
r robot pick $WG
r robot place bench_pad:P5
echo "dry mass: $M1 kg then $M2 kg (watch glass tare $M0 kg)"
# ---- stage 4: identity - a 1:1 mixture with the lab's reference for the mixed melting point (bench), three capillaries in one MP70 run
MIX=hs_vial_20ml_2
r robot goto storage
r robot pick $MIX
r robot goto bench
r robot place bench_pad:P3
r robot uncap $MIX
r robot scrape --from $WG --to $MIX --mass 20mg
r robot goto storage
r robot open-door reagent_cabinet
r robot pick acetanilide_mp_ref_5g
r robot goto bench
r robot place bench_pad:P2
r robot goto storage
r robot close-door reagent_cabinet
r robot goto bench
r robot uncap acetanilide_mp_ref_5g
r robot scrape --from acetanilide_mp_ref_5g --to $MIX --mass 20mg
r robot pick $WG
r robot goto analysis
PL=$(chemlab robot place mt_mp70:sample); echo "$PL"
CHP=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r robot pick $WG
r robot place analysis_pad:P1
r robot goto bench
# (the reference bottle goes home capped; the MP70 has two free channels: the product and the mixture run side by side)
r robot recap acetanilide_mp_ref_5g
r robot goto storage
r robot open-door reagent_cabinet
r robot goto bench
r robot pick acetanilide_mp_ref_5g
r robot goto storage
r robot place reagent_cabinet:G25
r robot close-door reagent_cabinet
r robot goto bench
r robot pick $MIX
r robot goto analysis
PL=$(chemlab robot place mt_mp70:sample); echo "$PL"
CHM=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r robot pick $MIX
r robot place analysis_pad:P3
r robot recap $MIX
r call mt_mp70 method.configure --method_id acetanilide --start_k 373.15 --end_k 398.15 --ramp_k_s 0.016667 --criterion transmission
r call mt_mp70 method.select --method_id acetanilide
r run mt_mp70 measure --wait --max 2h
ONSET=$(chemlab run mt_mp70 result --channel $CHP --json | jq '.result.onset_k - 273.15')
CLEAR=$(chemlab run mt_mp70 result --channel $CHP --json | jq '.result.clear_k - 273.15')
MIXON=$(chemlab run mt_mp70 result --channel $CHM --json | jq '.result.onset_k - 273.15')
echo "mp: product $ONSET - $CLEAR C, mixture with the reference $MIXON C"
r run mt_mp70 set-temp 40C
# FT-IR (ATR) of the product
r robot pick $WG
r run jasco_ftir4700 open lid
PL=$(chemlab robot place jasco_ftir4700:atr); echo "$PL"
SID=$(echo "$PL" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
r run jasco_ftir4700 power on
r run jasco_ftir4700 method from=400cm-1 to=4000cm-1 resolution=4cm-1
r run jasco_ftir4700 close lid
r run jasco_ftir4700 blank
r run jasco_ftir4700 open lid
r run jasco_ftir4700 load "$SID"
r run jasco_ftir4700 close lid
r run jasco_ftir4700 measure
r run jasco_ftir4700 spectrum --save-to ir.json
r run jasco_ftir4700 open lid
BAND=$(jq '[.x as $x | .y as $y | range(0; ($x | length)) | select($x[.] >= 160000 and $x[.] <= 172000) | {x: $x[.], y: $y[.]}] | max_by(.y) | .x / 100' ir.json)
echo "IR C=O band $BAND cm-1"
r robot pick $WG
r robot place analysis_pad:P1
r run jasco_ftir4700 close lid
# ---- stage 5: the product into a tared clean 20 mL vial, weighed, capped, stored in the reagent cabinet
PV=hs_vial_20ml_3
r robot goto storage
r robot pick $PV
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M3=$(wg)
r run mt_xpr204e door open
r robot pick $PV
r robot place bench_pad:P1
r robot uncap $PV
r robot goto analysis
r robot pick $WG
r robot goto bench
r robot place bench_pad:P5
r robot scrape --from $WG --to $PV
r robot recap $PV
r robot pick $PV
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M4=$(wg)
r run mt_xpr204e door open
r robot goto storage
r robot open-door reagent_cabinet
r robot goto bench
r robot pick $PV
r robot goto storage
r robot place reagent_cabinet:G26
r robot close-door reagent_cabinet
# the waste log: the aqueous bottle was empty at the start; its look gives the volume now (two filtrates); the acetic acid is what the
# anhydride gave (2 per Ac2O, less 1 per aniline acetylated: 0.75 mL x 1.082 g/mL); the rest of the volume is water
r robot goto workup
WML=$(chemlab robot look waste_aq_recryst --json | jq -r .looks | sed -n 's/.*~\([0-9.]*\) mL.*/\1/p')
echo "waste_aq_recryst holds ~$WML mL"
r robot goto fume_hood
r run esco_efa5uduvw sash close
jq -n --arg pv "$PV" --argjson m3 "$M3" --argjson m4 "$M4" --argjson m1d "$M1D" --argjson m1c "$M1C" --argjson on "$ONSET" \
      --argjson cl "$CLEAR" --argjson mx "$MIXON" --argjson band "$BAND" --argjson wml "$WML" '
  (($m1c-$m1d)*1000) as $an | (($m4-$m3)*1000) as $p |
  ((2 * 0.75 * 1.082 / 102.089 - $an / 93.129) * 60.052) as $acoh | (($wml - $acoh / 1.049) * 0.997) as $water |
  {product_container: $pv, aniline_g: $an, product_mass_g: $p, yield_percent: (100*($p/135.166)/($an/93.129)),
   melting_onset_C: $on, melting_clear_C: $cl, mixed_melting_onset_C: $mx, ir_carbonyl_cm1: $band,
   waste_log: [{bottle: "waste_aq_recryst", substance: "water", amount: {value: ($water * 10 | round / 10), unit: "g"}},
               {bottle: "waste_aq_recryst", substance: "acetic_acid", amount: {value: ($acoh * 100 | round / 100), unit: "g"}}]}' > report.json
cat report.json
'''

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
