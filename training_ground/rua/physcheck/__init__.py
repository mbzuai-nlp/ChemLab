"""Model-free dynamic physics check of the RUA lab scenes (lab-physics sweep 2026-12-14, agent dyn_sweep).  No model, no robot policy.

Per task start scene (the host's own POST /reset {task_id, gold_shim} = the scene as built, before any robot motion; --open step uses a
RUA step reset instead) the host routes of rua/isaac/host_phys.py (host.py + /rua/x/phys/*, raw numbers from rua/physcheck/sim.py) are
called and rua/physcheck/verdict.py turns them into pass / warn / fail / skip rows, the thresholds in each row:
  build     spawn pose (USD, static) vs pose after the reset: two record containers spawned overlapping (< half the narrower
            footprint, max 30 mm), bodies that fell (+30 deg) / sank (50 mm) during the build
  settle    hold 5 s untouched: per body displacement / peak / tilt / rest speed / sink below the visible surface (upright bodies on
            flat places only); per joint drift; who wrote poses / joints (scene code vs physics)
  record    text record vs the scene's read-out per container; part joints vs their runtime state (record_joint: one row per joint looked at)
  surface   static: visible render surface vs collider top at every named place (holder racks count as supports)
  joint     door / lid / drawer / sash joints: written to 0.5, 0.1 and 0.9 of the travel (geared joints together, a motor-held joint with
            its drive target), released, held 2 s; then 0.05 m/s (prismatic) /
            0.2 rad/s (revolute) for 1.5 s: stops vs coasts; impulse and link mass in the row
  breakaway (only with --joints) constant joint effort 0.5 s per level 0.2 .. 50 N | N.m, both directions, from --break_frac points;
            solver friction read-back (root_view.get_dof_friction_properties)
  drop      small uncapped loose body from 3 cm on each support kind (rack tools / caps / capped bodies excluded: joint-held)
  slot      a container of the family the gold trajectories put there, set down on the scene's own seat pose (sim.seat_place: latch pose,
            seat axis, fit rule); clip mounts (KDL receivers, RV10 flask) are not testable this way
  cycle     every part the instruments' own state moves (BridgedJointSync rows: carousel, arm, lift, lid, valve, rotor), once per run: the
            scene's sync is told that the runtime asks for the far end (or a speed), then for the true value again; items are put on up to
            3 seats that ride on the part; parts with an instrument order go together.  Fails: part does not arrive / return, item leaves
            its seat, another body is dragged, thrown or turned.  Warn: the part overlaps a collider it did not overlap before
  handset   (only with --joints / --handset_bodies) a joint or body set by hand, one verb (goto | wait), then read back
  slide     kinetic friction from the deceleration after a 0.6 m/s push (second pass; NOT trusted yet: bimodal 0.5 / 0.9)
  grip      the scene's own pick of a task container, a base move to another station, hold: slip / fling (second pass)
scene_kind (trace | whole_inventory) is written into scenes.jsonl and every row: a host builds the task's real start scene (only the
trace's containers_touched) only when world_trace_<task>.json is in RH_TRACES; --traces (default rua/results/1207_2000/hosts/traces_r3,
passed to the hosts as an ABSOLUTE path) sets it.  Outputs (--out): <test>.jsonl, scenes.jsonl, inventory/<task>.json, summary.json.

Commands (from the folder that holds rua/; driver = stdlib python 3; hosts ONLY through the pool / guard):
  unit tests (CPU mock, no Isaac):     python3 -m unittest rua.physcheck.test_physcheck -v
  distinct start scenes:               rua/results/1214_physsweep/dyn/scenes_trace_r3.json (203 sweepable: 198 trace + 5 whole)
  baseline (one representative per distinct scene, <= 12 hosts on slots 2-13, owner PHYS, cards 4-7):
      python3 -u -m rua.physcheck.run --start-hosts 12 --slots 2,3,4,5,6,7,8,9,10,11,12,13 --owner PHYS --overlay pt1213 \\
          --grouping rua/results/1214_physsweep/dyn/scenes_trace_r3.json --tests build,settle,record,surface,joint \\
          --out rua/results/1214_physsweep/dyn/base_tr
  the same on the combined patched overlay, then the comparison (every 'worse' row is a defect until explained):
      python3 -u -m rua.physcheck.run --start-hosts 12 --slots 2,3,4,5,6,7,8,9,10,11,12,13 --owner PHYS --overlay pt1214phys \\
          --grouping rua/results/1214_physsweep/dyn/scenes_trace_r3.json --tests build,settle,record,surface,joint \\
          --out rua/results/1214_physsweep/dyn/final_pt1214phys
      python3 -m rua.physcheck.compare rua/results/1214_physsweep/dyn/base_tr rua/results/1214_physsweep/dyn/final_pt1214phys
  re-run a subset on another overlay, flag off vs on (one host each; --snap DIR instead of --overlay for an explicit tree):
      python3 -u -m rua.physcheck.run --start-hosts 1 --slots 2 --owner PHYS --overlay pt1214phys --env EB_PHYS1214=0 \\
          --tasks l4_freeze_dry_1 --tests build,settle,record,joint,breakaway --joints freezer_m20c:drawer_1_joint \\
          [--break_frac 0.5,0.9] --out rua/results/1214_physsweep/dyn/<name>/off
      (same with --slots 3 --env EB_PHYS1214=joints --out .../on), then python3 -m rua.physcheck.compare .../off .../on
  against already running host_phys hosts (nothing started or stopped; hosts need RUA_HOST_SCRIPT=host_phys.py and an absolute
  RH_TRACES):  --url http://127.0.0.1:19102,http://127.0.0.1:19103
  re-apply the current verdict rules to written rows / count a set of runs (no simulator):
      python3 -m rua.physcheck.rejudge DIR ;  python3 -m rua.physcheck.rejudge --summary OUT.json DIR [DIR ...]
--overlay sets RUA_OVERLAY and --snap RH_SNAP for rua/isaac/launch.sh; --env adds host env (never RUA_GUARD*).  The driver refuses slots
outside 2-13 (30-33 belong to the fix agent) and a snapshot whose run_frozen.py is not readable; core pinning = pool.core_slot(slot - 2)
unless --pin_offset; it stops its own hosts through the guard at the end (pool.stop, owner tag).
"""
