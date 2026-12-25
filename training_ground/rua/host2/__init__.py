"""host2: the body-neutral RUA simulator host.  The two-handed bodies (rua/bodies/unitree_g1d_dex3, rua/bodies/unitree_h2plus)
run inside the real lab scene of a build, chosen by RUA_BODY; the pilot host rua/isaac/host.py and every file of rua/isaac stay as they
are (their paths and contents are the host identity that guards the pilot's stored step starts).

    host.py      the entry: rua/isaac/host.py's source executed up to its final RH.main() (same freeze loading, scene build, gold shim,
                 step reset, HTTP handler), then the /rua/* routes that depend on the body are replaced (reset, act, info, observe ...)
    scene.py     what changes in the scene for a two-handed body: the body's articulation in the env cfg (parked off the lab floor while
                 the gold replays the calls before the step with the Franka), contact reporting on the labware, the physics rate of the
                 body, the swap at the step start (Franka parked, body at the station's robot line), the physics stepping of the body
                 through the env (semantics, executor hooks), the stations in the body's terms
    bodies.py    one adapter per body (spawn, session, fingertips, hand points, holding) - the only body-specific code here
    session.py   TwoHandSession: the step episode (RuaSession's bookkeeping, read-outs, judges and clean-up) with the body's session
                 doing the physics; the Franka-specific places of the scene's rules are bridged here (list in FRANKA_ASSUMPTIONS)
    manual.py    the selected body's manual + the step's success rule (served at /rua/x/manual)
    env_host2.sh the launcher env file (RH_ENV) that starts host.py through rua/isaac_guard.sh -> rua/isaac/launch.sh
    run_milestones.py  the M1-M3 client (three real question-bank steps); results in checks/
"""
