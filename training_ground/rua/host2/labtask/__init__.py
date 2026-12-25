"""Lab-level tasks on host2 (one rollout = one whole lab task in a whole-lab room; GUIDE.md section 12).

No step index: the chemlab terminal runs the L6 task's text world; each command that needs the robot is turned into robot verbs
LIVE by the harness's own executor tables (robot_harness/executors/rua.py: VERB_CLASS_OF, index_gesture, instruction_for; the offline
gesture planner of the frozen lab for instrument operations); every verb goes to the body on the room scene as one step of its skill
pack (instruction, facts, success text, body manual) and is judged by that pack's physical check.

    expand.py        command call -> robot verbs (explicit base moves where the room station changes)
    executor.py      LabTaskExecutor: the chemlab world hook -> expand -> a verb runner (record / stand-in / host) -> commit
    compile.py       the task's gold run through the executor with the record runner -> checks/room/<task>_verbs.json
    milestones.py    which milestones are physical; the task score with the physical read-out fed in
    scene_port.py    what the room scene serves the session (interface + offline stand-in)
    host_side.py     the host's lab-task routes (/rua/labtask/*), body-neutral, on the scene port
    run.py           the driver: python -m rua.host2.wholetask labtask --task TASK ...
"""
