"""B5: reports from rua/results/<round>/steps.jsonl and tasks.jsonl; plumbing rows and RUA rows always apart.

    python -m rua.report [--results DIR] [--out DIR]       -> summary.md, summary.json, viewers/*.html
    rua.report.summary.build(results_dir, out_dir)          the same from code
    rua.report.viewer.write_step_viewer / write_task_viewer static HTML per step episode / whole-task episode
"""
