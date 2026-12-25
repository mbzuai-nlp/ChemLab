"""Static HTML viewers (no server): one per step episode (a steps.jsonl row) and one per whole-task episode (<episode>/rua_verbs.jsonl
written by robot_harness/executors/rua.py).  Same look as robot_harness/core/viewer.py (its CSS); shows program source, primitives
with their outcomes, the readout and frames.  Plumbing rows carry a visible banner."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

try:
    from robot_harness.core.viewer import CSS as _CSS
except Exception:  # noqa: BLE001 - robot_harness not on the path: a minimal style
    _CSS = "body{font:14px/1.45 system-ui,sans-serif;max-width:1100px;margin:auto;padding:16px}pre{background:#f3f2ee;padding:8px}"

CSS = _CSS + """
.banner{border:1px solid var(--warn,#8a5a00);color:var(--warn,#8a5a00);border-radius:6px;padding:6px 10px;margin:8px 0}
table{border-collapse:collapse;font-size:12.5px;width:100%} td,th{border-bottom:1px solid var(--line,#ddd);padding:3px 6px;text-align:left;vertical-align:top}
.frames{display:flex;flex-wrap:wrap;gap:8px} .frames figure{margin:0;width:260px}
"""
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _e(x):
    return html.escape(str(x if x is not None else ""))


def program_source(program_id, programs_dir):
    """Source of a program id '<class>/r<k>_<sha8>' (or '<class>/frozen_<sha8>' = the class's frozen.py)."""
    if not program_id or not programs_dir:
        return None
    pd = Path(programs_dir)
    p = pd / (program_id + ".py")
    if not p.is_file() and "/frozen_" in program_id:
        p = pd / program_id.split("/")[0] / "frozen.py"
    return p.read_text() if p.is_file() else None


def _prims_table(prims):
    rows = ['<table><tr><th>#</th><th>action</th><th>status</th><th>reason</th><th>pos err mm</th><th>contact</th><th>tcp xyz</th>'
            '<th>sim s</th><th>note</th></tr>']
    for p in prims or []:
        a, o = p.get("action") or {}, p.get("outcome") or {}
        act = {k: v for k, v in a.items() if k not in ("note",)}
        st = o.get("status")
        cls = "ok" if st in ("reached", "contact", "done") else ("bad" if st in ("refused", "diverged", "no_contact") else "warn")
        rows.append("<tr><td>%s</td><td><code>%s</code></td><td class='%s'>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
                    "<td>%s</td></tr>" % (_e(p.get("i")), _e(json.dumps(act)), cls, _e(st), _e(o.get("reason")), _e(o.get("pos_err_mm")),
                                          _e(o.get("contact")), _e((o.get("tcp") or {}).get("xyz")), _e(o.get("sim_s")), _e(a.get("note"))))
    rows.append("</table>")
    return "".join(rows)


def _frames(dir_, rel_to):
    if not dir_ or not os.path.isdir(dir_):
        return ""
    imgs = []
    for root, _d, files in os.walk(dir_):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                imgs.append(os.path.join(root, f))
    if not imgs:
        return ""
    out = ['<div class="mute">frames (%d)</div><div class="frames">' % len(imgs)]
    for p in imgs[:200]:
        r = os.path.relpath(p, rel_to)
        out.append('<figure><img loading="lazy" src="%s"><figcaption class="mute">%s</figcaption></figure>' % (_e(r), _e(r)))
    out.append("</div>")
    return "".join(out)


def _banner(plumbing, perception_mode, frame_mode, backend):
    if not plumbing:
        return ""
    return ('<div class="banner">PLUMBING NUMBER (not an RUA result): backend %s, perception %s, frames %s</div>'
            % (_e(backend), _e(perception_mode), _e(frame_mode)))


def _page(title, body):
    return ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            "<title>%s</title><style>%s</style></head><body>%s</body></html>") % (_e(title), CSS, body)


def write_step_viewer(row, out_html, programs_dir=None, frames_dir=None):
    """One step episode (a steps.jsonl row) -> out_html."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    ro = row.get("readout") or {}
    ok = row.get("success")
    kv = [("success", ok), ("end", row.get("end")), ("code", ro.get("code")), ("progress", ro.get("progress")),
          ("split", row.get("split")), ("program", row.get("program_id")), ("round", row.get("evolution_round")),
          ("exec", row.get("exec_mode")), ("perception", row.get("perception_mode")), ("frames", row.get("frame_mode")),
          ("backend", row.get("backend")), ("host run", row.get("host_run")), ("model calls", row.get("model_calls")),
          ("primitives", row.get("primitive_counts")), ("sim s", row.get("sim_s")), ("wall s", row.get("wall_s")),
          ("reset wall s", row.get("reset_wall_s"))]
    body = ['<h1>%s</h1>' % _e(row.get("step_task")),
            '<div class="mute">%s / %s / %s</div>' % (_e(row.get("task")), _e(row.get("verb_class")), _e(row.get("ts"))),
            _banner(row.get("plumbing"), row.get("perception_mode"), row.get("frame_mode"), row.get("backend")),
            '<div class="kv">' + "".join("<div><b>%s</b> <span class='%s'>%s</span></div>" % (
                _e(k), ("ok" if v is True else "bad" if v is False else ""), _e(v)) for k, v in kv) + "</div>"]
    if row.get("error"):
        body.append('<pre class="bad">%s</pre>' % _e(row["error"]))
    body.append('<details class="step" open><summary>readout</summary><pre>%s</pre></details>' % _e(json.dumps(ro, indent=1, default=str)))
    body.append('<details class="step" open><summary>primitives (%d)</summary>%s</details>' % (
        row["primitives"] if isinstance(row.get("primitives"), int) else len(row.get("primitives") or []),
        _prims_table(row.get("primitives") if isinstance(row.get("primitives"), list) else None)))
    src = program_source(row.get("program_id"), programs_dir)
    body.append('<details class="step"><summary>program source %s</summary><pre>%s</pre></details>' % (
        _e(row.get("program_id")), _e(src if src is not None else "(source not found under %s)" % programs_dir)))
    body.append(_frames(frames_dir, out_html.parent))
    out_html.write_text(_page("Step %s" % row.get("step_task"), "".join(body)))
    return out_html


def write_task_viewer(ep_dir, programs_dir=None):
    """One whole-task episode dir (rua_verbs.jsonl, rua_task_row.json, episode.json if the runner wrote it) -> rua_viewer.html."""
    ep_dir = Path(ep_dir)
    verbs = []
    if (ep_dir / "rua_verbs.jsonl").exists():
        verbs = [json.loads(ln) for ln in (ep_dir / "rua_verbs.jsonl").read_text().splitlines() if ln.strip()]
    row = json.loads((ep_dir / "rua_task_row.json").read_text()) if (ep_dir / "rua_task_row.json").exists() else {}
    progs = (row.get("programs") or {})
    kv = [("passed", row.get("passed")), ("score", row.get("score")), ("split", row.get("split")), ("verb calls", row.get("verb_calls")),
          ("by program", progs.get("program_calls")), ("program ok", progs.get("program_ok")), ("scripted fallback", row.get("fallback_calls")),
          ("refused (no program)", progs.get("refused_no_program")), ("fallback rule", progs.get("fallback")),
          ("perception", row.get("perception_mode")), ("frames", row.get("frame_mode")), ("backend", row.get("backend")),
          ("wall s", row.get("wall_s"))]
    body = ['<h1>%s</h1>' % _e(row.get("task") or ep_dir.name), '<div class="mute">rua whole-task episode %s</div>' % _e(row.get("ts")),
            _banner(row.get("plumbing", True), row.get("perception_mode"), row.get("frame_mode"), row.get("backend")),
            '<div class="kv">' + "".join("<div><b>%s</b> %s</div>" % (_e(k), _e(v)) for k, v in kv) + "</div>",
            '<div class="mute">programs: %s</div>' % _e(json.dumps(progs.get("ids") or {}))]
    if (ep_dir / "viewer.html").exists():
        body.append('<div><a href="viewer.html">chemlab turn-by-turn viewer</a></div>')
    shown = set()
    for i, v in enumerate(verbs, 1):
        cls = "ok" if v.get("status") == "ok" else "bad"
        head = '<span class="n">#%d</span><span class="%s">%s</span><code>%s %s</code><span class="mute">%s / %s%s</span>' % (
            i, cls, _e(v.get("status")), _e(v.get("verb")), _e(" ".join(map(str, v.get("args") or []))), _e(v.get("verb_class")),
            _e(v.get("mode")), (" / end " + _e(v.get("end"))) if v.get("end") else "")
        parts = ['<details class="step"><summary>%s</summary>' % head]
        if v.get("instruction"):
            parts.append("<div><b>instruction</b> %s</div>" % _e(v["instruction"]))
        if v.get("gesture"):
            parts.append('<div class="mute">gesture</div><pre>%s</pre>' % _e(json.dumps(v["gesture"], default=str)[:3000]))
        if v.get("mode") == "program":
            parts.append('<div class="mute">readout</div><pre>%s</pre>' % _e(json.dumps(v.get("readout"), indent=1, default=str)))
            parts.append(_prims_table(v.get("primitives")))
            pid = v.get("program_id")
            if pid not in shown:
                shown.add(pid)
                parts.append('<details><summary>program source %s</summary><pre>%s</pre></details>' % (
                    _e(pid), _e(program_source(pid, programs_dir) or "(source not found)")))
        if v.get("error"):
            parts.append('<pre class="bad">%s</pre>' % _e(v["error"]))
        parts.append("</details>")
        body.append("".join(parts))
    body.append(_frames(ep_dir / "rua", ep_dir))
    out = ep_dir / "rua_viewer.html"
    out.write_text(_page("RUA %s" % (row.get("task") or ep_dir.name), "".join(body)))
    return out
