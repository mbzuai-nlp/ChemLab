"""A static HTML viewer of one episode (episode.json + steps.jsonl + frames/): no server, open the file in a browser."""
import html
import json
from pathlib import Path

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--card:#fff;--line:#e4e3de;--ok:#1f7a3a;--bad:#b3261e;--warn:#8a5a00;--code:#f3f2ee}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171716;--fg:#ecebe6;--mute:#a09f99;--card:#1f1f1d;
--line:#34332f;--ok:#6fcf8a;--bad:#f28b82;--warn:#e7b65c;--code:#262624}}
:root[data-theme="dark"]{--bg:#171716;--fg:#ecebe6;--mute:#a09f99;--card:#1f1f1d;--line:#34332f;--ok:#6fcf8a;--bad:#f28b82;--warn:#e7b65c;--code:#262624}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:1100px;margin:auto}
h1{font-size:20px;margin:0 0 4px} .mute{color:var(--mute)} .ok{color:var(--ok)} .bad{color:var(--bad)} .warn{color:var(--warn)}
.kv{display:flex;flex-wrap:wrap;gap:6px 18px;margin:10px 0 16px} .kv div b{font-weight:600}
details.step{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:6px 0;padding:6px 10px}
details.step summary{cursor:pointer;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
pre{background:var(--code);padding:8px;border-radius:6px;overflow-x:auto;white-space:pre-wrap;word-break:break-word;margin:6px 0;font-size:12.5px}
.n{font-variant-numeric:tabular-nums;color:var(--mute);min-width:3em} code{font-size:12.5px}
img{max-width:100%;border-radius:6px;border:1px solid var(--line)} input{padding:4px 8px;margin:6px 0;width:min(100%,360px)}
"""


def _e(x):
    return html.escape(str(x if x is not None else ''))


def write_viewer(ep_dir):
    ep_dir = Path(ep_dir)
    ep = json.loads((ep_dir / 'episode.json').read_text()) if (ep_dir / 'episode.json').exists() else {}
    steps = []
    if (ep_dir / 'steps.jsonl').exists():
        steps = [json.loads(ln) for ln in (ep_dir / 'steps.jsonl').read_text().splitlines() if ln.strip()]
    res = 'ok' if ep.get('passed') else 'bad'
    head = ['<h1>%s</h1>' % _e(ep.get('task')),
            '<div class="mute">%s / %s / %s</div>' % (_e(ep.get('executor')), _e(ep.get('agent')), _e(ep.get('profile'))),
            '<div class="kv">' + ''.join('<div><b>%s</b> %s</div>' % (_e(k), _e(v)) for k, v in [
                ('passed', ep.get('passed')), ('score', ep.get('score')), ('reward', ep.get('reward')), ('ended', ep.get('ended')),
                ('commands', ep.get('commands')), ('refused', ep.get('refused')), ('lab time s', ep.get('lab_time_s')),
                ('sim s', ep.get('sim_s')), ('wall s', ep.get('wall_s')), ('tokens', '%s in / %s out' % (ep.get('tokens_in'), ep.get('tokens_out'))),
                ('failure codes', ep.get('failure_codes'))]) + '</div>',
            '<input id="q" placeholder="filter steps (text in command or reply)">']
    if ep.get('error'):
        head.append('<pre class="bad">%s</pre>' % _e(ep['error']))
    if ep.get('checks_failed'):
        head.append('<div class="bad">checks failed: %s</div>' % _e(', '.join(ep['checks_failed'][:30])))
    body = []
    for s in steps:
        cls = 'ok' if s.get('exit') == 0 else ('warn' if s.get('exit') == 3 else 'bad')
        parts = ['<details class="step" data-q="%s"><summary><span class="n">#%s</span><span class="%s">exit %s</span>'
                 '<code>%s</code><span class="mute">lab %s s (+%s)</span></summary>' % (
                     _e(((s.get('command') or '') + ' ' + (s.get('reply') or ''))[:4000].lower()), s.get('step'), cls, s.get('exit'),
                     _e((s.get('command') or s.get('tool') or '')[:160]), s.get('lab_time_s'), s.get('dt_lab_s'))]
        parts.append('<pre>$ %s</pre>' % _e(s.get('command') or s.get('tool')))
        parts.append('<pre>%s</pre>' % _e(s.get('reply')))
        if s.get('world_delta'):
            parts.append('<div class="mute">world delta</div><pre>%s</pre>' % _e(json.dumps(s['world_delta'], indent=1)[:6000]))
        if s.get('executor_calls'):
            parts.append('<div class="mute">executor calls</div><pre>%s</pre>' % _e(json.dumps(
                [{k: c.get(k) for k in ('verb', 'args', 'status', 'message', 'sim_s', 'wall_s')} for c in s['executor_calls']], indent=1)[:6000]))
        for f in s.get('frames') or []:
            parts.append('<figure><img loading="lazy" src="%s" alt="%s"><figcaption class="mute">%s %s</figcaption></figure>' % (
                _e(f.get('path')), _e(f.get('camera')), _e(f.get('camera')), _e(f.get('t_lab_s'))))
        ag = s.get('agent') or {}
        if ag.get('content'):
            parts.append('<div class="mute">model text</div><pre>%s</pre>' % _e(ag['content']))
        parts.append('</details>')
        body.append(''.join(parts))
    js = ("document.getElementById('q').addEventListener('input',e=>{const q=e.target.value.toLowerCase();"
          "document.querySelectorAll('details.step').forEach(d=>{d.style.display=!q||d.dataset.q.includes(q)?'':'none'})})")
    page = ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Episode %s</title><style>%s</style></head><body>%s%s<script>%s</script></body></html>') % (
        _e(ep.get('task')), CSS, ''.join(head), ''.join(body), js)
    (ep_dir / 'viewer.html').write_text(page)
    return ep_dir / 'viewer.html'
