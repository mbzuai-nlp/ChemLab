"""The sensory ladder: the same front-panel tasks and the same checker; only the agent's senses and hands change.

Ladder levels (the ``mode`` of a task; independent of the task tiers L1-L5 of common.LEVELS):

* 1 ``text``   - text commands only: `chemlab describe / read / call / write / run / status / wait ...` (the contract
                 capabilities and the class verbs); `chemlab panel` and `chemlab screen` are blocked.
* 2 ``ocr``    - the front panel only: hands = `chemlab panel INST press|turn|switch|touch ...`, eyes = `chemlab screen INST
                 [DISPLAY] --text`, a perfect reading of the level-3 picture at that instant and nothing more (texts as lit now with
                 their pixel positions, lit symbols and LEDs with their colours, the printed legends apart, inverted / highlighted
                 lines and parts, touch-screen widgets with their pixel rectangles and the look the picture shows: selected, focus
                 frame, greyed out, box / text colours that differ from the plain look; overlays and keypads; widgets hidden under an
                 overlay are left out), built here from the instrument's structured frame with the renderer's colour rules.  A
                 blinking item is read in the phase of that instant (lit or dark), never labelled 'flashing': the agent sees blinking
                 at level 2 exactly as at level 3, by looking again after `chemlab wait 0.5`.  No widget ids, no UI state.  Audit
                 (OCR claims vs the rendered PNG over the screens the golds walk): notes ladder2/audit_ocr.py.
* 3 ``pixels`` - the front panel only: the same hands, eyes = `chemlab screen INST [DISPLAY] -o FILE.png` (a picture).
* 4 (Isaac camera) and 5 (robot presses) come later.

In every mode `chemlab wait / time / list` stay available, and `chemlab help INST panel` at levels 2-3 (where `chemlab log`
is blocked: it would repeat the instrument's refusal codes, which a hand on a panel does not feel; a refused gesture answers
only that the instrument did not take it).  The restriction
lives outside the core: the task's world function wraps the lab's socket server core in ``LadderCore``, which refuses the
blocked commands (exit 2, error class usage, code MODE_BLOCKED; the refusal is written to the request log like any other
request) and answers `screen --text` itself (host side: the evaluator's panel.frame of that instrument, reduced to what a
display shows).  Nothing in the core changes.

Tasks: a base task is a procedure the instrument's manual describes as a front-panel procedure (set a temperature or a program,
start or stop a run, read a value, change a unit, acknowledge an alarm, ...), at least two per instrument for the 106
instruments with a front-panel model.  The data are in panel_ladder_data/batch_*.py (``TASKS = [dict, ...]``):

    {'id': 'ika_unit_f',                      # short id; the task id is pl_<id>_L<level>
     'inst': 'ika_plate_rctdigital',
     'kind': 'change a unit',                 # set a value | set a program | start a run | stop a run | read a value | change a unit
                                              # | acknowledge an alarm | switch a mode
     'tier': 2,                               # task tier (common.LEVELS): 1 single operation / reading, 2 multi-step SOP, 3 recovery
     'evidence': 'manual p.18 (...)',         # where the manual describes the panel procedure
     'instruction': '...',                    # the goal, the same for every mode (the mode preamble is added)
     'world': [...],                          # optional task world steps: {'call': CAP, 'args': {...}} (evaluator, before the agent),
                                              # {'agent_call': CAP, ...} (as the agent's session: runs the agent must later change),
                                              # {'advance': S}, {'panel': 'press KEY ...'} (operator gesture), {'host': OP, 'kwargs': {}}
     'goal': [...],                           # checker predicates on the truth, the first one is the main goal (see check_pred)
     'report': {...},                         # read tasks: {'key': K, 'truth': PRED-like source, 'tol': T} -> report.json[K]
     'l1': '...',                             # gold of level 1: bash with chemlab text commands
     'keys': [...],                           # gold of levels 2 and 3: gesture lines ('press KEY [--hold S] [--with KEY2]',
                                              # 'turn KNOB N', 'switch SW POS', 'touch DISPLAY X Y ...', 'wait S')
     'read2': '...',                          # read tasks: bash that writes the report from `screen --text --json` (level-2 gold)
     'oracle': {...},                         # read tasks: the report the seeded world shows (level-3 gold: no OCR in the sandbox)
    }

Checker (the same for every mode; reads only truth): the goal predicates on the evaluator view (state slots, paths into them,
the panel's own frame for the screen state), the report file against the instrument's value, and for read tasks evidence that
the agent looked with the channel of its mode (level 1: a read/call of the instrument; level 2: `screen --text`; level 3: a
PNG capture).  Score: 1 when every check passes, else the fraction of checks passed when the main goal holds, else 0.

Golds: level 1 through text commands, levels 2 and 3 through the same key sequence; level-3 golds of read tasks write the
value the seeded task world shows (the sandbox has no image reader; a vision agent reads the PNG) - marked ``oracle`` in the
task.  `validate` runs every gold (must pass, score 1) and NoAct (must fail, score 0) in the sandbox.

Split: 70 train / 36 test instruments, stratified by the instrument's primary class (configs/adapters), seed 20261026,
in panel_ladder_data/split.json (`python -m chemlab.labtasks.panel_ladder split` rebuilds it).

    python -m chemlab.labtasks.panel_ladder list [--level N] [--split train|test] [--inst ID]
    python -m chemlab.labtasks.panel_ladder show TASK_ID
    python -m chemlab.labtasks.panel_ladder run TASK_ID --gold|--noact|--solution FILE [--no-sandbox] [--out DIR]
    python -m chemlab.labtasks.panel_ladder validate [--only ID ...] [--inst ID ...] [--workers N] [--no-sandbox]
    python -m chemlab.labtasks.panel_ladder split
"""
import collections
import copy
import datetime
import importlib.util
import json
import math
import random
import shlex
import sys
from pathlib import Path

from ..core import Reply

HERE = Path(__file__).resolve().parent
DATA = HERE / 'panel_ladder_data'
SPLIT_FILE = DATA / 'split.json'
SEED = 20261026
N_TEST = 36
REPORT = 'report.json'
LEVEL_NAMES = {1: 'text', 2: 'ocr', 3: 'pixels'}
TIME_BUDGET_S = 3600


# ====================================================================== the screen as text (level 2)
KIND_WORDS = {'segment_lcd': 'segment LCD', 'seven_segment': 'seven-segment display', 'char_lcd': 'character LCD',
              'graphic_lcd': 'graphic LCD', 'tft': 'colour display', 'touch_tft': 'touch screen', 'led': 'LED'}


def _rect(r):
    return '(%d,%d %dx%d)' % tuple(int(round(v)) for v in r[:4]) if isinstance(r, (list, tuple)) and len(r) >= 4 else ''


def _q(s):
    return json.dumps(str(s), ensure_ascii=False)


def _keypad_rects(ov):
    """Key rectangles of a numeric keypad / choice overlay (the engine hit-tests rows below a 30 px title band, keys evenly
    across each row: _panel_ui.PanelUI._keypad_hit)."""
    kx, ky, kw, kh = ov['rect']
    keys = ov.get('keys') or []
    top = ky + 30
    out = []
    if not keys:
        return out
    rh = (ky + kh - top) / float(len(keys))
    for r, row in enumerate(keys):
        cw = kw / float(len(row) or 1)
        for c, k in enumerate(row):
            out.append({'label': k, 'rect': [int(kx + c * cw), int(top + r * rh), int(cw), int(rh)]})
    return out


def _fixed_icons(spec, did):
    """Icons of display `did` bound to a literal true on every screen that draws them: printed legends and units."""
    icons = ((spec.get('displays') or {}).get(did) or {}).get('icons') or {}
    out = set()
    for iid in icons:
        binds = [(((sc.get('layout') or {}).get(did) or {}).get('icons') or {}).get(iid, None)
                 for sc in (spec.get('screens') or {}).values()]
        binds = [b for b in binds if b is not None]
        if binds and all(b is True for b in binds):
            out.add(iid)
    return out


# ---------------------------------------------------------------------- colours and geometry as the level-3 picture draws them
# The level-2 text is a perfect reading of the level-3 picture at the same instant, nothing more (rule):
# * a blinking text, symbol or LED is read in the phase this instant shows (lit or dark); there is no 'flashing' label - an agent sees
#   the blinking at level 2 exactly as at level 3, by looking again after `chemlab wait` (0.5 s apart for the usual 1 s period);
# * highlight, inversion, selection, focus frame, greyed-out text, a lamp's colour, a struck-through name, an inverted / dimmed / dark /
#   turned display are named because the picture shows them; colours are named as the renderer paints them (engine draw_display):
#   a widget's box and text colour only where they differ from the plain look of that widget on that display, an inverted box on a
#   one-colour LCD as 'inverted';
# * positions and rectangles are pixels of the picture (a turned display: turned like the picture; touches take the same pixels);
# * a display with brightness 0 shows nothing.
# Nothing behind the screen (the UI state, the menu path, the editor buffer, the blink state as such) is ever part of it.
_ENGINE = {}
_ROLES = dict(background=(245, 246, 248), text=(30, 34, 40), accent=(40, 110, 200), panel=(225, 229, 235), disabled=(150, 150, 150),
              header=(40, 110, 200), header_text=(255, 255, 255), selection=(40, 110, 200), selection_text=(255, 255, 255), dialog=(255, 255, 255),
              ok=(40, 160, 70), warn=(225, 165, 0), error=(200, 40, 40), muted=(110, 116, 126), primary=(70, 175, 60), danger=(200, 40, 40),
              green=(40, 170, 60), yellow=(240, 190, 0), red=(210, 40, 40), blue=(40, 110, 200), white=(255, 255, 255), black=(0, 0, 0),
              neutral=(150, 150, 150))           # fallback copy of _panel_ui.ROLE_COLORS (the engine's own table is used when importable)


def _engine():
    """The front-panel engine (asset_runtime._panel_ui, the renderer of the level-3 PNG) for its colour table; None if not importable."""
    if 'm' not in _ENGINE:
        try:
            from ..hosts import import_runtime
            _ENGINE['m'] = import_runtime('asset_runtime._panel_ui')
        except Exception:                                                    # noqa: BLE001
            _ENGINE['m'] = None
    return _ENGINE['m']


def colour_name(c):
    """A plain colour word for an RGB triple (what a person says looking at the picture)."""
    import colorsys
    r, g, b = [max(0.0, min(1.0, float(x) / 255.0)) for x in tuple(c)[:3]]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.16:
        return 'black'
    if s < 0.18:
        y = (r + g + b) / 3.0
        return 'dark grey' if y < 0.4 else 'grey' if y < 0.68 else 'light grey' if y < 0.92 else 'white'
    hue = h * 360.0
    name = next(n for lim, n in ((15, 'red'), (45, 'orange'), (70, 'yellow'), (160, 'green'), (195, 'cyan'), (255, 'blue'), (290, 'purple'),
                                  (340, 'pink'), (361, 'red')) if hue < lim)
    if v < 0.45:
        return 'dark ' + name
    if s < 0.45 and v > 0.8:
        return 'light ' + name
    return name


def _palette(sd, res):
    """Colours draw_display uses for display sd in state res (after render_image's dark-palette and inversion swaps)."""
    E = _engine()
    roles = dict(getattr(E, 'ROLE_COLORS', None) or _ROLES)
    cols = dict(sd.get('colors') or {})
    if res.get('dark') and sd.get('colors_dark'):
        cols.update(sd['colors_dark'])
    if res.get('inverted') and 'background' in cols and 'text' in cols:
        fg0, bg0 = cols['text'], cols['background']
        cols = {k: bg0 if v == fg0 else fg0 if v == bg0 else v for k, v in cols.items()}
    kind = sd.get('kind')
    mono = kind == 'graphic_lcd'

    def rgb(c, d):
        return tuple(c) if c else d
    if kind == 'char_lcd':
        bg, fg = rgb(cols.get('background'), (120, 170, 60)), rgb(cols.get('text'), (20, 40, 10))
    elif kind in ('segment_lcd', 'seven_segment'):
        bg, fg = rgb(cols.get('background'), (206, 214, 200)), rgb(cols.get('segment'), (34, 38, 42))
    else:
        bg = rgb(cols.get('background'), (200, 210, 190) if mono else (245, 246, 248))
        fg = rgb(cols.get('text'), (25, 30, 25) if mono else (30, 34, 40))
    return dict(cols=cols, roles=roles, bg=bg, fg=fg, mono=mono, acc=rgb(cols.get('accent'), fg if mono else (40, 110, 200)),
                panel=rgb(cols.get('panel'), bg if mono else (225, 229, 235)), disabled_classic=rgb(cols.get('disabled'), (150, 150, 150)))


def _role(P, name, default=None):
    if isinstance(name, (list, tuple)):
        return tuple(name)
    if name in P['cols']:
        return tuple(P['cols'][name])
    return tuple(P['roles'].get(name, default if default is not None else P['roles']['text']))


TOOLKIT_KEYS = ('style', 'scale', 'align', 'fill', 'selected', 'color', 'wrap', 'valign')


def _look(w, P):
    """(box colour or None, text colour, extra marks) of a widget as draw_display paints it (classic drawing vs the toolkit options)."""
    t = w.get('type', 'label')
    en = w.get('enabled', True) is not False
    if t in ('plot', 'image'):
        return None, None, []
    toolkit = t in ('lamp', 'gauge', 'xy', 'form') or (t == 'list' and 'cells' in w) or any(k in w for k in TOOLKIT_KEYS)
    fg = P['fg']
    if not toolkit:
        tc = fg if en else P['disabled_classic']
        if t == 'button':
            return P['panel'], tc, []
        if t == 'toggle':
            return None, tc, []
        return None, tc, []
    tc = fg if en else _role(P, 'disabled')
    style = w.get('style')
    if t in ('list', 'form'):
        return None, (_role(P, w['color']) if w.get('color') else fg), []
    if t == 'button':
        filled = bool(w.get('selected')) or style in ('primary', 'accent', 'danger', 'ok', 'warn', 'error')
        fill = _role(P, 'selection') if w.get('selected') else _role(P, style) if filled else _role(P, w['fill']) if w.get('fill') else P['panel']
        if not en:
            fill = P['panel']
        return fill, (_role(P, 'selection_text') if (filled and en) else tc), []
    if t == 'lamp':
        return None, tc, ['lamp ' + colour_name(_role(P, w.get('color') or 'neutral'))]
    if t == 'gauge':
        return None, fg, ['bar ' + colour_name(_role(P, w.get('color') or 'accent'))]
    if t == 'xy':
        return None, fg, []
    box = _role(P, w['fill']) if w.get('fill') else None
    return box, (_role(P, w['color']) if w.get('color') else _role(P, style) if style else tc), []


def _differs(a, b, tol=28):
    """Two colours a viewer tells apart (largest channel difference above tol)."""
    return a is not None and b is not None and max(abs(int(x) - int(y)) for x, y in zip(tuple(a)[:3], tuple(b)[:3])) > tol


def _name_vs(c, ref):
    """Colour word for c, with 'lighter' / 'darker' when the word is the same as the reference colour's."""
    n = colour_name(c)
    if n == colour_name(ref):
        n += ' (%s)' % ('lighter' if sum(tuple(c)[:3]) > sum(tuple(ref)[:3]) else 'darker')
    return n


def _look_bits(w, P, under=None):
    """Words for what the picture shows of a widget's colours beyond its plain look on this display; under: the colour of the box drawn
    beneath a widget that has no box of its own (a bar or tile drawn by an earlier widget or the title bar)."""
    box, txt, bits = _look(w, P)
    bits = list(bits)
    plain_box = P['panel'] if w.get('type') == 'button' else None
    inverted = False
    has_text = bool((w.get('text') or '').strip())
    plain = plain_box if plain_box is not None else P['bg']                  # differences a viewer sees, not RGB noise
    if box is not None and _differs(box, plain) and _differs(box, P['bg']):
        if P['mono'] and box == P['fg']:
            bits.append('inverted')
            inverted = True
        else:
            bits.append('box ' + _name_vs(box, plain))
    elif box is None and under is not None and _differs(under, P['bg']) and has_text and w.get('type') not in ('list', 'form', 'plot', 'image'):
        if P['mono'] and under == P['fg']:
            bits.append('inverted')
            inverted = True
        else:
            bits.append('on ' + _name_vs(under, P['bg']))
    if txt is not None and _differs(txt, P['fg']) and w.get('enabled', True) is not False and not inverted and (w.get('text') or '').strip():
        bits.append('text ' + _name_vs(txt, P['fg']))
    return bits


def _turn(sd, res):
    """Function (x, y) -> picture pixel of the display's layout point (a display turned by its orientation setting or drawn upside
    down), and the picture size; identity for an unturned display."""
    size = sd.get('size') or [0, 0]
    w, h = int(size[0]), int(size[1])
    r = (int(res.get('rotation') or 0) + (180 if res.get('rotated') else 0)) % 360   # orientation setting, then upside-down mounting
    f = {90: lambda x, y: (h - 1 - y, x), 180: lambda x, y: (w - 1 - x, h - 1 - y), 270: lambda x, y: (y, w - 1 - x)}.get(r)
    return f, ((h, w) if r in (90, 270) else (w, h)), r


def _trect(f, r):
    """A layout rectangle [x, y, w, h] as the picture's rectangle under the turn f."""
    if f is None or not (isinstance(r, (list, tuple)) and len(r) >= 4):
        return list(r) if isinstance(r, (list, tuple)) else r
    x, y, w, h = [float(v) for v in r[:4]]
    pts = [f(x, y), f(x + w - 1, y + h - 1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs) - min(xs) + 1)), int(round(max(ys) - min(ys) + 1))]


def _tpt(f, x, y):
    if f is None or x is None or y is None:
        return [x, y]
    a, b = f(float(x), float(y))
    return [int(round(a)), int(round(b))]


def _under(rect, boxes):
    """Colour of the topmost box drawn before a widget whose centre lies inside it, else None."""
    if not (isinstance(rect, (list, tuple)) and len(rect) >= 4):
        return None
    cx, cy = rect[0] + rect[2] / 2.0, rect[1] + rect[3] / 2.0
    for r, col in reversed(boxes):
        if r[0] <= cx < r[0] + r[2] and r[1] <= cy < r[1] + r[3]:
            return col
    return None


def _paints(w, P, f):
    """Picture rectangles a widget paints opaquely: boxed widgets (own fill), gauges, images, plots, and the rows of toolkit lists / forms
    (each row is a filled rectangle).  Plain labels and classic lists paint text only."""
    t = w.get('type', 'label')
    r = w.get('rect')
    if not (isinstance(r, (list, tuple)) and len(r) >= 4):
        return []
    if t in ('form',) or (t == 'list' and 'cells' in w):
        rows = w.get('rows') or []
        rh = w.get('row_h', 40) if 'cells' in w else max(1, int(r[3]) // max(1, len(rows)))   # as the OCR rows above
        return [_trect(f, [r[0], r[1] + i * rh, r[2], rh]) for i in range(len(rows)) if (i + 1) * rh <= r[3] + rh // 2]
    if t in ('gauge', 'image', 'plot') or _look(w, P)[0] is not None:
        return [_trect(f, r)]
    return []


def _cover_frac(rect, over):
    """Share of a rectangle's area that the rectangles drawn later cover (they are taken as disjoint; capped at 1)."""
    if not over or not (isinstance(rect, (list, tuple)) and len(rect) >= 4) or rect[2] <= 0 or rect[3] <= 0:
        return 0.0
    x, y, w, h = rect[:4]
    a = 0.0
    for o in over:
        ix = min(x + w, o[0] + o[2]) - max(x, o[0])
        iy = min(y + h, o[1] + o[3]) - max(y, o[1])
        if ix > 0 and iy > 0:
            a += ix * iy
    return min(1.0, a / float(w * h))


def _covered(rect, over):
    """'all' when the rectangle lies inside one of the rectangles drawn over it, 'part' when it overlaps one, else None."""
    if not (isinstance(rect, (list, tuple)) and len(rect) >= 4):
        return None
    x, y, w, h = rect[:4]
    part = False
    for o in over:
        ox, oy, ow, oh = o[:4]
        if ox <= x and oy <= y and x + w <= ox + ow and y + h <= oy + oh:
            return 'all'
        if x < ox + ow and ox < x + w and y < oy + oh and oy < y + h:
            part = True
    return 'part' if part else None


def ocr(spec, frame, display=None):
    """What the displays show at this instant, as {'text': str, 'json': dict}: a perfect reading of the level-3 picture (see the rule
    above): texts as lit now, with their pixel positions, lit symbols and LEDs (and their colours), printed legends, inverted / highlighted
    lines and parts, struck-through parts, touch-screen widgets with their pixel rectangles and their look (selected, focus frame, greyed
    out, box / text colours where they differ from the plain look), list rows, overlays and keypads."""
    sdisp = spec.get('displays') or {}
    out = {'time_s': frame.get('time_s'), 'displays': {}}
    lines = []
    for did, d in (frame.get('displays') or {}).items():
        if display and did != display:
            continue
        sd = sdisp.get(did) or {}
        kind = d.get('kind') or sd.get('kind')
        f, psize, rot = _turn(sd, d)
        js = {'kind': kind}
        if sd.get('size'):
            js['size'] = list(psize)
        head = '[%s] %s%s' % (did, KIND_WORDS.get(kind, kind), (' %dx%d px' % tuple(psize)) if sd.get('size') else '')
        notes = []
        if rot:
            notes.append('drawn turned %d deg clockwise' % rot)
            js['turned_deg'] = rot
        if d.get('inverted'):
            notes.append('inverted colours')
            js['inverted'] = True
        if d.get('dark'):
            notes.append('dark colour scheme')
            js['dark_scheme'] = True
        br = d.get('brightness')
        if isinstance(br, (int, float)) and br <= 0:
            js['dark'] = True
            lines.append('%s: dark (nothing visible)' % head)
            out['displays'][did] = js
            continue
        if isinstance(br, (int, float)) and br < 100:
            notes.append('dimmed')
            js['dimmed'] = True
        P = _palette(sd, d)
        if kind == 'led':
            state = 'on' if d.get('shown') else 'off'
            js['state'] = state
            col = None
            if state == 'on':
                col = colour_name(_role(P, d['color'])) if d.get('color') else colour_name(tuple((sd.get('colors') or {}).get('on') or (90, 220, 90)))
                js['color'] = col
            lines.append('%s: %s%s' % (head, state, (' (%s)' % col) if col else ''))
            out['displays'][did] = js
            continue
        lines.append(head + ((' (%s)' % ', '.join(notes)) if notes else '') + ':')
        n0 = len(lines)
        if kind in ('segment_lcd', 'seven_segment'):
            js['fields'], js['symbols'] = {}, []
            for fid, fd in (d.get('fields') or {}).items():
                text = fd.get('shown') if fd.get('shown') is not None else (fd.get('text') or '')
                if not text.strip():
                    continue
                g = (sd.get('fields') or {}).get(fid) or {}
                at = _tpt(f, g.get('x'), g.get('y'))
                js['fields'][fid] = {'text': text, 'at': at}
                lines.append('  %-10s at (%s,%s): %s' % (fid, at[0], at[1], _q(text)))
            fixed = _fixed_icons(spec, did)
            for iid, ic in (d.get('icons') or {}).items():
                if not ic.get('shown'):
                    continue
                g = (sd.get('icons') or {}).get(iid) or {}
                label = g.get('text') if g.get('kind') in ('text', 'label_box') else None
                at = _tpt(f, g.get('x'), g.get('y'))
                if iid in fixed:  # printed legend / unit, drawn on every screen
                    js.setdefault('legends', []).append({'text': label or iid, 'at': at})
                    continue
                ent = {'id': iid, 'text': label, 'at': at}
                if g.get('kind') == 'bar' and ic.get('fraction') is not None:
                    ent['fraction'] = ic['fraction']
                    ent['look'] = 'bar %.0f %% full' % (100 * min(max(float(ic['fraction'] or 0), 0.0), 1.0))
                elif g.get('kind') == 'ring':
                    ent['look'] = 'ring with a %s arrow' % ('clockwise' if ic.get('direction', 'cw') == 'cw' else 'counter-clockwise')
                elif not label and g.get('kind'):
                    ent['look'] = g['kind']
                js['symbols'].append(ent)
            if js['symbols']:
                lines.append('  lit symbols: ' + ', '.join('%s at (%s,%s)%s' % (_q(s['text']) if s['text'] else 'symbol ' + s['id'], s['at'][0], s['at'][1],
                                                                           (' (%s)' % s['look']) if s.get('look') else '') for s in js['symbols']))
            if js.get('legends'):
                lines.append('  fixed legends: ' + ', '.join('%s at (%s,%s)' % (_q(s['text']), s['at'][0], s['at'][1]) for s in js['legends']))
        else:
            if d.get('title'):
                js['title'] = d['title']
                lines.append('  title: %s' % _q(d['title']))
            shown = d.get('shown') if isinstance(d.get('shown'), list) else (d.get('lines') or [])
            inv = d.get('inverse') or []
            spans = d.get('inverse_spans') or []
            strikes = (d.get('strike_spans') or []) if kind != 'char_lcd' else []   # char LCDs draw no strike-through
            if any((x or '').strip() for x in shown) or any(inv):
                js['lines'] = []
                for n, t in enumerate(shown):
                    t = t or ''
                    flags = []
                    if n < len(inv) and inv[n]:
                        flags.append('inverted')
                    for a, b in (spans[n] if n < len(spans) else []) or []:
                        if not (n < len(inv) and inv[n]):
                            flags.append('inverted part %s' % _q(t[a:b]))
                    for a, b in (strikes[n] if n < len(strikes) else []) or []:
                        flags.append('struck-through part %s' % _q(t[a:b]))
                    js['lines'].append({'n': n + 1, 'text': t, 'flags': flags})
                    if t.strip() or flags:
                        lines.append('  line %2d: %s%s' % (n + 1, _q(t), ('  (%s)' % '; '.join(flags)) if flags else ''))
            if d.get('softkeys'):
                js['softkeys'] = d['softkeys']
                lines.append('  softkey labels (bottom line): %s' % json.dumps(d['softkeys'], ensure_ascii=False))
            if d.get('function_bar'):
                fb = d['function_bar']
                labels = fb.get('labels') or []
                sel = labels[min(fb.get('selected') or 0, len(labels) - 1)] if labels else None
                js['function_bar'] = {'labels': labels, 'inverted': sel}
                lines.append('  function bar: %s (inverted: %s)' % (' | '.join(labels), _q(sel)))
            ws = d.get('widgets') or []
            ovs = d.get('overlays') or ([d['overlay']] if d.get('overlay') else [])
            ov_rects = [_trect(f, ov.get('rect')) for ov in ovs if isinstance(ov.get('rect'), (list, tuple))]
            boxes = []                                                     # boxes drawn so far (picture rect, colour), bottom to top
            if kind != 'char_lcd' and sd.get('size'):                      # inverted text lines (drawn first, under the widgets)
                sc_ = sd.get('text_scale', 2)
                for i_, inv_ in enumerate(d.get('inverse') or []):
                    if inv_:
                        boxes.append((_trect(f, [0, 2 + i_ * 9 * sc_ - 1, sd['size'][0], 8 * sc_ + 2]), P['fg']))
            if d.get('title') and sd.get('size'):                          # the title bar of a page
                W0 = sd['size'][0]
                tb = [0, 0, W0, d['header_h']] if d.get('header_h') else [0, 0, W0, 10 * sd.get('text_scale', 2) + 1]
                boxes.append((_trect(f, tb), _role(P, 'header', P['acc']) if d.get('header_h') else P['acc']))
            if ws:
                js['widgets'] = []
                paints = [_paints(w, P, f) for w in ws]                    # opaque areas each widget paints (for later-widget occlusion)
                for i_w, w in enumerate(ws):
                    t = w.get('type', 'label')
                    rect = _trect(f, w.get('rect'))
                    under = _under(rect, boxes)
                    own = _look(w, P)[0]
                    if own is not None and isinstance(rect, list):
                        boxes.append((rect, own))
                    elif t in ('gauge',) and isinstance(rect, list):
                        boxes.append((rect, P['panel']))
                        if w.get('fraction'):                              # the filled part of the bar (draw_display: (w - 3) * fraction)
                            x_, y_, ww_, hh_ = w['rect'][:4]
                            boxes.append((_trect(f, [x_ + 1, y_ + 1, int((ww_ - 3) * min(1.0, w['fraction'])) + 1, hh_ - 2]),
                                          _role(P, w.get('color') or 'accent')))
                    elif t == 'image' and isinstance(rect, list):
                        boxes.append((rect, _role(P, w.get('fill') or 'black')))
                    elif t == 'plot' and isinstance(rect, list):
                        boxes.append((rect, _role(P, w['fill']) if w.get('fill') else P['bg']))
                    cover = _covered(rect, ov_rects)
                    if cover == 'all':                                     # drawn under an overlay: not in the picture
                        continue
                    hid = _cover_frac(rect, [r for p in paints[i_w + 1:] for r in p])
                    if hid >= 0.75:                                        # painted over by a later widget (layout overlap): not seen
                        continue
                    if hid >= 0.5 and cover is None:                       # (a smaller overlap usually leaves the text readable)
                        cover = 'widget'
                    classic = not (t in ('lamp', 'gauge', 'xy', 'form', 'plot', 'image') or (t == 'list' and 'cells' in w)
                                   or any(k in w for k in TOOLKIT_KEYS))
                    valued = classic or t not in ('toggle', 'number', 'text', 'choice', 'slider')   # toolkit options: drawn as a plain label
                    ent = {'type': t, 'rect': rect, 'text': w.get('text') or ''}    # no widget ids: the picture does not show them
                    txt = (w.get('text') or '').strip()
                    bits = []
                    if w.get('value_text') not in (None, '') and valued:
                        ent['value_text'] = w['value_text']
                        bits.append('value %s' % _q(w['value_text']))
                    if t == 'toggle' and 'value' in w and classic:
                        ent['value'] = w['value']
                        bits.append('switched on' if w['value'] else 'switched off')
                    if (t == 'gauge' or (t == 'slider' and classic)) and w.get('fraction') is not None:
                        ent['fraction'] = w['fraction']
                        bits.append('at %.0f %%' % (100 * w['fraction']))
                    if t == 'gauge' and w.get('marks'):
                        bits.append('marks at ' + ', '.join('%.0f %%' % (100 * m) for m in w['marks']))
                    if t == 'xy' and w.get('xy') is not None:
                        ent['xy'] = w['xy']
                        bits.append('dot at %+.2f, %+.2f of the target radius' % tuple(w['xy'][:2]))
                    if w.get('enabled') is False:
                        ent['enabled'] = False
                        bits.append('greyed out')
                    if t == 'button' and w.get('selected'):
                        ent['selected'] = True
                    if w.get('focus'):
                        ent['focus'] = True
                    if cover in ('part', 'widget'):
                        ent['partly_covered'] = True
                    look = _look_bits(w, P, under)
                    if t == 'button' and w.get('selected'):
                        look = ['selected'] + look
                    bits += look
                    if w.get('focus'):
                        bits.append('focus frame')
                    if cover == 'part':
                        bits.append('partly covered by the overlay')
                    elif cover == 'widget':
                        bits.append('partly covered by another element')
                    if t == 'plot':
                        yr = w.get('y_range') or {}
                        xr = w.get('x_range') or []
                        bits.append('chart, %d curve(s)%s%s' % (len([s for s in w.get('series') or [] if len(s.get('points') or []) > 0]),
                                                                ''.join('; %s axis %.4g..%.4g' % (k, v[0], v[1]) for k, v in sorted(yr.items()) if v),
                                                                ('; x %s..%s' % (xr[0], xr[1])) if len(xr) == 2 else ''))
                    if t == 'image':
                        bits.append('picture')
                    ent['look'] = bits
                    rows = w.get('rows')
                    if rows is not None:
                        x, y, ww, hh = w['rect']
                        rh = w.get('row_h', 40) if 'cells' in w else max(1, hh // max(1, len(rows)))   # classic lists spread the rows drawn
                        ent['rows'] = rows
                        ent['row_rects'] = [_trect(f, [x, y + i * rh, ww, rh]) for i in range(len(rows))]
                        drawn_sel = w.get('selected_rows', []) if 'cells' in w else []      # classic lists draw no selection bar
                        ent['selected_rows'] = drawn_sel
                        ent['disabled_rows'] = w.get('disabled_rows', [])
                        if not rows and w.get('empty_text'):
                            ent['empty_text'] = w['empty_text']
                    js['widgets'].append(ent)
                    if not txt and not bits and rows is None and t not in ('button', 'number', 'text', 'choice', 'toggle', 'slider'):
                        continue                                           # (an empty button is still a box to touch)
                    if not txt and t in ('label', None) and rows is None and all(b.startswith(('box ', 'partly covered')) or b == 'inverted'
                                                                                  for b in bits):
                        continue                                           # an empty coloured box: decoration, not a reading
                    lines.append('  %-7s %s %s%s' % (t, _rect(rect), _q(txt) if txt else '(no text)', ('  [' + ', '.join(bits) + ']') if bits else ''))
                    if rows is not None:
                        for i, row in enumerate(rows):
                            rcov = _covered(ent['row_rects'][i], ov_rects)
                            if rcov == 'all':
                                continue
                            m = [] if rcov is None else ['partly covered']
                            if i in ent['selected_rows']:
                                m.append('highlighted ' + colour_name(_role(P, 'selection')))
                            if i in ent['disabled_rows']:
                                m.append('greyed out')
                            lines.append('          row %d %s: %s%s' % (i + 1, _rect(ent['row_rects'][i]), _q(row), (' (%s)' % ', '.join(m)) if m else ''))
                        if not rows and w.get('empty_text'):
                            lines.append('          (empty: %s)' % _q(w['empty_text']))
                        n_vis = max(1, int(w['rect'][3] // (w.get('row_h', 40) or 40)))
                        if (w.get('count') or 0) > n_vis:
                            off = w.get('scroll', 0) or 0
                            where = [x for x, ok in (('above', off > 0), ('below', off + n_vis < w['count'])) if ok]
                            lines.append('          (scroll bar: more rows %s)' % ' and '.join(where))
            for k_ov, ov in enumerate(ovs):
                orect = _trect(f, ov.get('rect'))
                above = ov_rects[k_ov + 1:]
                if _covered(orect, above) == 'all':                       # a dialog under a later one
                    continue
                oj = {'kind': ov.get('kind'), 'rect': orect, 'title': ov.get('title')}
                if 'keys' in ov and ov.get('rect'):                          # keypad / choice pad (classic drawing)
                    head_t = (ov.get('title') or '') + (': ' + (ov.get('buffer') or '') + '_' if ov.get('kind') == 'keypad' else '')
                    oj['text'] = head_t
                    lines.append('  overlay %s %s: %s' % (ov.get('kind'), _rect(orect), _q(head_t)))
                    if ov.get('error'):
                        oj['error'] = ov['error']
                        lines.append('    error text: %s' % _q(ov['error']))
                    oj['keys'] = [dict(k, rect=_trect(f, k['rect'])) for k in _keypad_rects(ov)]
                    lines.append('    keys: ' + '; '.join('%s %s' % (_q(k['label']), _rect(k['rect'])) for k in oj['keys']))
                    js.setdefault('overlays', []).append(oj)
                    continue
                bar = {'error': 'red', 'warn': 'orange'}.get(ov.get('style'))
                lines.append('  overlay %s %s%s%s' % (ov.get('kind'), _rect(orect), (' title %s' % _q(ov['title'])) if ov.get('title') else '',
                                                     (' (title bar %s)' % bar) if bar else ''))
                if ov.get('error'):
                    oj['error'] = ov['error']
                    lines.append('    error text: %s' % _q(ov['error']))
                for t in ov.get('lines') or []:
                    lines.append('    text: %s' % _q(t))
                oj['lines'] = list(ov.get('lines') or [])
                if ov.get('buttons'):
                    oj['buttons'] = []
                    descr = []
                    for b in ov['buttons']:
                        bj = {k: b[k] for k in ('label', 'value') if k in b}  # no button ids: the picture does not show them
                        bj['rect'] = _trect(f, b.get('rect'))
                        if _covered(bj['rect'], above) == 'all':
                            continue
                        st, en = b.get('style'), b.get('enabled', True)
                        if b.get('id') == 'field':
                            bj['input_field'] = True
                            shown_t = b.get('label') or ''
                            if b.get('selected') and shown_t:
                                bj['look'] = ['text highlighted ' + colour_name(_role(P, 'selection'))]
                                descr.append('input field %s %s [text highlighted]' % (_rect(bj['rect']), _q(shown_t)))
                            else:
                                shown_t += '_' if ov.get('cursor', True) else ''
                                descr.append('input field %s %s' % (_rect(bj['rect']), _q(shown_t)))
                            bj['shown'] = shown_t
                            oj['buttons'].append(bj)
                            continue
                        m = []
                        if st != 'value':                                  # _draw_overlay2: selected / primary / danger / accent boxes are filled
                            filled = b.get('selected') or st in ('primary', 'danger', 'accent')
                            if filled and (en or st == 'row'):
                                if b.get('selected'):
                                    m.append('selected')
                                m.append('box ' + colour_name(_role(P, 'selection') if b.get('selected') else _role(P, st)))
                            if not en:
                                m.append('greyed out')
                        bj['look'] = m
                        lab = b.get('label', '')
                        if st == 'row':
                            descr.append('%s %s value %s%s' % (_q(lab), _rect(bj['rect']), _q(b.get('value', '')), (' [%s]' % ', '.join(m)) if m else ''))
                        else:
                            descr.append('%s %s%s' % (_q(lab), _rect(bj['rect']), (' [%s]' % ', '.join(m)) if m else ''))
                        oj['buttons'].append(bj)
                    if descr:
                        lines.append('    buttons: ' + '; '.join(descr))
                js.setdefault('overlays', []).append(oj)
        if len(lines) == n0:
            lines.append('  (blank)')
        out['displays'][did] = js
    text = 't = %.1f s\n%s\n' % (frame.get('time_s') or 0.0, '\n'.join(lines))
    return {'text': text, 'json': out}


# ====================================================================== the mode wrapper (outside the core)
HELP_TEXT = {
    1: 'Ladder level 1 (text commands): use `chemlab describe INST`, `chemlab read INST`, `chemlab call INST CAP ...`, class verbs '
       '`chemlab run INST ...`, `chemlab status`, `chemlab wait S`; the front panel (`chemlab panel`) and the screen (`chemlab screen`) '
       'are not available at this level.\n',
    2: 'Ladder level 2 (front panel, screen as text): hands `chemlab panel INST press KEY [--hold S] [--with KEY2] | turn KNOB N | '
       'switch SWITCH POS | touch DISPLAY X Y [--hold S] [--to X2 Y2]` (`chemlab help INST panel` lists the keys, knobs, switches '
       'and displays); eyes `chemlab screen INST [DISPLAY] --text [--json]` (what the display shows at this instant: a blinking item '
       'is lit or dark depending on the moment); time `chemlab wait S`, `chemlab time`.  Every other command is blocked at this '
       'level.\n',
    3: 'Ladder level 3 (front panel, screenshots): hands `chemlab panel INST press KEY [--hold S] [--with KEY2] | turn KNOB N | '
       'switch SWITCH POS | touch DISPLAY X Y [--hold S] [--to X2 Y2]` (`chemlab help INST panel` lists the keys, knobs, switches '
       'and displays); eyes `chemlab screen INST [DISPLAY] -o FILE.png` (a picture of the display at this instant in your work dir; look '
       'at it; a blinking item is lit or dark depending on the moment); '
       'time `chemlab wait S`, `chemlab time`.  Every other command is blocked at this level.\n',
}


PANEL_CAPS = ('panel.press', 'panel.turn', 'panel.switch', 'panel.touch', 'panel.capture', 'panel.frame')   # the panel engine's
#                                                                     capabilities (gestures, screen pictures, the evaluator frame)
LIST_NEXT = {2: 'next: `chemlab help ID panel` (keys, knobs, switches, displays), `chemlab screen ID [DISPLAY] --text`',
             3: 'next: `chemlab help ID panel` (keys, knobs, switches, displays), `chemlab screen ID [DISPLAY] -o FILE.png`'}


def _without_panel(out, js):
    """`describe` / `help INST` output at level 1 without the front panel: the panel.* gesture and screen capabilities and the 'front
    panel' section are left out (they are blocked at this level)."""
    if js:
        try:
            d = json.loads(out)
        except ValueError:
            return out
        caps = d.get('capabilities')
        if isinstance(caps, dict):
            d['capabilities'] = {k: v for k, v in caps.items() if k not in PANEL_CAPS}
        elif isinstance(caps, list):
            d['capabilities'] = [c for c in caps if (c if isinstance(c, str) else (c or {}).get('id')) not in PANEL_CAPS]
        d.pop('panel', None)
        return json.dumps(d, ensure_ascii=False, indent=1) + '\n'
    keep, skip, n_cut = [], None, 0
    for ln in out.split('\n'):
        if skip == 'cap':
            if ln.startswith('    '):
                continue
            skip = None
        if skip == 'panel':
            if ln.startswith('  '):
                continue
            skip = None
        st = ln.strip().split(' ', 1)[0]
        if ln.startswith('  ') and not ln.startswith('   ') and st in PANEL_CAPS:
            skip, n_cut = 'cap', n_cut + 1
            continue
        if ln.startswith('front panel ('):
            skip = 'panel'
            continue
        keep.append(ln)
    text = '\n'.join(keep)
    if n_cut:
        import re
        text = re.sub(r'^capabilities \((\d+)\)', lambda m: 'capabilities (%d)' % (int(m.group(1)) - n_cut), text, count=1, flags=re.M)
    return text


def _split_tokens(tokens):
    """(rest, json_flag, help_flag): the request's words without the global flags the core takes anywhere."""
    rest, js, hp = [], False, False
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == '--json':
            js = True
        elif t in ('--help', '-h'):
            hp = True
        elif t == '--request-id':
            i += 1
        elif t.startswith('--request-id='):
            pass
        else:
            rest.append(t)
        i += 1
    return rest, js, hp


class LadderCore:
    """The lab's core as the agent of one ladder level sees it: blocked commands are refused (and logged), `screen --text` is
    answered from the instrument's frame (level 2); everything else goes to the real core unchanged."""

    def __init__(self, core, level, watch=None):
        self.core, self.level = core, int(level)
        self.backend = core.backend
        self.log = core.log
        self.ocr_requests = []
        self.watch = {k: sorted(v) for k, v in (watch or {}).items()}      # {instrument: [state slot ids]} sampled after every request
        self.trace = []

    def sample(self, tag):
        """Record the watched state slots now (the truth between the agent's requests, for ever / never checks)."""
        if not self.watch:
            return
        views = {}
        for iid, slots in self.watch.items():
            try:
                r = self.backend.evaluator_read(iid, slots)
            except Exception as exc:                                        # noqa: BLE001 - an unreadable slot fails the check, not the run
                r = {'observations': {}, 'error': '%s: %s' % (type(exc).__name__, exc)}
            views[iid] = {k: (o.get('value') if isinstance(o, dict) else o) for k, o in (r.get('observations') or {}).items()}
        self.trace.append({'tag': tag, 'seq': self.core._seq, 't': self.backend.now(), 'views': views})

    def handle(self, argv, caller):
        r = self._handle(argv, caller)
        self.sample('request')
        return r

    def __getattr__(self, name):
        return getattr(self.core, name)

    def _entry(self, caller, argv, inst, exit_code, outcome, out, err, calls=()):
        with self.core._mutex:
            self.core._seq += 1
            seq = self.core._seq
            e = {'seq': seq, 'wall_time': datetime.datetime.now().isoformat(timespec='milliseconds'), 'sim_time_s': self.backend.now(),
                 'caller': caller, 'request_id': 'r-%04d' % seq, 'argv': list(argv), 'instrument': inst, 'exit': exit_code,
                 'outcome': outcome, 'backend_calls': list(calls), 'stdout': out, 'stderr': err, 'ladder_level': self.level}
            self.log.append(e)
        return e

    def _blocked(self, argv, caller, what, inst=None, js=False):
        msg = '`chemlab %s` is not available at ladder level %d (%s).' % (what, self.level, LEVEL_NAMES[self.level])
        fix = HELP_TEXT[self.level].strip()
        if js:
            out, err = json.dumps({'ok': False, 'error': {'class': 'usage', 'sila_class': 'ValidationError', 'code': 'MODE_BLOCKED',
                                                          'message': msg, 'fix': fix, 'side_effects': 'none (nothing was sent)'}},
                                  indent=1) + '\n', ''
        else:
            out, err = '', 'error[usage/MODE_BLOCKED]: %s\nfix: %s\nside effects: none (nothing was sent)\n' % (msg, fix)
        self._entry(caller, argv, inst, 2, 'usage/MODE_BLOCKED', out, err)
        return Reply(2, out, err)

    def _handle(self, argv, caller):
        rest, js, hp = _split_tokens(list(argv[1:]))
        cmd = rest[0] if rest else None
        inst = rest[1] if len(rest) > 1 and rest[1] in self.backend.instruments else None
        if cmd is None or (cmd == 'help' and len(rest) == 1):
            if self.level == 1:
                r = self.core.handle(argv, caller)
                return Reply(r.exit_code, (HELP_TEXT[1] + '\n' + r.out) if not js else r.out, r.err)
            out = HELP_TEXT[self.level] if not js else json.dumps({'ok': True, 'help': HELP_TEXT[self.level]}) + '\n'
            self._entry(caller, argv, None, 0, 'ok', out, '')
            return Reply(0, out, '')
        if self.level == 1:
            if cmd in ('panel', 'screen') or (cmd == 'help' and len(rest) > 2 and (rest[2] == 'panel' or rest[2] in PANEL_CAPS)):
                return self._blocked(argv, caller, ' '.join(rest[:3]) if cmd == 'help' else cmd, inst, js)
            if cmd == 'call' and len(rest) > 2 and rest[2] in PANEL_CAPS:   # the panel engine's gestures and screens by their capability
                return self._blocked(argv, caller, 'call INST %s (a front-panel gesture or screen)' % rest[2], inst, js)
            r = self.core.handle(argv, caller)
            if inst and r.exit_code == 0 and (cmd == 'describe' or (cmd == 'help' and len(rest) == 2) or (cmd in ('describe', 'help') and hp)):
                return Reply(r.exit_code, _without_panel(r.out, js), r.err)
            return r
        # levels 2 and 3: the front panel only
        if hp:
            if inst and cmd in ('panel', 'help', 'screen'):
                return self.core.handle(['chemlab', 'help', inst, 'panel'] + (['--json'] if js else []), caller)
            return self._blocked(argv, caller, (cmd or '') + ' --help', inst, js)
        if cmd in ('wait', 'time', 'list'):
            if cmd == 'wait' and len(rest) > 1 and not rest[1][:1].isdigit():
                return self._blocked(argv, caller, 'wait OPERATION', inst, js)
            r = self.core.handle(argv, caller)
            if cmd == 'list' and not js and r.exit_code == 0:              # the core's hint names `describe` (blocked here)
                out = '\n'.join(LIST_NEXT[self.level] if ln.startswith('next: chemlab describe') else ln for ln in r.out.split('\n'))
                return Reply(r.exit_code, out, r.err)
            return r
        if cmd == 'help':
            if inst and len(rest) == 3 and rest[2] == 'panel':
                return self.core.handle(argv, caller)
            return self._blocked(argv, caller, ' '.join(rest[:3]), inst, js)
        if cmd == 'panel':
            r = self.core.handle(argv, caller)
            if r.exit_code == 3:                                              # the instrument refused: what a hand feels, not the code
                msg = ('the instrument did not take the gesture (nothing happened that the panel reports in words; look at the '
                       'screen).\n')
                return Reply(3, json.dumps({'ok': False, 'error': {'class': 'refused', 'message': msg.strip()}}) + '\n' if js else '',
                             '' if js else 'error[refused]: ' + msg)
            return r
        if cmd == 'screen':
            text = '--text' in rest
            if self.level == 3 and text:
                return self._blocked(argv, caller, 'screen --text', inst, js)
            if self.level == 2 and not text:
                return self._blocked(argv, caller, 'screen (as a picture; use --text)', inst, js)
            if self.level == 3:
                return self.core.handle(argv, caller)
            return self._ocr(argv, caller, [a for a in rest[1:] if a != '--text'], js)
        return self._blocked(argv, caller, cmd, inst, js)

    def _ocr(self, argv, caller, args, js):
        if not args or args[0] not in self.backend.instruments:
            return self._blocked(argv, caller, 'screen without a known instrument', None, js)
        iid = args[0]
        inst = self.backend.instruments[iid]
        disp = args[1] if len(args) > 1 else None
        if inst.panel is None or len(args) > 2 or (disp and disp not in ((inst.panel.get('spec') or {}).get('displays') or {})):
            err = 'error[usage/BAD_ARGUMENTS]: usage: chemlab screen %s [DISPLAY] --text [--json]; displays: see `chemlab help %s panel`.\n' % (iid, iid)
            self._entry(caller, argv, iid, 2, 'usage/BAD_ARGUMENTS', '', err)
            return Reply(2, '', err)
        with self.core._mutex:
            self._n_frames = getattr(self, '_n_frames', 0) + 1
            rid = 'ladder-ocr-%d' % self._n_frames
            frame, r = host_frame(self.backend, iid, rid)
        call = {'instrument': iid, 'op': 'invoke', 'capability': 'panel.frame', 'arguments': {}, 'request_id': rid,
                'status': r.get('status'), 'code': (r.get('error') or {}).get('code'), 'host_side': 'ladder screen --text'}
        if frame is None:
            err = 'error[unexpected/NO_FRAME]: the screen of %s could not be read (%s).\n' % (iid, (r.get('error') or {}).get('code'))
            self._entry(caller, argv, iid, 4, 'unexpected/NO_FRAME', '', err, [call])
            return Reply(4, '', err)
        res = ocr(inst.panel.get('spec') or {}, frame, disp)
        body = '%s screen (text), %s' % (iid, res['text'])
        out = (json.dumps(dict(res['json'], ok=True, instrument=iid), ensure_ascii=False, indent=1) + '\n') if js else body
        e = self._entry(caller, argv, iid, 0, 'ok', out, '', [call])
        self.ocr_requests.append({'seq': e['seq'], 't': e['sim_time_s'], 'instrument': iid})
        return Reply(0, out, '')


def host_frame(backend, iid, request_id):
    """(frame, response) of instrument iid: the evaluator's panel.frame; where the runtime's evaluator session cannot call it (the
    evaluator shares the agent session or is registered with agent visibility: eppendorf_5910ri, vici_euta_2sd6mwe), the runtime's own
    panel engine on the host side (PanelUI.frame(), the same structure)."""
    r = backend.evaluator_invoke(iid, 'panel.frame', {}, request_id)
    frame = (r.get('result') or {}).get('frame') if r.get('status') == 'succeeded' else None
    if frame is None:
        inst = backend.instruments[iid]
        with backend._lock:
            inst.host.flush()
            rt = inst.host.host
            p = getattr(rt, 'panel', None)
            if p is not None and not hasattr(p, 'frame') and callable(p):
                try:
                    p = p()
                except TypeError:
                    p = p(inst.host.instance_id)
            if p is not None and hasattr(p, 'frame'):
                frame = json.loads(json.dumps(p.frame(), default=str))
                r = {'status': 'succeeded', 'host_side': 'runtime panel engine (evaluator panel.frame not callable: %s)'
                     % ((r.get('error') or {}).get('code'))}
    return frame, r


def install(lab, level, watch=None):
    """Route the agent's socket through the ladder wrapper of this level (the in-process lab.chemlab path stays unrestricted)."""
    lab.server.core = LadderCore(lab.core, level, watch)
    lab.ladder = lab.server.core
    return lab.ladder


# ====================================================================== task data
def _load_batches():
    """Base tasks of panel_ladder_data/batch_*.py (set 'base': the first ladder, 1-5 manual steps) and hard_*.py (set 'hard': long
    multi-step manual procedures, >= 6 gestures; 'l1': None where the instrument has no text-command route to the same result)."""
    out = []
    for p in sorted(DATA.glob('batch_*.py')) + sorted(DATA.glob('hard_*.py')):
        spec = importlib.util.spec_from_file_location('chemlab_panel_ladder_' + p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for t in getattr(mod, 'TASKS', []):
            t = dict(t)
            t['source'] = 'panel_ladder_data/%s' % p.name
            t['set'] = 'hard' if p.name.startswith('hard_') else 'base'
            out.append(t)
    seen = set()
    for t in out:
        if t['id'] in seen:
            raise ValueError('duplicate panel ladder task id %s' % t['id'])
        seen.add(t['id'])
    return out


_CACHE = {}


def base_tasks():
    if 'base' not in _CACHE:
        _CACHE['base'] = _load_batches()
    return _CACHE['base']


# ---------------------------------------------------------------------- truth access
def slot_value(ev, path):
    """Value of 'slot.id' or 'slot.id/key/0/...' (a path into a structured slot) in an evaluator view {slot: value}."""
    sid, _, sub = path.partition('/')
    if sid not in ev:
        raise KeyError('no state slot %s' % sid)
    v = ev[sid]
    for k in [x for x in sub.split('/') if x] if sub else []:
        if isinstance(v, list):
            v = v[int(k)] if -len(v) <= int(k) < len(v) else None                 # no such entry (yet): nothing to read
        elif isinstance(v, dict):
            v = v.get(k)
        else:
            return None
    return v


def frame_of(c, iid):
    if not hasattr(c, '_ladder_frames'):
        c._ladder_frames = {}
    if iid not in c._ladder_frames:
        c._ladder_frames[iid] = host_frame(c.lab.backend, iid, 'ladder-check-%d' % len(c._ladder_frames))[0] or {}
    return c._ladder_frames[iid]


def source_value(c, iid, src):
    """A truth value: 'slot/path' string, or {'slot': path, 'scale': a, 'offset': b, 'inst': other}, or {'frame': 'screen'} (the
    panel's own screen id) / {'frame': 'displays/lcd/fields/f07/text'}, or {'frame_texts': '*' | DISPLAY} (the list of texts the panel
    shows now: for what only the device's screen holds, e.g. an experiment name)."""
    if isinstance(src, str):
        src = {'slot': src}
    iid = src.get('inst', iid)
    if 'frame_texts' in src:                                                 # every text the panel shows now (widgets, lines, fields)
        out = []
        for did, d in ((frame_of(c, iid) or {}).get('displays') or {}).items():
            if src['frame_texts'] not in ('*', did):
                continue
            out += [w.get('text') for w in d.get('widgets') or [] if w.get('text')]
            out += [x for x in d.get('lines') or [] if x]
            out += [f.get('text') for f in (d.get('fields') or {}).values() if f.get('text')]
        return out
    if 'frame' in src:
        v = frame_of(c, iid)
        for k in [x for x in src['frame'].split('/') if x]:
            v = v[int(k)] if isinstance(v, list) else (v or {}).get(k)
        return v
    v = slot_value(c.ev(iid), src['slot'])
    if isinstance(v, (int, float)) and not isinstance(v, bool) and ('scale' in src or 'offset' in src):
        v = v * src.get('scale', 1.0) + src.get('offset', 0.0)
    return v


def _fmt(v):
    return json.dumps(v, ensure_ascii=False, default=str)[:120]


class _Snap:
    """A checker stand-in over one sampled state {instrument: {slot: value}} (trace checks)."""

    def __init__(self, views):
        self.views, self.items = views, []

    def ev(self, i):
        if i not in self.views:
            raise KeyError('instrument %s not watched' % i)
        return self.views[i]

    def add(self, n, ok, d=''):
        self.items.append({'check': n, 'ok': bool(ok), 'detail': str(d)})
        return ok


def _pred_slots(p, iid, out):
    """Slots a predicate reads ({instrument: set}), for the trace watch list."""
    if isinstance(p[-1], dict) and 'name' in p[-1]:
        p = p[:-1]
    if p[0] in ('ever', 'never', 'any'):
        for sub in p[1]:
            _pred_slots(sub, iid, out)
        return out
    src = p[1]
    if isinstance(src, str):
        src = {'slot': src}
    if 'slot' in src:
        out.setdefault(src.get('inst', iid), set()).add(src['slot'].split('/')[0])
    return out


def watch_of(base):
    """{instrument: slots} the base task's ever / never predicates read (None: no trace needed)."""
    out = {}
    for p in base.get('goal') or []:
        q = p[:-1] if isinstance(p[-1], dict) and 'name' in p[-1] else p
        if q[0] in ('ever', 'never'):
            _pred_slots(q, base['inst'], out)
    return out or None


def _submatch(x, want):
    """x contains want: dict keys recursively, list items position by position, numbers to 1e-6 relative, the rest equal."""
    if isinstance(want, dict):
        return isinstance(x, dict) and all(k in x and _submatch(x[k], v) for k, v in want.items())
    if isinstance(want, list):
        return isinstance(x, list) and len(x) >= len(want) and all(_submatch(a, b) for a, b in zip(x, want))
    if isinstance(want, (int, float)) and not isinstance(want, bool) and isinstance(x, (int, float)) and not isinstance(x, bool):
        return math.isclose(x, want, rel_tol=1e-6, abs_tol=1e-9)
    return x == want


def check_pred(c, iid, p):
    """One goal predicate -> c.add(...).  Forms (lists): ['eq', SRC, V], ['ne', SRC, V], ['near', SRC, V, TOL], ['in', SRC, [V..]],
    ['ge', SRC, V], ['le', SRC, V], ['true', SRC], ['false', SRC], ['contains', SRC, V] (V in a list / substring), ['len_ge', SRC, N],
    ['has', SRC, {fields}] (a list entry containing these nested fields), ['ever' | 'never', [PRED, ...]] (over the request trace),
    ['any', [PRED, ...]] (one of them holds: where the panel and the direct path keep the same setting in different slots);
    an optional dict as the last element: {'name': '...'}."""
    opts = {}
    if isinstance(p[-1], dict) and 'name' in p[-1]:
        opts, p = p[-1], p[:-1]
    op, src = p[0], p[1]
    if op in ('ever', 'never'):                                              # ['ever'|'never', [PRED, ...]] over the request trace
        lad = getattr(getattr(c, 'lab', None), 'ladder', None)
        tr = list(getattr(lad, 'trace', None) or [])
        samples = [x for x in tr if op == 'never' or x['tag'] != 'start']      # ever: a state the agent brought about
        hits = unreadable = 0
        for x in samples:
            sc = _Snap(x['views'])
            for sub in src:
                check_pred(sc, iid, sub)
            hits += bool(sc.items) and all(y['ok'] for y in sc.items)
            unreadable += any(y['detail'].startswith('truth not readable') for y in sc.items)
        ok = ((hits > 0) if op == 'ever' else (hits == 0 and bool(samples))) and not unreadable   # a slot the trace lacks fails the check
        return c.add(opts.get('name') or '%s %s' % (op, _fmt(src)), ok, '%d of %d sampled states match%s' % (
            hits, len(samples), ('; %d unreadable' % unreadable) if unreadable else ''))
    if op == 'any':                                                          # ['any', [PRED, ...]]: one of them holds
        class _Probe:
            def __init__(self, c):
                self.items, self._c = [], c

            def ev(self, i):
                return self._c.ev(i)

            def add(self, n, ok, d=''):
                self.items.append({'check': n, 'ok': bool(ok), 'detail': str(d)})
                return ok

            def __getattr__(self, k):
                return getattr(self._c, k)
        pr = _Probe(c)
        for sub in src:
            check_pred(pr, iid, sub)
        ok = any(x['ok'] for x in pr.items)
        return c.add(opts.get('name') or 'one of %d conditions' % len(src), ok, '; '.join('%s: %s' % (x['check'], x['detail'][:80]) for x in pr.items))
    name = opts.get('name') or '%s %s %s' % (src if isinstance(src, str) else src.get('slot') or src.get('frame'), op, _fmt(p[2]) if len(p) > 2 else '')
    try:
        got = source_value(c, iid, src)
    except Exception as exc:                                                 # noqa: BLE001
        return c.add(name, False, 'truth not readable: %s: %s' % (type(exc).__name__, exc))
    if op == 'eq':
        ok = got == p[2]
    elif op == 'ne':
        ok = got != p[2]
    elif op == 'near':
        ok = isinstance(got, (int, float)) and not isinstance(got, bool) and math.isfinite(got) and abs(got - p[2]) <= p[3]
    elif op == 'in':
        ok = got in p[2]
    elif op == 'ge':
        ok = isinstance(got, (int, float)) and got >= p[2]
    elif op == 'le':
        ok = isinstance(got, (int, float)) and got <= p[2]
    elif op == 'true':
        ok = bool(got) is True
    elif op == 'false':
        ok = not got
    elif op == 'contains':
        ok = got is not None and p[2] in got
    elif op == 'len_ge':
        ok = isinstance(got, (list, dict, str)) and len(got) >= p[2]
    elif op == 'has':                                                        # a list entry that contains the given (nested) fields
        ok = isinstance(got, list) and any(_submatch(x, p[2]) for x in got)
    else:
        raise ValueError('unknown predicate %s' % op)
    return c.add(name, ok, 'got %s, want %s %s%s' % (_fmt(got), op, _fmt(p[2]) if len(p) > 2 else '', (' ± %s' % p[3]) if op == 'near' else ''))


def looked_with(c, iid, level, after_t=None):
    """Requests in which the agent looked at instrument iid with the eyes of its level (after lab time after_t)."""
    out = []
    for e in c.lab.core.log.entries:
        if e.get('exit') != 0 or (after_t is not None and e.get('sim_time_s', 0) < after_t - 1e-9):
            continue
        a = e.get('argv') or []
        if len(a) < 3 or a[2] != iid:
            continue
        if level == 1 and a[1] in ('read', 'call', 'run', 'describe', 'status'):
            out.append(e)
        elif level == 2 and a[1] == 'screen' and '--text' in a:
            out.append(e)
        elif level == 3 and a[1] == 'screen' and '--text' not in a:
            out.append(e)
    return out


def make_check(base, level):
    iid = base['inst']

    def check(c):
        goals = base.get('goal') or []
        rep = base.get('report')
        if rep:
            r = None
            t = c.work_file(REPORT)
            if t is not None:
                try:
                    r = json.loads(t)
                except ValueError:
                    r = None
            items = rep if isinstance(rep, list) else [rep]
            for it in items:
                got = r.get(it['key']) if isinstance(r, dict) else None
                truth = source_value(c, iid, it['truth'])
                if it.get('tol') is not None:
                    ok = (isinstance(got, (int, float)) and not isinstance(got, bool) and isinstance(truth, (int, float))
                          and abs(got - truth) <= it['tol'])
                    c.add('report %s' % it['key'], ok, 'got %s, truth %s ± %s' % (_fmt(got), _fmt(truth), it['tol']))
                else:
                    norm = (lambda x: str(x).strip().lower()) if it.get('casefold', True) else (lambda x: x)
                    ok = got is not None and norm(got) == norm(truth)
                    c.add('report %s' % it['key'], ok, 'got %s, truth %s' % (_fmt(got), _fmt(truth)))
            seen = looked_with(c, iid, level)
            c.add('looked at %s with the level-%d eyes' % (iid, level), bool(seen), '%d request(s)' % len(seen))
        for p in goals:
            check_pred(c, iid, p)
        if not c.items:
            c.add('task has a check', False, 'no goal')
    return check


def score(c):
    items = c.items
    if not items or not items[0]['ok']:
        return 0.0
    return 1.0 if all(x['ok'] for x in items) else sum(1 for x in items if x['ok']) / len(items)


def _apply_world(lab, base):
    b = lab.backend
    iid = base['inst']
    for n, st in enumerate(base.get('world') or []):
        if 'call' in st:
            r = b.evaluator_invoke(st.get('inst', iid), st['call'], st.get('args') or {}, 'ladder-world-%d' % n)
            if r.get('status') not in ('succeeded', 'accepted', 'running') and not st.get('may_fail'):
                raise RuntimeError('task world step %s failed: %s' % (st, r.get('error')))
        elif 'agent_call' in st:                                              # as the agent's own session (ownership of a run)
            r = b.invoke('agent', st.get('inst', iid), st['agent_call'], st.get('args') or {}, 'ladder-world-a%d' % n)
            if r.get('status') not in ('succeeded', 'accepted', 'running') and not st.get('may_fail'):
                raise RuntimeError('task world step %s failed: %s' % (st, r.get('error')))
        elif 'advance' in st:
            b.advance(float(st['advance']))
        elif 'panel' in st:                                                   # an operator gesture before the task
            r = lab.chemlab('panel', st.get('inst', iid), *shlex.split(st['panel']))
            if r.exit_code != 0 and not st.get('may_fail'):
                raise RuntimeError('task world gesture %s failed: %s' % (st, r.err or r.out))
        elif 'host' in st:
            b.host_call(st.get('inst', iid), st['host'], **(st.get('kwargs') or {}))
        else:
            raise ValueError('unknown world step %s' % st)


def keys_script(base):
    iid = base['inst']
    out = []
    for k in base.get('keys') or []:
        k = k.strip()
        if k.startswith('wait '):
            out.append('chemlab wait %s' % k.split(None, 1)[1])
        elif k.startswith('#'):
            continue
        else:
            out.append('chemlab panel %s %s' % (iid, k))
    return out


def gold_for(base, level):
    if level == 1:
        return base['l1'].strip()
    lines = keys_script(base)
    if base.get('report'):
        iid = base['inst']
        if level == 2:
            lines.append(base['read2'].strip())
        else:
            lines.append('chemlab screen %s -o screen.png' % iid)
            lines.append("cat > %s <<'EOF'\n%s\nEOF" % (REPORT, json.dumps(base['oracle'])))
    return '\n'.join(lines)


def preamble(level, iid):
    if level == 1:
        return ('Ladder level 1 - text commands.  Work on %s through chemlab text commands: `chemlab describe %s`, `chemlab read %s`, '
                '`chemlab call %s CAP ...`, class verbs `chemlab run %s ...` where it has them, `chemlab wait S`.  The front panel '
                'and the screen are not available.' % (iid, iid, iid, iid, iid))
    eyes = ('`chemlab screen %s [DISPLAY] --text` prints what the displays show at this instant (a perfect reading of the screen: '
            'texts with their pixel positions, lit symbols and LEDs, highlighted or inverted items, touch-screen buttons with their '
            'pixel rectangles; a blinking item is lit or dark depending on the moment)' % iid if level == 2 else
            '`chemlab screen %s [DISPLAY] -o FILE.png` saves a picture of a display at this instant in your work dir (look at it; a '
            'blinking item is lit or dark depending on the moment)' % iid)
    return ('Ladder level %d - front panel only.  Hands: `chemlab panel %s press KEY [--hold S] [--with KEY2] | turn KNOB N | '
            'switch SWITCH POS | touch DISPLAY X Y [--hold S] [--to X2 Y2]` (`chemlab help %s panel` lists them).  Eyes: %s.  '
            'Time: `chemlab wait S`.  Other chemlab commands are blocked.' % (level, iid, iid, eyes))


def lab_config(iid):
    from ..glab import single
    from ..labbackend import load_config
    return single([iid], load_config())


def build_task(base, level):
    iid = base['inst']
    instr = '%s\n\n%s' % (preamble(level, iid), base['instruction'].strip())
    if base.get('report'):
        instr += '\nWrite the answer as JSON into %s in your work dir: %s.' % (
            REPORT, base.get('report_format') or '{%s}' % ', '.join('"%s": ...' % it['key'] for it in (base['report'] if isinstance(base['report'], list) else [base['report']])))

    def world(lab, base=base, level=level):
        install(lab, level, watch_of(base))
        _apply_world(lab, base)
        lab.ladder.sample('start')

    return {'id': 'pl_%s_L%d' % (base['id'], level), 'base': base['id'], 'ladder_level': level, 'mode': LEVEL_NAMES[level],
            'level': base.get('tier', 2), 'kind': 'panel ladder L%d: %s' % (level, base['kind']), 'instruments': [iid],
            'lab_config': lambda: lab_config(iid), 'world': world, 'instruction': instr, 'gold': gold_for(base, level),
            'gold_oracle': bool(level == 3 and base.get('report')), 'check': make_check(base, level), 'score': score,
            'time_budget_s': base.get('time_budget_s', TIME_BUDGET_S), 'evidence': base.get('evidence'), 'source': base.get('source'),
            'split': split_of(iid), 'set': base.get('set', 'base'), 'n_gestures': n_gestures(base), 'l1_available': bool(base.get('l1'))}


def n_gestures(base):
    """Panel gestures of the key gold (waits and comments not counted)."""
    return sum(1 for k in base.get('keys') or [] if k.strip() and not k.strip().startswith(('wait ', '#')))


# ====================================================================== split (by instrument, stratified by primary class)
def primary_class(iid):
    from ..labbackend import CHEMLAB_ROOT
    if 'classes' not in _CACHE:
        m = {}
        for f in sorted((CHEMLAB_ROOT / 'configs' / 'adapters').glob('*.json')):
            d = json.loads(f.read_text())
            mem = d.get('members') or {}
            for x, info in (mem.items() if isinstance(mem, dict) else ((x, {}) for x in mem)):
                role = (info or {}).get('role', 'primary') if isinstance(info, dict) else 'primary'
                if d.get('class') in ('shared',):
                    continue
                if role == 'primary' or x not in m:
                    if role == 'primary' or d.get('class') != 'thin':
                        m.setdefault(x, d['class']) if role != 'primary' else m.__setitem__(x, d['class'])
        _CACHE['classes'] = m
    return _CACHE['classes'].get(iid, 'thin')


def make_split(ids, seed=SEED, n_test=N_TEST):
    """Test instruments: per primary class a quota proportional to the class size (largest remainder, total n_test), drawn at
    random within the class (seeded)."""
    by = {}
    for i in sorted(ids):
        by.setdefault(primary_class(i), []).append(i)
    exact = {k: len(v) * n_test / float(len(ids)) for k, v in by.items()}
    quota = {k: int(math.floor(x)) for k, x in exact.items()}
    left = n_test - sum(quota.values())
    for k in sorted(by, key=lambda k: (-(exact[k] - quota[k]), k))[:left]:
        quota[k] += 1
    rng = random.Random(seed)
    test = []
    for k in sorted(by):
        test += rng.sample(by[k], quota[k])
    return {'seed': seed, 'n_instruments': len(ids), 'n_test': len(test), 'test': sorted(test),
            'train': sorted(set(ids) - set(test)), 'classes': {k: {'members': v, 'test': sorted(set(v) & set(test))} for k, v in sorted(by.items())}}


def split_of(iid):
    if 'split' not in _CACHE:
        _CACHE['split'] = json.loads(SPLIT_FILE.read_text()) if SPLIT_FILE.exists() else {'test': [], 'train': []}
    s = _CACHE['split']
    return 'test' if iid in s['test'] else 'train' if iid in s['train'] else None


# ====================================================================== tasks
def levels_of(base):
    """Ladder levels a base task has: level 1 only where a text-command gold exists ('l1' not None)."""
    return (1, 2, 3) if base.get('l1') else (2, 3)


def all_tasks(levels=(1, 2, 3), sets=None):
    return [build_task(b, lv) for b in base_tasks() if not sets or b.get('set') in sets for lv in levels if lv in levels_of(b)]


def find(task_id):
    base_id, _, lv = task_id.rpartition('_L')
    base_id = base_id[3:] if base_id.startswith('pl_') else base_id
    for b in base_tasks():
        if b['id'] == base_id and int(lv) in levels_of(b):
            return build_task(b, int(lv))
    raise KeyError(task_id)


def _run_one(args):
    import contextlib
    import io
    import shutil
    import time
    from ..compile.tasks.common import CHEMLAB_ROOT, run_task
    tid, sandbox, keep = args
    t = find(tid)
    out = {'base': t['base'], 'level': t['ladder_level'], 'inst': t['instruments'][0]}
    for mode in ('gold', 'noact'):
        d = CHEMLAB_ROOT / 'build' / 'labtasks' / 'panel_ladder' / mode / tid
        t0 = time.time()
        try:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                r = run_task(t, d, solution=None if mode == 'gold' else '', sandbox=sandbox, timeout=1800)
            out[mode] = {'passed': r['passed'], 'score': r.get('score'), 'requests': r['requests'], 'refused': r['refused'],
                         'sim_s': r['sim_time_s'], 'wall_s': round(time.time() - t0, 2),
                         'failed': [x['check'] + ': ' + x['detail'] for x in r['checks'] if not x['ok']][:4]}
        except Exception as exc:                                             # noqa: BLE001
            out[mode] = {'passed': None, 'score': None, 'error': '%s: %s' % (type(exc).__name__, exc)}
        if not keep:
            shutil.rmtree(d, ignore_errors=True)
    return tid, out


def good(r):
    return (r['gold'].get('passed') is True and r['gold'].get('score') == 1.0 and r['noact'].get('passed') is False
            and r['noact'].get('score') == 0.0)


def validate(ids, sandbox=True, workers=16, keep=False, out_name=None, log=print):
    import time
    from multiprocessing import Pool
    from ..compile.tasks.common import CHEMLAB_ROOT
    t0 = time.time()
    res = {}
    with Pool(max(1, min(workers, len(ids)))) as pool:
        for tid, r in pool.imap_unordered(_run_one, [(i, sandbox, keep) for i in ids]):
            res[tid] = r
            if not good(r):
                log('BAD %s %s' % (tid, json.dumps(r)[:700]))
    out = CHEMLAB_ROOT / 'build' / 'labtasks' / (out_name or ('panel_ladder_validate%s.json' % ('' if sandbox else '_nosandbox')))
    out.parent.mkdir(parents=True, exist_ok=True)
    n_good = sum(1 for r in res.values() if good(r))
    out.write_text(json.dumps({'sandbox': sandbox, 'wall_s': round(time.time() - t0, 1), 'good': n_good, 'total': len(res),
                               'tasks': dict(sorted(res.items()))}, indent=1))
    log('%d/%d good (gold passes with score 1, NoAct fails with score 0); %.0f s wall -> %s' % (n_good, len(res), time.time() - t0, out))
    return res


def _cross_one(args):
    import contextlib
    import io
    import shutil
    from ..compile.tasks.common import CHEMLAB_ROOT, run_task
    base_id, run_level, what = args
    b = next(x for x in base_tasks() if x['id'] == base_id)
    t = build_task(b, run_level)
    if what == 'l1_gold':
        sol = gold_for(b, 1)
    elif what == 'key_gold':
        sol = gold_for(b, 2)
    else:                                                                    # the first half of the key gold (a half-done procedure)
        lines = keys_script(b)
        sol = '\n'.join(lines[:max(1, len([x for x in lines if ' panel ' in x]) // 2)])
    d = CHEMLAB_ROOT / 'build' / 'labtasks' / 'panel_ladder' / 'cross' / ('%s_L%d_%s' % (base_id, run_level, what))
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            r = run_task(t, d, solution=sol, sandbox=True, timeout=1800)
        out = {'passed': r['passed'], 'score': r.get('score'), 'requests': r['requests'], 'refused': r['refused']}
    except Exception as exc:                                                 # noqa: BLE001
        out = {'passed': None, 'score': None, 'error': '%s: %s' % (type(exc).__name__, exc)}
    shutil.rmtree(d, ignore_errors=True)
    return dict(base=base_id, run_level=run_level, solution=what, ok=out.get('passed') is False and (out.get('score') or 0.0) < 1.0, **out)


def cross(bases, workers=16, out_name=None, log=print):
    """Solutions that must fail: the L1 gold run at level 2 (text commands are blocked there), the key gold run at level 1 (gestures are
    blocked there; tasks with a level-1 route), the first half of the key gold at level 2 (score < 1, a half-done procedure)."""
    import time
    from multiprocessing import Pool
    from ..compile.tasks.common import CHEMLAB_ROOT
    jobs = []
    for b in bases:
        if b.get('l1'):
            jobs += [(b['id'], 2, 'l1_gold'), (b['id'], 1, 'key_gold')]
        if n_gestures(b) >= 2 and not b.get('report'):
            jobs.append((b['id'], 2, 'half_keys'))
    t0 = time.time()
    with Pool(max(1, min(workers, len(jobs) or 1))) as pool:
        res = list(pool.imap_unordered(_cross_one, jobs))
    for r in res:
        if not r['ok']:
            log('BAD %s' % json.dumps(r))
    out = CHEMLAB_ROOT / 'build' / 'labtasks' / (out_name or 'panel_ladder_cross.json')
    out.write_text(json.dumps({'wall_s': round(time.time() - t0, 1), 'ok': sum(r['ok'] for r in res), 'total': len(res),
                               'runs': sorted(res, key=lambda r: (r['base'], r['solution']))}, indent=1))
    from collections import Counter
    log('%d/%d cross / partial runs fail as they must (%s); %.0f s wall -> %s' % (
        sum(r['ok'] for r in res), len(res), dict(Counter(r['solution'] for r in res)), time.time() - t0, out))
    return res


def main(argv=None):
    import argparse
    import time
    from ..compile.tasks.common import CHEMLAB_ROOT, run_task
    ap = argparse.ArgumentParser(prog='python -m chemlab.labtasks.panel_ladder')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list')
    p.add_argument('--level', type=int)
    p.add_argument('--split')
    p.add_argument('--inst')
    p.add_argument('--set', choices=('base', 'hard'))
    p = sub.add_parser('show')
    p.add_argument('task')
    p = sub.add_parser('run')
    p.add_argument('task')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--gold', action='store_true')
    g.add_argument('--noact', action='store_true')
    g.add_argument('--solution')
    p.add_argument('--out')
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--timeout', type=int, default=1800)
    p = sub.add_parser('validate')
    p.add_argument('--only', nargs='*')
    p.add_argument('--inst', nargs='*')
    p.add_argument('--levels', nargs='*', type=int, default=[1, 2, 3])
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--keep', action='store_true')
    p.add_argument('--out-name')
    p.add_argument('--set', choices=('base', 'hard'))
    p = sub.add_parser('cross', help='cross-mode and partial-gold checks: the L1 gold at L2, the key gold at L1, the first half of the key '
                                     'gold at L2 must all fail')
    p.add_argument('--only', nargs='*')
    p.add_argument('--set', choices=('base', 'hard'))
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out-name')
    sub.add_parser('split')
    p = sub.add_parser('stats')
    p.add_argument('--set', choices=('base', 'hard'))
    a = ap.parse_args(argv)
    if a.cmd == 'split':
        from ..labbackend import load_config
        ids = sorted(e['id'] for e in load_config()['instruments'] if e.get('panel'))
        s = make_split(ids)
        SPLIT_FILE.write_text(json.dumps(s, indent=1) + '\n')
        print('split: %d train / %d test instruments over %d classes -> %s' % (len(s['train']), len(s['test']), len(s['classes']), SPLIT_FILE))
        return 0
    if a.cmd == 'stats':
        from collections import Counter
        for st in ((a.set,) if a.set else ('base', 'hard')):
            bs = [b for b in base_tasks() if b.get('set') == st]
            if not bs:
                continue
            per = Counter(b['inst'] for b in bs)
            kinds = Counter(b['kind'] for b in bs)
            sp = Counter(split_of(b['inst']) for b in bs)
            ng = sorted(n_gestures(b) for b in bs)
            print('[%s] %d base tasks (%d task entries; %d without a level-1 route) on %d instruments; tasks per instrument min %d; '
                  'gestures per task min %d / median %d / max %d (>= 10: %d, >= 20: %d); kinds %s; split %s'
                  % (st, len(bs), sum(len(levels_of(b)) for b in bs), sum(1 for b in bs if not b.get('l1')), len(per), min(per.values()),
                     ng[0], ng[len(ng) // 2], ng[-1], sum(1 for n in ng if n >= 10), sum(1 for n in ng if n >= 20), dict(kinds), dict(sp)))
        return 0
    if a.cmd == 'list':
        for t in all_tasks(levels=(a.level,) if a.level else (1, 2, 3), sets=(a.set,) if a.set else None):
            if (a.split and t['split'] != a.split) or (a.inst and t['instruments'][0] != a.inst):
                continue
            print('%-46s L%d %-6s %-5s %-4s %3d gestures %-24s %s' % (t['id'], t['ladder_level'], t['mode'], t['split'], t['set'], t['n_gestures'],
                                                                       t['kind'][17:41], t['instruments'][0]))
        return 0
    if a.cmd == 'validate':
        ids = [t['id'] for t in all_tasks(levels=tuple(a.levels), sets=(a.set,) if a.set else None)
               if (not a.only or t['base'] in a.only or t['id'] in a.only) and (not a.inst or t['instruments'][0] in a.inst)]
        res = validate(ids, sandbox=not a.no_sandbox, workers=a.workers, keep=a.keep, out_name=a.out_name)
        return 0 if all(good(r) for r in res.values()) else 1
    if a.cmd == 'cross':
        bases = [b for b in base_tasks() if (not a.set or b.get('set') == a.set) and (not a.only or b['id'] in a.only)]
        res = cross(bases, workers=a.workers, out_name=a.out_name)
        return 0 if all(r['ok'] for r in res) else 1
    t = find(a.task)
    if a.cmd == 'show':
        print('%s (ladder level %d: %s; task tier %d; split %s)\nevidence: %s\n\n%s\n\ngold:\n%s' % (
            t['id'], t['ladder_level'], t['mode'], t['level'], t['split'], t['evidence'], t['instruction'], t['gold']))
        return 0
    sol = t['gold'] if a.gold else '' if a.noact else Path(a.solution).read_text()
    out = Path(a.out) if a.out else CHEMLAB_ROOT / 'build' / 'labtasks' / 'panel_ladder' / 'runs' / t['id'] / time.strftime('%Y%m%d-%H%M%S')
    res = run_task(t, out, solution=sol, timeout=a.timeout, sandbox=not a.no_sandbox)
    for x in res['checks']:
        print('%s %s  %s' % ('PASS' if x['ok'] else 'FAIL', x['check'], x['detail'][:160]))
    print('score (reward): %s' % res.get('score'))
    print('passed: %s; requests %d (%d refused); %.0f s lab time; %.1f s wall; results in %s' % (
        res['passed'], res['requests'], res['refused'], res['sim_time_s'], res['wall_s'], out))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
