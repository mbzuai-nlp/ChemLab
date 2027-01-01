// the leaderboard: the pen line of the front page (media/front/home.js, the same lines), the folded rows, the words beside the pointer
{
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)], still = matchMedia('(prefers-reduced-motion: reduce)').matches;
// ---- the one line: through every .k of the page, in their order; three strokes side by side make it a broad nib
const svg = $('#line'), NS = 'http://www.w3.org/2000/svg', strokes = [0, 1, 2].map(i => { const p = svg.appendChild(document.createElementNS(NS, 'path')); p.setAttribute('transform', `translate(${i*.95} ${-i*.7})`); return p; });
let len = 0, reach = [], now = 0, busy = 0;
function lay() {
  const top = document.body.getBoundingClientRect(), pts = [];
  for (const e of $$('.k')) { if (!e.offsetParent) continue; const r = e.getBoundingClientRect(); pts.push({ x: r.left-top.left, y: r.top-top.top, loop: +(e.dataset.loop || 0), flat: !!e.closest('.ground,.under') }); }
  const P = [];
  pts.forEach((p, i) => {
    if (!p.loop) { P.push([p.flat ? p.x : Math.max(5, Math.min(innerWidth-6, p.x)), p.y, p.flat]); return; }
    const a = pts[i-1] || p, b = pts[i+1] || p, l = Math.hypot(b.x-a.x, b.y-a.y) || 1, d = [(b.x-a.x)/l, (b.y-a.y)/l], n = [d[1], -d[0]], r = p.loop*(innerWidth < 821 ? .7 : 1);
    for (let k = 0; k <= 12; k++) { const t = k/12*2*Math.PI, f = r*Math.sin(t) + r*1.1*(k/12-.5), g = r*(1-Math.cos(t)); P.push([p.x+d[0]*f+n[0]*g, p.y+d[1]*f+n[1]*g, true]); }
  });
  // like a hand that goes on: smooth through every knot, straight along the margins
  const n = P.length, W = innerWidth, D = (a, b) => Math.hypot(b[0]-a[0], b[1]-a[1]) || 1, T = P.map((p, i) => { const a = P[i-1] || p, c = P[i+1] || p, l = D(a, c), t = [(c[0]-a[0])/l, (c[1]-a[1])/l]; return !p[2] && (p[0] < W*.035 || p[0] > W*.965) ? [0, Math.sign(t[1]) || 1] : t; });
  let s = `M${P[0][0]} ${P[0][1]}`; for (let i = 1; i < n; i++) { const a = P[i-1], b = P[i], m = D(a, b), k = m*.36, u = T[i-1], v = T[i]; s += `C${a[0]+u[0]*k} ${a[1]+u[1]*k} ${b[0]-v[0]*k} ${b[1]-v[1]*k} ${b[0]} ${b[1]}`; }
  svg.style.height = document.body.offsetHeight+'px'; strokes.forEach(p => p.setAttribute('d', s)); len = strokes[0].getTotalLength(); reach = []; let m = 0; const q = Math.ceil(len/24); for (let i = 0; i <= q; i++) { m = Math.max(m, strokes[0].getPointAtLength(len*i/q).y); reach.push(m); }
  strokes.forEach(p => p.style.strokeDasharray = `${len} ${len}`); now = Math.min(now, len); tick();
}
const goal = () => { if (still) return len; const y = scrollY + innerHeight*.74; if (scrollY + innerHeight > document.body.offsetHeight-60) return len; let a = 0, b = reach.length-1; while (a < b) { const m = (a+b+1) >> 1; reach[m] <= y ? a = m : b = m-1; } return len*a/(reach.length-1); };
function tick() { busy = 0; const g = goal(), d = g-now; now += still ? d : Math.abs(d) < 1 ? d : d*.075; strokes.forEach(p => p.style.strokeDashoffset = len-now); if (Math.abs(g-now) > .5) run(); }
const run = () => { if (!busy) busy = requestAnimationFrame(tick); };
addEventListener('scroll', run, { passive: true }); let w8; new ResizeObserver(() => { clearTimeout(w8); w8 = setTimeout(lay, 120); }).observe(document.body); document.fonts && document.fonts.ready.then(lay); addEventListener('load', lay);
// ---- more about a model
$$('.mo button').forEach(b => { const r = document.getElementById(b.getAttribute('aria-controls')), set = on => { r.hidden = !on; b.setAttribute('aria-expanded', on); }; set(false); b.addEventListener('click', () => set(r.hidden)); });
// ---- what a mark says
const tip = $('#tip'); let on = null;
const put = (x, y) => { const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.transform = `translate(${Math.max(12, Math.min(innerWidth-w-12, x-w/2))}px,${y-h-14 < 8 ? y+22 : y-h-14}px)`; };
const say = (e, x, y) => { on = e; tip.textContent = e.dataset.tip; tip.hidden = false; put(x, y); }, hush = () => { on = null; tip.hidden = true; };
$$('[data-tip]').forEach(e => { e.addEventListener('pointermove', v => say(e, v.clientX, v.clientY)); e.addEventListener('pointerleave', hush); e.addEventListener('focus', () => { const r = e.getBoundingClientRect(); say(e, r.left+r.width/2, r.top); }); e.addEventListener('blur', hush); });
addEventListener('scroll', () => on && hush(), { passive: true }); addEventListener('keydown', e => e.key === 'Escape' && hush());
}
