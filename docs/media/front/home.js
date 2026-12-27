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

// ---- the mountain
const hero = $('.hero'), cv = $('canvas', hero), ring = $('.ring'), found = $('.found'), no = $('#no'), T = hero.dataset;
const put = (e, x, y) => e.style.transform = `translate(${x}px,${y}px)`;
mountain(cv, { marks: T.marks, still: hero.hasAttribute('data-still'),
  place: (w, h) => w > 820 ? { x: w > 1100 ? .735 : .76, y: .36, dist: 37, el: .33, az: -.25, lens: 2.15 } : { x: .60, y: w > 600 ? .62 : .755, dist: 44, el: .33, az: -.25, lens: 1.55 },
  summit: (x, y) => { const s = hero.clientWidth > 820 ? 1 : .72; ring.style.transform = `translate(${x-56*s}px,${y-34*s}px) scale(${s})`; ring.style.transformOrigin = '0 0'; hero.clientWidth > 820 ? put(found, Math.min(x+78, hero.clientWidth-found.offsetWidth-12), y-92) : put(found, Math.max(16, x-54-found.offsetWidth), y-60); },
  found: () => hero.classList.add('on') }).then(m => {
  if (!m) throw 0; $('.still', hero)?.remove(); if (!matchMedia('(hover:hover)').matches) return; let f = 0;
  hero.addEventListener('pointermove', e => { m.sway((e.clientX/innerWidth-.5)*2); if (f) return; f = setTimeout(() => { f = 0; const r = hero.getBoundingClientRect(), c = e.target === cv && m.at(e.clientX-r.left, e.clientY-r.top); no.hidden = !c; if (c) { no.lastChild.textContent = T.no.replace('#', (c.i+1).toLocaleString('en')) + ' ' + (c.near < 5 ? T.almost : T.not); put(no, Math.min(c.x+12, r.width-250), c.y-34); } }, 45); });
  hero.addEventListener('pointerleave', () => no.hidden = true);
}).catch(() => { cv.remove(); hero.classList.add('plain'); });

// ---- the film
const film = $('.film video'); $$('.pick button').forEach(b => b.addEventListener('click', () => { $$('.pick button').forEach(x => x.setAttribute('aria-pressed', x === b)); film.src = b.dataset.f; film.poster = b.dataset.p; film.play().catch(() => {}); }));
// ---- the labs
const view = $('.view'), ink = $('.ink', view), photo = $('.photo', view), flip = $('.flip'); let warm = false;
const show = b => { $$('.rows button').forEach(x => x.setAttribute('aria-selected', x === b)); ink.src = b.dataset.ink; ink.alt = b.dataset.alt; if (warm) photo.src = b.dataset.photo; photo.alt = b.dataset.alt; };
$$('.rows button').forEach((b, i, all) => { b.addEventListener('click', () => show(b)); b.addEventListener('keydown', e => { const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (d) { e.preventDefault(); const n = all[(i+d+all.length)%all.length]; n.focus(); show(n); } }); });
flip.addEventListener('click', () => { warm = true; const r = view.dataset.real === '1'; view.dataset.real = r ? 0 : 1; flip.textContent = r ? flip.dataset.a : flip.dataset.b; show($('.rows [aria-selected=true]')); });
// ---- the instruments: all fetched before the row comes into view, so that none is missing when it passes
const belt = $('.belt'); new IntersectionObserver((es, o) => { if (es.some(e => e.isIntersecting)) { $$('img', belt).forEach(i => i.loading = 'eager'); o.disconnect(); } }, { rootMargin: '1200px' }).observe(belt);
// ---- clips play only while they are seen
const eye = new IntersectionObserver(es => es.forEach(e => { const v = e.target; if (e.isIntersecting) { if (!v.src) v.src = v.dataset.src; if (!still) v.play().catch(() => {}); } else v.pause(); }), { rootMargin: '120px' }); $$('video[data-src]').forEach(v => eye.observe(v));
}
