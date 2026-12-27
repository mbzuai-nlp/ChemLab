// The mountain of the film "A Lifetime", drawn live: 61,407 crosses, contour lines and a wash of ink. Plain WebGL2, no library.
// mountain(canvas, {marks, place(w,h) -> {x,y,dist,el,az}, summit(x,y), found()}): place says where on the canvas the summit stands
async function mountain(cv, o) {
  const HILL = [17,14,10.5,3.9, 15,15,2.2,9, 6,21,4.6,5.5, -20,9,6.6,5, -30,17,3.2,7, -13,29,3.6,6, -7,-9,2.6,7, 31,-13,5.2,5, 37,30,4.2,7, -35,-20,4.2,6, 12,-28,2.6,7, -14,-32,3.2,7, 25,3,2.4,6, 41,5,2.4,6, -42,34,4,8, 26,42,3.6,7, -2,44,4,7, -24,-6,2.2,5];
  const h = (x, y) => {
    let z = 0;
    for (let i = 0; i < HILL.length; i += 4) { const c = HILL[i+2], s = HILL[i+3], r = (x-HILL[i])**2 + (y-HILL[i+1])**2; z += s <= 5 ? c*(.55*Math.exp(-r/(2*s*s)) + .45/(1+r/(s*s*1.2))**1.5) : c*Math.exp(-r/(2*s*s)); }
    z += .55*Math.sin(x*.21+1.3)*Math.cos(y*.17) + .30*Math.sin(x*.43-y*.31) + .14*Math.sin(x*.9+y*.7)*Math.cos(y*1.1-x*.3);
    const e = Math.min(1, Math.max(0, (Math.max(Math.abs(x), Math.abs(y))-36)/14)); return z*(1-e*e*(3-2*e));
  };
  const gl = cv.getContext('webgl2', { antialias: true, alpha: false }); if (!gl) return null;
  const raw = new Int16Array(await (await fetch(o.marks)).arrayBuffer()), n = raw.length/2, TOP = [17, 14, h(17, 14)];
  const HEAD = `#version 300 es
precision highp float; precision highp int; uniform mat4 V; uniform vec2 F, D; uniform vec3 C; uniform float K, N, PX, H;
vec4 cam(vec3 p){ vec4 q = V*vec4(p,1.); float w = -q.z; return vec4(q.xy*F + D*w, w-1., w); }
const vec3 PAPER = vec3(.961,.949,.925), INK = vec3(.085,.115,.30);
`;
  const prog = (v, f) => {
    const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const x = gl.createShader(t); gl.shaderSource(x, HEAD + s); gl.compileShader(x); gl.attachShader(p, x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(x)); }
    gl.linkProgram(p); const u = {}; for (const k of ['V','F','D','C','K','N','PX','H']) u[k] = gl.getUniformLocation(p, k); return { p, u };
  };
  const land = prog(`layout(location=0) in vec3 a; layout(location=1) in vec2 g; out vec3 w; out vec3 m;
void main(){ w = vec3(a.xy, a.z*K); m = vec3(-g*K, 1.); gl_Position = cam(w); }`,
`in vec3 w; in vec3 m; out vec4 o;
float iso(float a, float wd){ float g = fwidth(a); return clamp(wd*PX - abs(fract(a+.5)-.5)/max(g,1e-5) + .5, 0., 1.)*clamp(1.3-g*3.2, 0., 1.); }
void main(){
  vec3 n = normalize(m), v = normalize(C-w); float d = length(C-w), nv = max(dot(n,v), 0.);
  float edge = clamp((1.25-max(abs(w.x),abs(w.y))/40.)*2., 0., 1.), fade = exp(-max(d-30.,0.)/60.)*edge;
  float s = clamp((.80-dot(n, normalize(vec3(-.62,-.30,.72))))*1.15, 0., 1.)*clamp(w.z/2.2, 0., 1.), rim = pow(1.-nv, 3.)*clamp(w.z/1.2, 0., 1.);
  vec3 c = PAPER*exp(-(s*.66 + rim*.8)*fade*vec3(1.15,.80,.42));
  c *= exp(-(max(iso(w.x/2.,.55), iso(w.y/2.,.55))*.20 + max(iso(w.x/10.,.7), iso(w.y/10.,.7))*.34)*fade*vec3(1.5,.62,.40));
  float a = w.z + .05*sin(w.x*.9+w.y*1.7) + .04*sin(w.x*2.3-w.y*1.1), l = max(iso(a,.85)*.78, iso(a/5.,1.6)*1.)*smoothstep(.55,.8,w.z);
  l = max(l, smoothstep(.20,.05,nv)*smoothstep(.5,1.6,w.z)*.9);
  o = vec4(mix(c, INK, l*fade*.88), 1.);
}`);
  const mark = prog(`layout(location=0) in vec2 q; layout(location=1) in vec3 a; layout(location=2) in vec3 g; out vec2 uv; out float al; out float wd;
void main(){
  float id = float(gl_InstanceID); vec3 p = vec3(a.xy, a.z*K), n = normalize(vec3(-g.xy*K,1.)); float d = length(C-p);
  vec3 t1 = normalize(vec3(1.,0.,g.x*K)), t2 = cross(n,t1); float c = cos(g.z), s = sin(g.z), px = .15*F.y*H/d, grow = max(1., 2.2*PX/px);
  float pop = 1.+1.6*clamp(1.-(N-id)/900.,0.,1.); vec2 r = mat2(c,-s,s,c)*q; uv = q*1.05; wd = clamp(.62*PX/(px*grow), .09, .30);
  p += (t1*r.x+t2*r.y)*.15*grow*pop + n*.04;
  al = step(id,N)*exp(-max(d-30.,0.)/52.)*clamp((1.25-max(abs(a.x),abs(a.y))/40.)*1.6,0.,1.)*mix(.95,.45,clamp((grow-1.)/1.6,0.,1.));
  gl_Position = al < .02 ? vec4(2.,2.,2.,1.) : cam(p);
}`, `in vec2 uv; in float al; in float wd; out vec4 o;
void main(){ vec2 e = fwidth(uv)*.8; vec2 b = 1.-smoothstep(vec2(wd)-e, vec2(wd)+e, abs(uv.yx)); float m = max(b.x*step(abs(uv.x),1.), b.y*step(abs(uv.y),1.))*al; if (m < .02) discard; o = vec4(INK, m); }`);
  const buf = (loc, data, size, div, stride = 0, off = 0) => { if (data) { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); } gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off); if (div) gl.vertexAttribDivisor(loc, 1); };
  const E = .06, slope = (x, y, z) => [(h(x+E, y)-z)/E, (h(x, y+E)-z)/E];
  // the sheet
  const G = 260, A = gl.createVertexArray(), P = new Float32Array((G+1)**2*5), I = new Uint32Array(G*G*6); let j = 0;
  for (let y = 0; y <= G; y++) for (let x = 0; x <= G; x++) { const X = x/G*100-50, Y = y/G*100-50, z = h(X, Y); P.set([X, Y, z, ...slope(X, Y, z)], j); j += 5; }
  j = 0; for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) { const i = y*(G+1)+x; I.set([i, i+1, i+G+1, i+1, i+G+2, i+G+1], j); j += 6; }
  gl.bindVertexArray(A); buf(0, P, 3, 0, 20); buf(1, null, 2, 0, 20, 12); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW);
  // the crosses, in the order of their making
  const B = gl.createVertexArray(), Q = new Float32Array(n*6); let seed = 7; const rnd = () => (seed = seed*16807 % 2147483647)/2147483647;
  for (let i = 0; i < n; i++) { const x = raw[2*i]/600, y = raw[2*i+1]/600, z = h(x, y); Q.set([x, y, z, ...slope(x, y, z), rnd()*1.2-.6], i*6); }
  gl.bindVertexArray(B); buf(0, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), 2); buf(1, Q, 3, 1, 24); buf(2, null, 3, 1, 24, 12);

  const still = matchMedia('(prefers-reduced-motion: reduce)').matches || o.still; let t0 = 0, sway = 0, aim = 0, last = null, seen = true, up = 0, raf = 0, told = false;
  const view = () => {
    const w = cv.clientWidth, H = cv.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(w*dpr), Hh = Math.round(H*dpr); if (cv.width !== W || cv.height !== Hh) { cv.width = W; cv.height = Hh; }
    const p = o.place(w, H), az = p.az + sway*.10, el = p.el + up*.35, k = p.k, T = [17, 14, 5.5], c = [T[0]+p.dist*Math.sin(az)*Math.cos(el), T[1]-p.dist*Math.cos(az)*Math.cos(el), T[2]+p.dist*Math.sin(el)];
    const f = [0,1,2].map(i => (T[i]-c[i])/p.dist), r = [Math.cos(az), Math.sin(az), 0], u = [r[1]*f[2]-r[2]*f[1], r[2]*f[0]-r[0]*f[2], r[0]*f[1]-r[1]*f[0]], dot = a => -(a[0]*c[0]+a[1]*c[1]+a[2]*c[2]);
    const V = [r[0],u[0],-f[0],0, r[1],u[1],-f[1],0, r[2],u[2],-f[2],0, dot(r),dot(u),-dot(f),1], fy = p.lens || 2.4, F = [fy*H/w, fy];
    const eye = q => { const x = V[0]*q[0]+V[4]*q[1]+V[8]*q[2]+V[12], y = V[1]*q[0]+V[5]*q[1]+V[9]*q[2]+V[13], z = -(V[2]*q[0]+V[6]*q[1]+V[10]*q[2]+V[14]); return [x*F[0]/z, y*F[1]/z, z]; };
    const s = eye(TOP), D = [p.x*2-1-s[0], 1-p.y*2-s[1]];
    return { w, H, dpr, W, Hh, V, F, D, c, scr: q => { const e = eye(q); return [(e[0]+D[0]+1)/2*w, (1-e[1]-D[1])/2*H, e[2]]; } };
  };
  const draw = (K, N) => {
    const v = last = view(); gl.viewport(0, 0, v.W, v.Hh); gl.clearColor(.961, .949, .925, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    for (const [g, a] of [[land, A], [mark, B]]) {
      gl.useProgram(g.p); gl.uniformMatrix4fv(g.u.V, false, v.V); gl.uniform2fv(g.u.F, v.F); gl.uniform2fv(g.u.D, v.D); gl.uniform3fv(g.u.C, v.c); gl.uniform1f(g.u.K, K); gl.uniform1f(g.u.N, N); gl.uniform1f(g.u.PX, v.dpr); gl.uniform1f(g.u.H, v.Hh/2); gl.bindVertexArray(a);
      if (g === land) { gl.disable(gl.BLEND); gl.drawElements(gl.TRIANGLES, I.length, gl.UNSIGNED_INT, 0); } else { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.min(n-1, Math.ceil(N))); gl.depthMask(true); }
    }
    const s = v.scr([TOP[0], TOP[1], TOP[2]*K]); o.summit && o.summit(s[0], s[1]);
  };
  const frame = t => {
    raf = 0; if (!seen) return; t0 = t0 || t; const s = still ? 9 : (t-t0)/1000, a = Math.min(1, s/3.4), K = still ? 1 : 1-(1-a)**3, N = still ? n+900 : 9000 + (n-8100)*Math.min(1, s/4.2)**1.6;
    sway += (aim-sway)*.05; draw(K, N); if (s >= 4.2 && !told) { told = true; o.found && o.found(); }
    if (s < 4.3 || Math.abs(aim-sway) > .002) go();
  };
  const go = () => { if (!raf) raf = requestAnimationFrame(frame); };
  addEventListener('resize', go); new IntersectionObserver(e => { seen = e[0].isIntersecting; if (seen) go(); }).observe(cv);
  if (!still) addEventListener('scroll', () => { up = Math.min(1, scrollY/innerHeight); if (seen) go(); }, { passive: true });
  go();
  // the cross under the pointer: its number, or -1
  const at = (x, y) => {
    if (!last || !told) return null; let b = null, bd = 15*15;
    for (let i = 0; i < n; i++) { const p = last.scr([Q[6*i], Q[6*i+1], Q[6*i+2]]), d = (p[0]-x)**2+(p[1]-y)**2; if (d < bd && (!b || p[2] < b.z+1.5)) { bd = Math.min(bd, Math.max(d, 16)); b = { i, x: p[0], y: p[1], z: p[2], near: Math.hypot(Q[6*i]-17, Q[6*i+1]-14) }; } }
    if (!b) return null; const c = last.c, q = [Q[6*b.i], Q[6*b.i+1], Q[6*b.i+2]]; for (let s = .04; s < .96; s += .03) { const X = q[0]+(c[0]-q[0])*s, Y = q[1]+(c[1]-q[1])*s; if (h(X, Y) > q[2]+(c[2]-q[2])*s + .05) return null; } return b;
  };
  return { at, sway: v => { if (!still) { aim = v; go(); } }, n };
}
