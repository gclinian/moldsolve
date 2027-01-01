// Draws the run of examples/fan: the part filling, cooling and warping, its mould and its channels. WebGL 2, no libraries. Used by render.html to make the films; the page itself does not load it.
// Everything that carries a colour scale is a value of the run, see make_data.py. Lengths in mm, times in s.

import { RAMPS, START } from "./scenes.js";

const TYPES = {u1: Uint8Array, i1: Int8Array, u2: Uint16Array, i2: Int16Array, i4: Int32Array};

async function unpack(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

export async function load() {
  const [meta, raw] = await Promise.all([fetch("data/fan.json").then(r => r.json()), unpack("build/fan.bin.gz")]);
  const a = {};
  let at = 0;
  for (const f of meta.layout) {
    const T = TYPES[f.type], size = T.BYTES_PER_ELEMENT, bytes = new Uint8Array(f.n * size);
    if (size === 1) bytes.set(raw.subarray(at, at + f.n));
    else for (let b = 0; b < size; b++) for (let i = 0, o = at + b * f.n; i < f.n; i++) bytes[i * size + b] = raw[o + i];
    const x = new T(bytes.buffer);
    if (f.delta) for (let i = 1; i < f.n; i++) x[i] += x[i - 1];
    a[f.name] = x;
    a[f.name + "_"] = f;
    at += f.n * size;
  }
  return {meta, a};
}

const PART_V = `#version 300 es
layout(location=0) in vec3 pos; layout(location=1) in vec3 nor; layout(location=2) in float fill; layout(location=3) in vec4 f1; layout(location=4) in vec2 f2; layout(location=5) in vec3 warp;
uniform mat4 VP; uniform float unit, top, cut, amp; uniform vec2 fillR;
out vec3 P, N, O; out float F; out vec4 A; out vec2 B;
void main() {
  vec3 p = pos * unit;
  p.z = mix(p.z, min(p.z, top), cut);
  O = p; p += warp * amp; P = p; N = nor; F = mix(fillR.x, fillR.y, fill); A = f1; B = f2;
  gl_Position = VP * vec4(p, 1.);
}`;

const COMMON = `#version 300 es
precision highp float;
uniform vec3 eye; uniform float clock; uniform vec2 turn; uniform vec3 key;
vec3 lamp(vec3 v) { return vec3(turn.x * v.x + turn.y * v.y, turn.x * v.y - turn.y * v.x, v.z); }
vec3 studio(vec3 r, float lit) {                                     // what a shiny surface mirrors: a dark room with three lamps
  vec3 c = mix(vec3(.018,.024,.036), vec3(.10,.13,.18), smoothstep(-.6, 1., r.z));
  c += vec3(1.,.97,.92) * 1.7 * lit * smoothstep(.80, .97, dot(r, key));
  c += vec3(.35,.55,1.) * .9 * smoothstep(.72, .98, dot(r, normalize(vec3(.9,.25,.25))));
  c += vec3(1.,.55,.3) * .25 * smoothstep(.6, 1., dot(r, normalize(vec3(-.3,.9,-.1))));
  return c;
}
vec3 light(vec3 N, vec3 V, vec3 albedo, float ao, float gloss, float metal, float lit) {
  N = lamp(N); V = lamp(V);
  vec3 L2 = normalize(vec3(.9,.25,.25));
  float d1 = max(dot(N, key) * .8 + .2, 0.) * mix(.16, 1., lit), d2 = max(dot(N, L2), 0.);
  vec3 sky = mix(vec3(.05,.055,.07), vec3(.20,.24,.31), N.z * .5 + .5);
  float fr = pow(1. - max(dot(N, V), 0.), 5.);
  vec3 f0 = mix(vec3(.04), albedo, metal), spec = studio(reflect(-V, N), lit) * (f0 + (1. - f0) * fr) * gloss;
  return albedo * (1. - metal) * (sky * ao + vec3(1.,.96,.9) * 1.05 * d1 * mix(1., ao, .5) + vec3(.4,.6,1.) * .35 * d2 * ao) + spec * mix(ao, 1., .3);
}
`;

const PART_F = COMMON + `
in vec3 P, N, O; in float F; in vec4 A; in vec2 B;
layout(location=0) out vec4 colour;
uniform float t, span, tc, hotness, pick, mixField, clipY, ghost, ghostFull, alpha; uniform vec2 range, solidR; uniform vec3 plastic, ghostCol; uniform sampler2D ramps; uniform highp sampler2DShadow shade; uniform mat4 LP;
float lit(vec3 p, vec3 n) { vec4 q = LP * vec4(p + n * .35, 1.); return texture(shade, q.xyz * .5 + .5 - vec3(0., 0., .0012)); }
vec3 ember(float h) { return h < .5 ? mix(vec3(.22,.020,.004), vec3(.92,.155,.014), h * 2.) : mix(vec3(.92,.155,.014), vec3(2.1,1.2,.45), h * 2. - 1.); }
void main() {
  if (O.y < clipY) discard;
  vec3 V = normalize(eye - P), n = normalize(N);
  bool filled = F <= t;
  if (ghost > .5) {                                       // the cavity that is still empty, like glass
    if (filled && ghostFull < .5) discard;
    float e = 1. - abs(dot(n, V));
    colour = vec4(ghostCol * (.035 + .55 * e * e * e), 0.) * alpha; return;
  }
  if (!filled) discard;
  float age = max(t - F, 0.), solidAt = mix(solidR.x, solidR.y, A.x), ao = B.y;
  float melt = hotness * (1. - smoothstep(-.16 * solidAt, .05 * solidAt, tc - solidAt));
  float front = exp(-age / (.035 * span)), h = .34 + .22 * exp(-age / (.28 * span)) + .44 * front;
  h = mix(h, .5 - .42 * clamp(tc / max(solidAt, .01), 0., 1.), smoothstep(0., .15 * solidR.y, tc));
  if (!gl_FrontFacing) {                                  // one looks into the melt behind the front, or into a cut
    vec3 inner = mix(plastic * .25, ember(min(h + .2, 1.)) * .9, melt);
    colour = vec4(inner, 1.); return;
  }
  vec3 base = plastic, glow = vec3(0.);
  if (mixField > 0.) {
    float v = pick < 1.5 ? A.y : pick < 2.5 ? A.z : pick < 3.5 ? A.w : pick < 4.5 ? B.x : F / span;
    float x = clamp((v - range.x) / (range.y - range.x), 0., 1.);
    vec3 c = pow(texture(ramps, vec2(x * .996 + .002, pick > 2.5 && pick < 3.5 ? .833 : .5)).rgb, vec3(2.2));
    base = mix(base, c, mixField);
    if (pick > 2.5 && pick < 3.5) glow = ember(.62) * smoothstep(.2, .8, x) * mixField * .3;
  }
  float sun = lit(P, n);
  vec3 cold = light(n, V, base, ao, 1., 0., sun) + glow, hot = ember(h);
  float face = max(dot(n, V), 0.);
  hot = hot * (.62 + .38 * face) * mix(.75, 1., ao) + light(n, V, vec3(.25,.05,.01), ao, .55, 0., sun);
  colour = vec4(mix(cold, hot, melt), 1.);
}`;

// what the main lamp sees: the plastic that is there, for its shadows
const SHADE_F = `#version 300 es
precision highp float; in vec3 O; in float F; uniform float t, clipY;
void main() { if (O.y < clipY || F > t) discard; }`;

const PLAIN_V = `#version 300 es
layout(location=0) in vec3 pos; layout(location=1) in vec3 nor; layout(location=2) in float along;
uniform mat4 VP; uniform vec3 moved; out vec3 P, N; out float S;
void main() { P = pos + moved; N = nor; S = along; gl_Position = VP * vec4(P, 1.); }`;

const METAL_F = COMMON + `
in vec3 P, N; in float S; uniform float clipY, alpha; out vec4 colour;
void main() { if (P.y < clipY) discard; vec3 n = normalize(N) * (gl_FrontFacing ? 1. : -1.); colour = vec4(light(n, normalize(eye - P), vec3(.86,.60,.24), .9, 1.25, 1., 1.) + vec3(.10,.065,.02), 1.); }`;

const PIPE_F = COMMON + `
in vec3 P, N; in float S; uniform float alpha; out vec4 colour;
void main() {
  float e = 1. - abs(dot(normalize(N), normalize(eye - P)));
  float s = fract(S / 46. - clock * .55), pulse = smoothstep(0., .5, s) * (1. - smoothstep(.5, .62, s));
  vec3 c = vec3(.06,.30,.85) * (.07 + .60 * e * e) + vec3(.25,.62,1.) * pulse * (.10 + .22 * e);
  colour = vec4(c, 0.) * alpha;
}`;

const SLICE_V = `#version 300 es
uniform mat4 VP; uniform vec4 box; out vec2 U; out vec3 P;
void main() { vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1); U = c; P = vec3(mix(box.x, box.y, c.x), 0., mix(box.z, box.w, c.y)); gl_Position = VP * vec4(P, 1.); }`;
const SLICE_F = COMMON + `
in vec2 U; in vec3 P; uniform float alpha; uniform vec2 degrees; uniform sampler2D mould, kind, ramps; out vec4 colour;
void main() {
  float k = texture(kind, U).r * 255.;
  if (k > .5 && k < 1.5) discard;                         // the cavity: there the part itself is drawn
  float x = texture(mould, U).r;
  vec3 c = pow(texture(ramps, vec2(x * .996 + .002, .167)).rgb, vec3(2.2)) * .85;
  float T = mix(degrees.x, degrees.y, x) / 2., w = fwidth(T), l = abs(fract(T - .5) - .5) / max(w, 1e-4);
  c = mix(c, c * 1.9 + .03, (1. - smoothstep(.4, 1.5, l)) * .55);
  if (k > 1.5) c = vec3(.10,.38,.95);
  vec2 b = min(U, 1. - U); float edge = smoothstep(0., .05, min(b.x, b.y));
  colour = vec4(c, 1.) * alpha * (.25 + .75 * edge);
}`;

const FULL_V = `#version 300 es
out vec2 U; void main() { U = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(U * 2. - 1., 0., 1.); }`;
const BACK_F = `#version 300 es
precision highp float; in vec2 U; uniform vec2 spot; uniform float wide, soft; out vec4 colour;
void main() { float r = length((U - spot) * (soft > .5 ? vec2(2.) : vec2(wide, 1.) / .95)); vec3 c = mix(vec3(.0150,.0200,.0325), vec3(.00078,.00154,.0036), smoothstep(0., 1., r)); colour = vec4(c, 1.); }`;   // at the edge the colour of the page
const COPY_F = `#version 300 es
precision highp float; in vec2 U; uniform sampler2D from; out vec4 colour; void main() { colour = vec4(texture(from, U).rgb, 1.); }`;
const BLUR_F = `#version 300 es
precision highp float; in vec2 U; uniform sampler2D from; uniform vec2 step_; uniform float bright; out vec4 colour;
vec3 get(vec2 u) { vec3 c = min(texture(from, u).rgb, vec3(4.)); if (bright > .5) { float l = max(c.r, max(c.g, c.b)); c *= smoothstep(.85, 1.7, l); } return c; }
void main() { vec3 c = get(U) * .227027; float w[4] = float[](.1945946, .1216216, .054054, .016216); for (int i = 0; i < 4; i++) c += (get(U + step_ * float(i + 1)) + get(U - step_ * float(i + 1))) * w[i]; colour = vec4(c, 1.); }`;
const SHOW_F = `#version 300 es
precision highp float; in vec2 U; uniform sampler2D scene, glow1, glow2; uniform float seed; out vec4 colour;
float grain(vec2 p) { return fract(sin(dot(p, vec2(12.9898,78.233)) + seed) * 43758.5453); }
void main() {
  vec3 c = texture(scene, U).rgb + texture(glow1, U).rgb * .38 + texture(glow2, U).rgb * .42;
  c = (c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14);          // film curve, Narkowicz 2015
  c = pow(clamp(c, 0., 1.), vec3(1. / 2.2)) + (grain(gl_FragCoord.xy) - .5) / 200.;
  colour = vec4(c, 1.);
}`;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function camera(s, wide) {                                 // view and projection in one matrix, and the eye
  const c = Math.cos(s.pitch), e = [Math.cos(s.yaw) * c, Math.sin(s.yaw) * c, Math.sin(s.pitch)], mid = s.target;
  const tan = Math.tan(s.fov * Math.PI / 360), far = s.size / tan / Math.min(1, wide * (s.room ?? 1)), eye = e.map((x, i) => mid[i] + far * x);
  const z = unit(e), x = unit(cross([0, 0, 1], z)), y = cross(z, x), n = far * .2, f = far * 3, t = [-dot(x, eye), -dot(y, eye), -dot(z, eye)];
  const px = 1 / (tan * wide), py = 1 / tan, a = (f + n) / (n - f), b = 2 * f * n / (n - f), m = new Float32Array(16);
  for (let i = 0; i < 4; i++) {
    const X = i < 3 ? x[i] : t[0], Y = i < 3 ? y[i] : t[1], Z = i < 3 ? z[i] : t[2], W = i < 3 ? 0 : 1;
    m[4 * i] = px * X - s.shift[0] * Z; m[4 * i + 1] = py * Y - s.shift[1] * Z; m[4 * i + 2] = a * Z + b * W; m[4 * i + 3] = -Z;
  }
  return {m, eye};
}

function pipe(path, r, n = 14) {                           // a tube along points, with round corners
  const p = [];
  for (let i = 0; i < path.length; i++) {
    if (!i || i === path.length - 1) { p.push(path[i]); continue; }
    const a = sub(path[i - 1], path[i]), b = sub(path[i + 1], path[i]), la = Math.hypot(...a), lb = Math.hypot(...b), c = Math.min(r * 1.6, la * .48, lb * .48), A = path[i].map((x, k) => x + a[k] / la * c), B = path[i].map((x, k) => x + b[k] / lb * c);
    for (let k = 0; k <= 6; k++) { const u = k / 6; p.push(path[i].map((x, j) => (1 - u) ** 2 * A[j] + 2 * u * (1 - u) * x + u * u * B[j])); }
  }
  const v = [], ix = []; let side = null, s = 0;
  p.forEach((q, i) => {
    const d = unit(sub(p[Math.min(i + 1, p.length - 1)], p[Math.max(i - 1, 0)]));
    side = unit(side ? sub(side, d.map(x => x * dot(side, d))) : cross(d, Math.abs(d[2]) < .9 ? [0, 0, 1] : [1, 0, 0]));
    const up = cross(d, side); if (i) s += Math.hypot(...sub(q, p[i - 1]));
    for (let k = 0; k <= n; k++) { const a = 2 * Math.PI * k / n, m = [0, 1, 2].map(j => Math.cos(a) * side[j] + Math.sin(a) * up[j]); v.push(...q.map((x, j) => x + r * m[j]), ...m, s); }
    if (i) for (let k = 0; k < n; k++) { const a = (i - 1) * (n + 1) + k, b = a + n + 1; ix.push(a, b, a + 1, a + 1, b, b + 1); }
  });
  return {v, ix};
}

function bush(b, n = 72) {
  const v = [], ix = [], ring = (r1, z1, r2, z2, nr, nz) => { const o = v.length / 7; for (let k = 0; k <= n; k++) { const a = 2 * Math.PI * k / n, c = Math.cos(a), s = Math.sin(a); v.push(r1 * c, r1 * s, z1, nr * c, nr * s, nz, 0, r2 * c, r2 * s, z2, nr * c, nr * s, nz, 0); } for (let k = 0; k < n; k++) { const a = o + 2 * k; ix.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); } };
  const [lo, hi] = b.z, top = hi + .05;
  ring(b.radius, lo, b.radius, top, 1, 0); ring(b.hole, top, b.hole, lo, -1, 0); ring(b.radius, top, b.hole, top, 0, 1); ring(b.hole, lo, b.radius, lo, 0, -1);
  return {v, ix};
}

const mixColour = (stops, x) => { const i = Math.min(stops.length - 2, Math.floor(x * (stops.length - 1))), u = x * (stops.length - 1) - i; return [0, 1, 2].map(k => Math.round(stops[i][k] + u * (stops[i + 1][k] - stops[i][k]))); };
const SHADE = 2048, KEY = unit([-.45, -.35, .82]), halton = (i, b) => { let f = 1, r = 0; for (i++; i > 0; i = Math.floor(i / b)) { f /= b; r += f * (i % b); } return r; };

function seen(d, mid, r) {                                 // the view of a lamp far away in the direction d, r mm to each side
  const x = unit(cross([0, 0, 1], d)), y = cross(d, x), m = new Float32Array(16);
  for (let i = 0; i < 3; i++) { m[4 * i] = x[i] / r; m[4 * i + 1] = y[i] / r; m[4 * i + 2] = -d[i] / r; }
  m[12] = -dot(x, mid) / r; m[13] = -dot(y, mid) / r; m[14] = dot(d, mid) / r; m[15] = 1;
  return m;
}

export class Viewer {
  constructor(canvas, {meta, a}, keep = false) {
    const gl = this.gl = canvas.getContext("webgl2", {antialias: false, alpha: false, powerPreference: "high-performance", preserveDrawingBuffer: keep});
    if (!gl) throw new Error("WebGL 2 is not available");
    this.canvas = canvas; this.meta = meta;
    this.half = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
    gl.getExtension("OES_texture_float_linear");
    this.fillR = [a.fill_.lo, a.fill_.hi]; this.solidR = [a.solid_.lo, a.solid_.hi];
    this.ranges = {sink: [a.sink_.lo, a.sink_.hi], stress: [a.stress_.lo, a.stress_.hi], weld: [0, 1]};
    const n = meta.points, pick = (names, T) => { const out = new T(n * 4); names.forEach((k, j) => { const x = a[k]; if (x) for (let i = 0; i < n; i++) out[4 * i + j] = x[i]; }); return out; };
    const size = new Uint8Array(n); let most = 0; const w = new Float32Array(n);
    for (let i = 0; i < n; i++) { w[i] = Math.hypot(a.wx[i], a.wy[i], a.wz[i]); most = Math.max(most, w[i]); }
    for (let i = 0; i < n; i++) size[i] = Math.round(255 * w[i] / most);
    this.ranges.warp = [0, most / 32767 * a.wx_.scale]; a.warp = size;
    this.hub = [0, 0, 0]; let near = 0;                    // the bush goes with the plastic around it
    for (let i = 0; i < n; i++) if (Math.hypot(a.x[i], a.y[i]) < 6.5 / meta.unit_mm * 32767) { near++; this.hub[0] += a.wx[i]; this.hub[1] += a.wy[i]; this.hub[2] += a.wz[i]; }
    this.hub = this.hub.map(x => x / near / 32767);
    const index = new Uint32Array(3 * meta.triangles); for (let i = 0; i < meta.triangles; i++) { index[3 * i] = a.i0[i]; index[3 * i + 1] = a.i0[i] + a.i1[i]; index[3 * i + 2] = a.i0[i] + a.i2[i]; }
    this.warpScale = a.wx_.scale / 1000;                  // mm for a full integer
    this.part = this.mesh(index, [[0, 3, gl.SHORT, true, pick(["x", "y", "z"], Int16Array)], [1, 3, gl.SHORT, true, pick(["nx", "ny", "nz"], Int16Array)], [2, 1, gl.UNSIGNED_SHORT, true, a.fill],
      [3, 4, gl.UNSIGNED_BYTE, true, pick(["solid", "sink", "stress", "weld"], Uint8Array)], [4, 2, gl.UNSIGNED_BYTE, true, pick(["warp", "ao"], Uint8Array)], [5, 3, gl.SHORT, true, pick(["wx", "wy", "wz"], Int16Array)]]);
    const plain = ({v, ix}) => this.mesh(new Uint32Array(ix), null, new Float32Array(v));
    this.pipes = meta.channels.map(c => plain(pipe(c.path, c.diameter / 2)));
    this.bush = plain(bush(meta.bush));
    this.empty = gl.createVertexArray();
    this.P = {shade: this.program(PART_V, SHADE_F), part: this.program(PART_V, PART_F), metal: this.program(PLAIN_V, METAL_F), pipe: this.program(PLAIN_V, PIPE_F), slice: this.program(SLICE_V, SLICE_F), back: this.program(FULL_V, BACK_F), copy: this.program(FULL_V, COPY_F), blur: this.program(FULL_V, BLUR_F), show: this.program(FULL_V, SHOW_F)};
    const hex = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16)), row = name => Array.from({length: 256}, (_, i) => [...mixColour(RAMPS[name].map(hex), i / 255), 255]).flat();
    this.ramps = this.texture(256, 3, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([...row("heat"), ...row("blue"), ...row("weld")]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    this.shade = this.texture(SHADE, SHADE, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    this.dark = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.dark); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shade, 0);
    if (meta.mould) { gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); this.mould = this.texture(...meta.mould.n, gl.R8, gl.RED, gl.UNSIGNED_BYTE, a.mould); this.kind = this.texture(...meta.mould.n, gl.R8, gl.RED, gl.UNSIGNED_BYTE, a.kind, gl.NEAREST); }
  }

  program(v, f) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const a = gl.getActiveUniform(p, i); u[a.name] = [gl.getUniformLocation(p, a.name), a.type]; }
    return {p, u};
  }

  set(prog, values) {
    const gl = this.gl; gl.useProgram(prog.p); let slot = 0;
    for (const [k, [at, type]] of Object.entries(prog.u)) {
      const v = values[k]; if (v === undefined) throw new Error(`uniform ${k} has no value`);
      if (type === gl.FLOAT_MAT4) gl.uniformMatrix4fv(at, false, v); else if (type === gl.SAMPLER_2D || type === gl.SAMPLER_2D_SHADOW) { gl.activeTexture(gl.TEXTURE0 + slot); gl.bindTexture(gl.TEXTURE_2D, v); gl.uniform1i(at, slot++); }
      else if (type === gl.FLOAT) gl.uniform1f(at, v); else gl[`uniform${v.length}fv`](at, v);
    }
  }

  mesh(index, parts, all) {
    const gl = this.gl, vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const buffer = x => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, x, gl.STATIC_DRAW); };
    if (parts) for (const [loc, n, type, norm, x] of parts) { buffer(x); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, type, norm, loc === 2 ? 0 : 4 * x.BYTES_PER_ELEMENT, 0); }
    else { buffer(all); [[0, 3, 0], [1, 3, 12], [2, 1, 24]].forEach(([loc, n, o]) => { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 28, o); }); }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW); gl.bindVertexArray(null);
    return {vao, n: index.length};
  }

  texture(w, h, inner, format, type, data, filter = this.gl.LINEAR) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, format, type, data);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }

  targets(w, h) {
    if (this.w === w && this.h === h) return;
    const gl = this.gl, [inner, type] = this.half ? [gl.RGBA16F, gl.HALF_FLOAT] : [gl.RGBA8, gl.UNSIGNED_BYTE]; this.w = w; this.h = h;
    for (const o of this.old ?? []) o();
    this.old = [];
    const make = (tw, th) => { const tex = this.texture(tw, th, inner, gl.RGBA, type, null), fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0); this.old.push(() => { gl.deleteTexture(tex); gl.deleteFramebuffer(fb); }); return {tex, fb, w: tw, h: th}; };
    this.flat = make(w, h); this.sum = make(w, h); const q = [Math.ceil(w / 4), Math.ceil(h / 4)], r = [Math.ceil(w / 12), Math.ceil(h / 12)]; this.g = [make(...q), make(...q), make(...r), make(...r)];
    const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); const samples = Math.min(4, gl.getInternalformatParameter(gl.RENDERBUFFER, inner, gl.SAMPLES)?.[0] ?? 0);
    for (const [f, at] of [[inner, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]]) { const b = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, b); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, f, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, b); this.old.push(() => gl.deleteRenderbuffer(b)); }
    this.old.push(() => gl.deleteFramebuffer(fb)); this.many = fb;
  }

  // states: what to draw, see START in scenes.js. Several are laid over each other: moments while the shutter is open, each a little aside and with the lamp at another place, for even edges and soft shadows.
  draw(states, ratio = 1, soft = false) {
    const gl = this.gl, cw = this.canvas.clientWidth || this.canvas.width, ch = this.canvas.clientHeight || this.canvas.height, w = Math.max(2, Math.round(cw * ratio)), h = Math.max(2, Math.round(ch * ratio));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.targets(w, h); states = [states].flat();
    const full = () => { gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLES, 0, 3); };
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sum.fb); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    states.forEach((s, i) => {
      this.scene(s, w, h, states.length > 1 ? i : -1, soft, full);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.sum.fb); gl.viewport(0, 0, w, h); gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, 1 / states.length); gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE);
      this.set(this.P.copy, {from: this.flat.tex}); full(); gl.disable(gl.BLEND);
    });
    const blur = (from, to, dx, dy, bright) => { gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, to.w, to.h); this.set(this.P.blur, {from: from.tex, step_: [dx / to.w, dy / to.h], bright}); full(); }, [a, b, c, d] = this.g;
    blur(this.sum, a, 1, 0, 1); blur(a, b, 0, 1, 0); blur(b, c, 1, 0, 0); blur(c, d, 0, 1, 0); blur(d, c, 1.6, 0, 0); blur(c, d, 0, 1.6, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h); this.set(this.P.show, {scene: this.sum.tex, glow1: b.tex, glow2: d.tex, seed: 1}); full();
  }

  scene(s, w, h, i, soft, full) {
    const gl = this.gl, mesh = x => { gl.bindVertexArray(x.vao); gl.drawElements(gl.TRIANGLES, x.n, gl.UNSIGNED_INT, 0); }, u = i < 0 ? [.5, .5, .5, .5] : [2, 3, 5, 7].map(b => halton(i, b));
    const {m: VP, eye} = camera({...s, shift: [s.shift[0] + (2 * u[0] - 1) * 1.2 / w, s.shift[1] + (2 * u[1] - 1) * 1.2 / h]}, w / h);
    const a = s.yaw - START.yaw, turn = [Math.cos(a), Math.sin(a)], r = .13 * Math.sqrt(u[2]) * (i < 0 ? 0 : 1), f = 2 * Math.PI * u[3], side = unit(cross([0, 0, 1], KEY)), up = cross(KEY, side);
    const key = unit(KEY.map((x, k) => x + r * (Math.cos(f) * side[k] + Math.sin(f) * up[k]))), LP = seen([turn[0] * key[0] - turn[1] * key[1], turn[1] * key[0] + turn[0] * key[1], key[2]], [0, 0, 12], 72);
    const pick = {sink: 1, stress: 2, weld: 3, warp: 4, fill: 5}[s.field] ?? 1, code = this.ranges[s.field], range = s.field === "fill" ? [0, 1] : s.range && code ? s.range.map(x => (x - code[0]) / (code[1] - code[0])) : [0, 1];
    const part = {VP, eye, clock: s.clock, turn, key, LP, shade: this.shade, unit: this.meta.unit_mm, top: this.meta.top, cut: s.cut, amp: s.amp * this.warpScale, fillR: this.fillR, t: s.t, span: this.fillR[1], tc: s.tc, hotness: s.hot, pick, mixField: s.fieldMix, clipY: s.clipY, range, solidR: this.solidR, plastic: s.plastic, ramps: this.ramps, ghostCol: [.34, .56, 1.], ghost: 0, ghostFull: 0, alpha: 1};
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.dark); gl.viewport(0, 0, SHADE, SHADE); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT);
    this.set(this.P.shade, {...part, VP: LP}); mesh(this.part);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.many); gl.viewport(0, 0, w, h); gl.disable(gl.DEPTH_TEST);
    this.set(this.P.back, {spot: soft ? [.5, .5] : [.5 + s.shift[0] / 2, .52 + s.shift[1] / 2], wide: w / h, soft: +soft}); full();
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT);
    this.set(this.P.part, part); mesh(this.part);
    if (s.bush > 0) { this.set(this.P.metal, {VP, eye, clock: s.clock, turn, key, clipY: s.clipY, alpha: 1, moved: this.hub.map(x => x * part.amp)}); mesh(this.bush); }
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (s.slice > .003 && this.mould) { const b = this.meta.mould; this.set(this.P.slice, {VP, eye, clock: s.clock, turn, key, box: [...b.x, ...b.z], alpha: s.slice, degrees: [b.lo, b.hi], mould: this.mould, kind: this.kind, ramps: this.ramps}); gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
    gl.depthMask(false);
    if (s.pipes > .003) { this.set(this.P.pipe, {VP, eye, clock: s.clock, turn, key, alpha: s.pipes, moved: [0, 0, 0]}); this.pipes.forEach(mesh); }
    if (s.ghost > .003) { this.set(this.P.part, {...part, ghost: 1, alpha: s.ghost}); mesh(this.part); }
    if (s.before > .003) { this.set(this.P.part, {...part, ghost: 1, ghostFull: 1, amp: 0, clipY: -999, cut: 0, alpha: s.before}); mesh(this.part); }      // where it was before it warped
    gl.depthMask(true); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.many); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.flat.fb); gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  }
}
