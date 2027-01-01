// The films of the page: what is seen at each moment, and what stands beside it. render.html draws them with viewer.js, page.js shows the finished videos and the numbers.
// Every film is a loop. The rotor looks the same after a third of a turn, and so does a loop that turns that far.

export const RAMPS = {heat: ["#1d0f0c", "#5c1d0c", "#a8380d", "#e8671c", "#fba35a", "#ffe3bd"], blue: ["#e3eaf3", "#a8ccf4", "#5ca3f2", "#2377d8", "#124c9b", "#0b2f66"], weld: ["#c8d0db", "#dfb596", "#f59152", "#ef6a1f", "#c8430a", "#8f2a04"]};
export const gradient = name => `linear-gradient(90deg, ${RAMPS[name].join(", ")})`;

export const START = {yaw: -1.1, pitch: .62, fov: 24, size: 56, room: 1, target: [0, 0, 5], shift: [0, 0], clock: 0, t: 99, tc: 99, hot: 0, field: "stress", fieldMix: 0, range: null, clipY: -999, cut: 0, amp: 0, plastic: [.40, .45, .53], bush: 1, slice: 0, pipes: 0, ghost: 0, before: 0};
export const FPS = 30, WARP = 40;

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), ease = (x, a = 0, b = 1) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); };
const THIRD = 2 * Math.PI / 3, wave = x => .5 - .5 * Math.cos(2 * Math.PI * x);

// length: s. poster: the moment of the still picture. state(s): what viewer.js draws. hud(s, say): the numbers
export function films(meta) {
  const H = meta.history, R = meta.ranges, T = H.fill.t.at(-1), END = meta.case.eject_s, cool = Math.min(END - T, meta.run.last_to_solidify[0].solid_after_s + 1);
  const at = (x, a, b) => { let i = b.findIndex(v => v >= x); if (i < 0) i = b.length - 1; if (!i) return a[0]; return a[i - 1] + (x - b[i - 1]) / (b[i] - b[i - 1] || 1) * (a[i] - a[i - 1]); };
  const filling = (t, say) => { const f = Math.round(100 * at(t, H.fill.filled, H.fill.t)), p = at(t, H.fill.gate_MPa, H.fill.t).toFixed(0); return {now: `${t.toFixed(2)} s`, what: say(`${f} % filled`, `已充填 ${f} %`), more: say(`${p} MPa at the gates`, `澆口壓力 ${p} MPa`), done: t / T}; };
  const cooling = (t, say) => { const f = Math.round(100 * at(t, H.pack.solid, H.pack.t)), p = at(t, H.pack.gate_MPa, H.pack.t).toFixed(0); return {now: `${(t + T).toFixed(1)} s`, what: say(`${f} % solid`, `已固化 ${f} %`), more: say(`${p} MPa at the gates`, `澆口壓力 ${p} MPa`), done: (t + T) / END}; };
  // the time goes on after the cavity is full, up to twice the filling time: until then the last fronts stop glowing
  const sway = (s, length, wide) => wide * Math.sin(2 * Math.PI * s / length);

  const cycle = {length: 15, poster: 4.3, t: s => s < 13.3 ? T * clamp(s / 5.4, 0, 2) : 2 * T * (1 - ease(s, 13.3, 14.9)), tc: s => cool * clamp((s - 6) / 4.8) ** 1.3 * (1 - ease(s, 12.2, 13.4)),
    state(s) { return {...START, yaw: -1.1 + THIRD * s / 15, t: 1.001 * this.t(s), tc: this.tc(s), hot: 1, ghost: 1, clock: s}; },
    hud(s, say) { return s < 6 || s > 13.4 ? filling(Math.min(this.t(s), T), say) : cooling(this.tc(s), say); }};
  const fill = {length: 13, poster: 3.6, t: s => s < 11.3 ? T * clamp(s / 6.5, 0, 1.73) : 1.73 * T * (1 - ease(s, 11.3, 12.9)), weld: s => ease(s, 7, 7.8) * (1 - ease(s, 10.8, 11.5)),
    state(s) { const w = this.weld(s); return {...START, yaw: -1.1 + THIRD * s / 13, pitch: .70, size: 58, t: 1.001 * this.t(s), tc: 0, hot: 1 - w, ghost: 1, field: "weld", fieldMix: w, range: [0, .8], clock: s}; },
    hud(s, say) { return this.weld(s) > .3 ? {legend: legends.weld(say)} : filling(Math.min(this.t(s), T), say); }};
  const cooled = {length: 11, poster: 3.4, tc: s => cool * clamp(s / 7.4) ** 1.25 * (1 - ease(s, 9.4, 10.7)),
    state(s) { return {...START, yaw: -1.1 + THIRD * s / 11, pitch: .52, size: 54, tc: this.tc(s), hot: 1, clock: s}; },
    hud(s, say) { return cooling(this.tc(s), say); }};
  const mould = {length: 16, poster: 6,
    state(s) { const o = ease(s, .5, 2.6) * (1 - ease(s, 13.6, 15.6)); return {...START, yaw: -Math.PI / 2 + .30 + sway(s, 16, .24), pitch: .30, size: 71, target: [0, 0, 8], pipes: o, slice: o, before: .8 * o, clipY: o > 0 ? -62 + 62 * o : -999, clock: s * Math.round(16 * .55) / .55 / 16}; },
    hud(s, say) { const m = meta.mould; return {legend: {ramp: "heat", lo: `${m.lo.toFixed(0)} °C`, hi: `${m.hi.toFixed(0)} °C`, title: say("steel, mean over a cycle", "鋼材溫度，整個週期的平均")}}; }};
  const legends = {
    sink: say => ({ramp: "blue", lo: "0", hi: `${Math.round(.8 * R.sink[1])} µm`, title: say("missing depth under the surface", "表面下缺少的厚度")}),
    weld: say => ({ramp: "weld", lo: "180°", hi: "36°", title: say("angle at which two fronts met", "兩股料流相遇的角度")}),
    stress: say => ({ramp: "blue", lo: R.stress[0].toFixed(0), hi: `${(.85 * R.stress[1]).toFixed(0)} MPa`, title: say("residual stress, von Mises", "殘留應力（von Mises）")}),
  };
  const ranges = {sink: [0, .8 * R.sink[1]], weld: [0, .8], stress: [R.stress[0], .85 * R.stress[1]]};
  const defect = field => ({length: 12, poster: 1.5,
    state(s) { return {...START, yaw: -1.1 + sway(s, 12, .55), pitch: .58 + .06 * Math.cos(2 * Math.PI * s / 12), size: 55, field, fieldMix: 1, range: ranges[field], cut: field === "stress" ? 1 : 0, clock: s}; },
    hud(s, say) { return {legend: legends[field](say)}; }});
  const warp = {length: 12, poster: 3, amp: s => WARP * wave(s / 6),
    state(s) { return {...START, yaw: -1.25 + sway(s, 12, .38), pitch: .34, size: 52, field: "warp", fieldMix: 1, range: [0, R.warp[1]], before: 1, cut: 1, amp: this.amp(s), clock: s}; },
    hud(s, say) { const a = this.amp(s).toFixed(0); return {now: say(`${a} times larger`, `放大 ${a} 倍`), what: "", more: "", legend: {ramp: "blue", lo: "0", hi: `${Math.round(R.warp[1])} µm`, title: say("distance from the intended shape", "偏離設計形狀的距離")}}; }};
  return {cycle, fill, cool: cooled, mould, sink: defect("sink"), weld: defect("weld"), stress: defect("stress"), warp};
}
