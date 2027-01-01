import { gradient, load, Viewer } from "./viewer.js";

const $ = (s, at = document) => at.querySelector(s), $$ = (s, at = document) => [...at.querySelectorAll(s)], root = document.documentElement;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), ease = x => { x = clamp(x); return x * x * (3 - 2 * x); };
const q = new URLSearchParams(location.search), still = matchMedia("(prefers-reduced-motion: reduce)").matches;

// language
const speak = l => { root.lang = l; $("#lang").textContent = l === "en" ? "中文" : "English"; try { localStorage.setItem("lang", l); } catch { /* private window */ } };
let kept = null; try { kept = localStorage.getItem("lang"); } catch { /* private window */ }
speak(q.get("lang") === "zh" ? "zh-Hant" : q.get("lang") === "en" ? "en" : kept || (/^zh/i.test(navigator.language) ? "zh-Hant" : "en"));
$("#lang").onclick = () => { speak(root.lang === "en" ? "zh-Hant" : "en"); };
const say = (en, zh) => root.lang === "en" ? en : zh;
addEventListener("scroll", () => $("header").classList.toggle("on", scrollY > 40), {passive: true});

// the model
export const START = {yaw: -1.1, pitch: .62, fov: 24, size: 66, room: .52, target: [0, 0, 9], shift: [.36, 0], clock: 0, t: 0, tc: 0, hot: 1, field: "stress", fieldMix: 0, range: null, clipY: -999, cut: 0, amp: 0, plastic: [.60, .66, .74], bush: 1, slice: 0, pipes: 0, ghost: 1, before: 0};
const WARP = 40;

function scenes(meta, ranges) {
  const H = meta.history, T = H.fill.t.at(-1), END = meta.case.eject_s, at = (x, a, b) => { let i = b.findIndex(v => v >= x); if (i < 0) i = b.length - 1; if (!i) return a[0]; const u = (x - b[i - 1]) / (b[i] - b[i - 1] || 1); return a[i - 1] + u * (a[i] - a[i - 1]); };
  const filling = t => ({now: `${t.toFixed(2)} s`, what: say(`${Math.round(100 * at(t, H.fill.filled, H.fill.t))} % filled`, `已充填 ${Math.round(100 * at(t, H.fill.filled, H.fill.t))} %`), more: say(`${at(t, H.fill.gate_MPa, H.fill.t).toFixed(0)} MPa at the gates`, `澆口壓力 ${at(t, H.fill.gate_MPa, H.fill.t).toFixed(0)} MPa`), done: t / T});
  const cooling = t => ({now: `${(t + T).toFixed(1)} s`, what: say(`${Math.round(100 * at(t, H.pack.solid, H.pack.t))} % solid`, `已固化 ${Math.round(100 * at(t, H.pack.solid, H.pack.t))} %`), more: say(`${at(t, H.pack.gate_MPa, H.pack.t).toFixed(0)} MPa at the gates`, `澆口壓力 ${at(t, H.pack.gate_MPa, H.pack.t).toFixed(0)} MPa`), done: (t + T) / END});
  const scale = (field, unit, en, zh, lo, hi) => ({ramp: field === "weld" ? "weld" : "blue", lo, hi, unit, title: say(en, zh)});
  const solidEnd = meta.run.last_to_solidify?.[0]?.solid_after_s ?? 20, cool = Math.min(END - T, solidEnd + 1);
  const defects = {
    sink: () => ({range: [0, .8 * ranges.sink[1]], hud: {legend: scale("sink", "µm", "missing depth under the surface", "表面下缺少的厚度", "0", `${Math.round(.8 * ranges.sink[1])} µm`)}}),
    weld: () => ({range: [0, .8], hud: {legend: scale("weld", "", "angle at which two fronts met", "兩股料流相遇的角度", "180°", "36°")}}),
    stress: () => ({range: [ranges.stress[0], .85 * ranges.stress[1]], hud: {legend: scale("stress", "MPa", "residual stress, von Mises", "殘留應力（von Mises）", `${ranges.stress[0].toFixed(0)}`, `${(.85 * ranges.stress[1]).toFixed(0)} MPa`)}}),
  };
  return {
    cycle(s) {                                             // one shot after the other
      const c = 15.5, x = s % c, fill = T * clamp(x / 5.4), tc = x < 6.2 ? 0 : cool * clamp((x - 6.2) / 4.6) ** 1.3, out = clamp((x - 13.9) / 1.2);
      return {set: {t: out ? T * (1 - ease(out)) * 1.001 : fill * 1.001 + (x > 5.4 ? .01 : 0), tc, hot: 1, spin: .16}, go: {ghost: 1, fieldMix: 0, pipes: 0, slice: 0, amp: 0, before: 0, clip: 0, pitch: .62, size: 66, target: [0, 0, 9], cut: 0}, hud: x < 6.2 ? filling(Math.min(fill, T)) : cooling(tc)};
    },
    fill(s) {
      const c = 13, x = s % c, t = T * clamp(x / 6.5), weld = x > 7.4 && x < 12.6;
      return {set: {t: t * 1.001 + (x > 6.5 ? .01 : 0), tc: 0, spin: .10}, go: {ghost: 1, hot: weld ? 0 : 1, fieldMix: weld ? 1 : 0, field: "weld", range: [0, .8], pitch: .72, size: 64, pipes: 0, slice: 0, amp: 0, before: 0, clip: 0, target: [0, 0, 9], cut: 0}, hud: weld ? defects.weld().hud : filling(t)};
    },
    cool(s) {
      const c = 9.5, tc = cool * clamp((s % c) / 7) ** 1.25;
      return {set: {t: 99, tc, hot: 1, spin: .10}, go: {ghost: 0, fieldMix: 0, pitch: .46, size: 62, pipes: .0, slice: 0, amp: 0, before: 0, clip: 0, target: [0, 0, 9], cut: 0}, hud: cooling(tc)};
    },
    mould() {
      const m = meta.mould;
      return {set: {t: 99, tc: 99, sway: [-Math.PI / 2 + .30, .22]}, go: {ghost: 0, hot: 0, fieldMix: 0, pipes: 1, slice: 1, clip: 1, pitch: .30, size: 74, amp: 0, before: .8, target: [0, 0, 8], cut: 0}, hud: {legend: {ramp: "heat", lo: `${m.lo.toFixed(0)} °C`, hi: `${m.hi.toFixed(0)} °C`, title: say("steel, mean over a cycle", "鋼材溫度，整個週期的平均")}}};
    },
    defects(s, pick) {
      const d = defects[pick]();
      return {set: {t: 99, tc: 99, spin: .10}, go: {ghost: 0, hot: 0, fieldMix: 1, field: pick, range: d.range, pipes: 0, slice: 0, clip: 0, pitch: .58, size: 62, amp: 0, before: 0, target: [0, 0, 9], cut: pick === "stress" ? 1 : 0}, hud: d.hud};
    },
    warp(s) {
      const a = WARP * (.5 - .5 * Math.cos(s * 1.15));
      return {set: {t: 99, tc: 99, spin: .07, amp: a}, go: {ghost: 0, hot: 0, fieldMix: 1, field: "warp", range: [0, ranges.warp[1]], pipes: 0, slice: 0, clip: 0, pitch: .30, size: 62, before: 1, target: [0, 0, 9], cut: 1}, hud: {now: say(`${a.toFixed(0)} times larger`, `放大 ${a.toFixed(0)} 倍`), what: "", more: "", legend: {ramp: "blue", lo: "0", hi: `${Math.round(ranges.warp[1])} µm`, title: say("distance from the intended shape", "偏離設計形狀的距離")}}};
    },
  };
}

async function start() {
  const data = await load(), canvas = $("#gl"), view = new Viewer(canvas, data, q.has("capture")), S = {...START}, scene = scenes(data.meta, view.ranges);
  let now = "cycle"; const narrow = () => innerWidth <= 860, place = () => narrow() ? {shift: [0, now === "cycle" ? .40 : .30], room: now === "cycle" ? .94 : 1.02} : {shift: [.40, 0], room: .545};
  Object.assign(S, place());
  if (q.has("capture")) { window.demo = {view, data, scene, START, draw: (s, w, h) => { canvas.style.cssText = `width:${w}px;height:${h}px`; view.draw({...START, ...s}, 1); return canvas.toDataURL("image/png"); }}; return; }
  $(".poster")?.remove();
  let since = 0, pick = "sink", clip = 0, turned = 0, held = null, rate = 1, seen = true, slow = 0, ratio = Math.min(devicePixelRatio || 1, 2);
  const steps = $$(".step"), hud = $(".hud"), last = {};
  const show = h => {
    const key = JSON.stringify(h); if (last.key === key) return; last.key = key;
    $(".clock", hud).style.display = h.now ? "" : "none"; $(".now", hud).textContent = h.now ?? ""; $(".what", hud).textContent = h.what ?? ""; $(".more", hud).textContent = h.more ?? "";
    $(".bar", hud).style.display = h.done === undefined ? "none" : ""; if (h.done !== undefined) $(".bar i", hud).style.transform = `scaleX(${clamp(h.done)})`;
    const l = $(".scale", hud); l.style.display = h.legend ? "" : "none"; if (h.legend) { $("i", l).style.background = gradient(h.legend.ramp); $(".title", l).textContent = h.legend.title; $(".lo", l).textContent = h.legend.lo; $(".hi", l).textContent = h.legend.hi; }
  };
  const choose = () => { const mid = innerHeight * (narrow() ? .8 : .55); let best = steps[0]; for (const s of steps) if (s.getBoundingClientRect().top < mid) best = s; const name = best.dataset.scene; if (name !== now) { now = name; since = performance.now(); } };
  addEventListener("scroll", choose, {passive: true}); choose();
  $$(".chips button").forEach(b => b.onclick = () => { pick = b.dataset.field; $$(".chips button").forEach(o => o.setAttribute("aria-pressed", o === b)); });
  canvas.onpointerdown = e => { held = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); rate = 0; };
  canvas.onpointermove = e => { if (!held) return; S.yaw -= (e.clientX - held[0]) * .007; turned = clamp(turned + (e.clientY - held[1]) * .005, -1.2, .9); held = [e.clientX, e.clientY]; };
  canvas.onpointerup = canvas.onpointercancel = () => { held = null; };
  canvas.onkeydown = e => { const d = {ArrowLeft: [.12, 0], ArrowRight: [-.12, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08]}[e.key]; if (d && (d[0] || e.shiftKey)) { e.preventDefault(); rate = 0; S.yaw += d[0]; turned = clamp(turned + d[1], -1.2, .9); } };
  new IntersectionObserver(x => { seen = x[0].isIntersecting; }).observe($(".stage"));
  since = performance.now(); let before = since, first = true;
  const frame = time => {
    requestAnimationFrame(frame);
    const dt = Math.min(.05, (time - before) / 1000); const took = time - before; before = time;
    if (!seen || document.hidden) return;
    if (took > 45 && took < 400) { if (++slow > 25 && ratio > .6) { ratio *= .75; slow = 0; } } else slow = Math.max(0, slow - .2);
    const s = (time - since) / 1000, d = scene[now](still ? (now === "warp" ? Math.PI / 1.15 : now === "cycle" ? 5.3 : 6.9) : s, pick), k = first ? 1 : 1 - Math.exp(-dt * 4.2); first = false;
    const {spin = 0, sway, ...set} = d.set, {clip: wanted = 0, field, range, ...go} = d.go; Object.assign(S, set); Object.assign(go, place());
    if (field && field !== S.field && S.fieldMix > .03) go.fieldMix = 0; else if (field) { S.field = field; S.range = range; }
    for (const [n, v] of Object.entries(go)) S[n] = Array.isArray(v) ? v.map((x, i) => S[n][i] + (x - S[n][i]) * k) : S[n] + (v - S[n]) * k;
    clip += (wanted - clip) * k; S.clipY = clip < .01 ? -999 : -62 + 62 * clip;
    if (!held) rate += (1 - rate) * (1 - Math.exp(-dt * .5));
    if (sway) { const to = sway[0] + sway[1] * Math.sin(s * .35), w = 2 * Math.PI; const gap = ((to - S.yaw) % w + 1.5 * w) % w - w / 2; if (!held) S.yaw += gap * k * .6 * rate; } else if (!held && !still) S.yaw += spin * dt * rate;
    if (!held) turned *= Math.exp(-dt * .25 * rate);
    S.clock = still ? 0 : time / 1000;
    const pitch = S.pitch; S.pitch = clamp(pitch + turned, -1.35, 1.45); view.draw(S, ratio); S.pitch = pitch;
    show(d.hud);
  };
  requestAnimationFrame(frame);
}
start().catch(e => { console.warn(e); $(".hud").style.display = "none"; root.classList.add("plain"); });

// the results page, loaded when asked for
$(".live button").onclick = e => { const f = document.createElement("iframe"); f.src = "demo/fan.html#field=fill_time_s"; f.title = "MoldSolve results page"; e.currentTarget.replaceWith(f); };
$$(".copy button").forEach(b => b.onclick = async () => { await navigator.clipboard.writeText($("pre", b.parentElement).dataset.text ?? $("pre", b.parentElement).innerText); b.textContent = say("Copied", "已複製"); setTimeout(() => { b.textContent = say("Copy", "複製"); }, 1500); });

// plots
const NS = "http://www.w3.org/2000/svg", el = (n, a, ...kids) => { const e = document.createElementNS(NS, n); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); e.append(...kids); return e; };
const tip = $("#tip"), point = (e, html) => { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY + 14 + "px"; }, hide = () => { tip.style.display = "none"; };

function pressures(d) {
  const W = 520, H = 250, L = 34, B = 30, x = t => L + t / 26.5 * (W - L - 8), y = p => H - B - p / 52 * (H - B - 10);
  for (const [name, box] of [["P3", $("#p3")], ["P4", $("#p4")]]) {
    const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `cavity pressure ${name}, measured and calculated`}), c = d[name];
    for (const p of [0, 10, 20, 30, 40, 50]) svg.append(el("line", {x1: L, x2: W - 8, y1: y(p), y2: y(p), stroke: "rgba(160,185,220,.13)"}), el("text", {x: L - 8, y: y(p) + 4, "text-anchor": "end"}, String(p)));
    for (const t of [0, 5, 10, 15, 20, 25]) svg.append(el("text", {x: x(t), y: H - 8, "text-anchor": "middle"}, t === 25 ? "25 s" : String(t)));
    svg.append(el("path", {d: c.t.map((t, i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(c.p[i]).toFixed(1)}`).join(""), fill: "none", stroke: "#57a5ff", "stroke-width": 2.2, "stroke-linejoin": "round"}));
    c.mt.forEach((t, i) => svg.append(el("circle", {cx: x(t), cy: y(c.mp[i]), r: 4, fill: "#0b1018", stroke: "#eef3fa", "stroke-width": 1.5})));
    const cross = el("line", {y1: 10, y2: H - B, stroke: "rgba(160,185,220,.5)", visibility: "hidden"}); svg.append(cross);
    svg.onpointermove = e => { const r = svg.getBoundingClientRect(), t = (e.clientX - r.left) / r.width * W; let i = 0; c.mt.forEach((m, j) => { if (Math.abs(x(m) - t) < Math.abs(x(c.mt[i]) - t)) i = j; }); const a = c.t.findIndex(v => v >= c.mt[i]); cross.setAttribute("x1", x(c.mt[i])); cross.setAttribute("x2", x(c.mt[i])); cross.setAttribute("visibility", "visible"); point(e, `${c.mt[i].toFixed(1)} s<br>${say("measured", "量測")} ${c.mp[i].toFixed(1)} MPa<br>${say("calculated", "計算")} ${c.p[a < 0 ? c.p.length - 1 : a].toFixed(1)} MPa`); };
    svg.onpointerleave = () => { hide(); cross.setAttribute("visibility", "hidden"); };
    box.append(svg);
  }
}
fetch("data/validation.json").then(r => r.json()).then(pressures);
