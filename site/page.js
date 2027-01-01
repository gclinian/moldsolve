import { films, gradient } from "./scenes.js";

const $ = (s, at = document) => at.querySelector(s), $$ = (s, at = document) => [...at.querySelectorAll(s)], root = document.documentElement;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const q = new URLSearchParams(location.search), still = matchMedia("(prefers-reduced-motion: reduce)").matches;

// language
const speak = l => { root.lang = l; $("#lang").textContent = l === "en" ? "中文" : "English"; try { localStorage.setItem("lang", l); } catch { /* private window */ } };
let kept = null; try { kept = localStorage.getItem("lang"); } catch { /* private window */ }
speak(q.get("lang") === "zh" ? "zh-Hant" : q.get("lang") === "en" ? "en" : kept || (/^zh/i.test(navigator.language) ? "zh-Hant" : "en"));
$("#lang").onclick = () => { speak(root.lang === "en" ? "zh-Hant" : "en"); };
const say = (en, zh) => root.lang === "en" ? en : zh;
addEventListener("scroll", () => $("header").classList.toggle("on", scrollY > 40), {passive: true});

// The films of the run. They were drawn beforehand, see make_media.mjs; only the numbers beside them are written here, from the time in the film.
async function start() {
  const all = films(await fetch("data/fan.json").then(r => r.json())), box = $(".film"), hud = $(".hud"), hold = $(".hold"), steps = $$(".step"), videos = {}, last = {};
  let now = null, pick = "sink", paused = still;
  const video = name => videos[name] ??= (() => {
    const v = document.createElement("video"); Object.assign(v, {muted: true, loop: true, playsInline: true, preload: "auto", poster: `media/${name}.webp`, disablePictureInPicture: true}); v.setAttribute("aria-hidden", "true");
    for (const [file, type] of [[`${name}.av1.mp4`, 'video/mp4; codecs="av01.0.08M.10"'], [`${name}.mp4`, 'video/mp4; codecs="avc1.640028"']]) v.append(Object.assign(document.createElement("source"), {src: "media/" + file, type}));
    if (still) v.addEventListener("loadedmetadata", () => { v.currentTime = all[name].poster; }, {once: true});
    box.append(v); return v;
  })();
  const button = () => { hold.hidden = false; hold.classList.toggle("paused", paused); }, play = v => v.play().then(button, e => { if (e.name === "NotAllowedError") { paused = true; button(); } });      // some phones do not start a film by themselves
  const film = name => {
    if (name === now) return;
    const old = now && videos[now], v = video(name); now = name;
    if (!still) v.currentTime = 0;
    if (!paused) play(v); else button();
    for (const e of box.children) e.classList.toggle("on", e === v);
    if (old) setTimeout(() => { if (now !== old.dataset.name) old.pause(); }, 700);
    v.dataset.name = name;
  };
  const wanted = s => s.dataset.scene === "defects" ? pick : s.dataset.scene;
  const choose = () => { const mid = innerHeight * (innerWidth <= 860 ? .8 : .55); let best = 0; steps.forEach((s, i) => { if (s.getBoundingClientRect().top < mid) best = i; }); film(wanted(steps[best])); if (steps[best + 1] && scrollY > 0 && !navigator.connection?.saveData) video(wanted(steps[best + 1])); };
  addEventListener("scroll", choose, {passive: true}); choose();
  $$(".chips button").forEach(b => b.onclick = () => { pick = b.dataset.field; $$(".chips button").forEach(o => o.setAttribute("aria-pressed", o === b)); film(pick); });
  hold.onclick = () => { paused = !paused; const v = videos[now]; if (paused) v.pause(); else play(v); button(); };
  new IntersectionObserver(x => { const v = videos[now]; if (!x[0].isIntersecting) v.pause(); else if (!paused) play(v); }).observe($(".stage"));
  const show = h => {
    const key = JSON.stringify(h); if (last.key === key) return; last.key = key;
    $(".clock", hud).style.display = h.now ? "" : "none"; $(".now", hud).textContent = h.now ?? ""; $(".what", hud).textContent = h.what ?? ""; $(".more", hud).textContent = h.more ?? "";
    $(".bar", hud).style.display = h.done === undefined ? "none" : ""; if (h.done !== undefined) $(".bar i", hud).style.transform = `scaleX(${clamp(h.done)})`;
    const l = $(".scale", hud); l.style.display = h.legend ? "" : "none"; if (h.legend) { $("i", l).style.background = gradient(h.legend.ramp); $(".title", l).textContent = h.legend.title; $(".lo", l).textContent = h.legend.lo; $(".hi", l).textContent = h.legend.hi; }
  };
  const tick = () => { requestAnimationFrame(tick); const v = videos[now], f = all[now]; show(f.hud(v.readyState < 2 ? f.poster : v.currentTime % f.length, say)); };
  tick();
}
start().catch(e => { console.warn(e); $(".hud").style.display = "none"; });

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
