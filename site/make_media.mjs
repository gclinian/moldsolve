// Draws the frames of the animation in the README and the pictures of the page with the viewer of the page itself, in Chrome without a window.
//   python -m http.server 8765 -d site &   node site/make_media.mjs http://127.0.0.1:8765/ FRAMES_DIR && python site/make_media.py FRAMES_DIR
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out] = process.argv.slice(2), dir = mkdtempSync(join(tmpdir(), "chrome-")), port = 9300 + Math.floor(Math.random() * 600), sleep = t => new Promise(r => setTimeout(r, t));
mkdirSync(out, {recursive: true});
const chrome = spawn(process.env.CHROME ?? "google-chrome", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${dir}`, "--no-first-run", "--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "about:blank"], {stdio: "ignore"});
let tabs; for (let i = 0; i < 80 && !tabs; i++) { await sleep(150); try { tabs = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { /* not ready */ } }
const ws = new WebSocket(tabs.find(t => t.type === "page").webSocketDebuggerUrl), wait = new Map(); let id = 0;
await new Promise(r => { ws.onopen = r; });
ws.onmessage = e => { const m = JSON.parse(e.data); wait.get(m.id)?.(m); };
const send = (method, params = {}) => new Promise(r => { wait.set(++id, r); ws.send(JSON.stringify({id, method, params})); });
const ask = async expression => { const r = (await send("Runtime.evaluate", {expression, awaitPromise: true, returnByValue: true})).result; if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description); return r.result.value; };
await send("Page.enable"); await send("Page.navigate", {url: url + "?capture&lang=en"});
for (let i = 0; i < 200 && !await ask("!!window.demo"); i++) await sleep(100);
const save = async (name, state, w, h) => writeFileSync(join(out, name + ".png"), Buffer.from((await ask(`demo.draw(${JSON.stringify(state)}, ${w}, ${h})`)).split(",")[1], "base64"));
const H = await ask("demo.data.meta.history"), R = await ask("demo.view.ranges"), meta = await ask("({mould: demo.data.meta.mould, run: demo.data.meta.run})"), T = H.fill.t.at(-1), END = meta.run.last_to_solidify[0].solid_after_s;
const at = (x, a, b) => { let i = b.findIndex(v => v >= x); if (i < 0) i = b.length - 1; if (!i) return a[0]; return a[i - 1] + (x - b[i - 1]) / (b[i] - b[i - 1]) * (a[i] - a[i - 1]); };
const ease = (x, a, b) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); }, mix = (a, b, u) => a + (b - a) * u;

// pictures
const still = {shift: [0, 0], room: 1, size: 64, clock: 3, t: 99, tc: 99, ghost: 0, hot: 0, yaw: -1.0}, W = 1280;
await save("card", {shift: [.36, -.02], room: .62, size: 62, yaw: -.95, t: .70 * T, ghost: 1}, 1200, 630);
await save("poster", {shift: [.40, 0], room: .545, size: 66, yaw: -.95, t: .70 * T}, 1600, 960);
await save("weld", {...still, field: "weld", fieldMix: 1, range: [0, .8], pitch: .60}, W, 800);
await save("sink", {...still, field: "sink", fieldMix: 1, range: [0, .8 * R.sink[1]], pitch: .52}, W, 800);
await save("mould", {...still, pipes: 1, slice: 1, clipY: 0, before: .8, yaw: -Math.PI / 2 + .32, pitch: .32, size: 72, room: .9, target: [0, 0, 8]}, W, 800);
await save("warp", {...still, field: "warp", fieldMix: 1, range: [0, R.warp[1]], pitch: .30, before: 1, cut: 1, amp: 40}, W, 800);

// animation: filling, cooling, mould, warping
const fps = 20, parts = [4.4, 3.2, 3.6, 4.0], total = parts.reduce((a, b) => a + b), labels = [];
for (let i = 0; i < Math.round(total * fps); i++) {
  const s = i / fps, a = parts[0], b = a + parts[1], c = b + parts[2], fill = T * Math.min(1, s / 4), tc = END * Math.min(1, Math.max(0, (s - a) / 2.8)) ** 1.2;
  const mould = ease(s, b - .1, b + .6) * (1 - ease(s, c - .5, c + .2)), warp = ease(s, c, c + .7) * (1 - ease(s, total - .5, total)), amp = s < c ? 0 : 40 * (.5 - .5 * Math.cos(2 * Math.PI * Math.min(1, (s - c - .1) / (parts[3] - .7)) * 1.0)) * (s > c + .1);
  const spin = -1.25 + .16 * Math.min(s, b) + (s > b ? .0 : 0), yaw = mix(spin, -Math.PI / 2 + .32, mould), last = ease(s, total - .45, total - .02);
  await save(`f${String(i).padStart(4, "0")}`, {shift: [0, 0], room: 1, clock: s, yaw: mix(yaw, -1.25, s > c ? ease(s, c, total) : 0), pitch: mix(mix(.66, .32, mould), mix(.34, .66, last), s > c ? ease(s, c - .2, c + .6) : 0), size: mix(63, 72, mould), target: [0, 0, 9],
    t: s < a ? fill * 1.001 + (s > 4 ? .01 : 0) : last > 0 ? T * (1 - last) : 99, tc: s < a || last > 0 ? (last > 0 ? 99 : 0) : tc, ghost: s < a ? 1 : last, hot: s < b ? 1 : 0, pipes: mould, slice: mould, clipY: mould > .01 ? -62 + 62 * ease(mould, 0, .9) : -999, before: Math.max(.8 * mould, warp), field: "warp", fieldMix: warp, range: [0, R.warp[1]], cut: s > c ? 1 - last : 0, amp: amp * (1 - last)}, 960, 540);
  labels.push(s < a ? ["Filling", `${fill.toFixed(2)} s`, `${Math.round(100 * at(fill, H.fill.filled, H.fill.t))} % filled`, `${at(fill, H.fill.gate_MPa, H.fill.t).toFixed(0)} MPa at the gates`] : s < b ? ["Packing and cooling", `${(T + tc).toFixed(1)} s`, `${Math.round(100 * at(tc, H.pack.solid, H.pack.t))} % solid`, `${at(tc, H.pack.gate_MPa, H.pack.t).toFixed(0)} MPa at the gates`]
    : s < c ? ["Mould temperature", `${meta.mould.lo.toFixed(0)} to ${meta.mould.hi.toFixed(0)} °C`, "mean over a cycle", "section, cooling channels in blue"] : ["Warpage", `${amp.toFixed(0)}× larger`, `up to ${(meta.run.warpage_max_um / 1000).toFixed(2)} mm`, "glass: the intended shape"]);
}
writeFileSync(join(out, "labels.json"), JSON.stringify({fps, labels, cells: meta.run.cells, device: meta.run.device}));
await send("Browser.close"); chrome.kill(); await sleep(300); rmSync(dir, {recursive: true, force: true}); process.exit(0);
