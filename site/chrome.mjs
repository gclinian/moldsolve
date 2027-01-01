// Opens a page of this folder in Chrome without a window. ask(expression) gives its value there.
import { spawn } from "node:child_process";
import { createReadStream, existsSync, mkdtempSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";

const TYPE = {".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".css": "text/css", ".svg": "image/svg+xml", ".webp": "image/webp", ".jpg": "image/jpeg", ".mp4": "video/mp4"}, sleep = t => new Promise(r => setTimeout(r, t));

export async function open(path, {width = 1280, height = 800, ready = "true", args = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"]} = {}) {
  const here = import.meta.dirname, server = createServer((q, a) => {
    const f = join(here, normalize(decodeURIComponent(new URL(q.url, "http://x").pathname)).replace(/\/$/, "/index.html"));
    if (!f.startsWith(here) || !existsSync(f) || !statSync(f).isFile()) { a.writeHead(404).end(); return; }
    const size = statSync(f).size, r = /bytes=(\d+)-(\d*)/.exec(q.headers.range ?? ""), from = r ? +r[1] : 0, to = r && r[2] ? +r[2] : size - 1;
    a.writeHead(r ? 206 : 200, {"content-type": TYPE[extname(f)] ?? "application/octet-stream", "content-length": to - from + 1, "accept-ranges": "bytes", ...(r ? {"content-range": `bytes ${from}-${to}/${size}`} : {})}); createReadStream(f, {start: from, end: to}).pipe(a);
  });
  await new Promise(r => server.listen(0, "127.0.0.1", r));
  const dir = mkdtempSync(join(tmpdir(), "chrome-")), chrome = spawn(process.env.CHROME ?? "google-chrome", ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${dir}`, "--no-first-run", `--window-size=${width},${height}`, "--autoplay-policy=no-user-gesture-required", ...args, "about:blank"], {stdio: ["ignore", "ignore", "pipe"]});
  const port = await new Promise((r, no) => { let s = ""; chrome.stderr.on("data", d => { s += d; const m = /127\.0\.0\.1:(\d+)\/devtools/.exec(s); if (m) r(m[1]); }); chrome.on("exit", () => no(new Error("Chrome did not start: " + s.slice(0, 500)))); });
  let tab; while (!tab) { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === "page"); await sleep(50); }
  const ws = new WebSocket(tab.webSocketDebuggerUrl), wait = new Map(), errors = []; let id = 0; await new Promise(r => { ws.onopen = r; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { wait.get(m.id)(m); wait.delete(m.id); } else if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); else if (m.method === "Log.entryAdded" && m.params.entry.level === "error") errors.push(`${m.params.entry.text} ${m.params.entry.url ?? ""}`); };
  const send = (method, params = {}) => new Promise((r, no) => { wait.set(++id, m => m.error ? no(new Error(m.error.message)) : r(m.result)); ws.send(JSON.stringify({id, method, params})); });
  const ask = async expression => { const r = await send("Runtime.evaluate", {expression, awaitPromise: true, returnByValue: true}); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  const close = async () => { send("Browser.close").catch(() => {}); await sleep(300); chrome.kill(); server.close(); server.closeAllConnections(); rmSync(dir, {recursive: true, force: true}); };
  await send("Page.enable"); await send("Runtime.enable"); await send("Log.enable"); await send("Page.navigate", {url: `http://127.0.0.1:${server.address().port}/${path}`});
  for (let i = 0; !await ask(ready).catch(() => false); i++) { if (i > 300) { await close(); throw new Error(`${path} is not ready after 30 s: ${errors.join("; ")}`); } await sleep(100); }
  return {ask, send, errors, close, sleep};
}
