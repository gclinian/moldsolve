// Draws the films and the pictures of the page with viewer.js, in Chrome without a window. Nothing is drawn in the browser of a visitor. After make_data.py:
//   FFMPEG=ffmpeg node site/make_media.mjs films [NAME ...]                                     media/NAME.mp4 (H.264), NAME.av1.mp4 and NAME.webp, the still picture; see scenes.js for the names
//   node site/make_media.mjs pictures FRAMES_DIR && python site/make_media.py FRAMES_DIR        the animation of the README and the other pictures
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { open } from "./chrome.mjs";

const [what, ...rest] = process.argv.slice(2), MEDIA = join(import.meta.dirname, "media"), FFMPEG = process.env.FFMPEG ?? "ffmpeg", W = 1440, H = 1080, MANY = 16;
const page = await open("render.html", {ready: "!!window.demo"}), {ask} = page, png = async expression => Buffer.from((await ask(expression)).split(",")[1], "base64");

async function film(name) {
  const f = await ask(`({length: demo.films.${name}.length, poster: demo.films.${name}.poster, fps: demo.FPS})`), n = Math.round(f.length * f.fps), colour = ["-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"];
  const to709 = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int", run = args => { const p = spawn(FFMPEG, ["-nostats", "-hide_banner", "-loglevel", "error", "-y", ...args], {stdio: ["pipe", "inherit", "inherit"]}); return {p, end: once(p, "close").then(([c]) => { if (c) throw new Error(`${FFMPEG} ended with ${c}`); })}; };
  const {p, end} = run(["-f", "image2pipe", "-framerate", String(f.fps), "-c:v", "png", "-i", "-",
    "-vf", to709, "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-profile:v", "high", "-aq-mode", "3", ...colour, join(MEDIA, `${name}.mp4`),
    "-vf", to709 + ",format=yuv420p10le", "-c:v", "libsvtav1", "-preset", "5", "-crf", "31", "-g", "300", ...colour.slice(2), join(MEDIA, `${name}.av1.mp4`)]);
  const t = Date.now();
  for (let i = 0; i < n; i++) if (!p.stdin.write(await png(`demo.frame("${name}", ${i}, ${W}, ${H}, ${MANY})`))) await once(p.stdin, "drain");
  p.stdin.end(); await end;
  const still = run(["-f", "image2pipe", "-c:v", "png", "-i", "-", "-vf", "scale=1120:-2:flags=lanczos", "-c:v", "libwebp", "-quality", "80", "-frames:v", "1", join(MEDIA, `${name}.webp`)]);
  still.p.stdin.end(await png(`demo.frame("${name}", ${Math.round(f.poster * f.fps)}, ${W}, ${H}, 32)`)); await still.end;
  console.log(`${name}: ${n} frames in ${((Date.now() - t) / 1000).toFixed(0)} s`);
}

async function pictures(out) {
  mkdirSync(out, {recursive: true});
  const save = async (name, state, w, h) => writeFileSync(join(out, name + ".png"), await png(`demo.still(${JSON.stringify(state)}, ${w}, ${h})`));
  const size = [1672, 1052];
  await save("card", {...(await ask("demo.films.cycle.state(3.8)")), shift: [.38, 0], size: 66, room: .66}, 1200, 630);
  for (const [name, at] of [["weld", 2], ["sink", 2], ["mould", 7], ["warp", 3]]) await save(name, {...(await ask(`demo.films.${name}.state(${at})`)), size: {mould: 76, warp: 56}[name] ?? 60}, ...size);
  // the animation: filling and cooling, the mould, warping
  const fps = 16, labels = [], shots = [["cycle", 0, 11.6], ["mould", 1.2, 9], ["warp", 0, 6]], titles = {cycle: "Filling", mould: "Mould temperature", warp: "Warpage"}; let k = 0;
  for (const [name, from, to] of shots) for (let i = 0; i < Math.round((to - from) * fps); i++) {
    const s = from + i / fps, hud = await ask(`demo.films.${name}.hud(${s}, en => en)`);
    writeFileSync(join(out, `f${String(k++).padStart(4, "0")}.png`), await png(`demo.moment("${name}", ${s}, ${1 / fps}, 960, 600, ${MANY}, ${name === "mould" ? 74 : 62})`));
    labels.push(name === "cycle" ? [/solid/.test(hud.what) ? "Packing and cooling" : "Filling", hud.now, hud.what, hud.more] : name === "mould" ? [titles[name], `${hud.legend.lo.replace(" °C", "")} to ${hud.legend.hi}`, hud.legend.title, "cooling channels in blue"] : [titles[name], hud.now, `up to ${hud.legend.hi}`, "glass: the intended shape"]);
  }
  writeFileSync(join(out, "labels.json"), JSON.stringify({fps, labels, cells: await ask("demo.data.meta.run.cells")}));
}

if (what === "films") for (const name of rest.length ? rest : await ask("Object.keys(demo.films)")) await film(name);
else if (what === "pictures" && rest[0]) await pictures(rest[0]);
else throw new Error("films [NAME ...] or pictures FRAMES_DIR");
await page.close(); process.exit(0);
