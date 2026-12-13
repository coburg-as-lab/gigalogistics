#!/usr/bin/env node
// Multi-shot showreel renderer: title card, replay shots with scripted cameras and captions, end card,
// joined with crossfades into one H.264 mp4.
//
//   node viewer/showreel.mjs --shots shots.json --out reel.mp4 [--jobs 2] [--keep]
//   node viewer/showreel.mjs --auto --html hall.html,yard.html,site.html [--sbs hall.html] --out reel.mp4 [--dur 70]
//
// Shot-list JSON (html paths relative to the JSON file):
// {
//   "size": "1280x720", "dpr": 1, "fps": 30, "xfade": 0.6, "crf": 23,   // --size / --dpr override; dpr 1.5 at 1920x1080 keeps the 720p layout
//   "title": {"title": "GigaLogistics", "subtitle": "...", "dur": 3},   // optional; "end" has the same shape
//   "end":   {"title": "...", "subtitle": "...", "dur": 3},
//   "shots": [ {
//       "html": "hall.html", "rep": 0, "sbs": false,
//       "t0": 12, "t1": 40, "speed": 3,              // sim seconds; video length = (t1 - t0) / speed
//       "caption": "Forklift picks at 5 m", "sub": "PPO policy · hall · 2.5D",   // optional lower third
//       "targets": false, "mode": "3d" | "2d", "markers": "auto" | "on" | "off", "score": true (sbs scoreboard),
//       "camera": one of
//         {"type": "path", "keys": [{"u": 0, "pos": [x, h, y], "target": [x, h, y], "fov": 50}, ...]}
//              Catmull-Rom through the keys (u in 0..1 along the shot, eased);
//         {"type": "follow", "agent": 11, "from": {"az": 30, "el": 25, "dist": 9}, "to": {...}}
//              orbit offset relative to the robot heading, interpolated from -> to;
//         {"type": "overview", "from": {"az": -40, "el": 40}, "to": {"az": -10, "el": 35}}
//         {"type": "shot", "kind": "orbit"|"dolly"|"hero"|"crane"|"overview", "agent": 11, "az"?, "el"?, "dist"?}
//              director shot (src/director.js), framing checked against racks and walls;
//         {"type": "tour"}  the deterministic auto-director camera;
//         {"type": "cam", "name": "chase"|"onboard"|..., "agent": 11}  any viewer camera mode on a robot;
//         {"type": "none"}  no camera (use with "mode": "2d", the whole-map 2D view).
//   },
//   {"type": "card", "title": "...", "subtitle": "...", "dur": 3},          // title card between shots
//   {"type": "slide", "html": "slides.html", "slide": "rl", "dur": 10}    // animated HTML slide: opens html#s=<slide>,
//        awaits window.slideReady, then calls window.slideAt(t) for t = 0..dur and screenshots each frame
//   ]
// }
// --auto picks shots from window.viewer.moments() in each player (rep 0 = the PPO replay) and writes
// the shot list next to the video (<out>.shots.json), so it can be edited and re-rendered.

import { spawn, execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import path from 'node:path';
import fs from 'node:fs';
import os from 'node:os';
import { pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
function loadPlaywright() {
  for (const p of ['playwright', '/opt/node22/lib/node_modules/playwright']) {
    try { return require(p); } catch { /* try next */ }
  }
  throw new Error('playwright not found (npm i -g playwright)');
}
const { chromium } = loadPlaywright();
const LAUNCH = {
  headless: true,
  executablePath: fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined,
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
    '--disable-gpu-vsync', '--disable-frame-rate-limit'],
};

function parseArgs(argv) {
  const o = { shots: null, out: null, auto: false, html: '', sbs: null, dur: 70, jobs: 2, keep: false };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i].replace(/^--/, '');
    if (k === 'auto' || k === 'keep') { o[k] = true; continue; }
    o[k] = argv[++i];
  }
  o.dur = +o.dur; o.jobs = Math.max(1, +o.jobs | 0);
  if (!o.out) throw new Error('--out is required');
  if (!o.auto && !o.shots) throw new Error('--shots <json> or --auto is required');
  return o;
}

// ------------------------------------------------------------------------------------ camera math
const smooth = (u) => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); };
const lerp = (a, b, u) => a + (b - a) * u;
const lerpView = (a = {}, b = {}, u) => {
  const o = {};
  for (const k of ['az', 'el', 'dist']) {
    const x = a[k] ?? b[k], y = b[k] ?? a[k];
    if (x !== undefined) o[k] = lerp(x, y, u);
  }
  return o;
};
function catmull(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return p1.map((_, i) => 0.5 * (2 * p1[i] + (-p0[i] + p2[i]) * t + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * t2
    + (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * t3));
}
/** Camera pose on a key path at progress u (0..1, eased here). */
function pathPose(keys, u) {
  keys = keys.slice().sort((a, b) => a.u - b.u);
  if (keys.length === 1) return keys[0];
  const e = smooth(u);
  let i = 0;
  while (i < keys.length - 2 && e > keys[i + 1].u) i++;
  const k0 = keys[Math.max(0, i - 1)], k1 = keys[i], k2 = keys[i + 1], k3 = keys[Math.min(keys.length - 1, i + 2)];
  const t = Math.max(0, Math.min(1, (e - k1.u) / Math.max(1e-6, k2.u - k1.u)));
  return {
    pos: catmull(k0.pos, k1.pos, k2.pos, k3.pos, t),
    target: catmull(k0.target, k1.target, k2.target, k3.target, t),
    fov: lerp(k1.fov ?? 50, k2.fov ?? 50, t),
  };
}

// ------------------------------------------------------------------------------------ rendering
function ffmpegSink(out, fps, crf) {
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(fps),
    '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', String(crf), '-pix_fmt', 'yuv420p',
    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', out], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((res, rej) => ff.on('close', (c) => (c === 0 ? res() : rej(new Error(`ffmpeg exit ${c}`)))));
  return {
    async write(buf) { if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r)); },
    async close() { ff.stdin.end(); await done; },
  };
}

async function openPlayer(browser, htmlPath, shot, W, H, dpr = 1) {
  // dpr > 1 renders the same CSS layout (captions, labels) at a higher pixel size, e.g. 1280x720 layout -> 1920x1080.
  const page = await browser.newPage({ viewport: { width: Math.round(W / dpr), height: Math.round(H / dpr) }, deviceScaleFactor: dpr });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const hash = new URLSearchParams({ ui: '0', info: '0', sel: '0', play: '0', rep: String(shot.rep || 0), sbs: shot.sbs ? '1' : '0',
    targets: shot.targets ? '1' : '0', mode: shot.mode === '2d' ? '2d' : '3d', markers: shot.markers || 'auto',
    score: shot.score ? '1' : '0' });
  await page.goto(pathToFileURL(path.resolve(htmlPath)).href + '#' + hash.toString());
  await page.waitForFunction(() => window.viewer && window.viewer.ready, null, { timeout: 120000 });
  return { page, errors };
}

/** Render one replay shot to an mp4 segment. Returns its duration in seconds. */
async function renderShot(browser, shot, baseDir, outFile, cfg, tag) {
  const [W, H] = cfg.size;
  const { page, errors } = await openPlayer(browser, path.resolve(baseDir, shot.html), shot, W, H, cfg.dpr);
  const dt = await page.evaluate(() => window.viewer.dt);
  const speed = shot.speed || 1, t0 = shot.t0 || 0;
  const nF = Math.max(2, Math.round(((shot.t1 - t0) / speed) * cfg.fps));
  const cam = shot.camera || { type: 'tour' };
  await page.evaluate(([t, cam, s]) => {
    const v = window.viewer;
    v.setTime(t);
    if (cam.type === 'none') { /* 2D mode: whole-map canvas view */ } else if (cam.type === 'tour') v.setCamera('tour');
    else if (cam.type === 'cam') v.setCamera(cam.name, cam.agent);
    else if (cam.type === 'shot') v.setShot({ ...cam, t0: s.t0, t1: s.t1 });
    v.setCaption(s.caption ? `${s.caption}${s.sub ? `<small>${s.sub}</small>` : ''}` : null);
  }, [t0 / dt, cam, { t0, t1: shot.t1, caption: shot.caption, sub: shot.sub }]);
  const sink = ffmpegSink(outFile, cfg.fps, cfg.crf);
  const t00 = Date.now();
  for (let i = 0; i < nF; i++) {
    const u = i / (nF - 1), step = (t0 + (i * speed) / cfg.fps) / dt;
    let pose = null, follow = null, over = null;
    if (cam.type === 'path') pose = pathPose(cam.keys, u);
    else if (cam.type === 'follow') follow = { agent: cam.agent, view: lerpView(cam.from, cam.to, smooth(u)) };
    else if (cam.type === 'overview') over = lerpView(cam.from, cam.to, smooth(u));
    await page.evaluate(([step, pose, follow, over]) => {
      const v = window.viewer;
      v.setTime(step);
      if (pose) v.setCameraPose(pose);
      else if (follow) v.setCamera('follow', follow.agent, follow.view);
      else if (over) v.setCamera('overview', undefined, over);
      v.render();
    }, [step, pose, follow, over]);
    await sink.write(await page.screenshot({ type: 'jpeg', quality: 92 }));
    if (i % 60 === 0) process.stderr.write(`[${tag}] frame ${i + 1}/${nF} ${((Date.now() - t00) / 1000 / (i + 1)).toFixed(2)} s/frame\n`);
  }
  await sink.close();
  await page.close();
  if (errors.length) console.error(`[${tag}] page errors:\n  ` + errors.join('\n  '));
  return nF / cfg.fps;
}

/** Animated HTML slide (explainer/slides.html): window.slideAt(t) sets the frame for slide time t. */
async function renderSlide(browser, shot, baseDir, outFile, cfg, tag) {
  const [W, H] = cfg.size;
  const page = await browser.newPage({ viewport: { width: Math.round(W / cfg.dpr), height: Math.round(H / cfg.dpr) }, deviceScaleFactor: cfg.dpr });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(baseDir, shot.html)).href + '#s=' + encodeURIComponent(shot.slide));
  await page.waitForFunction(() => window.slideAt && window.slideReady, null, { timeout: 60000 });
  await page.evaluate(() => window.slideReady);
  const nF = Math.max(2, Math.round((shot.dur || 8) * cfg.fps));
  const sink = ffmpegSink(outFile, cfg.fps, cfg.crf);
  for (let i = 0; i < nF; i++) {
    await page.evaluate((t) => window.slideAt(t), i / cfg.fps);
    await sink.write(await page.screenshot({ type: 'jpeg', quality: 93 }));
  }
  await sink.close();
  await page.close();
  if (errors.length) console.error(`[${tag}] page errors:\n  ` + errors.join('\n  '));
  return nF / cfg.fps;
}

/** Title / end card: dark background, big title, subtitle; rendered once and held for `dur` s. */
async function renderCard(browser, card, outFile, cfg, tmp) {
  const [W, H] = cfg.size;
  const esc = (s) => String(s || '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const html = `<!doctype html><meta charset="utf-8"><style>
    html,body{margin:0;height:100%;background:radial-gradient(ellipse at 30% 35%,#26303f 0%,#12161d 70%);color:#fff;
      font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
    .w{position:absolute;left:9%;right:9%;top:50%;transform:translateY(-50%)}
    .bar{width:84px;height:7px;background:#e2701c;border-radius:2px;margin-bottom:26px}
    h1{font-size:${Math.round(H * 0.1)}px;margin:0;font-weight:750;letter-spacing:-1px}
    p{font-size:${Math.round(H * 0.036)}px;margin:18px 0 0;color:#c4ccd8;font-weight:430;line-height:1.35;white-space:pre-line}
    .f{position:absolute;left:9%;bottom:7%;font-size:${Math.round(H * 0.022)}px;color:#7f8a99}
  </style><div class="w"><div class="bar"></div><h1>${esc(card.title)}</h1><p>${esc(card.subtitle)}</p></div>
  <div class="f">${esc(card.footer || '')}</div>`;
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  await page.setContent(html);
  const png = path.join(tmp, path.basename(outFile, '.mp4') + '.png');
  await page.screenshot({ path: png });
  await page.close();
  const dur = card.dur || 3;
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-loop', '1', '-framerate', String(cfg.fps), '-i', png, '-t', String(dur),
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', String(cfg.crf), '-pix_fmt', 'yuv420p', outFile]);
  return dur;
}

/** Join segments with crossfades (xfade); durations in seconds. */
function joinSegments(files, durs, out, cfg) {
  const D = cfg.xfade;
  if (files.length === 1) { fs.copyFileSync(files[0], out); return; }
  const args = ['-y', '-loglevel', 'error'];
  files.forEach((f) => args.push('-i', f));
  const fl = files.map((_, i) => `[${i}:v]fps=${cfg.fps},format=yuv420p,setsar=1,settb=AVTB[s${i}]`);
  let prev = 's0', acc = durs[0];
  for (let i = 1; i < files.length; i++) {
    const o = i === files.length - 1 ? 'vout' : `x${i}`;
    fl.push(`[${prev}][s${i}]xfade=transition=fade:duration=${D}:offset=${(acc - D).toFixed(3)}[${o}]`);
    acc += durs[i] - D;
    prev = o;
  }
  args.push('-filter_complex', fl.join(';'), '-map', '[vout]', '-c:v', 'libx264', '-preset', 'medium', '-crf', String(cfg.crf),
    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-r', String(cfg.fps), out);
  execFileSync('ffmpeg', args, { stdio: 'inherit' });
  return acc;
}

// ------------------------------------------------------------------------------------ auto shot list
const FAMILY = { hall: 'Indoor hall', yard: 'Outdoor yard', site: 'Combined site (hall + yard)' };

/** Build a shot list from the moments in each player. Video time per map ~ (dur - 14) / n. */
async function autoShots(browser, htmls, sbsHtml, o, cfg) {
  const [W, H] = cfg.size;
  const shots = [];
  const perMap = Math.max(12, (o.dur - 6 - (sbsHtml ? 8 : 0)) / Math.max(1, htmls.length));
  for (const h of htmls) {
    const { page } = await openPlayer(browser, h, { rep: 0 }, W, H);
    const info = await page.evaluate(() => {
      const r = window.viewer.replays[0];
      return { meta: r.meta, dt: r.dt, n: r.nFrames, moments: window.viewer.moments(0), agents: r.agents.map((a) => a.type) };
    });
    await page.close();
    const { meta, dt, moments } = info;
    const fam = meta.family || 'hall', mode = (meta.mode || '2.5d').toUpperCase();
    const sub = `PPO self-play policy · ${FAMILY[fam] || fam} · ${mode}`;
    const rel = path.basename(h);
    const used = [];
    const free = (m) => !used.some((u) => Math.min(u.t1, m.t1) - Math.max(u.t0, m.t0) > 0);
    const best = (kinds) => moments.filter((m) => kinds.includes(m.kind) && free(m)).sort((a, b) => b.score - a.score)[0];
    // 1) establishing orbit over the map, sped up
    const est = moments.find((m) => m.kind === 'busy') || { t0: 0, t1: Math.round(10 / dt) };
    const estDur = perMap * 0.28;
    shots.push({ html: rel, rep: 0, t0: +(est.t0 * dt).toFixed(1), t1: +(est.t0 * dt + estDur * 3).toFixed(1), speed: 3,
      caption: FAMILY[fam] || fam, sub: `${mode} simulation · forklifts, AMRs and people · 3x speed`,
      camera: { type: 'overview', from: { az: -55, el: 46 }, to: { az: -20, el: 36 } } });
    // 2) the highest lift (or a trailer load), hero / orbit shot
    const lift = best(['high_lift', 'trailer']);
    if (lift) {
      used.push(lift);
      const span = (lift.t1 - lift.t0) * dt, vid = perMap * 0.42, speed = Math.max(1, Math.min(4, span / vid));
      shots.push({ html: rel, rep: 0, t0: +(lift.t0 * dt).toFixed(1), t1: +(lift.t0 * dt + vid * speed).toFixed(1), speed: +speed.toFixed(2),
        caption: lift.label, sub: `${sub}${speed > 1.05 ? ` · ${speed.toFixed(1)}x` : ''}`,
        camera: { type: 'shot', kind: lift.kind === 'trailer' ? 'orbit' : 'hero', agent: lift.agent } });
    }
    // 3) a person crossing near a vehicle, side tracking shot near real time
    const ped = best(['ped_crossing']) || best(['amr_pick']);
    if (ped) {
      used.push(ped);
      const vid = perMap * 0.3, speed = 1.5;
      const mid = ((ped.t0 + ped.t1) / 2) * dt, half = (vid * speed) / 2;
      shots.push({ html: rel, rep: 0, t0: +Math.max(0, mid - half).toFixed(1), t1: +(Math.max(0, mid - half) + vid * speed).toFixed(1), speed,
        caption: ped.label, sub: `${sub} · ${speed}x`, camera: { type: 'shot', kind: 'dolly', agent: ped.agent, ...(ped.other >= 0 ? { other: ped.other } : {}) } });
    }
  }
  if (sbsHtml) {
    shots.push({ html: path.basename(sbsHtml), rep: 0, sbs: true, t0: 20, t1: 20 + 8 * 8, speed: 8,
      caption: 'Same map, same seed: PPO policy (left) vs fleet-manager baseline (right)', sub: 'Orders delivered and collisions counted live · 8x speed',
      camera: { type: 'overview', from: { az: -40, el: 52 }, to: { az: -25, el: 48 } } });
  }
  return {
    size: `${cfg.size[0]}x${cfg.size[1]}`, fps: cfg.fps, xfade: cfg.xfade, crf: cfg.crf,
    title: { title: 'GigaLogistics', subtitle: 'Self-play reinforcement learning for mixed intralogistics traffic\nautonomous forklifts · AMRs · people on foot', dur: 3.2 },
    end: { title: 'GigaLogistics', subtitle: 'One shared PPO policy drives every robot.\nBenchmarked against safety-field, Nav2-DWB-style and fleet-manager baselines.', dur: 3.2 },
    shots,
  };
}

// ------------------------------------------------------------------------------------ main
async function main() {
  const o = parseArgs(process.argv.slice(2));
  let list, baseDir;
  const browser0 = await chromium.launch(LAUNCH);
  const defaults = { size: [1280, 720], fps: 30, xfade: 0.6, crf: 23 };
  if (o.auto) {
    const htmls = o.html.split(',').filter(Boolean).map((h) => path.resolve(h));
    if (!htmls.length) throw new Error('--auto needs --html a.html,b.html');
    const dirs = new Set([...htmls, ...(o.sbs ? [path.resolve(o.sbs)] : [])].map((h) => path.dirname(h)));
    if (dirs.size > 1) throw new Error('--auto: all players must be in one folder');
    baseDir = [...dirs][0];
    list = await autoShots(browser0, htmls, o.sbs ? path.resolve(o.sbs) : null, o, defaults);
    const jf = o.out.replace(/\.mp4$/, '') + '.shots.json';
    // html paths in the written list are relative to the JSON file
    const rel = path.relative(path.dirname(path.resolve(jf)), baseDir);
    const out = { ...list, shots: list.shots.map((s) => ({ ...s, html: path.join(rel, s.html) })) };
    fs.writeFileSync(jf, JSON.stringify(out, null, 1));
    console.error(`wrote ${jf} (${list.shots.length} shots)`);
  } else {
    list = JSON.parse(fs.readFileSync(o.shots, 'utf8'));
    baseDir = path.dirname(path.resolve(o.shots));
  }
  const cfg = {
    size: (o.size || list.size || '1280x720').split('x').map(Number), fps: list.fps || 30,
    dpr: +(o.dpr || list.dpr || 1),
    xfade: list.xfade ?? 0.6, crf: list.crf || 23,
  };
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'reel-'));
  const t0 = Date.now();

  // segments in order: title, shots..., end
  const segs = [];
  if (list.title) segs.push({ card: list.title });
  list.shots.forEach((s) => segs.push(s.type === 'card' ? { card: s } : { shot: s }));
  if (list.end) segs.push({ card: list.end });
  segs.forEach((s, i) => { s.file = path.join(tmp, `seg_${String(i).padStart(2, '0')}.mp4`); });

  for (const s of segs) if (s.card) s.dur = await renderCard(browser0, s.card, s.file, cfg, tmp);
  await browser0.close();

  // shots in parallel, one browser per worker (software GL uses several threads per browser)
  const queue = segs.filter((s) => s.shot);
  const workers = Array.from({ length: Math.min(o.jobs, queue.length) }, async (_, w) => {
    const br = await chromium.launch(LAUNCH);
    while (queue.length) {
      const s = queue.shift();
      const k = segs.indexOf(s);
      s.dur = s.shot.type === 'slide' ? await renderSlide(br, s.shot, baseDir, s.file, cfg, `slide ${k}`)
        : await renderShot(br, s.shot, baseDir, s.file, cfg, `shot ${k}`);
    }
    await br.close();
  });
  await Promise.all(workers);

  const total = joinSegments(segs.map((s) => s.file), segs.map((s) => s.dur), o.out, cfg);
  console.error(`wrote ${o.out} (${segs.length} segments, ${(total ?? segs[0].dur).toFixed(1)} s video, ${((Date.now() - t0) / 1000).toFixed(0)} s render)`);
  if (o.keep) console.error(`segments kept in ${tmp}`);
  else fs.rmSync(tmp, { recursive: true, force: true });
}

main().catch((e) => { console.error(e); process.exit(1); });
