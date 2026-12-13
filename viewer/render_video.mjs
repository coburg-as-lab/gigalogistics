#!/usr/bin/env node
// Render a replay viewer HTML (built by build.py) to an mp4 (or a single jpg with --still) using
// headless Chrome (software GL) via Playwright, piping JPEG screenshots into ffmpeg.
//
//   node viewer/render_video.mjs --html viewer/out/sample.html --out out.mp4 \
//        --t0 0 --t1 60 --fps 30 --speed 4 --cam follow --agent 0 --size 1280x720 [--sbs] [--rep 0]
//   node viewer/render_video.mjs --html viewer/out/sample.html --still out.jpg --t0 12 --cam overview
//
// Options: --az/--el/--dist (camera orbit preset, degrees/m; follow: az 0 = behind the robot),
//          --mode 3d|2d, --targets 0|1, --quality (jpeg, 90), --crf 23, --chrome PATH.
// Frame i shows sim time t0 + i * speed / fps (seconds); frames run until t1 (inclusive-ish).

import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import path from 'node:path';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
function loadPlaywright() {
  for (const p of ['playwright', '/opt/node22/lib/node_modules/playwright']) {
    try { return require(p); } catch { /* try next */ }
  }
  throw new Error('playwright not found (npm i -g playwright)');
}

function parseArgs(argv) {
  const o = { fps: 30, speed: 1, t0: 0, t1: null, cam: 'overview', agent: null, size: '1280x720', sbs: false,
    rep: 0, mode: '3d', az: null, el: null, dist: null, targets: null, quality: 90, crf: 23, html: null, out: null, still: null, chrome: null };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i].replace(/^--/, '');
    if (k === 'sbs') { o.sbs = true; continue; }
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for --${k}`);
    o[k] = ['fps', 'speed', 't0', 't1', 'agent', 'rep', 'quality', 'crf', 'az', 'el', 'dist'].includes(k) ? +v : v;
  }
  if (!o.html) throw new Error('--html is required');
  if (!o.out && !o.still) throw new Error('--out (mp4) or --still (jpg) is required');
  return o;
}

async function main() {
  const o = parseArgs(process.argv.slice(2));
  const [W, H] = o.size.split('x').map(Number);
  const { chromium } = loadPlaywright();
  const exe = o.chrome || (fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined);
  const browser = await chromium.launch({
    headless: true,
    executablePath: exe,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
      '--disable-gpu-vsync', '--disable-frame-rate-limit'],
  });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('console', (m) => {
    const t = m.text();
    if ((m.type() === 'error' || m.type() === 'warning') && !/GL Driver Message|GPU stall/.test(t)) errors.push(`[${m.type()}] ${t}`);
  });
  page.on('pageerror', (e) => errors.push(`[pageerror] ${e.message}`));

  const hash = new URLSearchParams({ ui: '0', mode: o.mode, cam: o.cam, rep: String(o.rep), play: '0', sbs: o.sbs ? '1' : '0' });
  if (o.agent !== null && !Number.isNaN(o.agent)) hash.set('agent', String(o.agent));
  if (o.targets !== null) hash.set('targets', String(o.targets));
  const url = pathToFileURL(path.resolve(o.html)).href + '#' + hash.toString();
  await page.goto(url);
  await page.waitForFunction(() => window.viewer && window.viewer.ready, null, { timeout: 120000 });
  const { nFrames, dt } = await page.evaluate(() => ({ nFrames: window.viewer.nFrames, dt: window.viewer.dt }));
  const tMax = (nFrames - 1) * dt;
  // (re)apply the camera now that the layout has its final size
  const view = {};
  for (const k of ['az', 'el', 'dist']) if (o[k] !== null && !Number.isNaN(o[k])) view[k] = o[k];
  await page.evaluate(([cam, agent, t, view]) => {
    window.viewer.setTime(t); // follow presets are relative to the robot pose at t0
    window.viewer.setCamera(cam, agent ?? undefined, view);
  }, [o.cam, Number.isNaN(o.agent) ? null : o.agent, o.t0 / dt, view]);

  const shoot = async (tSec) => {
    await page.evaluate((s) => { window.viewer.setTime(s); window.viewer.render(); }, Math.min(tSec, tMax) / dt);
    return page.screenshot({ type: 'jpeg', quality: o.quality });
  };

  const t0 = Date.now();
  if (o.still) {
    fs.writeFileSync(o.still, await shoot(o.t0));
    console.error(`wrote ${o.still}`);
  } else {
    const t1 = Math.min(o.t1 ?? tMax, tMax);
    const n = Math.max(1, Math.floor(((t1 - o.t0) * o.fps) / o.speed) + 1);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(o.fps),
      '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', String(o.crf), '-pix_fmt', 'yuv420p',
      '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-movflags', '+faststart', o.out], { stdio: ['pipe', 'inherit', 'inherit'] });
    const done = new Promise((res, rej) => ff.on('close', (c) => (c === 0 ? res() : rej(new Error(`ffmpeg exit ${c}`)))));
    for (let i = 0; i < n; i++) {
      const buf = await shoot(o.t0 + (i * o.speed) / o.fps);
      if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
      if (i % 30 === 0) process.stderr.write(`\rframe ${i + 1}/${n}  ${((Date.now() - t0) / 1000 / (i + 1)).toFixed(2)} s/frame `);
    }
    ff.stdin.end();
    await done;
    console.error(`\nwrote ${o.out} (${n} frames, ${((Date.now() - t0) / 1000).toFixed(1)} s)`);
  }
  if (errors.length) console.error('browser console:\n  ' + errors.join('\n  '));
  await browser.close();
}

main().catch((e) => { console.error(e); process.exit(1); });
