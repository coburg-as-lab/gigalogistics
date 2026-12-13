#!/usr/bin/env node
// Fork audit: flags frames where a forklift's drawn tines (or its carried load) pass through drawn solid geometry
// (rack uprights / beams, stored pallets and block stacks, loose pallets at stations, trailers, walls ...).
//
//   node viewer/audit_forks.mjs player.html [more.html ...] [--every 1] [--tol 0.01] [--deep 0.05] [--json out.json] [--bodies 1]
//
// --bodies 1: vehicle audit. Also checks forklift bodies (sim footprint up to the guard), AMR bodies and AMR loads
// against the same solids (parts 'body', 'amr', 'amr_load'); a vehicle handling a station may enter that
// station's own pallet (AMR lift-under).
//
// Hits up to `deep` (5 cm) are reported as touches (grid resolution of the sim's static collision check);
// deeper ones as "through" (tines / load visibly inside a rack, pallet, trailer ...). Exit code 1 if any "through".
//
// Runs the built player headless and calls window.viewer.auditForks(replay, step) for every replay and step:
// sample points inside the tine boxes (and the carried pallet + carton) are tested against the solid boxes that
// scene3d.buildStatic drew (same geometry as on screen). A "hit" = a sample point more than `tol` metres inside.
// Pallet pockets are modelled (bottom boards, block rows, top deck), so tines inside a pocket are not hits.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
function loadPlaywright() {
  for (const p of ['playwright', '/opt/node22/lib/node_modules/playwright']) {
    try { return require(p); } catch { /* try next */ }
  }
  throw new Error('playwright not found (npm i -g playwright)');
}
const { chromium } = loadPlaywright();

const args = process.argv.slice(2);
const opt = { every: 1, tol: 0.01, deep: 0.05, json: null, bodies: 0 };
const files = [];
for (let i = 0; i < args.length; i++) {
  if (args[i].startsWith('--')) opt[args[i].slice(2)] = args[++i];
  else files.push(args[i]);
}
if (!files.length) { console.error('usage: node viewer/audit_forks.mjs player.html [...] [--every 1] [--tol 0.01] [--json out.json]'); process.exit(2); }

const browser = await chromium.launch({
  headless: true,
  executablePath: fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined,
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
const report = [];
for (const f of files) {
  const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
  page.on('pageerror', (e) => console.error('pageerror', e.message));
  await page.goto(pathToFileURL(path.resolve(f)).href + '#ui=0&play=0&info=0&sel=0');
  await page.waitForFunction(() => window.viewer && window.viewer.ready, null, { timeout: 120000 });
  const res = await page.evaluate(({ every, tol, deep, bodies }) => {
    const v = window.viewer, out = [];
    for (let ri = 0; ri < v.nReplays; ri++) {
      const r = window.REPLAYS[ri];
      const nF = r.frames.length;
      const types = r.agents.map((a) => a.type);
      const nFork = types.filter((t) => t === 'forklift' || (bodies && t === 'amr')).length;
      const byLabel = {}, frames = new Set(), deepFrames = new Set(), worst = [];
      for (let st = 0; st < nF; st += every) {
        const hits = v.auditForks(ri, st, tol, bodies);
        for (const h of hits) {
          const key = h.part + ' -> ' + h.label.split(':')[0];
          const b = byLabel[key] || (byLabel[key] = { frames: 0, through: 0, maxDepth: 0, _last: -1, _lastD: -1 });
          if (b._last !== st) { b.frames++; b._last = st; }
          if (h.depth > deep && b._lastD !== st) { b.through++; b._lastD = st; deepFrames.add(st); }
          b.maxDepth = Math.max(b.maxDepth, h.depth);
          frames.add(st);
          worst.push({ t: +(st * (r.dt || 0.2)).toFixed(1), step: st, ...h });
        }
      }
      for (const b of Object.values(byLabel)) { delete b._last; delete b._lastD; }
      // "through" episodes: consecutive steps with the same agent / part / kind of solid
      const eps = [], open = new Map();
      for (const w of worst.filter((x) => x.depth > deep).sort((a, b) => a.step - b.step)) {
        const kind = w.label.split(':')[0], key = `${w.agent}|${w.part}|${kind}`, last = open.get(key);
        if (last && w.step - last.step1 <= 3) {
          last.step1 = w.step; if (w.depth > last.depth) { last.depth = w.depth; last.at = w.at; last.worstStep = w.step; }
        } else {
          const e = { agent: w.agent, part: w.part, kind, step0: w.step, step1: w.step, depth: w.depth, at: w.at, worstStep: w.step };
          eps.push(e); open.set(key, e);
        }
      }
      eps.sort((a, b) => a.agent - b.agent || a.step0 - b.step0);
      worst.sort((a, b) => b.depth - a.depth);
      out.push({ replay: ri, title: (r.meta && r.meta.title) || r.title || '', steps: Math.ceil(nF / every), forklifts: nFork,
        forkliftSteps: Math.ceil(nF / every) * nFork, framesWithHits: frames.size, framesThrough: deepFrames.size, byLabel, episodes: eps, worst: worst.slice(0, 12) });
    }
    return out;
  }, { every: +opt.every, tol: +opt.tol, deep: +opt.deep, bodies: !!+opt.bodies });
  for (const r of res) {
    console.log(`${path.basename(f)} replay ${r.replay} (${r.title}): ${r.steps} steps x ${r.forklifts} ${opt.bodies ? 'vehicles' : 'forklifts'} -> ` +
      `${r.framesThrough} steps with ${opt.bodies ? 'a vehicle, tines or load' : 'tines/load'} through solid (> ${opt.deep} m), ${r.framesWithHits} incl. touches`);
    for (const [k, b] of Object.entries(r.byLabel)) console.log(`   ${k.padEnd(20)} through ${String(b.through).padStart(5)} steps, touch-or-through ${String(b.frames).padStart(5)}, max depth ${b.maxDepth.toFixed(2)} m`);
    for (const e of r.episodes) console.log(`   through: agent ${e.agent} ${e.part} in ${e.kind} steps ${e.step0}-${e.step1} ` +
      `(max ${e.depth} m at step ${e.worstStep}, solid centred at ${JSON.stringify(e.at)})`);
    report.push({ file: path.basename(f), ...r });
  }
  await page.close();
}
await browser.close();
const through = report.reduce((a, r) => a + r.framesThrough, 0);
console.log(`TOTAL: ${through} replay steps with tines or load through solid geometry (> ${opt.deep} m)`);
if (opt.json) fs.writeFileSync(opt.json, JSON.stringify(report, null, 1));
process.exit(through > 0 ? 1 : 0);
