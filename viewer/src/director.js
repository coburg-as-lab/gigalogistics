// Camera director: finds interesting moments in a replay and turns them into camera shots.
//
// Everything here is a pure function of (replay, step), so a video rendered frame by frame
// (render_video.mjs --cam tour, showreel.mjs) is deterministic and matches interactive playback.
//
// Coordinates: poses are [x, h, y] = map x, height, map y, which is also three.js (X, Y, Z) order.
//
//   findMoments(rep)                       -> [{t0, t1, agent, other, kind, score, label}]  (steps)
//   shotPose(rep, shot, step, aspect)      -> {pos, target, fov, agent}
//   tourPlan(rep)                          -> [shot, ...]  (one per TOUR_SHOT seconds of sim time)
//   tourCamera(rep, step, states, aspect)  -> {pos, target, fov, agent, shot}
//
// A shot is {s0, s1, kind, agent, az, el, dist, fov, clr}: kind one of 'orbit', 'dolly', 'hero',
// 'crane', 'overview'; az (deg) is relative to the agent's heading at s0 (0 = behind it, 90 = its
// left side); el (deg) elevation, dist (m) camera distance. `clr` = clearance fix chosen at plan time.
// h0 = reference heading (rad), by default the agent's heading at step hRef (default: mid-shot).

import { F, nearestStation } from './replay.js';

export const TOUR_SHOT = 8; // s of sim time per tour shot
const RESPAWN = 2.0; // m per step above which an agent has jumped (respawn)
const D2R = Math.PI / 180;

const smooth = (u) => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); };
const lerp = (a, b, u) => a + (b - a) * u;
/** Deterministic hash -> [0, 1). */
function hash01(a, b = 0) {
  let h = (Math.imul(a + 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x7f4a7c15, 0xc2b2ae35)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b) >>> 0;
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
}

// ------------------------------------------------------------------------------------ moments

/** Contiguous runs where pred(t) holds for agent i: [[t0, t1], ...] (t1 exclusive). */
function runs(rep, i, pred, minLen = 1) {
  const out = [];
  let s = -1;
  for (let t = 0; t <= rep.nFrames; t++) {
    const on = t < rep.nFrames && rep.frames[t][i] && pred(rep.frames[t][i], t);
    if (on && s < 0) s = t;
    else if (!on && s >= 0) { if (t - s >= minLen) out.push([s, t]); s = -1; }
  }
  return out;
}

/** Does agent i jump (respawn) anywhere in [t0, t1)? */
function jumps(rep, i, t0, t1) {
  for (let t = Math.max(1, t0); t < Math.min(rep.nFrames, t1); t++) {
    const a = rep.frames[t - 1][i], b = rep.frames[t][i];
    if (a && b && Math.hypot(b[0] - a[0], b[1] - a[1]) > RESPAWN) return true;
  }
  return false;
}

const _momCache = new WeakMap();

/** Interesting moments of a replay, sorted by t0 (steps). Cached per replay. */
export function findMoments(rep) {
  if (_momCache.has(rep)) return _momCache.get(rep);
  const n = rep.nFrames, sec = 1 / rep.dt;
  const clampT = (t) => Math.max(0, Math.min(n - 1, Math.round(t)));
  const out = [];
  const push = (m) => {
    m.t0 = clampT(m.t0); m.t1 = clampT(m.t1);
    if (m.t1 - m.t0 >= 2 * sec) out.push(m);
  };

  rep.agents.forEach((a, i) => {
    if (a.type === 'forklift') {
      for (const [s, e] of runs(rep, i, (r) => r[F.HANDLING] > 0, 2)) {
        let fz = 0;
        for (let t = s; t < e; t++) fz = Math.max(fz, rep.frames[t][i][F.FZ], rep.frames[t][i][F.TZ]);
        const r = rep.frames[s][i];
        const st = nearestStation(rep.map, r[F.TX], r[F.TY], 3.0);
        const what = r[F.PHASE] ? 'drop' : 'pick';
        if (st && st[2] === 2) {
          push({ t0: s - 5 * sec, t1: e + 3 * sec, agent: i, kind: 'trailer', score: 3 + fz * 0.3,
            label: `Forklift #${a.id} ${what} at a trailer` });
        } else if (fz > 2) {
          push({ t0: s - 5 * sec, t1: e + 3 * sec, agent: i, kind: 'high_lift', score: 2 + fz,
            label: `Forklift #${a.id} ${what} at ${fz.toFixed(1)} m` });
        }
      }
    } else if (a.type === 'amr') {
      for (const [s, e] of runs(rep, i, (r) => r[F.HANDLING] > 0, 2)) {
        const what = rep.frames[s][i][F.PHASE] ? 'drop' : 'pick';
        push({ t0: s - 4 * sec, t1: e + 3 * sec, agent: i, kind: 'amr_pick', score: 1.2, label: `AMR #${a.id} ${what}` });
      }
    }
  });

  // pedestrians close to moving vehicles (sampled every 2 steps, merged into runs per pair)
  const peds = [], veh = [];
  rep.agents.forEach((a, i) => (a.type === 'ped' ? peds : veh).push(i));
  for (const p of peds) {
    let cur = null;
    const flush = () => {
      if (cur && cur.t1 - cur.t0 >= 2 && !jumps(rep, cur.agent, cur.t0, cur.t1)) {
        const va = rep.agents[cur.agent];
        push({ t0: cur.t0 - 4 * sec, t1: cur.t1 + 3 * sec, agent: cur.agent, other: p, kind: 'ped_crossing',
          score: (va.type === 'forklift' ? 2.4 : 1.6) + Math.max(0, 3 - cur.dmin) * 0.5, label: `Person crossing near ${va.type === 'forklift' ? 'a forklift' : 'an AMR'}` });
      }
      cur = null;
    };
    for (let t = 0; t < n; t += 2) {
      const pr = rep.frames[t][p];
      let best = -1, bd = 3.0;
      for (const v of veh) {
        const r = rep.frames[t][v];
        if (!r || Math.abs(r[F.V]) < 0.4) continue;
        const d = Math.hypot(r[0] - pr[0], r[1] - pr[1]);
        if (d < bd) { bd = d; best = v; }
      }
      if (best >= 0 && cur && cur.agent === best && t - cur.t1 <= 4) { cur.t1 = t; cur.dmin = Math.min(cur.dmin, bd); }
      else if (best >= 0) { flush(); cur = { t0: t, t1: t, agent: best, dmin: bd }; }
      else if (cur && t - cur.t1 > 4) flush();
    }
    flush();
  }

  // busy windows: most agents moving, 8 s, best 3 non-overlapping
  const W = Math.round(8 * sec), moving = new Float32Array(n);
  for (let t = 0; t < n; t++) for (const r of rep.frames[t]) if (r && Math.abs(r[F.V]) > 0.3) moving[t]++;
  const cands = [];
  for (let t = 0; t + W < n; t += Math.round(sec)) {
    let s = 0;
    for (let k = t; k < t + W; k++) s += moving[k];
    cands.push([s / W, t]);
  }
  cands.sort((a, b) => b[0] - a[0]);
  const busy = [];
  for (const [m, t] of cands) {
    if (busy.length >= 3) break;
    if (busy.some((b) => Math.abs(b - t) < W)) continue;
    busy.push(t);
    push({ t0: t, t1: t + W, agent: -1, kind: 'busy', score: 1 + m / Math.max(1, rep.agents.length), label: `${Math.round(m)} robots and people moving` });
  }

  // merge overlapping moments of the same kind and agent
  out.sort((a, b) => a.t0 - b.t0 || b.score - a.score);
  const merged = [];
  for (const m of out) {
    const q = merged.find((o) => o.kind === m.kind && o.agent === m.agent && m.t0 <= o.t1);
    if (q) { q.t1 = Math.max(q.t1, m.t1); if (m.score > q.score) { q.score = m.score; q.label = m.label; } }
    else merged.push({ ...m });
  }
  _momCache.set(rep, merged);
  return merged;
}

// ------------------------------------------------------------------------------------ occlusion grid

const CELL = 0.5;
const _gridCache = new WeakMap();

/** 2D grid of vertical spans [zb, zt] of solid scenery (walls, racks, trailers, stacks, overheads). */
function occGrid(rep) {
  if (_gridCache.has(rep)) return _gridCache.get(rep);
  const m = rep.map;
  const nx = Math.ceil(m.width / CELL) + 1, ny = Math.ceil(m.height / CELL) + 1;
  const cells = new Array(nx * ny);
  const add = (x0, y0, x1, y1, zb, zt) => {
    const i0 = Math.max(0, Math.floor(x0 / CELL)), i1 = Math.min(nx - 1, Math.floor(x1 / CELL));
    const j0 = Math.max(0, Math.floor(y0 / CELL)), j1 = Math.min(ny - 1, Math.floor(y1 / CELL));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) (cells[j * nx + i] ||= []).push(zb, zt);
  };
  for (const r of m.rects) add(r[0], r[1], r[2], r[3], r[5] || 0, r[6]);
  for (const r of m.racks) add(r[0], r[1], r[2], r[3], 0, r[4][r[4].length - 1] + 1.4);
  const g = { nx, ny, cells, w: m.width, h: m.height };
  _gridCache.set(rep, g);
  return g;
}

/** Fraction of the segment camera -> target (excluding the last 1.5 m) that is inside scenery. */
function blocked(g, pos, tgt) {
  const dx = tgt[0] - pos[0], dh = tgt[1] - pos[1], dy = tgt[2] - pos[2];
  const L = Math.hypot(dx, dh, dy);
  const nS = Math.max(2, Math.ceil(L / 0.22)); // < CELL so thin walls are not skipped
  const end = Math.max(0, 1 - 1.5 / Math.max(L, 1e-3));
  let hit = 0;
  for (let k = 0; k <= nS; k++) {
    const u = (k / nS) * end;
    const x = pos[0] + dx * u, h = pos[1] + dh * u, y = pos[2] + dy * u;
    const i = Math.floor(x / CELL), j = Math.floor(y / CELL);
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) continue;
    const c = g.cells[j * g.nx + i];
    if (!c) continue;
    for (let q = 0; q < c.length; q += 2) if (h >= c[q] - 0.1 && h <= c[q + 1] + 0.3) { hit += k === 0 ? 4 : 1; break; }
  }
  return hit / (nS + 1);
}

// ------------------------------------------------------------------------------------ shots

/** Smoothed agent position (+ heading) at fractional step s: mean over +-1.2 s, ignoring respawns. */
function agentAt(rep, i, s) {
  const c = rep.sample(i, s);
  let x = 0, y = 0, w = 0;
  for (let d = -6; d <= 6; d += 2) {
    const q = rep.sample(i, s + d);
    if (Math.hypot(q.x - c.x, q.y - c.y) > 4) continue;
    const k = 1 - Math.abs(d) / 8;
    x += q.x * k; y += q.y * k; w += k;
  }
  return { x: x / w, y: y / w, h: c.h, fz: c.fz, type: rep.agents[i].type };
}

function mapInfo(rep) {
  const m = rep.map;
  return { cx: m.width / 2, cy: m.height / 2, R: Math.hypot(m.width, m.height) / 2 };
}

/** Height (m) the camera looks at for an agent: forklifts follow their forks when lifting high. */
function lookHeight(a) {
  if (a.type === 'forklift') return Math.max(1.1, Math.min(4, 0.7 + a.fz * 0.6));
  return a.type === 'ped' ? 1.1 : 0.6;
}

/**
 * Camera pose of `shot` at fractional step `step` (u = progress through the shot, eased).
 * Returns {pos, target, fov, agent}.
 */
export function shotPose(rep, shot, step, aspect = 16 / 9) {
  const span = Math.max(1, shot.s1 - shot.s0);
  const u = Math.max(0, Math.min(1, (step - shot.s0) / span)), e = smooth(u);
  const mi = mapInfo(rep);
  const clr = shot.clr || { dist: 1, el: 0, az: 0 };
  // overview distance that fits the map at this aspect
  const fov0 = 50, vfit = mi.R / Math.sin((fov0 / 2) * D2R);
  const ovDist = (aspect < 1.3 ? vfit * 1.25 : vfit) * 0.62 + 4;

  if (shot.kind === 'overview' || shot.agent < 0) {
    const az = (shot.az + e * 24) * D2R, el = (shot.el ?? 38) * D2R, d = (shot.dist || ovDist) * lerp(1.04, 0.94, e);
    const tgt = [mi.cx, 0, mi.cy];
    return { pos: [tgt[0] + Math.sin(az) * Math.cos(el) * d, Math.sin(el) * d, tgt[2] + Math.cos(az) * Math.cos(el) * d], target: tgt, fov: fov0, agent: -1 };
  }

  const a = agentAt(rep, shot.agent, step);
  const a0 = shot.h0 ?? rep.sample(shot.agent, shot.s0).h; // reference heading (see makeShot)
  let az = shot.az, el = shot.el, dist = shot.dist, fov = shot.fov || 50;
  let tgt = [a.x, lookHeight(a), a.y];
  if (a.type === 'forklift') dist *= 1 + Math.max(0, a.fz - 1.5) * 0.12; // pull back as the forks go up
  if (shot.other >= 0 && shot.other !== undefined && shot.kind !== 'crane') {
    // two subjects (person + vehicle): aim between them and back off far enough to keep both in frame
    const b = agentAt(rep, shot.other, step);
    if (Math.hypot(b.x - a.x, b.y - a.y) < 14) {
      const sep = Math.hypot(b.x - a.x, b.y - a.y);
      tgt = [(a.x * 0.6 + b.x * 0.4), Math.max(1.0, tgt[1] * 0.8), (a.y * 0.6 + b.y * 0.4)];
      dist = Math.max(dist, sep * 1.25 + 3.5);
    }
  }
  switch (shot.kind) {
    case 'orbit': az += lerp(-25, 25, e); dist *= lerp(1.08, 0.92, e); break;
    case 'dolly': az += lerp(-12, 12, e); break; // side tracking: nearly fixed relative offset
    case 'hero': az += lerp(15, -15, e); dist *= lerp(1.1, 0.85, e); el += lerp(0, 4, e); break;
    case 'crane': {
      // start close and low on the agent, rise and pull back to a map overview
      const k = smooth(u * 1.15 - 0.1);
      dist = lerp(dist, ovDist * 0.9, k);
      el = lerp(el, 50, k);
      tgt = [lerp(a.x, mi.cx, k), lerp(tgt[1], 0, k), lerp(a.y, mi.cy, k)];
      break;
    }
    default: break;
  }
  az += clr.az; el += clr.el; dist *= clr.dist;
  dist = Math.max(dist, MIN_DIST[a.type] || 3); // never inside the robot (forklift overhead guard, mast)
  const ang = a0 + Math.PI + az * D2R; // direction from target to camera in the map plane
  const elr = el * D2R;
  const pos = [tgt[0] + Math.cos(ang) * Math.cos(elr) * dist, tgt[1] + Math.sin(elr) * dist, tgt[2] + Math.sin(ang) * Math.cos(elr) * dist];
  pos[1] = Math.max(0.6, pos[1]);
  return { pos, target: tgt, fov, agent: shot.agent };
}

/**
 * Pick a clearance fix for the whole shot (so the camera never jumps mid-shot): try azimuth flips,
 * shorter distances and higher elevations, keep the first set whose line of sight is mostly clear.
 */
function fixClearance(rep, shot, aspect) {
  if (shot.kind === 'overview' || shot.agent < 0) return shot;
  const g = occGrid(rep);
  const tries = [];
  // azimuth offsets first (keep the framing), then closer / higher; aisles usually need +-90 (along the aisle)
  for (const [dist, el] of [[1, 0], [0.8, 8], [0.6, 14], [0.45, 4], [0.36, 10], [1, 24], [0.7, 34], [0.55, 48]]) {
    for (const az of [0, 30, -30, 60, -60, 90, -90, 120, -120, 180]) tries.push({ az, dist, el });
  }
  let best = null, bestCost = Infinity;
  for (const clr of tries) {
    const s = { ...shot, clr };
    let cost = 0, worst = 0;
    for (let k = 0; k <= 6; k++) {
      const p = shotPose(rep, s, lerp(shot.s0, shot.s1, k / 6), aspect);
      const b = Math.min(1, blocked(g, p.pos, p.target) * 3 + nearSolid(g, p.pos) * 0.5);
      cost += b; worst = Math.max(worst, b);
      const m = rep.map; // camera far outside the map is fine; inside a wall is not
      if (p.pos[0] < -15 || p.pos[2] < -15 || p.pos[0] > m.width + 15 || p.pos[2] > m.height + 15) cost += 0.2;
    }
    cost = cost / 7 + worst * 0.5; // one bad moment in a shot is as bad as a mediocre shot
    cost += (Math.abs(clr.az) / 180) * 0.04 + clr.el / 600 + (1 - clr.dist) * 0.03; // prefer small changes
    if (cost < bestCost) { bestCost = cost; best = clr; }
  }
  return { ...shot, clr: best, cost: +bestCost.toFixed(3) };
}

const MIN_DIST = { forklift: 4.2, amr: 2.6, ped: 2.6 };

/** 1 if the camera position is inside or within ~0.6 m of solid scenery at its height, else 0. */
function nearSolid(g, pos) {
  const i0 = Math.floor((pos[0] - 0.6) / CELL), i1 = Math.floor((pos[0] + 0.6) / CELL);
  const j0 = Math.floor((pos[2] - 0.6) / CELL), j1 = Math.floor((pos[2] + 0.6) / CELL);
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) continue;
    const c = g.cells[j * g.nx + i];
    if (!c) continue;
    for (let q = 0; q < c.length; q += 2) if (pos[1] >= c[q] - 0.3 && pos[1] <= c[q + 1] + 0.4) return 1;
  }
  return 0;
}

const SHOT_PARAMS = {
  orbit: { forklift: [28, 26, 9], amr: [30, 32, 7.5], ped: [30, 28, 7] },
  dolly: { forklift: [90, 14, 7.5], amr: [90, 20, 6.5], ped: [90, 16, 6] },
  hero: { forklift: [120, 8, 6.5], amr: [140, 16, 6], ped: [140, 14, 5.5] },
  crane: { forklift: [40, 16, 8], amr: [40, 20, 7], ped: [40, 18, 6.5] },
};

/** Build a shot from a kind and an agent over [s0, s1]. az/el/dist from SHOT_PARAMS unless given. */
export function makeShot(rep, kind, agent, s0, s1, aspect = 16 / 9, extra = {}) {
  const type = agent >= 0 ? rep.agents[agent].type : 'amr';
  const [az, el, dist] = kind === 'overview' ? [-28, 38, 0] : (SHOT_PARAMS[kind] || SHOT_PARAMS.orbit)[type];
  const shot = { s0, s1, kind, agent, az, el, dist, fov: kind === 'hero' ? 42 : 50, ...extra };
  // reference heading: the agent's heading mid-shot (when a forklift has turned to face its rack),
  // frozen for the whole shot so the camera does not swing with every steering correction
  if (agent >= 0 && shot.h0 === undefined) shot.h0 = rep.sample(agent, shot.hRef ?? (s0 + s1) / 2).h;
  return fixClearance(rep, shot, aspect);
}

const _planCache = new WeakMap();

/** Tour plan: one shot per TOUR_SHOT s of sim time, chosen from the moments overlapping it. */
export function tourPlan(rep, aspect = 16 / 9) {
  const key = Math.round(aspect * 100);
  let byAspect = _planCache.get(rep);
  if (!byAspect) _planCache.set(rep, (byAspect = new Map()));
  if (byAspect.has(key)) return byAspect.get(key);
  const L = Math.round(TOUR_SHOT / rep.dt), n = rep.nFrames;
  const moments = findMoments(rep);
  const plan = [];
  let prevAgent = -2, prevKind = '';
  for (let k = 0; k * L < n; k++) {
    const s0 = k * L, s1 = Math.min(n - 1, s0 + L);
    let best = null, bs = 0;
    for (const m of moments) {
      const ov = Math.min(m.t1, s1) - Math.max(m.t0, s0);
      if (ov < L * 0.4 || m.agent < 0 || jumps(rep, m.agent, s0, s1 + 1)) continue;
      const sc = m.score * (ov / L) * (m.agent === prevAgent ? 0.8 : 1) * (0.9 + 0.2 * hash01(k, m.agent));
      if (sc > bs) { bs = sc; best = m; }
    }
    let kind, agent;
    if (k === 0 || !best || k % 5 === 4) {
      // open on the whole map; every 5th shot pulls back (crane from the agent, or a map orbit)
      kind = k === 0 || !best || k % 10 === 9 ? 'overview' : 'crane';
      agent = kind === 'crane' ? best.agent : -1;
    } else {
      agent = best.agent;
      const pool = best.kind === 'high_lift' || best.kind === 'trailer' ? ['hero', 'orbit', 'dolly']
        : best.kind === 'ped_crossing' ? ['dolly', 'orbit', 'hero'] : ['orbit', 'dolly'];
      kind = pool[Math.floor(hash01(k, 7) * pool.length)];
      if (kind === prevKind && agent === prevAgent) kind = pool[(pool.indexOf(kind) + 1) % pool.length];
    }
    const extra = kind === 'overview' ? { az: -28 + k * 9 } : best && best.other >= 0 && kind !== 'crane' ? { other: best.other } : {};
    const shot = makeShot(rep, kind, agent, s0, s1, aspect, extra);
    shot.label = best && agent >= 0 ? best.label : '';
    plan.push(shot);
    prevAgent = agent; prevKind = kind;
  }
  byAspect.set(key, plan);
  return plan;
}

/** Tour camera at fractional step: pure function of (rep, step, aspect). `states` unused (API symmetry). */
export function tourCamera(rep, step, _states, aspect = 16 / 9) {
  const plan = tourPlan(rep, aspect);
  const L = Math.round(TOUR_SHOT / rep.dt);
  const shot = plan[Math.max(0, Math.min(plan.length - 1, Math.floor(step / L)))];
  return { ...shotPose(rep, shot, step, aspect), shot };
}

/**
 * Chase-camera distance for agent i at step: the longest of the candidate distances (<= dist) whose line of
 * sight to the robot is clear, minimised over a +-1 s window so the camera eases in before an obstacle
 * and does not pop. Pure function of (rep, i, step).
 */
export function chaseDistance(rep, i, step, dist, eye) {
  const g = occGrid(rep);
  let best = dist;
  for (let k = -5; k <= 5; k += 2.5) {
    const s = rep.sample(i, Math.max(0, Math.min(rep.nFrames - 1, step + k)));
    const c = Math.cos(s.h), sn = Math.sin(s.h);
    const tgt = [s.x, 1.0, s.y];
    let d = dist;
    for (; d > 1.4; d -= 0.4) {
      const pos = [s.x - c * d, eye, s.y - sn * d];
      if (blocked(g, pos, tgt) < 0.02) break;
    }
    // weight the window centre more: far samples only limit when they are much closer
    const w = 1 - Math.abs(k) / 10;
    best = Math.min(best, d + (dist - d) * (1 - w));
  }
  return Math.max(1.4, best);
}
