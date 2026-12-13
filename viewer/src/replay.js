// Replay loading / normalisation and derived per-step data.
//
// A replay (schema v2, see docs/REPLAY_SCHEMA.md) is turned into a `Replay` object with:
//   - frames padded to 13 numbers (older 11-number frames get tz = fork_z, mast_top = 2.1)
//   - cumulative counters per step (orders delivered = drop events so far, collisions so far)
//   - cumulative travelled distance per agent (drives the pedestrians' leg swing deterministically)
//   - "loose pallets": pallets standing at stations, derived from order / pick / drop events
//   - helpers to sample an interpolated agent state at a fractional step

// Indices into a frame row.
export const F = {
  X: 0, Y: 1, H: 2, V: 3, LOADED: 4, PHASE: 5, TX: 6, TY: 7, COLL: 8, FZ: 9, HANDLING: 10, TZ: 11, MAST: 12,
};

const RESPAWN_DIST = 2.0; // m moved in one frame above which we do not interpolate

/** Shortest signed angle difference b - a. */
export function angDiff(a, b) {
  let d = (b - a) % (2 * Math.PI);
  if (d > Math.PI) d -= 2 * Math.PI;
  if (d < -Math.PI) d += 2 * Math.PI;
  return d;
}

export class Replay {
  constructor(raw, index) {
    this.index = index;
    this.meta = raw.meta || {};
    this.dt = +this.meta.dt || 0.2;
    this.map = normaliseMap(raw.map || {});
    this.agents = (raw.agents || []).map((a, i) => ({ id: a.id ?? i, type: a.type || 'amr' }));
    this.frames = (raw.frames || []).map((fr) => fr.map(padRow));
    if (!this.frames.length) this.frames = [this.agents.map(() => padRow([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))];
    this.nFrames = this.frames.length;
    this.events = (raw.events || []).slice().sort((a, b) => a.t - b.t);
    this.label = replayLabel(this.meta, index);
    this._counters();
    this._distances();
    this.loosePallets = derivePallets(this);
  }

  /** Per-step cumulative counts of drops and collisions (index = step). */
  _counters() {
    const n = this.nFrames;
    const drops = new Int32Array(n), colls = new Int32Array(n);
    const hasCollEvents = this.events.some((e) => e.type === 'collision');
    for (const e of this.events) {
      const t = Math.max(0, Math.min(n - 1, Math.round(e.t)));
      if (e.type === 'drop') drops[t]++;
      if (e.type === 'collision') colls[t]++;
    }
    if (!hasCollEvents) {
      // Fall back to the per-frame collision flags (count agents flagged on each step).
      for (let t = 0; t < n; t++) for (const r of this.frames[t]) if (r[F.COLL]) colls[t]++;
    }
    for (let t = 1; t < n; t++) { drops[t] += drops[t - 1]; colls[t] += colls[t - 1]; }
    this.dropsCum = drops;
    this.collsCum = colls;
  }

  _distances() {
    const nA = this.agents.length;
    this.dist = this.frames.map(() => new Float32Array(nA));
    this.sdist = this.frames.map(() => new Float32Array(nA)); // signed (forward +) distance: wheel spin
    for (let t = 1; t < this.nFrames; t++) {
      const a = this.frames[t - 1], b = this.frames[t];
      for (let i = 0; i < nA; i++) {
        if (!a[i] || !b[i]) continue;
        const dx = b[i][0] - a[i][0], dy = b[i][1] - a[i][1];
        const d = Math.hypot(dx, dy), jump = d > RESPAWN_DIST;
        // turning on the spot also takes steps (0.35 m of gait per radian), so people do not slide round
        const turn = this.agents[i].type === 'ped' && !jump ? Math.abs(angDiff(a[i][2], b[i][2])) * 0.35 : 0;
        this.dist[t][i] = this.dist[t - 1][i] + (jump ? 0 : d) + turn;
        const fwd = dx * Math.cos(a[i][2]) + dy * Math.sin(a[i][2]);
        this.sdist[t][i] = this.sdist[t - 1][i] + (jump ? 0 : fwd);
      }
    }
  }

  /**
   * Smoothed kinematics of agent i around step s (window +-win steps): forward speed v (m/s, signed)
   * and yaw rate w (rad/s). Used for the forklift's rear-wheel steering angle and body lean.
   */
  kinematics(i, s, win = 2) {
    const n = this.nFrames;
    const t0 = Math.max(0, Math.floor(s) - win), t1 = Math.min(n - 1, Math.floor(s) + 1 + win);
    if (t1 <= t0) return { v: 0, w: 0 };
    const a = this.frames[t0][i], b = this.frames[t1][i];
    if (!a || !b) return { v: 0, w: 0 };
    const T = (t1 - t0) * this.dt;
    const sd = this.sdist[t1][i] - this.sdist[t0][i];
    const dh = Math.hypot(b[0] - a[0], b[1] - a[1]) > RESPAWN_DIST * (t1 - t0) ? 0 : angDiff(a[2], b[2]);
    return { v: sd / T, w: dh / T };
  }

  /**
   * Steering angle (rad) of a rear-steered vehicle with wheelbase L: from the smoothed kinematics; when the
   * vehicle stands still, the last angle it had (look back up to 4 s) so wheels do not snap to straight.
   */
  steerAngle(i, s, L) {
    for (let k = 0; k < 20; k++) {
      const st = s - k;
      if (st < 0) break;
      const { v, w } = this.kinematics(i, st);
      if (Math.abs(v) > 0.05 || Math.abs(w) > 0.03) {
        // rear wheel lateral velocity = -L * w; angle relative to forward travel
        let d = Math.atan2(-L * w, Math.abs(v) < 1e-3 ? 0 : Math.abs(v));
        if (v < 0) d = -d;
        return Math.max(-1.4, Math.min(1.4, d));
      }
    }
    return 0;
  }

  clampStep(s) { return Math.max(0, Math.min(this.nFrames - 1, s)); }

  counters(step) {
    const t = Math.floor(this.clampStep(step));
    return { orders: this.dropsCum[t], collisions: this.collsCum[t] };
  }

  /** Was agent i flagged as colliding within `win` steps before `step`? Returns 0..1 freshness. */
  collisionRecency(step, i, win = 8) {
    const t = Math.floor(this.clampStep(step));
    for (let k = 0; k <= win && t - k >= 0; k++) {
      const r = this.frames[t - k][i];
      if (r && r[F.COLL]) return 1 - k / (win + 1);
    }
    return 0;
  }

  /**
   * Interpolated state of agent i at fractional step s. Returns a plain object.
   * Discrete fields (loaded, phase, handling, targets) come from the earlier frame.
   */
  sample(i, s) {
    s = this.clampStep(s);
    const t0 = Math.floor(s), t1 = Math.min(this.nFrames - 1, t0 + 1), u = s - t0;
    const a = this.frames[t0][i], b = this.frames[t1][i] || a;
    let k = u;
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) > RESPAWN_DIST) k = u < 1 ? 0 : 1; // respawn jump
    const lerp = (j) => a[j] + (b[j] - a[j]) * k;
    const d0 = this.dist[t0][i], d1 = this.dist[t1][i];
    return {
      x: lerp(F.X), y: lerp(F.Y), h: a[F.H] + angDiff(a[F.H], b[F.H]) * k,
      v: lerp(F.V), loaded: a[F.LOADED], phase: a[F.PHASE], tx: a[F.TX], ty: a[F.TY], tz: a[F.TZ],
      coll: a[F.COLL], fz: lerp(F.FZ), handling: a[F.HANDLING], mast: lerp(F.MAST),
      fzPrev: a[F.FZ], fzNext: b[F.FZ], dist: d0 + (d1 - d0) * k,
      sdist: this.sdist[t0][i] + (this.sdist[t1][i] - this.sdist[t0][i]) * k,
      time: s * this.dt, step: s, i,
    };
  }
}

function padRow(r) {
  if (!r) return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  if (r.length >= 13) return r;
  const o = r.slice();
  while (o.length < 11) o.push(0);
  o[11] = o[9]; // tz = fork_z
  o[12] = 2.1; // mast_top default
  return o;
}

function normaliseMap(m) {
  return {
    width: +m.width || 50,
    height: +m.height || 50,
    zones: m.zones || [],
    rects: (m.rects || []).map((r) => [r[0], r[1], r[2], r[3], r[4] ?? 1, r[5] ?? 0, r[6] ?? (r[4] === 6 ? 3 : 2.5)]),
    racks: (m.racks || []).map((r) => [r[0], r[1], r[2], r[3], Array.isArray(r[4]) && r[4].length ? r[4] : [0]]),
    stations: (m.stations || []).map((s) => [s[0], s[1], s[2] ?? 1, s[3] ?? 0, s[4] ?? 0]),
  };
}

export function replayLabel(meta, i) {
  const pol = (meta.policy || '').toLowerCase();
  if (meta.title) return meta.title;
  if (pol === 'ppo') return 'PPO self-play';
  if (pol === 'baseline') return 'Baseline';
  return pol ? pol : `Replay ${i + 1}`;
}

/** Nearest station to (x, y) within maxD (m), or null. */
export function nearestStation(map, x, y, maxD = 3.0) {
  let best = null, bd = maxD;
  for (const s of map.stations) {
    const d = Math.hypot(s[0] - x, s[1] - y);
    if (d < bd) { bd = d; best = s; }
  }
  return best;
}

/**
 * Loose pallets standing at stations: [{x, y, z, face, t0, t1, seed}] visible for t0 <= step < t1.
 * - an order's pick location shows a pallet from the order event until the matching pick event
 * - a drop event leaves a pallet that stays until a later pick near it
 * Positions are snapped to the nearest station (events may carry the agent position).
 * Trailer stations (kind 2) put the pallet on the bed (>= 1.2 m).
 */
function derivePallets(rep) {
  const map = rep.map;
  const out = [];
  const place = (x, y, z) => {
    const s = nearestStation(map, x, y, 3.0);
    if (!s) return { x, y, z: z || 0, face: 0 };
    let zz = s[3];
    if (s[2] === 2) zz = Math.max(zz, 1.2);
    return { x: s[0], y: s[1], z: zz, face: s[4], kind: s[2] };
  };
  const same = (p, q) => Math.hypot(p.x - q.x, p.y - q.y) < 0.6 && Math.abs(p.z - q.z) < 0.5;
  const open = []; // pallets currently present (t1 not yet known)
  let seed = 1;
  // The sim logs a forklift's pick / drop event when the whole handling (insert, lift, back out) has finished,
  // but the load changes hands at the frame where the agent's `loaded` flag flips. Move the event to that
  // frame so the pallet never exists twice (carried + still standing) or vanishes during the back-out.
  const loadedAt = (ag, t) => { const r = rep.frames[t] && rep.frames[t][ag]; return r ? +r[F.LOADED] > 0.5 : null; };
  const flipStep = (e) => {
    const want = e.type === 'pick'; // loaded after the flip
    // AMRs log the event one frame before the flag flips, forklifts after the back-out: search back from t+3
    const t1 = Math.min(rep.nFrames - 1, Math.round(e.t) + 3);
    const win = rep.agents[e.agent] && rep.agents[e.agent].type === 'amr' ? 8 : 600;
    for (let t = t1; t > Math.max(0, t1 - win); t--) {
      const a = loadedAt(e.agent, t), b = loadedAt(e.agent, t - 1);
      if (a === null || b === null) break;
      if (a === want && b !== want) return t;
      if (a !== b) break; // the opposite flip comes first: the wanted one belongs to an older handling (e.g. cut off at the episode end)
    }
    return e.t;
  };
  // events name their station (index into map.stations) in newer replays: exact, no guessing from positions
  const stationLoc = (k) => (k != null && map.stations[k] ? [map.stations[k][0], map.stations[k][1], map.stations[k][3]] : null);
  const vehicles = rep.agents.map((a, i) => (a.type === 'forklift' || a.type === 'amr' ? i : -1)).filter((i) => i >= 0);
  const clearFrom = (p, t0) => {
    if (p.z > 0.3) return t0; // rack slots / trailer beds: vehicles never stand on them
    for (let t = Math.max(0, Math.round(t0)); t < rep.nFrames; t++) {
      const fr = rep.frames[t];
      const near = (i) => {
        const r = fr[i];
        if (Math.hypot(r[F.X] - p.x, r[F.Y] - p.y) < 1.4) return true;
        if (rep.agents[i].type !== 'forklift') return false; // forks / load up to 2.4 m ahead of a forklift
        return Math.hypot(r[F.X] + Math.cos(r[F.H]) * 1.8 - p.x, r[F.Y] + Math.sin(r[F.H]) * 1.8 - p.y) < 1.2;
      };
      if (!vehicles.some(near)) return t;
    }
    return rep.nFrames;
  };
  const events = rep.events.map((e) => ((e.type === 'pick' || e.type === 'drop') && e.agent != null ? { ...e, t: flipStep(e) } : e));
  // A handling cut off by the episode end (forklift still backing out, or blocked) never logs its event:
  // add a pick / drop at every unmatched `loaded` flip that happens during a handling at the agent's target.
  for (const ag of rep.agents.map((x, i) => (x.type === 'forklift' ? i : -1)).filter((i) => i >= 0)) {
    for (let t = 1; t < rep.nFrames; t++) {
      const a = loadedAt(ag, t), b = loadedAt(ag, t - 1);
      if (a === b || a === null || b === null) continue;
      const type = a ? 'pick' : 'drop';
      if (events.some((e) => e.agent === ag && e.type === type && Math.abs(e.t - t) <= 3)) continue;
      const r = rep.frames[t - 1][ag];
      if (!(+r[F.HANDLING] > 0.5)) continue;
      const st = nearestStation(map, r[F.TX], r[F.TY], 0.6);
      const k = st ? map.stations.indexOf(st) : -1;
      if (k >= 0) events.push({ t, type, agent: ag, station: k, x: r[F.TX], y: r[F.TY], z: r[F.TZ], synthetic: true });
    }
  }
  // an order is logged in the same frame as the drop/pick that ended the previous one, but that event moves to the
  // `loaded` flip (up to a few frames later): handle the order after it, or a just-dropped pallet looks like a restock
  const key = (e) => e.t + (e.type === 'order' ? 3 : 0);
  events.sort((a, b) => key(a) - key(b));
  for (const e of events) {
    if (e.type === 'order' && Array.isArray(e.pick)) {
      const ps = stationLoc(e.pick_station);
      const p = ps ? place(ps[0], ps[1], ps[2]) : place(e.pick[0], e.pick[1], e.pick[2]);
      if (!open.some((q) => same(p, q))) {
        // a new order's pallet is restocked at its station; show it once no vehicle stands on the spot
        // (the vehicle that just picked there is usually still leaving it)
        const item = { ...p, t0: clearFrom(p, e.t), t1: Infinity, seed: seed++ };
        out.push(item); open.push(item);
      }
    } else if (e.type === 'pick') {
      let loc = stationLoc(e.station) || locateEvent(rep, e);
      const p = place(loc[0], loc[1], loc[2]);
      const k = open.findIndex((q) => same(p, q));
      if (k >= 0) { open[k].t1 = e.t; open.splice(k, 1); }
    } else if (e.type === 'drop') {
      const loc = stationLoc(e.station) || locateEvent(rep, e);
      const p = place(loc[0], loc[1], loc[2]);
      const k = open.findIndex((q) => same(p, q));
      if (k >= 0) { open[k].t1 = e.t; open.splice(k, 1); } // replace a stale one
      const item = { ...p, t0: e.t, t1: Infinity, seed: seed++ };
      out.push(item); open.push(item);
    }
  }
  return out;
}

/** Best guess of where a pick/drop happened: the agent's target at that step, else the event xyz. */
function locateEvent(rep, e) {
  const t = Math.max(0, Math.min(rep.nFrames - 1, Math.round(e.t) - 1));
  const r = rep.frames[t] && rep.frames[t][e.agent];
  if (r && (r[F.TX] || r[F.TY])) {
    const ex = e.x ?? r[F.TX], ey = e.y ?? r[F.TY];
    // Prefer the target if the event position is the agent body position (a few m away).
    if (Math.hypot(ex - r[F.TX], ey - r[F.TY]) < 3.5) return [r[F.TX], r[F.TY], r[F.TZ]];
  }
  return [e.x ?? 0, e.y ?? 0, e.z ?? 0];
}
