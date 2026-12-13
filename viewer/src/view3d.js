// One 3D "pane": scene for a single replay (static map + agents + loose pallets + overlays).
// The WebGL renderer and the camera rig are shared and live in main.js.

import * as THREE from 'three';
import { buildStatic, LoadInstances, loadColliders } from './scene3d.js';
import { makeAgent, makeRing } from './agents3d.js';

export const SKY = '#e9e6e0';

export class View3D {
  constructor(rep) {
    this.rep = rep;
    const map = rep.map;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(SKY);
    const D = Math.max(map.width, map.height);
    this.scene.fog = new THREE.Fog(SKY, D * 1.1 + 40, D * 3 + 160);
    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, D * 6 + 500);

    // lights: warm hemisphere + sun with shadow map
    this.scene.add(new THREE.HemisphereLight('#fffaf2', '#b3aa9c', 1.55));
    const sun = new THREE.DirectionalLight('#fff4e6', 1.7);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.03;
    this.sun = sun;
    this.scene.add(sun, sun.target);
    this.sunDir = new THREE.Vector3(-0.45, 1.0, -0.3).normalize();
    this.shadowFocus(new THREE.Vector3(map.width / 2, 0, map.height / 2), true);

    this.staticGroup = new THREE.Group();
    this.scene.add(this.staticGroup);
    this.colliders = buildStatic(map, this.staticGroup).colliders;

    // loose pallets (event driven): rebuilt every update from rep.loosePallets
    this.loose = new LoadInstances(rep.loosePallets.length + 1, true);
    this.scene.add(this.loose.group);

    // agents
    this.agents = rep.agents.map((a, i) => {
      const m = makeAgent(a.type, i);
      this.scene.add(m.group);
      const coll = makeRing('#e53935', m.radius + 0.15, m.radius + 0.35);
      coll.visible = false;
      this.scene.add(coll);
      return { ...m, type: a.type, coll };
    });
    this.pickables = this.agents.flatMap((a) => a.pick);

    // overview markers: constant-size dots above each agent (forklift orange, AMR blue, person green),
    // faded in when the camera is far away so robots stay readable in wide shots
    const dotTex = {};
    const dot = (col) => dotTex[col] || (dotTex[col] = markerTexture(col));
    this.markers = this.agents.map((a) => {
      const col = a.type === 'forklift' ? '#e2701c' : a.type === 'ped' ? '#3faa3a' : '#2f62d4';
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: dot(col), sizeAttenuation: false, depthTest: false, transparent: true }));
      sp.renderOrder = 10;
      sp.visible = false;
      this.scene.add(sp);
      return sp;
    });
    this.selRing = makeRing('#2f6fe4', 1, 1.15);
    this.scene.add(this.selRing);

    // target lines (one segment per agent)
    const n = Math.max(1, rep.agents.length);
    this.tgtPos = new Float32Array(n * 6);
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.BufferAttribute(this.tgtPos, 3));
    this.tgtLines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: '#3a3a3a', transparent: true, opacity: 0.45 }));
    this.tgtLines.frustumCulled = false;
    this.scene.add(this.tgtLines);
    this.states = [];
  }

  /**
   * Fork audit at fractional step s (after update): samples points inside every forklift's drawn tines (and the
   * carried load) and returns the solid drawn boxes they enter (racks, stored / loose pallets, trailers, walls ...).
   * Returns [{agent, part, label, n, depth}] (n = sample points inside, depth = deepest penetration in m).
   * bodies = true also checks forklift bodies, AMR bodies and AMR loads (parts 'body', 'amr', 'amr_load').
   */
  auditForks(s, tol = 0.01, bodies = false) {
    if (!this._cgrid) { // 1 m bucket grid over the static colliders
      this._cgrid = new Map();
      this.colliders.forEach((c, k) => {
        for (let gx = Math.floor(c[0]); gx <= Math.floor(c[2]); gx++) for (let gy = Math.floor(c[1]); gy <= Math.floor(c[3]); gy++) {
          const key = gx * 100003 + gy; let l = this._cgrid.get(key); if (!l) this._cgrid.set(key, (l = [])); l.push(k);
        }
      });
    }
    const st = Math.floor(this.rep.clampStep(s));
    const loose = [];
    for (const p of this.rep.loosePallets) if (st >= p.t0 && st < p.t1) loadColliders(loose, p.x, p.y, p.z, -p.face, 1.0, 1.1, 0.75, 'loose');
    const out = [];
    const v = new THREE.Vector3();
    this.agents.forEach((a, i) => {
      const parts = bodies && a.solidParts ? a.solidParts() : a.forkParts ? a.forkParts() : null;
      if (!parts) return;
      a.group.updateMatrixWorld(true);
      // a vehicle handling a station may enter that station's own pallet (AMR lift-under, forks in the pockets)
      const s1 = this.states[i];
      // (an AMR drives under the pallet of its target station before handling starts as well)
      const own = s1 && (s1.handling || a.type === 'amr') ? [s1.tx, s1.ty] : null;
      // ... and leaves from under the pallet it has just set down or picked up (lift-under)
      const prev = a.type === 'amr' ? this._lastStation(i, st) : null;
      for (const part of parts) {
        const hits = new Map();
        const stp = part.step || 0.05;
        for (const [cx, cy, cz, sx, sy, sz] of part.boxes) {
          const nx = Math.max(2, Math.ceil(sx / stp)), ny = part.step ? Math.max(2, Math.ceil(sy / 0.25)) : 2, nz = Math.max(3, Math.ceil(sz / stp));
          for (let ix = 0; ix < nx; ix++) for (let iy = 0; iy < ny; iy++) for (let iz = 0; iz < nz; iz++) {
            v.set(cx - sx / 2 + (sx * (ix + 0.5)) / nx, cy - sy / 2 + (sy * (iy + 0.5)) / ny, cz - sz / 2 + (sz * (iz + 0.5)) / nz);
            v.applyMatrix4(part.obj.matrixWorld);
            const px = v.x, py = v.z, pz = v.y; // map coords
            const test = (c) => {
              const d = Math.min(px - c[0], c[2] - px, py - c[1], c[3] - py, pz - c[4], c[5] - pz);
              if (d > tol) {
                const h = hits.get(c[6]) || { n: 0, depth: 0, at: null }; h.n++;
                if (d > h.depth) { h.depth = d; h.at = [+((c[0] + c[2]) / 2).toFixed(2), +((c[1] + c[3]) / 2).toFixed(2), +c[4].toFixed(2)]; }
                hits.set(c[6], h);
              }
            };
            const l = this._cgrid.get(Math.floor(px) * 100003 + Math.floor(py));
            if (l) for (const k of l) test(this.colliders[k]);
            for (const c of loose) {
              const cx = (c[0] + c[2]) / 2, cy = (c[1] + c[3]) / 2;
              if (own && (part.label === 'amr' || (part.label === 'body' && s1.handling)) && Math.abs(cx - own[0]) < 0.7 && Math.abs(cy - own[1]) < 0.7) continue;
              if (prev && part.label === 'amr' && Math.abs(cx - prev[0]) < 0.7 && Math.abs(cy - prev[1]) < 0.7) continue;
              test(c);
            }
          }
        }
        for (const [label, h] of hits) out.push({ agent: i, part: part.label, label, n: h.n, depth: +h.depth.toFixed(3), at: h.at });
      }
    });
    return out;
  }

  /** Station (x, y) of agent i's last pick / drop within the previous 40 steps, else null. */
  _lastStation(i, st) {
    if (!this._hev) {
      const map = this.rep.map;
      this._hev = this.rep.agents.map(() => []);
      for (const e of this.rep.events) {
        if ((e.type !== 'pick' && e.type !== 'drop') || e.agent == null || !this._hev[e.agent]) continue;
        const sx = e.station != null && map.stations[e.station] ? map.stations[e.station] : [e.x, e.y];
        this._hev[e.agent].push([e.t, sx[0], sx[1]]);
      }
    }
    let best = null;
    for (const [t, x, y] of this._hev[i]) if (t <= st + 2 && st - t < 40) best = [x, y];
    return best;
  }

  /**
   * Shadow camera: cover the whole map when it is small, else a 70 m window around `p`
   * (follow / chase cams), so that shadows stay crisp on big yards.
   */
  shadowFocus(p, force = false) {
    const map = this.rep.map;
    const D = Math.max(map.width, map.height);
    const whole = D <= 90;
    if (whole && !force) return;
    const c = whole ? new THREE.Vector3(map.width / 2, 0, map.height / 2) : p.clone().setY(0);
    const half = whole ? D * 0.75 + 6 : 38;
    // snap to texel grid to avoid shimmering while following
    if (!whole) { const q = (2 * half) / 2048; c.x = Math.round(c.x / q) * q; c.z = Math.round(c.z / q) * q; }
    const cam = this.sun.shadow.camera;
    cam.left = -half; cam.right = half; cam.top = half; cam.bottom = -half;
    cam.near = 1; cam.far = half * 4 + 80;
    cam.updateProjectionMatrix();
    this.sun.position.copy(c).addScaledVector(this.sunDir, half * 2 + 30);
    this.sun.target.position.copy(c);
    this.sun.target.updateMatrixWorld();
  }

  /** Update all dynamic objects to fractional step s. */
  update(s, opts) {
    const rep = this.rep;
    const st = Math.floor(rep.clampStep(s));
    // loose pallets visible at this step
    this.loose.reset();
    for (const p of rep.loosePallets) {
      if (st >= p.t0 && st < p.t1) this.loose.push(p.x, p.y, p.z, -p.face, 1.0, p.seed % 7);
    }
    this.loose.finish();

    this.states = this.agents.map((a, i) => {
      const s1 = rep.sample(i, s);
      a.group.position.set(s1.x, 0, s1.y);
      a.group.rotation.y = -s1.h;
      a.update(s1, rep);
      const rc = rep.collisionRecency(s, i);
      a.coll.visible = rc > 0;
      if (rc > 0) { a.coll.position.set(s1.x, 0.03, s1.y); a.coll.material.opacity = 0.35 + 0.6 * rc; }
      const o = i * 6;
      const show = opts.targets && (Math.abs(s1.tx - s1.x) + Math.abs(s1.ty - s1.y) > 0.3);
      if (show) {
        this.tgtPos.set([s1.x, 0.08, s1.y, s1.tx, Math.max(0.08, s1.tz), s1.ty], o);
      } else this.tgtPos.fill(0, o, o + 6);
      return s1;
    });
    this.tgtLines.geometry.attributes.position.needsUpdate = true;
    this.tgtLines.visible = !!opts.targets;

    const sel = opts.agent;
    const a = this.agents[sel];
    this.selRing.visible = !!a && opts.showSel;
    if (a) {
      const s1 = this.states[sel];
      this.selRing.position.set(s1.x, 0.025, s1.y);
      this.selRing.scale.setScalar(a.radius);
    }
  }

  /**
   * Fade the overview markers in with camera distance (call after posing the camera, before rendering).
   * mode: 'auto' (fade in from ~28 m to ~45 m camera distance), 'on' or 'off'.
   */
  updateMarkers(camera, mode = 'auto') {
    const s = this.states;
    for (let i = 0; i < this.markers.length; i++) {
      const m = this.markers[i], st = s[i];
      if (!st || mode === 'off') { m.visible = false; continue; }
      const h = this.agents[i].type === 'forklift' ? 2.6 + Math.max(0, st.fz) : this.agents[i].type === 'ped' ? 2.2 : 1.4;
      m.position.set(st.x, h, st.y);
      const d = camera.position.distanceTo(m.position);
      // auto: only for high, far cameras (overviews), never for street-level shots
      const high = Math.max(0, Math.min(1, (camera.position.y - 10) / 8));
      const k = mode === 'on' ? 1 : Math.max(0, Math.min(1, (d - 28) / 17)) * high;
      m.visible = k > 0.02;
      m.material.opacity = 0.9 * k;
      const sz = this.agents[i].type === 'ped' ? 0.016 : 0.021;
      m.scale.set(sz, sz, 1);
    }
  }

  /** World position (three coords) of agent i's centre at mid height. */
  agentPos(i, out = new THREE.Vector3()) {
    const s = this.states[i];
    if (!s) return out.set(this.rep.map.width / 2, 0, this.rep.map.height / 2);
    return out.set(s.x, 1.0, s.y);
  }
}

/** Round marker texture: coloured disc with a white rim. */
function markerTexture(color) {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.beginPath(); g.arc(32, 32, 28, 0, Math.PI * 2); g.fillStyle = '#ffffff'; g.fill();
  g.beginPath(); g.arc(32, 32, 21, 0, Math.PI * 2); g.fillStyle = color; g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
