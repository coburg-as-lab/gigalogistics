// Small geometry helpers: vertex-coloured boxes merged into one BufferGeometry so that
// static scenery and agent models need very few draw calls (important for software GL).
//
// Coordinates here are three.js coordinates: X = map x, Y = up (map z), Z = map y.

import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

const _c = new THREE.Color();

/** Collects coloured primitives and merges them into one geometry. */
export class GeoBuilder {
  constructor() { this.parts = []; }

  /** Axis-aligned box given centre (cx, cy, cz) and size (sx, sy, sz) in three coords. */
  box(cx, cy, cz, sx, sy, sz, color, rotY = 0) {
    if (sx <= 0 || sy <= 0 || sz <= 0) return this;
    const g = new THREE.BoxGeometry(sx, sy, sz);
    if (rotY) g.rotateY(rotY);
    g.translate(cx, cy, cz);
    return this.add(g, color);
  }

  /** Box from map-frame extents: x0..x1, y0..y1 (map), z0..z1 (height). */
  mapBox(x0, y0, x1, y1, z0, z1, color) {
    return this.box((x0 + x1) / 2, (z0 + z1) / 2, (y0 + y1) / 2, x1 - x0, z1 - z0, y1 - y0, color);
  }

  /** Box with an arbitrary Euler rotation (rx, ry, rz) about its own centre. */
  boxR(cx, cy, cz, sx, sy, sz, color, rx = 0, ry = 0, rz = 0) {
    const g = new THREE.BoxGeometry(sx, sy, sz);
    g.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(rx, ry, rz)));
    g.translate(cx, cy, cz);
    return this.add(g, color);
  }

  /** Box spanning from point p0 to p1 (three coords) with cross-section w x d (a strut / rod). */
  strut(p0, p1, w, d, color) {
    const a = new THREE.Vector3(...p0), c = new THREE.Vector3(...p1);
    const len = a.distanceTo(c);
    const g = new THREE.BoxGeometry(w, len, d);
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), c.clone().sub(a).normalize());
    g.applyQuaternion(q);
    g.translate((a.x + c.x) / 2, (a.y + c.y) / 2, (a.z + c.z) / 2);
    return this.add(g, color);
  }

  /** Cylinder with its axis along three X (used for wheels: axis across the vehicle = Z). */
  cylZ(cx, cy, cz, r, len, color, seg = 10) {
    const g = new THREE.CylinderGeometry(r, r, len, seg);
    g.rotateX(Math.PI / 2);
    g.translate(cx, cy, cz);
    return this.add(g, color);
  }

  cylY(cx, cy, cz, r0, r1, len, color, seg = 8) {
    const g = new THREE.CylinderGeometry(r0, r1, len, seg);
    g.translate(cx, cy, cz);
    return this.add(g, color);
  }

  sphere(cx, cy, cz, r, color, seg = 8) {
    const g = new THREE.SphereGeometry(r, seg, Math.max(4, seg - 2));
    g.translate(cx, cy, cz);
    return this.add(g, color);
  }

  /** Flat horizontal quad at height y (three), map extents. */
  floorQuad(x0, y0, x1, y1, h, color) {
    const g = new THREE.PlaneGeometry(x1 - x0, y1 - y0);
    g.rotateX(-Math.PI / 2);
    g.translate((x0 + x1) / 2, h, (y0 + y1) / 2);
    return this.add(g, color);
  }

  add(g, color) {
    g = g.index ? g.toNonIndexed() : g;
    for (const k of Object.keys(g.attributes)) if (k !== 'position' && k !== 'normal') g.deleteAttribute(k);
    _c.set(color);
    const n = g.attributes.position.count;
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { col[i * 3] = _c.r; col[i * 3 + 1] = _c.g; col[i * 3 + 2] = _c.b; }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    this.parts.push(g);
    return this;
  }

  /** Merge everything (null if empty). */
  build() {
    if (!this.parts.length) return null;
    const g = mergeGeometries(this.parts, false);
    this.parts.forEach((p) => p.dispose());
    this.parts = [];
    g.computeBoundingSphere();
    return g;
  }
}

/** Shared materials (Lambert = cheap per-vertex-ish lighting, fine for flat boxes). */
export const MAT = {
  vc: new THREE.MeshLambertMaterial({ vertexColors: true }),
  white: new THREE.MeshLambertMaterial({ color: 0xffffff }),
  glow: new THREE.MeshBasicMaterial({ vertexColors: true }), // unlit: lamps, LEDs
};
let _carton = null;
/** Lambert material with the carton texture (lazily created: needs a DOM canvas). */
export function cartonMaterial() {
  if (!_carton) _carton = new THREE.MeshLambertMaterial({ color: 0xffffff, map: cartonTexture() });
  return _carton;
}

/**
 * EUR pallet (1.2 x 0.15 x 0.8, long side along X) added to builder `b` with its bottom at height y0:
 * 3 bottom boards, 9 blocks, 3 cross boards, 5 top deck boards (light and darker wood tones).
 */
export function addPallet(b, x0 = 0, y0 = 0, z0 = 0) {
  const top = '#c3965f', mid = '#a97c49', blk = '#8f6538';
  for (const z of [-0.3275, 0, 0.3275]) b.box(x0, y0 + 0.011, z0 + z, 1.2, 0.022, z ? 0.1 : 0.145, mid);
  for (const x of [-0.5275, 0, 0.5275]) {
    for (const z of [-0.3275, 0, 0.3275]) b.box(x0 + x, y0 + 0.063, z0 + z, x ? 0.145 : 0.145, 0.082, z ? 0.1 : 0.145, blk);
    b.box(x0 + x, y0 + 0.1155, z0, x ? 0.145 : 0.145, 0.023, 0.8, mid);
  }
  for (const [z, w] of [[-0.3275, 0.145], [-0.1625, 0.1], [0, 0.145], [0.1625, 0.1], [0.3275, 0.145]]) {
    b.box(x0, y0 + 0.1385, z0 + z, 1.2, 0.023, w, top);
  }
  return b;
}

/** Unit pallet (EUR, 1.2 x 0.15 x 0.8, long side along X), origin at bottom centre. */
export function palletGeometry() {
  return addPallet(new GeoBuilder()).build();
}

/**
 * Carton texture: near-white cardboard (tinted per instance by the instance colour) with a tape band,
 * darker edges and a small shipping label, so plain boxes read as packed loads.
 */
export function cartonTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#f4f1ec'; g.fillRect(0, 0, 64, 64);
  g.fillStyle = 'rgba(90,60,30,0.10)';
  g.fillRect(0, 0, 64, 3); g.fillRect(0, 61, 64, 3); g.fillRect(0, 0, 3, 64); g.fillRect(61, 0, 3, 64);
  g.fillStyle = 'rgba(120,85,40,0.22)'; g.fillRect(27, 0, 10, 64); // tape
  g.fillStyle = '#fbfbf8'; g.fillRect(42, 40, 16, 12); // label
  g.fillStyle = 'rgba(40,40,40,0.55)';
  for (let k = 0; k < 4; k++) g.fillRect(44, 42 + k * 2.5, 12 - (k % 2) * 4, 1);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 2;
  return t;
}

/** Unit cube with origin at its bottom centre (boxes scaled per instance). */
export function unitBoxGeometry() {
  const g = new THREE.BoxGeometry(1, 1, 1);
  g.translate(0, 0.5, 0);
  return g;
}

/** Deterministic PRNG (mulberry32). */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Load box colours: cardboard browns and off-whites (like the reference screenshots). */
export const BOX_COLORS = ['#c9a16a', '#be955d', '#d2ae78', '#e6e0d4', '#dcd6ca', '#cfc9bd', '#b88d58'];

/** Yellow/black hazard stripe canvas texture. */
export function hazardTexture() {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#f2c400'; g.fillRect(0, 0, 64, 64);
  g.fillStyle = '#1d1d1d';
  for (let i = -64; i < 128; i += 32) {
    g.beginPath(); g.moveTo(i, 0); g.lineTo(i + 16, 0); g.lineTo(i + 16 - 64, 64); g.lineTo(i - 64, 64); g.closePath(); g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
