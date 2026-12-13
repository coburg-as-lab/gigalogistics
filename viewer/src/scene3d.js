// Static 3D scenery built from replay.map: floor zones, walls/rects, racks with decorative loads,
// station markings. Everything static is merged (vertex colours) or instanced to keep draw calls low.

import * as THREE from 'three';
import { GeoBuilder, MAT, palletGeometry, unitBoxGeometry, rng, BOX_COLORS, hazardTexture, cartonMaterial } from './geom.js';

const ZONE_COLORS = { 0: '#ece5d8', 1: '#8e9093', 2: '#86b36a', 3: '#d9d4c8' };
const WALL_LOW = '#a7a196', WALL_HIGH = '#ddd3c2';
const UPRIGHT = '#3d4043', BEAM = '#8b9096', BEAM_ACCENT = '#cf7536';
const YELLOW = '#e9b824';

export const BAY_PITCH = 2.7;
const PALLET_H = 0.15;

/** Bays of a rack: long-axis info and slot centres. */
export function rackLayout(r) {
  const [x0, y0, x1, y1, levels] = r;
  const alongX = x1 - x0 >= y1 - y0;
  const len = alongX ? x1 - x0 : y1 - y0;
  const depth = alongX ? y1 - y0 : x1 - x0;
  const nBays = Math.max(1, Math.floor(len / BAY_PITCH + 1e-3)); // csrc rack_row: nb = (int)(len / 2.7)
  const pitch = len / nBays;
  const nDeep = Math.max(1, Math.round(depth / 1.15));
  const perBay = Math.max(1, Math.round(pitch / 1.3));
  const top = levels[levels.length - 1] + 1.4;
  // map (along, across) -> map (x, y)
  const toXY = (a, c) => (alongX ? [x0 + a, y0 + c] : [x0 + c, y0 + a]);
  return { x0, y0, x1, y1, levels, alongX, len, depth, nBays, pitch, nDeep, perBay, top, toXY };
}

/**
 * Builds the static scene into `group`. Returns { bounds, instancedBoxes } for later use.
 * `pallets` is the shared instanced pallet+box helper (see LoadInstances).
 */
export function buildStatic(map, group, opts = {}) {
  const W = map.width, H = map.height;
  const b = new GeoBuilder(); // casts + receives shadows
  const floor = new GeoBuilder(); // receives only
  const glass = new GeoBuilder(); // fence panels (transparent)
  const hazard = []; // overhead obstacle boxes (textured)
  const loads = []; // decorative pallets [x, y, z, rotY, boxH, colourIdx, boxW, boxD]

  // ---------------------------------------------------------------- ground & zones
  const pad = Math.max(W, H) * 1.5 + 40;
  floor.floorQuad(-pad, -pad, W + pad, H + pad, -0.02, '#e2ded6');
  map.zones.forEach((z, i) => {
    const [x0, y0, x1, y1, kind] = z;
    const h = 0.002 + i * 0.002;
    floor.floorQuad(x0, y0, x1, y1, h, ZONE_COLORS[kind] || ZONE_COLORS[0]);
    if (kind === 2) {
      // green walkway with yellow edge lines and cross-hatches
      const lw = 0.12, alongX = x1 - x0 > y1 - y0;
      const hh = h + 0.001;
      if (alongX) {
        floor.floorQuad(x0, y0, x1, y0 + lw, hh, YELLOW); floor.floorQuad(x0, y1 - lw, x1, y1, hh, YELLOW);
        for (let x = x0 + 1; x < x1 - 0.5; x += 4) floor.floorQuad(x, y0 + lw, x + 0.5, y1 - lw, hh, '#a6c98c');
      } else {
        floor.floorQuad(x0, y0, x0 + lw, y1, hh, YELLOW); floor.floorQuad(x1 - lw, y0, x1, y1, hh, YELLOW);
        for (let y = y0 + 1; y < y1 - 0.5; y += 4) floor.floorQuad(x0 + lw, y, x1 - lw, y + 0.5, hh, '#a6c98c');
      }
    } else if (kind === 3) {
      const lw = 0.1, hh = h + 0.001;
      floor.floorQuad(x0, y0, x1, y0 + lw, hh, YELLOW); floor.floorQuad(x0, y1 - lw, x1, y1, hh, YELLOW);
      floor.floorQuad(x0, y0, x0 + lw, y1, hh, YELLOW); floor.floorQuad(x1 - lw, y0, x1, y1, hh, YELLOW);
    }
  });
  const zTop = 0.004 + map.zones.length * 0.002;

  // ---------------------------------------------------------------- rects
  const colliders = []; // solid boxes [x0,y0,x1,y1,z0,z1,label] for the fork audit (tools/audit_forks.mjs)
  const RECT_LABEL = ['rack', 'wall', 'trailer', 'stack', 'building', 'fence', 'overhead', 'mezzanine', 'column'];
  for (const r of map.rects) {
    const [x0, y0, x1, y1, kind, zb, zt] = r;
    const sx = x1 - x0, sy = y1 - y0;
    if (kind !== 0 && kind !== 2 && kind !== 3) colliders.push([x0, y0, x1, y1, zb, zt, RECT_LABEL[kind] || 'rect']);
    switch (kind) {
      case 1: { // wall: darker dado + beige upper part
        const split = Math.min(zt, zb + 2.2);
        b.mapBox(x0, y0, x1, y1, zb, split, WALL_LOW);
        if (zt > split) b.mapBox(x0, y0, x1, y1, split, zt, WALL_HIGH);
        if (zt - zb > 4.5 && Math.max(sx, sy) > 3) {
          // tall hall walls: daylight window band near the top, cladding ribs and a coping
          const alongX = sx >= sy, L = alongX ? sx : sy, e = 0.025;
          const w0 = zt - 1.5, w1 = zt - 0.7;
          if (alongX) b.mapBox(x0, y0 - e, x1, y1 + e, w0, w1, '#b7c4cc');
          else b.mapBox(x0 - e, y0, x1 + e, y1, w0, w1, '#b7c4cc');
          for (let a = 3; a < L - 1; a += 3) {
            if (alongX) b.mapBox(x0 + a - 0.05, y0 - 2 * e, x0 + a + 0.05, y1 + 2 * e, w0, w1, '#8f9599'); // mullions
            else b.mapBox(x0 - 2 * e, y0 + a - 0.05, x1 + 2 * e, y0 + a + 0.05, w0, w1, '#8f9599');
          }
          for (let a = 1.5; a < L - 0.5; a += 1.5) {
            if (alongX) b.mapBox(x0 + a - 0.04, y0 - e, x0 + a + 0.04, y1 + e, split, w0, '#d3c9b8');
            else b.mapBox(x0 - e, y0 + a - 0.04, x1 + e, y0 + a + 0.04, split, w0, '#d3c9b8');
          }
          if (alongX) b.mapBox(x0, y0 - 0.06, x1, y1 + 0.06, zt - 0.12, zt, '#9a9286');
          else b.mapBox(x0 - 0.06, y0, x1 + 0.06, y1, zt - 0.12, zt, '#9a9286');
        }
        break;
      }
      case 2: buildTrailer(b, r, map, colliders); break;
      case 3: blockStack(r, loads, map); break;
      case 4: { // building or container
        const cont = Math.min(sx, sy) < 3.2 && zt - zb < 3.5;
        if (cont) {
          const cols = ['#2f6f9f', '#a8453b', '#3f7d55', '#8a8f96'];
          const c = cols[Math.abs(Math.floor(x0 * 7 + y0 * 13)) % cols.length];
          b.mapBox(x0, y0, x1, y1, zb, zt, c);
          // corrugation ribs on the long sides
          const alongX = sx >= sy;
          const L = alongX ? sx : sy;
          for (let a = 0.4; a < L - 0.2; a += 0.6) {
            if (alongX) { b.mapBox(x0 + a, y0 - 0.03, x0 + a + 0.12, y1 + 0.03, zb + 0.1, zt - 0.1, c); }
            else { b.mapBox(x0 - 0.03, y0 + a, x1 + 0.03, y0 + a + 0.12, zb + 0.1, zt - 0.1, c); }
          }
        } else {
          b.mapBox(x0, y0, x1, y1, zb, zt, '#d4cdc1');
          b.mapBox(x0 - 0.1, y0 - 0.1, x1 + 0.1, y1 + 0.1, zt - 0.4, zt, '#9c968c');
        }
        break;
      }
      case 5: buildFence(b, glass, r); break;
      case 6: hazard.push(r); break;
      case 7: { // mezzanine slab + columns + edge rail
        b.mapBox(x0, y0, x1, y1, zb, zt, '#9a9a96');
        const nx = Math.max(1, Math.round(sx / 4)), ny = Math.max(1, Math.round(sy / 4));
        for (let i = 0; i <= nx; i++) for (let j = 0; j <= ny; j++) {
          if (i > 0 && i < nx && j > 0 && j < ny) continue;
          const cx = Math.min(x1 - 0.1, Math.max(x0 + 0.1, x0 + (sx * i) / nx));
          const cy = Math.min(y1 - 0.1, Math.max(y0 + 0.1, y0 + (sy * j) / ny));
          b.mapBox(cx - 0.1, cy - 0.1, cx + 0.1, cy + 0.1, 0, zb, '#6f7378');
        }
        b.mapBox(x0, y0, x1, y0 + 0.05, zt, zt + 1.0, YELLOW); b.mapBox(x0, y1 - 0.05, x1, y1, zt, zt + 1.0, YELLOW);
        b.mapBox(x0, y0, x0 + 0.05, y1, zt + 0.95, zt + 1.05, YELLOW); b.mapBox(x1 - 0.05, y0, x1, y1, zt + 0.95, zt + 1.05, YELLOW);
        break;
      }
      case 8: { // column / light pole with hazard band at the base
        b.mapBox(x0, y0, x1, y1, zb, zt, '#7d8187');
        hazard.push([x0 - 0.02, y0 - 0.02, x1 + 0.02, y1 + 0.02, 6, zb, zb + 1.2]);
        break;
      }
      default: b.mapBox(x0, y0, x1, y1, zb, zt, '#bbb5aa');
    }
  }

  // ---------------------------------------------------------------- racks
  const uprights = [], beams = [];
  map.racks.forEach((r, ri) => buildRack(r, ri, map, uprights, beams, loads, b, floor, zTopOf(map)));

  // ---------------------------------------------------------------- stations: floor markings
  for (const s of map.stations) {
    const [x, y, kind, , face] = s;
    if (kind !== 1) continue;
    const c = Math.cos(face), sn = Math.sin(face);
    // square outline 1.4 x 1.0 around the station, rotated to the face
    const hw = 0.7, hd = 0.5, lw = 0.06;
    const seg = [[-hw, -hd, hw, -hd], [-hw, hd, hw, hd], [-hw, -hd, -hw, hd], [hw, -hd, hw, hd]];
    for (const [a0, b0, a1, b1] of seg) {
      const mx = (a0 + a1) / 2, my = (b0 + b1) / 2;
      const len = Math.hypot(a1 - a0, b1 - b0) + lw;
      const horiz = Math.abs(a1 - a0) > 0.01;
      const gx = x + mx * c - my * sn, gy = y + mx * sn + my * c;
      const g = new THREE.PlaneGeometry(horiz ? len : lw, horiz ? lw : len);
      g.rotateX(-Math.PI / 2); g.rotateY(-face); g.translate(gx, zTop, gy);
      floor.add(g, '#3c3f44');
    }
  }

  // ---------------------------------------------------------------- assemble meshes
  const solid = b.build();
  if (solid) {
    const m = new THREE.Mesh(solid, MAT.vc);
    m.castShadow = m.receiveShadow = true; group.add(m);
  }
  const fl = floor.build();
  // planar UVs (6 m tiles on a global grid) for the concrete detail texture multiplied into the floor colours
  const fp = fl.attributes.position, fuv = new Float32Array(fp.count * 2);
  for (let i = 0; i < fp.count; i++) {
    const outside = fp.getY(i) < -0.01; // the ground pad around the map stays plain (one texel)
    fuv[2 * i] = outside ? 0.5 : fp.getX(i) / 6; fuv[2 * i + 1] = outside ? 0.5 : fp.getZ(i) / 6;
  }
  fl.setAttribute('uv', new THREE.BufferAttribute(fuv, 2));
  const floorMesh = new THREE.Mesh(fl, floorMaterial());
  floorMesh.receiveShadow = true; group.add(floorMesh);
  const gl = glass.build();
  if (gl) group.add(new THREE.Mesh(gl, new THREE.MeshLambertMaterial({ vertexColors: true, transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide })));
  if (hazard.length) group.add(hazardMesh(hazard));

  for (const u of uprights) colliders.push([...u.slice(0, 6), 'rack:upright']);
  for (const u of beams) colliders.push([...u.slice(0, 6), 'rack:beam']);
  for (const l of loads) loadColliders(colliders, l[0], l[1], l[2], l[3], l[4], l[6], l[7], 'stored');
  group.add(instanced(uprights, '#ffffff', true));
  group.add(instanced(beams, '#ffffff', true));
  const ld = new LoadInstances(loads.length, true);
  loads.forEach((l) => ld.push(...l));
  ld.finish();
  group.add(ld.group);
  return { floorMesh, colliders };
}

/** Instanced unit boxes: items = [x0,y0,x1,y1,z0,z1,colour] in map coords. */
function instanced(items, _c, shadow) {
  const geo = new THREE.BoxGeometry(1, 1, 1);
  const mesh = new THREE.InstancedMesh(geo, MAT.white, Math.max(1, items.length));
  const m = new THREE.Matrix4(), col = new THREE.Color();
  items.forEach((it, i) => {
    const [x0, y0, x1, y1, z0, z1, c] = it;
    m.makeScale(x1 - x0, z1 - z0, y1 - y0);
    m.setPosition((x0 + x1) / 2, (z0 + z1) / 2, (y0 + y1) / 2);
    mesh.setMatrixAt(i, m);
    mesh.setColorAt(i, col.set(c));
  });
  mesh.count = items.length;
  mesh.castShadow = shadow; mesh.receiveShadow = shadow;
  mesh.computeBoundingSphere();
  return mesh;
}

/**
 * Pallets + boxes as two InstancedMeshes. push(x, y, z, rotY, boxH, colourIdx, boxW, boxD)
 * x/y map coords, z height of pallet bottom, rotY = -heading of the pallet's long side.
 * Used for static decorative loads and (dynamic=true) for loose pallets at stations.
 */
export class LoadInstances {
  constructor(capacity, shadow) {
    this.cap = Math.max(1, capacity);
    this.pal = new THREE.InstancedMesh(palletGeometry(), MAT.vc, this.cap);
    this.box = new THREE.InstancedMesh(unitBoxGeometry(), cartonMaterial(), this.cap);
    this.box.setColorAt(0, new THREE.Color(1, 1, 1));
    for (const m of [this.pal, this.box]) { m.castShadow = shadow; m.receiveShadow = shadow; m.frustumCulled = false; }
    this.group = new THREE.Group();
    this.group.add(this.pal, this.box);
    this.n = 0;
    this._m = new THREE.Matrix4(); this._q = new THREE.Quaternion(); this._s = new THREE.Vector3();
    this._p = new THREE.Vector3(); this._c = new THREE.Color(); this._ax = new THREE.Vector3(0, 1, 0);
  }

  reset() { this.n = 0; }

  push(x, y, z, rotY, boxH, ci, bw = 1.1, bd = 0.75) {
    if (this.n >= this.cap) return;
    const i = this.n++;
    this._q.setFromAxisAngle(this._ax, rotY);
    this._m.compose(this._p.set(x, z, y), this._q, this._s.set(1, 1, 1));
    this.pal.setMatrixAt(i, this._m);
    if (boxH > 0) {
      this._m.compose(this._p.set(x, z + PALLET_H, y), this._q, this._s.set(bw, boxH, bd));
    } else {
      this._m.makeScale(0, 0, 0);
    }
    this.box.setMatrixAt(i, this._m);
    this.box.setColorAt(i, this._c.set(BOX_COLORS[ci % BOX_COLORS.length]));
  }

  finish() {
    this.pal.count = this.box.count = this.n;
    this.pal.instanceMatrix.needsUpdate = true;
    this.box.instanceMatrix.needsUpdate = true;
    if (this.box.instanceColor) this.box.instanceColor.needsUpdate = true;
  }
}

/** Height just above the topmost floor zone (for floor markings). */
function zTopOf(map) { return 0.004 + map.zones.length * 0.002 + 0.001; }

function buildRack(r, ri, map, uprights, beams, loads, b, floor, zFloor) {
  const L = rackLayout(r);
  const { levels, alongX, nBays, pitch, depth, nDeep, perBay, top, toXY } = L;
  const t = 0.09; // upright section
  const rand = rng(1000 + ri * 7919);
  // map-aligned box from (along, across) extents
  const ab = (a0, a1, c0, c1, z0, z1, col, out) => {
    const [px0, py0] = toXY(a0, c0), [px1, py1] = toXY(a1, c1);
    out.push([Math.min(px0, px1), Math.min(py0, py1), Math.max(px0, px1), Math.max(py0, py1), z0, z1, col]);
  };
  // uprights at every bay boundary, front and back of each depth section
  const frames = [];
  for (let k = 0; k <= nDeep; k++) frames.push((depth * k) / nDeep);
  for (let i = 0; i <= nBays; i++) {
    const a = Math.min(L.len - t, Math.max(0, i * pitch - t / 2));
    for (const c of frames) {
      const cc = Math.min(depth - t, Math.max(0, c - t / 2));
      ab(a, a + t, cc, cc + t, 0, top, UPRIGHT, uprights);
    }
    // a few diagonal-ish cross ties (horizontal bars) between front/back uprights
    for (let z = 0.4; z < top; z += 1.6) ab(a, a + t * 0.6, 0, depth, z, z + 0.05, UPRIGHT, uprights);
    // frame bracing: zig-zag diagonals between neighbouring uprights of each depth section
    if (b) {
      const am = a + t * 0.3;
      for (let k = 0; k < nDeep; k++) {
        const c0 = frames[k] + 0.05, c1 = frames[k + 1] - 0.05;
        let up = true;
        for (let z = 0.15; z + 0.9 <= top - 0.2; z += 0.95) {
          const p0 = toXY(am, up ? c0 : c1), p1 = toXY(am, up ? c1 : c0);
          b.strut([p0[0], z, p0[1]], [p1[0], z + 0.95, p1[1]], 0.035, 0.035, '#555a60');
          up = !up;
        }
      }
      // base plates
      for (const c of frames) {
        const cc = Math.min(depth - t, Math.max(0, c - t / 2));
        ab(a - 0.04, a + t + 0.04, cc - 0.04, cc + t + 0.04, 0, 0.012, '#5b5f64', uprights);
      }
    }
  }
  if (b) {
    // end-of-row protectors (yellow, black top band) at both ends of the row
    for (const [a0, a1] of [[-0.18, -0.04], [L.len + 0.04, L.len + 0.18]]) {
      const [px0, py0] = toXY(a0, -0.04), [px1, py1] = toXY(a1, depth + 0.04);
      const X0 = Math.min(px0, px1), X1 = Math.max(px0, px1), Y0 = Math.min(py0, py1), Y1 = Math.max(py0, py1);
      b.mapBox(X0, Y0, X1, Y1, 0, 0.32, YELLOW);
      b.mapBox(X0, Y0, X1, Y1, 0.32, 0.4, '#222');
    }
    // yellow floor line along both long faces of the row (rack face marking)
    if (floor) {
      for (const c of [-0.12, depth + 0.12]) {
        const [px0, py0] = toXY(0, c - 0.04), [px1, py1] = toXY(L.len, c + 0.04);
        floor.floorQuad(Math.min(px0, px1), Math.min(py0, py1), Math.max(px0, px1), Math.max(py0, py1), zFloor, YELLOW);
      }
    }
  }
  // beams at each level > 0 (front & back), orange face on the aisle sides
  for (const lv of levels) {
    if (lv <= 0.01) continue;
    for (const c of frames) {
      const cc = Math.min(depth - 0.06, Math.max(0, c - 0.03));
      const col = c === 0 || c === depth ? BEAM_ACCENT : BEAM;
      ab(0, L.len, cc, cc + 0.06, lv - 0.12, lv, col, beams);
    }
  }
  // decorative loads: per bay, per level, per depth slot, perBay pallets across the bay
  for (let li = 0; li < levels.length; li++) {
    const lv = levels[li];
    const clear = li + 1 < levels.length ? levels[li + 1] - lv - 0.25 : 1.3;
    for (let i = 0; i < nBays; i++) {
      for (let d = 0; d < nDeep; d++) {
        for (let k = 0; k < perBay; k++) {
          const a = i * pitch + (pitch * (k + 0.5)) / perBay;
          const c = (depth * (d + 0.5)) / nDeep;
          const [x, y] = toXY(a, c);
          const occ = rand(), hR = rand(), cR = rand();
          if (occ < 0.18) continue; // empty slot
          // keep station slots free (their pallets are driven by events)
          if (map.stations.some((s) => s[2] === 0 && Math.hypot(s[0] - x, s[1] - y) < 0.8 && Math.abs(s[3] - lv) < 0.4)) continue;
          const z = lv <= 0.01 ? 0 : lv;
          const bh = Math.max(0.4, Math.min(clear - PALLET_H - 0.05, 0.55 + hR * 0.6));
          // pallet long side (1.2) goes into the rack depth
          const rotY = alongX ? Math.PI / 2 : 0;
          loads.push([x, y, z, rotY, bh, Math.floor(cR * BOX_COLORS.length), 1.1, 0.75]);
        }
      }
    }
  }
}

function blockStack(r, loads, map) {
  const [x0, y0, x1, y1, , zb, zt] = r;
  const alongX = x1 - x0 >= y1 - y0;
  // sim: stacks of EUR pallets 1.2 m deep (long side into the stack), 1.25 m per layer (csrc: lvs 0/1.25/2.5)
  const pw = alongX ? 0.85 : 1.2, pd = alongX ? 1.2 : 0.85; // footprint in x / y
  const nx = Math.max(1, Math.floor((x1 - x0) / pw + 1e-3)), ny = Math.max(1, Math.floor((y1 - y0) / pd + 1e-3));
  const layerH = 1.25;
  const nz = Math.max(1, Math.round((zt - zb) / layerH));
  const rand = rng(Math.floor(x0 * 31 + y0 * 17) + 5);
  const boxH = Math.min(1.0, layerH - PALLET_H - 0.05);
  // the pallet the sim picks (block station = top pallet of the front column) is drawn from events instead
  const st = (map ? map.stations : []).filter((s) => s[2] === 3 && s[0] >= x0 && s[0] <= x1 && s[1] >= y0 && s[1] <= y1);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = x0 + ((x1 - x0) * (i + 0.5)) / nx, y = y0 + ((y1 - y0) * (j + 0.5)) / ny;
    const atSt = st.find((s) => Math.abs(s[0] - x) < pw / 2 && Math.abs(s[1] - y) < pd / 2);
    let nzh = rand() < 0.2 ? nz - 1 : nz; // some columns one layer lower
    if (atSt) nzh = Math.round(atSt[3] / layerH); // layers below the station pallet
    for (let k = 0; k < nzh; k++) {
      loads.push([x, y, zb + k * layerH, alongX ? Math.PI / 2 : 0, boxH, Math.floor(rand() * 3), 1.1, 0.75]);
    }
  }
}

/**
 * Solid boxes of a pallet + carton as drawn by LoadInstances.push / addPallet, for the fork audit:
 * pushes [x0,y0,x1,y1,z0,z1,label] map-aligned boxes (rotY must be a multiple of pi/2).
 */
export function loadColliders(out, x, y, z, rotY, boxH, bw = 1.1, bd = 0.75, label = 'pallet') {
  const swap = Math.abs(Math.sin(rotY)) > 0.5; // long side (local x) along map y
  const box = (cx, cz, lx, lz, z0, z1, lab) => { // local (x along long side, z across)
    const [hx, hy] = swap ? [lz / 2, lx / 2] : [lx / 2, lz / 2];
    const [ox, oy] = swap ? [cz, cx] : [cx, cz];
    out.push([x + ox - hx, y + oy - hy, x + ox + hx, y + oy + hy, z0, z1, lab]);
  };
  for (const zc of [-0.3275, 0, 0.3275]) {
    const w = zc ? 0.1 : 0.145;
    box(0, zc, 1.2, w, z, z + 0.022, label + ':bottom');
    box(0, zc, 1.2, w, z + 0.022, z + 0.104, label + ':blocks');
  }
  box(0, 0, 1.2, 0.8, z + 0.104, z + 0.15, label + ':deck');
  if (boxH > 0) box(0, 0, bw, bd, z + PALLET_H, z + PALLET_H + boxH, label + ':carton');
}

/** Box trailer: dark chassis, white box from the bed (1.2 m) up, open rear end, wheels. */
function buildTrailer(b, r, map, colliders) {
  const [x0, y0, x1, y1, , zb, zt0] = r;
  const zt = Math.max(zt0, 3.0);
  const bed = zb + 1.2;
  const alongX = x1 - x0 >= y1 - y0;
  const L = alongX ? x1 - x0 : y1 - y0;
  // rear (open) end: the end nearest a trailer station, else nearest the map centre
  const st = map.stations.filter((s) => s[2] === 2 && s[0] >= x0 - 1 && s[0] <= x1 + 1 && s[1] >= y0 - 1 && s[1] <= y1 + 1);
  let rearLow; // true if the rear is at the low coordinate end
  if (st.length) {
    const p = alongX ? st[0][0] : st[0][1];
    rearLow = p - (alongX ? x0 : y0) < L / 2;
  } else {
    const c = alongX ? map.width / 2 : map.height / 2;
    rearLow = Math.abs((alongX ? x0 : y0) - c) < Math.abs((alongX ? x1 : y1) - c);
  }
  // helper in (along, across) local coords
  const A0 = alongX ? x0 : y0, C0 = alongX ? y0 : x0, Wd = alongX ? y1 - y0 : x1 - x0;
  const box = (a0, a1, c0, c1, z0, z1, col) => {
    const bx = alongX ? [A0 + a0, C0 + c0, A0 + a1, C0 + c1] : [C0 + c0, A0 + a0, C0 + c1, A0 + a1];
    b.mapBox(bx[0], bx[1], bx[2], bx[3], z0, z1, col);
    if (colliders) colliders.push([...bx, z0, z1, 'trailer']);
  };
  const aR = (a) => (rearLow ? a : L - a); // distance from the rear -> along coordinate
  const span = (d0, d1) => [Math.min(aR(d0), aR(d1)), Math.max(aR(d0), aR(d1))];
  const dark = '#2e3033', white = '#f1f1ee', wall = 0.06;
  // chassis + bed
  box(0, L, 0.25, Wd - 0.25, zb + 0.75, bed - 0.12, dark);
  box(0, L, 0, Wd, bed - 0.12, bed, '#5a5650');
  // wheels near the rear (two axles), landing legs near the front
  for (const d of [1.2, 2.5]) {
    const [a0, a1] = span(d - 0.45, d + 0.45);
    box(a0, a1, 0.05, 0.4, zb, zb + 0.95, '#1b1b1b'); box(a0, a1, Wd - 0.4, Wd - 0.05, zb, zb + 0.95, '#1b1b1b');
  }
  { const [a0, a1] = span(L - 2.6, L - 2.4); box(a0, a1, 0.4, 0.55, zb, bed - 0.1, dark); box(a0, a1, Wd - 0.55, Wd - 0.4, zb, bed - 0.1, dark); }
  // box body: side walls, front wall, roof; rear open (door frame)
  box(0, L, 0, wall, bed, zt, white); box(0, L, Wd - wall, Wd, bed, zt, white);
  { const [a0, a1] = span(L - wall, L); box(a0, a1, 0, Wd, bed, zt, white); }
  box(0, L, 0, Wd, zt - 0.08, zt, '#e4e4e0');
  { const [a0, a1] = span(0, 0.12); box(a0, a1, 0, 0.12, bed, zt, '#9a9a96'); box(a0, a1, Wd - 0.12, Wd, bed, zt, '#9a9a96'); box(a0, a1, 0, Wd, zt - 0.25, zt, '#9a9a96'); }
  // red rear lights
  { const [a0, a1] = span(-0.02, 0.05); box(a0, a1, 0.15, 0.45, bed - 0.35, bed - 0.15, '#c0392b'); box(a0, a1, Wd - 0.45, Wd - 0.15, bed - 0.35, bed - 0.15, '#c0392b'); }
}

function buildFence(b, glass, r) {
  const [x0, y0, x1, y1, , zb, zt] = r;
  const alongX = x1 - x0 >= y1 - y0;
  const L = alongX ? x1 - x0 : y1 - y0;
  const n = Math.max(1, Math.round(L / 2.5));
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, pt = 0.06;
  for (let i = 0; i <= n; i++) {
    const a = (L * i) / n;
    if (alongX) b.mapBox(x0 + a - pt, cy - pt, x0 + a + pt, cy + pt, zb, zt, '#6c7075');
    else b.mapBox(cx - pt, y0 + a - pt, cx + pt, y0 + a + pt, zb, zt, '#6c7075');
  }
  // top & mid rails
  for (const z of [zt - 0.05, zb + 0.15]) {
    if (alongX) b.mapBox(x0, cy - 0.03, x1, cy + 0.03, z - 0.03, z + 0.03, '#6c7075');
    else b.mapBox(cx - 0.03, y0, cx + 0.03, y1, z - 0.03, z + 0.03, '#6c7075');
  }
  if (alongX) glass.mapBox(x0, cy - 0.01, x1, cy + 0.01, zb + 0.15, zt - 0.05, '#c8ccd0');
  else glass.mapBox(cx - 0.01, y0, cx + 0.01, y1, zb + 0.15, zt - 0.05, '#c8ccd0');
}

/** All overhead obstacles merged into one mesh with world-space planar UVs for the stripes. */
function hazardMesh(rects) {
  const parts = rects.map(([x0, y0, x1, y1, , zb, zt]) => {
    const g = new THREE.BoxGeometry(x1 - x0, zt - zb, y1 - y0);
    g.translate((x0 + x1) / 2, (zb + zt) / 2, (y0 + y1) / 2);
    const p = g.attributes.position, uv = g.attributes.uv;
    for (let i = 0; i < p.count; i++) uv.setXY(i, (p.getX(i) + p.getZ(i)) / 0.8, p.getY(i) / 0.8);
    return g;
  });
  const geo = new GeoBuilderMerge(parts);
  const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ map: hazardTexture() }));
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

function GeoBuilderMerge(parts) {
  // tiny local merge (keeps uv) without pulling vertex colours in
  let n = 0;
  const g2 = parts.map((g) => g.toNonIndexed());
  g2.forEach((g) => { n += g.attributes.position.count; });
  const pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), uv = new Float32Array(n * 2);
  let o = 0;
  for (const g of g2) {
    pos.set(g.attributes.position.array, o * 3); nor.set(g.attributes.normal.array, o * 3); uv.set(g.attributes.uv.array, o * 2);
    o += g.attributes.position.count;
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv, 3 - 1));
  out.computeBoundingSphere();
  return out;
}

let _floorMat = null;
/**
 * Floor material: vertex colours (zones, markings) multiplied by a near-white detail texture: soft concrete
 * mottling, fine speckle and faint saw-cut joints on a 6 m grid. One 256 px tile = 6 x 6 m.
 */
function floorMaterial() {
  if (_floorMat) return _floorMat;
  const N = 256, c = document.createElement('canvas');
  c.width = c.height = N;
  const g = c.getContext('2d');
  const r = rng(77);
  g.fillStyle = '#ffffff'; g.fillRect(0, 0, N, N);
  for (let k = 0; k < 26; k++) { // mottling
    const x = r() * N, y = r() * N, rad = 20 + r() * 60, a = 0.03 + r() * 0.04;
    for (const dx of [-N, 0, N]) for (const dy of [-N, 0, N]) {
      const grd = g.createRadialGradient(x + dx, y + dy, 0, x + dx, y + dy, rad);
      grd.addColorStop(0, `rgba(90,80,70,${a})`); grd.addColorStop(1, 'rgba(90,80,70,0)');
      g.fillStyle = grd; g.fillRect(x + dx - rad, y + dy - rad, 2 * rad, 2 * rad);
    }
  }
  for (let k = 0; k < 700; k++) { // speckle
    g.fillStyle = `rgba(70,70,70,${0.04 + r() * 0.06})`;
    g.fillRect(r() * N, r() * N, 1, 1);
  }
  g.fillStyle = 'rgba(90,82,72,0.30)'; // saw-cut joints (tile repeats: one line per edge pair)
  g.fillRect(0, 0, N, 1.5); g.fillRect(0, 0, 1.5, N);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  _floorMat = new THREE.MeshLambertMaterial({ vertexColors: true, map: t });
  return _floorMat;
}
