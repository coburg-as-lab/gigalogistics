// Agent models (forklift, AMR, pedestrian). Each model is a THREE.Group whose static parts are merged
// into a few vertex-coloured meshes (cheap on software GL); only moving parts are separate objects:
//   forklift: wheels (spin), rear steering axle, tilting mast with telescoping inner mast, lift cylinder
//             rods and chains that stretch, carriage + forks + load, amber beacon, blue-spot / red-zone
//             floor lights;
//   AMR:      lift plate, load, status light strip;
//   person:   articulated skeleton (pelvis, torso, head, upper/lower arms, thighs, shins) with a
//             distance-driven walk cycle and an idle pose.
// All animation is a pure function of the replay sample (state at a fractional step), so scrubbing and
// frame-by-frame video rendering are deterministic.
// Local frame: +X = heading (forward), +Y = up, +Z = map +y side.

import * as THREE from 'three';
import { GeoBuilder, MAT, BOX_COLORS, addPallet, rng, cartonMaterial } from './geom.js';

const ORANGE = '#e2701c', ORANGE_DK = '#b4531a', BLACK = '#1e1f21', MAST = '#2c2e31', STEEL = '#4a4d52';
const CHROME = '#cfd4da', RUBBER = '#18191b', RIM = '#8d9196';
const AMR_BLUE = '#2f62d4';

function mesh(builder, shadow = true, mat = MAT.vc) {
  const m = new THREE.Mesh(builder.build(), mat);
  m.castShadow = shadow; m.receiveShadow = shadow;
  return m;
}

/**
 * Carried load: EUR pallet + one carton unit (1.1 x 1.0 x 0.75) with the same carton texture as the pallets
 * standing in racks and at stations, so a load looks the same before and after it is picked.
 * Returns a Group (bottom centre at origin); its two meshes are in `.userData.parts` for picking.
 */
function loadMesh(seed) {
  const g = new THREE.Group();
  const pal = mesh(addPallet(new GeoBuilder()));
  const mat = cartonMaterial().clone();
  mat.color.set(BOX_COLORS[seed % BOX_COLORS.length]);
  const box = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.0, 0.75), mat);
  box.position.y = 0.15 + 0.5;
  box.castShadow = box.receiveShadow = true;
  g.add(pal, box);
  g.userData.parts = [pal, box];
  return g;
}

/** Wheel (tyre + rim + hub) as a group spinning about its local Z axis. */
function wheel(r, w, seg = 16) {
  const b = new GeoBuilder();
  b.cylZ(0, 0, 0, r, w, RUBBER, seg);
  b.cylZ(0, 0, 0, r * 0.62, w + 0.012, RIM, seg);
  b.cylZ(0, 0, 0, r * 0.25, w + 0.03, '#5d6166', 8);
  // tread blocks / spokes so that rotation is visible
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2;
    b.boxR(Math.cos(a) * r * 0.42, Math.sin(a) * r * 0.42, 0, r * 0.12, r * 0.3, w + 0.02, '#6f7378', 0, 0, a + Math.PI / 2);
  }
  const g = new THREE.Group();
  g.add(mesh(b));
  return g;
}

/** A unit-height (y from 0 to 1) box mesh to be scaled at runtime (rods, chains). */
function unitStrut(w, d, color) {
  const b = new GeoBuilder();
  b.box(0, 0.5, 0, w, 1, d, color);
  return mesh(b);
}

function glowMesh(builder, color) {
  return new THREE.Mesh(builder.build(), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 1 }));
}

/** Floor light (blue spot / red zone line): unlit transparent decal just above the floor. */
function floorDecal(geo, color, opacity) {
  geo.rotateX(-Math.PI / 2);
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
  m.renderOrder = 3;
  return m;
}

// ------------------------------------------------------------------------------------ forklift
const FL = {
  wheelFront: 0.62, wheelRear: -0.72, rF: 0.33, rR: 0.25, // drive axle / steer axle x, radii
  mastX: 1.0, mastPivotY: 0.25, mastH: 2.1, freeLift: 0.6, tineZ: 0.175,
  loadX: 0.8, loadY: -0.09, // carried pallet: centre 1.8 m ahead of the body centre (sim FK_LOAD_OFF 1.75), tines in its pockets
};

/** Forklift. update(s, rep) animates wheels, steering, mast, chains, cylinders, carriage, lights. */
function makeForklift(i) {
  const g = new THREE.Group();
  const b = new GeoBuilder();
  // --- chassis & body
  b.box(-0.1, 0.27, 0, 1.9, 0.18, 0.96, '#2a2b2e'); // frame
  b.box(-0.18, 0.66, 0, 0.86, 0.66, 1.06, ORANGE); // main body (battery / engine bay)
  b.box(0.52, 0.55, 0, 0.62, 0.44, 0.6, ORANGE); // front section between the drive wheels (footwell)
  b.box(0.52, 0.79, 0, 0.6, 0.04, 0.62, '#26282b'); // floor plate
  for (const z of [-0.43, 0.43]) {
    b.box(0.6, 0.72, z, 0.78, 0.05, 0.25, ORANGE_DK); // fenders over the drive wheels
    b.box(0.25, 0.52, z, 0.06, 0.4, 0.25, ORANGE_DK);
    b.box(0.25, 0.33, z * 1.18, 0.3, 0.035, 0.14, '#3b3d40'); // entry step
  }
  b.box(-0.18, 1.0, 0, 0.86, 0.03, 1.07, ORANGE_DK); // hood seam
  // counterweight: rounded rear (cylinder) + filler, slightly darker top cap
  b.cylY(-0.62, 0.7, 0, 0.53, 0.53, 0.82, ORANGE, 20);
  b.box(-0.6, 0.7, 0, 0.12, 0.82, 1.06, ORANGE);
  b.cylY(-0.62, 1.13, 0, 0.5, 0.53, 0.04, ORANGE_DK, 20);
  b.box(-1.11, 0.36, 0, 0.1, 0.1, 0.16, '#2a2b2e'); // tow pin housing
  for (const z of [-0.36, 0.36]) {
    b.box(-0.99, 1.0, z, 0.05, 0.07, 0.11, '#b3201c'); // tail lights
    b.box(-0.99, 0.91, z, 0.05, 0.05, 0.11, '#e9e6dd'); // reversing lights
  }
  // --- operator compartment (kept: autonomous truck with manual override)
  b.box(-0.32, 1.08, 0, 0.44, 0.13, 0.5, BLACK); // seat
  b.box(-0.53, 1.36, 0, 0.09, 0.46, 0.46, BLACK); // backrest
  for (const z of [-0.26, 0.26]) b.box(-0.33, 1.2, z, 0.34, 0.05, 0.06, BLACK); // armrests
  b.boxR(0.18, 1.16, 0, 0.08, 0.52, 0.08, BLACK, 0, 0, 0.42); // steering column
  const sw = new THREE.TorusGeometry(0.16, 0.018, 6, 18);
  sw.rotateY(Math.PI / 2); sw.rotateZ(0.55); sw.translate(0.08, 1.38, 0);
  b.add(sw, BLACK);
  b.box(0.36, 1.05, 0, 0.18, 0.12, 0.5, '#303235'); // dash / control panel
  b.box(0.36, 1.12, 0.15, 0.05, 0.02, 0.1, '#7cf08a'); // panel display
  for (const z of [-0.08, 0, 0.08]) b.cylY(0.38, 1.18, z, 0.012, 0.012, 0.12, '#c33', 6); // control levers
  // --- overhead guard: rear posts upright, front posts raked, slatted roof
  for (const z of [-0.48, 0.48]) {
    b.box(-0.72, 1.56, z, 0.07, 1.12, 0.07, BLACK);
    b.strut([0.62, 0.78, z], [0.46, 2.08, z], 0.07, 0.07, BLACK);
  }
  b.box(-0.13, 2.1, -0.48, 1.25, 0.06, 0.07, BLACK); b.box(-0.13, 2.1, 0.48, 1.25, 0.06, 0.07, BLACK);
  b.box(-0.72, 2.1, 0, 0.07, 0.06, 1.03, BLACK); b.box(0.46, 2.1, 0, 0.07, 0.06, 1.03, BLACK);
  for (let k = 1; k <= 5; k++) b.box(-0.72 + (k * 1.18) / 6, 2.1, 0, 0.05, 0.035, 0.96, BLACK);
  // --- autonomy kit: 3D lidar on the roof, safety scanners, cameras
  b.cylY(0.38, 2.2, 0, 0.075, 0.08, 0.12, '#25272a', 14);
  b.cylY(0.38, 2.24, 0, 0.065, 0.065, 0.035, '#5a6a7a', 14);
  b.box(0.38, 2.14, 0, 0.18, 0.03, 0.18, '#3a3c3f');
  for (const z of [-0.4, 0.4]) b.box(0.82, 0.3, z, 0.1, 0.1, 0.12, '#f1c40f'); // front scanners (yellow)
  b.box(-1.14, 0.3, 0, 0.08, 0.1, 0.14, '#f1c40f'); // rear scanner
  for (const z of [-0.5, 0.5]) b.box(-0.74, 1.95, z * 1.04, 0.07, 0.06, 0.06, '#222'); // rear cams
  // headlights on the front posts
  const lamps = new GeoBuilder();
  for (const z of [-0.5, 0.5]) lamps.cylZ(0.5, 1.92, z * 1.05, 0.04, 0.03, '#fffbe8', 10);
  lamps.box(-1.0, 1.0, 0.36, 0.01, 0.01, 0.01, '#fff');
  const body = mesh(b);
  g.add(body);
  g.add(new THREE.Mesh(lamps.build(), MAT.glow));

  // --- wheels: two drive wheels (front), twin steer wheels on a pivoting rear axle
  const wf = [-0.43, 0.43].map((z) => { const w = wheel(FL.rF, 0.22); w.position.set(FL.wheelFront, FL.rF, z); g.add(w); return w; });
  const steer = new THREE.Group();
  steer.position.set(FL.wheelRear, 0, 0);
  const wr = [-0.12, 0.12].map((z) => { const w = wheel(FL.rR, 0.15, 12); w.position.set(0, FL.rR, z); steer.add(w); return w; });
  const kb = new GeoBuilder();
  kb.box(0, FL.rR + 0.1, 0, 0.12, 0.2, 0.1, '#2a2b2e'); // king pin housing
  steer.add(mesh(kb));
  g.add(steer);

  // --- mast assembly (tilts about the pivot at the front of the frame)
  const mastPivot = new THREE.Group();
  mastPivot.position.set(FL.mastX, FL.mastPivotY, 0);
  g.add(mastPivot);
  const om = new GeoBuilder(); // outer mast (fixed height), coordinates relative to the pivot
  const y0 = -0.2;
  for (const z of [-0.36, 0.36]) {
    om.box(0, y0 + FL.mastH / 2, z, 0.12, FL.mastH, 0.025, MAST); // channel web
    om.box(0, y0 + FL.mastH / 2, z - Math.sign(z) * 0.04, 0.025, FL.mastH, 0.08, MAST); // channel flange (front)
    om.box(-0.05, y0 + FL.mastH / 2, z - Math.sign(z) * 0.04, 0.025, FL.mastH, 0.08, MAST);
  }
  om.box(-0.02, y0 + 0.08, 0, 0.1, 0.12, 0.74, MAST); om.box(-0.02, y0 + FL.mastH - 0.05, 0, 0.1, 0.1, 0.74, MAST);
  om.box(-0.04, y0 + 1.1, 0, 0.05, 0.06, 0.74, MAST);
  // lift cylinder barrels (behind the rails)
  for (const z of [-0.2, 0.2]) om.cylY(-0.08, y0 + 0.92, z, 0.05, 0.05, 1.7, '#3d4045', 10);
  // tilt cylinders: from the frame to the outer mast (pivot frame; the truck side is fixed visually)
  for (const z of [-0.3, 0.3]) om.strut([-0.36, 0.55, z], [-0.05, 0.95, z], 0.06, 0.06, '#3d4045');
  // hydraulic hoses on the side of the mast
  for (const z of [-0.43, 0.43]) om.box(-0.07, y0 + 1.0, z, 0.02, 1.8, 0.02, '#111');
  const outer = mesh(om);
  mastPivot.add(outer);

  // middle and inner mast stages (triplex mast: each stage 2.1 m, the middle one rises half as much)
  const stage = (zr, x, col, sheaves) => {
    const sb = new GeoBuilder();
    for (const z of [-zr, zr]) {
      sb.box(x, y0 + FL.mastH / 2 + 0.02, z, 0.1, FL.mastH - 0.04, 0.025, col);
      sb.box(x, y0 + FL.mastH / 2 + 0.02, z + Math.sign(z) * 0.035, 0.02, FL.mastH - 0.04, 0.07, col);
    }
    sb.box(x - 0.03, y0 + FL.mastH - 0.03, 0, 0.12, 0.09, 2 * zr + 0.06, col); // crosshead
    sb.box(x - 0.03, y0 + 0.08, 0, 0.08, 0.07, 2 * zr + 0.06, col); // bottom tie
    if (sheaves) for (const z of [-0.12, 0.12]) sb.cylZ(x + 0.02, y0 + FL.mastH - 0.03, z, 0.06, 0.05, '#55595e', 12);
    return mesh(sb);
  };
  const middle = stage(0.32, 0.03, '#34373b', false);
  const inner = stage(0.28, 0.06, '#3d4045', true);
  mastPivot.add(middle, inner);

  // cylinder rods (chrome), unit height scaled between the barrel top and the middle stage crosshead
  const rods = [-0.2, 0.2].map((z) => { const r = unitStrut(0.055, 0.055, CHROME); r.position.set(-0.08, -0.2 + 1.77, z); mastPivot.add(r); return r; });
  // chains: from the carriage top over the inner stage sheaves (front strand), unit height scaled
  const chains = [-0.12, 0.12].map((z) => { const c = unitStrut(0.03, 0.045, '#4b4e52'); c.position.set(0.13, 0, z); mastPivot.add(c); return c; });

  // carriage + forks (origin at the fork top surface)
  const cb = new GeoBuilder();
  for (const y of [0.1, 0.45]) cb.box(0.16, y, 0, 0.07, 0.11, 0.98, BLACK); // fork bars
  for (const z of [-0.47, 0.47]) cb.box(0.16, 0.28, z, 0.07, 0.5, 0.04, BLACK);
  cb.box(0.14, 0.6, 0, 0.05, 0.05, 0.98, BLACK); // load backrest frame
  cb.box(0.14, 1.2, 0, 0.05, 0.05, 0.98, BLACK);
  for (const z of [-0.47, -0.235, 0, 0.235, 0.47]) cb.box(0.14, 0.9, z, 0.04, 0.6, 0.04, BLACK);
  // tines at +-0.175 m: centred in the EUR pallet's fork pockets (between the block rows), 1.15 m long from the
  // carriage face like the sim (FK_FORK_LEN), blade top = carriage origin = fork_z + 0.05
  const tineBoxes = []; // [cx, cy, cz, sx, sy, sz] in carriage space, for the fork audit
  for (const z of [-FL.tineZ, FL.tineZ]) {
    cb.box(0.215, 0.24, z, 0.045, 0.52, 0.12, STEEL); // fork shank
    cb.box(0.215, 0.5, z, 0.06, 0.05, 0.13, STEEL); // hook on the bar
    cb.box(0.66, -0.0225, z, 0.9, 0.045, 0.12, STEEL); // blade
    cb.box(1.16, -0.03, z, 0.2, 0.03, 0.115, '#5c6066'); // tapered tip
    cb.box(0.25, -0.0225, z, 0.12, 0.045, 0.12, STEEL); // heel
    tineBoxes.push([0.71, -0.0225, z, 1.0, 0.045, 0.12], [1.16, -0.03, z, 0.2, 0.03, 0.115]);
  }
  const carriage = mesh(cb);
  mastPivot.add(carriage);

  const load = loadMesh(i * 3 + 1);
  load.position.set(FL.loadX, FL.loadY, 0);
  carriage.add(load);

  // --- lights: amber beacon on the roof, blue spot ahead in the travel direction, red zone lines aside
  const bb = new GeoBuilder();
  bb.cylY(0, 0, 0, 0.055, 0.07, 0.1, '#ffb300', 12);
  const beacon = glowMesh(bb, '#ffb300');
  beacon.position.set(-0.55, 2.19, 0);
  g.add(beacon);
  const bbase = new GeoBuilder(); bbase.cylY(-0.55, 2.14, 0, 0.08, 0.08, 0.04, '#222', 12);
  g.add(mesh(bbase, false));
  const spot = floorDecal(new THREE.CircleGeometry(0.32, 24), '#2f8cff', 0.75);
  g.add(spot);
  const zones = [-1, 1].map((sgn) => {
    const z = floorDecal(new THREE.PlaneGeometry(2.0, 0.08), '#ff3b2f', 0.7);
    z.position.set(-0.1, 0.012, sgn * 0.95);
    g.add(z);
    return z;
  });

  return {
    group: g, pick: [body, middle, inner, carriage, ...load.userData.parts], radius: 1.7, height: 2.2,
    // fork audit: solid parts in front of the mast as boxes in their object's space
    forkParts: () => [{ obj: carriage, boxes: tineBoxes, label: 'tines' },
      ...(load.visible ? [{ obj: load, boxes: [[0, 0.075, 0, 1.2, 0.15, 0.8], [0, 0.65, 0, 1.1, 1.0, 0.75]], label: 'load' }] : [])],
    // all solid parts for the vehicle audit: + the truck body (sim footprint FK_LEN x FK_WID, to the guard height)
    solidParts() { return [...this.forkParts(), { obj: g, boxes: [[0, 1.1, 0, 2.15, 2.0, 1.05]], label: 'body', step: 0.1 }]; },
    update(s, rep) {
      const fz = Math.max(0, s.fz);
      const mast = Math.max(FL.mastH, s.mast || FL.mastH, fz + FL.freeLift);
      const ext = mast - FL.mastH; // inner mast extension
      inner.position.y = ext;
      middle.position.y = ext / 2;
      carriage.position.set(0.0, fz + 0.05 - FL.mastPivotY, 0);
      load.visible = !!s.loaded;
      // mast tilt: back ~2.5 deg while travelling loaded, upright while handling / empty
      mastPivot.rotation.z = s.loaded && !s.handling ? 0.045 : s.handling ? -0.008 : 0.015;
      // lift cylinder rods: barrel top (y0+1.77) up to the crosshead
      for (const r of rods) r.scale.y = Math.max(0.02, ext / 2 + FL.mastH - 0.03 - 1.77);
      // chains from the carriage backrest bar up to the sheaves
      const cTop = y0 + FL.mastH - 0.03 + ext, cBot = carriage.position.y + 0.5;
      for (const c of chains) { c.position.y = cBot; c.scale.y = Math.max(0.02, cTop - cBot); }
      // wheels: spin from signed distance; rear axle steers from smoothed yaw rate
      const sd = s.sdist ?? s.dist;
      for (const w of wf) w.rotation.z = -sd / FL.rF;
      for (const w of wr) w.rotation.z = -sd / FL.rR;
      if (rep) steer.rotation.y = -rep.steerAngle(s.i, s.step, FL.wheelFront - FL.wheelRear);
      // lights
      const moving = Math.abs(s.v) > 0.05;
      const blink = 0.5 + 0.5 * Math.sin(s.time * 2 * Math.PI * 1.5);
      beacon.material.opacity = moving || s.handling ? 0.35 + 0.65 * blink : 0.25;
      const dir = s.v < -0.02 ? -1 : 1; // blue spot in front when driving forks-first, behind when reversing
      spot.visible = moving;
      spot.position.set(dir > 0 ? 3.6 : -3.4, 0.013, 0);
      for (const z of zones) z.visible = moving || !!s.handling;
    },
  };
}

// ------------------------------------------------------------------------------------ AMR
const AMR_STATE = { idle: '#7cf08a', move: '#33d0ff', loaded: '#2f62d4', handling: '#ffb300', coll: '#ff3b2f' };

function makeAMR(i) {
  const g = new THREE.Group();
  const b = new GeoBuilder();
  b.box(0, 0.2, 0, 0.32, 0.26, 0.7, AMR_BLUE); // body (1.0 x 0.7 overall with the rounded ends)
  for (const x of [-0.16, 0.16]) b.cylY(x, 0.2, 0, 0.34, 0.34, 0.26, AMR_BLUE, 20); // rounded ends
  b.box(0, 0.08, 0, 0.32, 0.07, 0.72, '#22262c'); // bumper skirt
  for (const x of [-0.16, 0.16]) b.cylY(x, 0.08, 0, 0.355, 0.355, 0.07, '#22262c', 20);
  b.box(0, 0.334, 0, 0.62, 0.012, 0.6, '#1f3f8f'); // top rim
  // safety lidars at two diagonal corners (360 deg coverage)
  for (const [x, z] of [[0.36, -0.24], [-0.36, 0.24]]) {
    b.cylY(x, 0.17, z, 0.06, 0.06, 0.09, '#1a1b1e', 12);
    b.cylY(x, 0.22, z, 0.045, 0.06, 0.03, '#f1c40f', 12);
  }
  b.box(0.5, 0.24, 0, 0.02, 0.05, 0.3, '#e8eef9'); // front light bar
  b.box(-0.5, 0.24, 0, 0.02, 0.05, 0.3, '#c0392b'); // rear light bar
  b.box(-0.47, 0.25, 0.2, 0.06, 0.07, 0.07, '#f1c40f'); // e-stop (rear face)
  b.box(-0.5, 0.25, 0.2, 0.03, 0.045, 0.045, '#d62c1f');
  b.box(0.47, 0.2, -0.2, 0.05, 0.06, 0.12, '#111'); // front camera
  for (const z of [-0.37, 0.37]) b.cylZ(0, 0.1, z, 0.1, 0.04, RUBBER, 12); // drive wheels (just visible)
  const body = mesh(b);
  g.add(body);
  // light strip around the body (unlit; colour = state)
  const lb = new GeoBuilder();
  lb.box(0, 0.125, 0.352, 0.32, 0.025, 0.004, '#fff');
  lb.box(0, 0.125, -0.352, 0.32, 0.025, 0.004, '#fff');
  const strip = new THREE.Mesh(lb.build(), new THREE.MeshBasicMaterial({ color: AMR_STATE.idle }));
  g.add(strip);
  const pb = new GeoBuilder();
  pb.box(0, 0.345, 0, 0.8, 0.025, 0.56, '#9ba5b4');
  for (const x of [-0.25, 0, 0.25]) pb.box(x, 0.36, 0, 0.04, 0.01, 0.54, '#7d8796'); // grip ribs
  const plate = mesh(pb);
  g.add(plate);
  const load = loadMesh(i * 5 + 2);
  load.position.set(0, 0.36, 0);
  g.add(load);
  return {
    group: g, pick: [body, plate, ...load.userData.parts], radius: 0.85, height: 0.4,
    // vehicle audit: AMR body (1.0 x 0.7, sim AMR_LEN x AMR_WID) and the carried pallet + carton
    solidParts: () => [{ obj: g, boxes: [[0, 0.2, 0, 0.95, 0.26, 0.65]], label: 'amr', step: 0.1 },
      ...(load.visible ? [{ obj: load, boxes: [[0, 0.075, 0, 1.2, 0.15, 0.8], [0, 0.65, 0, 1.1, 1.0, 0.75]], label: 'amr_load', step: 0.1 }] : [])],
    update(s, rep) {
      const lift = s.loaded ? 0.03 : 0;
      plate.position.y = lift;
      load.position.y = 0.36 + lift;
      load.visible = !!s.loaded;
      const coll = rep && rep.collisionRecency(s.step, s.i, 3) > 0;
      const st = coll ? 'coll' : s.handling ? 'handling' : Math.abs(s.v) > 0.05 ? (s.loaded ? 'loaded' : 'move') : 'idle';
      const on = st === 'handling' ? 0.55 + 0.45 * Math.sin(s.time * 8) : 1;
      strip.material.color.set(AMR_STATE[st]).multiplyScalar(on);
    },
  };
}

// ------------------------------------------------------------------------------------ person
const VESTS = ['#c9ea2f', '#ff8a1c', '#c9ea2f', '#f5e12a', '#c9ea2f'];
const PANTS = ['#2b313b', '#33405a', '#3a3a36', '#263042', '#40362e'];
const SKIN = ['#c89a76', '#a8774f', '#e0b896', '#8a5a3a', '#d9a77f'];
const HELMET = ['#f2f2ee', '#f5d21f', '#2f62d4', '#f2f2ee', '#e2701c'];

/**
 * Articulated person, ~1.75 m. Hierarchy: root > hips (bob) > pelvis/torso (twist) > shoulders > elbows;
 * hips > thighs > knees (shins + shoes). Walk cycle phase from travelled distance (stride 1.45 m),
 * amplitude from speed; standing people shift their weight and look around slowly.
 */
function makePed(i) {
  const r = rng(4242 + i * 31);
  const pick = (arr) => arr[Math.floor(r() * arr.length)];
  const vest = pick(VESTS), pants = pick(PANTS), skin = pick(SKIN), helmet = pick(HELMET);
  const shirt = r() < 0.5 ? '#3c4452' : '#5a6270';
  const scale = 0.93 + r() * 0.12;
  const seed = r() * 100;
  const g = new THREE.Group();
  const root = new THREE.Group();
  root.scale.setScalar(scale);
  g.add(root);
  const parts = [];
  const seg = (builder) => { const m = mesh(builder); parts.push(m); return m; };

  const hips = new THREE.Group(); hips.position.y = 0.93; root.add(hips);
  const pb = new GeoBuilder();
  pb.box(0, 0.02, 0, 0.2, 0.16, 0.34, pants); // pelvis
  hips.add(seg(pb));
  const torso = new THREE.Group(); torso.position.y = 0.08; hips.add(torso);
  const tb = new GeoBuilder();
  tb.box(0, 0.28, 0, 0.22, 0.5, 0.36, shirt); // chest
  tb.box(0.005, 0.27, 0, 0.25, 0.42, 0.39, vest); // hi-vis vest
  for (const y of [0.15, 0.36]) tb.box(0.006, y, 0, 0.255, 0.035, 0.395, '#e6e6e0'); // reflective bands
  tb.box(-0.13, 0.33, 0, 0.02, 0.18, 0.2, '#e6e6e0'); // back logo patch
  tb.box(0, 0.56, 0, 0.09, 0.07, 0.09, skin); // neck
  torso.add(seg(tb));
  const head = new THREE.Group(); head.position.y = 0.6; torso.add(head);
  const hb = new GeoBuilder();
  hb.sphere(0.0, 0.1, 0, 0.105, skin, 10);
  hb.box(0.09, 0.09, 0, 0.03, 0.04, 0.05, skin); // nose
  hb.sphere(0, 0.15, 0, 0.12, helmet, 10); // helmet shell
  hb.box(0.08, 0.1, 0, 0.1, 0.012, 0.2, helmet); // brim
  head.add(seg(hb));
  if (r() < 0.35) { // some carry a hand scanner on the chest strap
    const sb = new GeoBuilder();
    sb.box(0.13, 0.32, 0.08, 0.04, 0.1, 0.06, '#222');
    torso.add(seg(sb));
  }

  const limb = (len, w, d, color, extra) => {
    const lb = new GeoBuilder();
    lb.box(0, -len / 2, 0, w, len, d, color);
    if (extra) extra(lb);
    return seg(lb);
  };
  // arms: shoulder pivot (top of the chest), upper arm, elbow, forearm + hand
  const arms = [-1, 1].map((sg) => {
    const sh = new THREE.Group(); sh.position.set(0, 0.5, sg * 0.22); torso.add(sh);
    sh.add(limb(0.3, 0.09, 0.09, shirt));
    const el = new THREE.Group(); el.position.y = -0.3; sh.add(el);
    el.add(limb(0.27, 0.08, 0.08, shirt, (lb) => { lb.box(0.01, -0.3, 0, 0.07, 0.09, 0.06, skin); lb.box(0, -0.24, 0, 0.085, 0.04, 0.085, '#e8e8e0'); }));
    sh.rotation.x = -sg * 0.06; // arms slightly away from the body
    return { sh, el };
  });
  // legs: hip pivot, thigh, knee, shin + shoe
  const legs = [-1, 1].map((sg) => {
    const hp = new THREE.Group(); hp.position.set(0, -0.02, sg * 0.1); hips.add(hp);
    hp.add(limb(0.44, 0.14, 0.14, pants));
    const kn = new THREE.Group(); kn.position.y = -0.44; hp.add(kn);
    kn.add(limb(0.44, 0.12, 0.12, pants, (lb) => { lb.box(0.05, -0.45, 0, 0.27, 0.07, 0.12, '#17191c'); lb.box(0.15, -0.44, 0, 0.06, 0.06, 0.12, '#f1c40f'); }));
    return { hp, kn };
  });

  return {
    group: g, pick: parts, radius: 0.55, height: 1.75,
    update(s, rep) {
      // gait speed: forward speed, or stepping while turning on the spot (from the yaw rate)
      const speed = Math.max(Math.abs(s.v), rep ? Math.min(0.8, Math.abs(rep.kinematics(s.i, s.step, 1).w) * 0.35) : 0);
      const k = Math.min(1, speed / 1.3); // gait amplitude
      const ph = (s.dist / 1.45) * Math.PI * 2; // one full cycle (two steps) per 1.45 m
      const sn = Math.sin(ph), cs = Math.cos(ph);
      // legs: hip swing, knee flexes during the swing phase (leg moving forward: cos > 0)
      const hipA = 0.42 * k;
      legs[0].hp.rotation.z = sn * hipA;
      legs[1].hp.rotation.z = -sn * hipA;
      legs[0].kn.rotation.z = -(0.08 + 0.85 * Math.max(0, cs) ** 1.5) * k;
      legs[1].kn.rotation.z = -(0.08 + 0.85 * Math.max(0, -cs) ** 1.5) * k;
      // arms swing opposite to the legs, elbows a little bent (more when walking fast)
      arms[0].sh.rotation.z = -sn * 0.38 * k;
      arms[1].sh.rotation.z = sn * 0.38 * k;
      for (const a of arms) a.el.rotation.z = 0.15 + 0.3 * k;
      // pelvis bob (lowest at double support) and slight torso twist / forward lean
      hips.position.y = 0.93 - 0.035 * k * Math.abs(sn) + 0.012 * k;
      hips.rotation.y = 0.07 * sn * k;
      torso.rotation.y = -0.12 * sn * k;
      torso.rotation.z = -0.05 * k;
      // idle: weight shift, breathing, looking around (pure function of time)
      const idle = 1 - k;
      const t = s.time + seed;
      hips.rotation.x = idle * 0.03 * Math.sin(t * 0.7);
      torso.scale.y = 1 + idle * 0.008 * Math.sin(t * 1.9);
      head.rotation.y = idle * 0.6 * Math.sin(t * 0.37) * Math.sin(t * 0.23) + k * 0.06 * sn;
      head.rotation.z = idle * 0.08 * Math.sin(t * 0.29);
    },
  };
}

export function makeAgent(type, i) {
  const a = type === 'forklift' ? makeForklift(i) : type === 'ped' ? makePed(i) : makeAMR(i);
  a.group.traverse((o) => { o.userData.agent = i; });
  return a;
}

/** Flat ring on the floor (selection = blue, collision = red). */
export function makeRing(color, r0, r1) {
  const geo = new THREE.RingGeometry(r0, r1, 40);
  geo.rotateX(-Math.PI / 2);
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9, depthWrite: false }));
  m.renderOrder = 2;
  return m;
}
