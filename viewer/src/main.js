// GigaLogistics replay viewer: entry point.
//
// Reads window.REPLAYS (schema v2, docs/REPLAY_SCHEMA.md), builds the UI, a shared WebGL renderer
// with one scene per replay (View3D) and 2D canvases (View2D), and drives playback.
// Single-pane or side-by-side (two replays in sync, same camera).
//
// Automation: URL hash  #cam=follow&agent=3&t=120&rep=0&mode=3d&play=1&speed=4&sbs=1&ui=0&targets=0&info=0&sel=0&markers=auto|on|off&az=25&el=38&dist=9
// (cam = overview | top | follow | chase | tour; 'free' and 'shot' are set through window.viewer)
// (t in sim seconds; az/el/dist optional camera orbit preset) and window.viewer = { setTime(step), render(), setCamera(name, agent), nFrames, dt, ... }.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Replay } from './replay.js';
import { View3D } from './view3d.js';
import { View2D } from './view2d.js';
import { findMoments, tourCamera, tourPlan, shotPose, makeShot, chaseDistance } from './director.js';

// ------------------------------------------------------------------------------------ data
const reps = (window.REPLAYS || []).map((r, i) => new Replay(r, i));
if (!reps.length) {
  document.body.innerHTML = '<p style="padding:20px">No replays embedded (window.REPLAYS is empty).</p>';
  throw new Error('no replays');
}
const nFrames = Math.max(...reps.map((r) => r.nFrames));
const dt = reps[0].dt;
const CAMS = ['overview', 'top', 'follow', 'chase', 'onboard', 'tour']; // buttons
const ALL_CAMS = [...CAMS, 'free', 'shot']; // + scripted (window.viewer.setCameraPose / setShot)
const SPEEDS = [0.5, 1, 2, 4, 8, 16];
const TYPE_NAME = { forklift: 'Forklift', amr: 'AMR', ped: 'Pedestrian' };
const POLICY_DOT = { ppo: '#2456d6', baseline: '#e2701c' };

// ------------------------------------------------------------------------------------ state
const hp = Object.fromEntries(new URLSearchParams(location.hash.replace(/^#/, '')));
const state = {
  cur: clampInt(+hp.rep || 0, 0, reps.length - 1),
  sbs: hp.sbs === '1' && reps.length > 1,
  mode: hp.mode === '2d' ? '2d' : '3d',
  step: hp.t ? Math.max(0, Math.min(nFrames - 1, +hp.t / dt)) : 0,
  playing: hp.play === '1',
  speed: +hp.speed > 0 ? +hp.speed : 1,
  cam: CAMS.includes(hp.cam) ? hp.cam : 'overview',
  info: hp.info !== '0', // agent info box (follow / chase / tour / selection)
  sel: hp.sel !== '0', // selection ring (sel=0 hides it, e.g. for showreels)
  shot: null, // scripted shot for cam 'shot'
  agent: hp.agent !== undefined ? Math.max(0, +hp.agent | 0) : 0,
  selected: hp.agent !== undefined, // show selection ring / info only once something is chosen
  targets: hp.targets !== '0',
  ui: hp.ui !== '0',
  markers: ['on', 'off'].includes(hp.markers) ? hp.markers : 'auto', // overview dots above agents
  score: hp.score === '1', // side-by-side scoreboard (orders delivered / collisions, both replays)
};
let dirty = true;

function clampInt(v, a, b) { return Math.max(a, Math.min(b, Math.round(v) || 0)); }
/** Replay indices shown in the panes. */
function paneReps() { return state.sbs ? [state.cur, (state.cur + 1) % reps.length] : [state.cur]; }

// ------------------------------------------------------------------------------------ DOM
const title = window.VIEWER_TITLE || reps[0].meta.title || 'GigaLogistics replay';
document.title = title;
const app = document.getElementById('app') || document.body.appendChild(Object.assign(document.createElement('div'), { id: 'app' }));
app.innerHTML = `
<header>
  <h1></h1>
  <div class="seg" id="repSeg"></div>
  <div class="seg"><button id="sbsBtn" title="Show two replays side by side, in sync">Side by side</button></div>
  <div class="spacer"></div>
  <div class="seg" id="modeSeg"><button data-m="2d">2D</button><button data-m="3d">3D</button></div>
</header>
<div id="stage">
  <canvas id="c3d" tabindex="0"></canvas>
  <div id="panes"></div>
  <div class="cams seg" id="camSeg">${CAMS.map((c) => `<button data-c="${c}">${c[0].toUpperCase() + c.slice(1)}</button>`).join('')}</div>
  <div class="hint" id="hint"></div>
  <div class="caption" id="caption"></div>
  <div class="score" id="score"></div>
</div>
<footer>
  <button class="ib" id="playBtn" title="Play / pause (space)">&#9654;</button>
  <button class="ib" id="stepBtn" title="Step one frame (right arrow)">&#9197;</button>
  <div class="scrubwrap"><div class="marks" id="marks"></div><input type="range" id="scrub" min="0" max="${nFrames - 1}" step="0.01" value="0"></div>
  <span class="time" id="timeTxt"></span>
  <select id="speedSel" title="Playback speed">${SPEEDS.map((s) => `<option value="${s}">${s}x</option>`).join('')}</select>
  <label><input type="checkbox" id="tgtChk"> targets</label>
</footer>`;
app.querySelector('h1').textContent = title;
document.body.classList.toggle('noui', !state.ui);
const $ = (id) => document.getElementById(id);
const stage = $('stage'), canvas3d = $('c3d'), panesEl = $('panes');

// replay segmented switch
const repSeg = $('repSeg');
reps.forEach((r, i) => {
  const b = document.createElement('button');
  b.textContent = r.label;
  b.title = `${r.meta.policy || ''} · seed ${r.meta.seed ?? '?'} · ${r.meta.family || ''}`;
  b.onclick = () => { state.cur = i; state.sbs = false; layout(); };
  repSeg.appendChild(b);
});
$('sbsBtn').disabled = reps.length < 2;
$('sbsBtn').onclick = () => { state.sbs = !state.sbs; layout(); };
$('modeSeg').onclick = (e) => { const m = e.target.dataset.m; if (m) { state.mode = m; layout(); } };
$('camSeg').onclick = (e) => { const c = e.target.dataset.c; if (c) setCamera(c, state.agent); };
$('playBtn').onclick = () => togglePlay();
$('stepBtn').onclick = () => { state.playing = false; setStep(Math.floor(state.step) + 1); };
$('scrub').oninput = (e) => { setStep(+e.target.value); };
$('speedSel').value = String(SPEEDS.includes(state.speed) ? state.speed : 1);
$('speedSel').onchange = (e) => { state.speed = +e.target.value; };
$('tgtChk').checked = state.targets;
$('tgtChk').onchange = (e) => { state.targets = e.target.checked; dirty = true; };
$('hint').textContent = 'Drag to rotate · right-drag or two fingers to pan · wheel or pinch to zoom · click a robot';

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); state.playing = false; setStep(Math.floor(state.step) + (e.shiftKey ? Math.round(5 / dt) : 1)); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); state.playing = false; setStep(Math.ceil(state.step) - (e.shiftKey ? Math.round(5 / dt) : 1)); }
  else if (/^[1-6]$/.test(e.key) && state.mode === '3d') setCamera(CAMS[+e.key - 1], state.agent);
  else if (e.key === 'm' || e.key === 'M') jumpMoment(e.key === 'M' ? -1 : 1);
  else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    e.preventDefault();
    const i = SPEEDS.indexOf(state.speed);
    state.speed = SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, (i < 0 ? 1 : i) + (e.key === 'ArrowUp' ? 1 : -1)))];
    $('speedSel').value = String(state.speed);
  }
});

// ------------------------------------------------------------------------------------ moment markers
// Ticks above the scrub bar for the director's moments (high lifts, trailer loads, people near vehicles,
// AMR picks). Click a tick (or press m / M) to jump there with a director shot on that robot.
const MARK_COLORS = { high_lift: '#e2701c', trailer: '#8e44ad', ped_crossing: '#d62c1f' }; // AMR picks are too frequent to mark
const MARK_SHOT = { high_lift: 'hero', trailer: 'orbit', ped_crossing: 'dolly', amr_pick: 'orbit' };
let marks = [];
function buildMarks() {
  const el = $('marks');
  el.innerHTML = '';
  if (state.mode !== '3d') { marks = []; return; }
  marks = findMoments(reps[state.cur]).filter((m) => MARK_COLORS[m.kind]).sort((a, b) => a.t0 - b.t0);
  for (const m of marks) {
    const d = document.createElement('div');
    d.className = 'mark';
    const mid = Math.max(0, Math.min(nFrames - 1, m.t0 + (m.t1 - m.t0) * 0.25));
    d.style.left = `calc(${(100 * mid) / Math.max(1, nFrames - 1)}% - 4px)`;
    d.style.background = MARK_COLORS[m.kind];
    d.title = `${m.label} · ${fmtTime(Math.max(0, m.t0))}`;
    d.onclick = () => playMoment(m);
    el.appendChild(d);
  }
}
function playMoment(m) {
  const t0 = Math.max(0, m.t0), t1 = Math.min(nFrames - 1, m.t1);
  state.shot = makeShot(reps[paneReps()[0]], MARK_SHOT[m.kind] || 'orbit', m.agent, t0, t1, paneAspect(),
    m.other >= 0 ? { other: m.other } : {});
  state.agent = m.agent; state.selected = true;
  setStep(t0);
  setCamera('shot');
  state.playing = true;
}
function jumpMoment(dir) {
  if (!marks.length) return;
  const cur = state.step;
  const m = dir > 0 ? marks.find((q) => q.t0 > cur + 1) || marks[0] : [...marks].reverse().find((q) => q.t0 < cur - 1) || marks[marks.length - 1];
  playMoment(m);
}

function togglePlay() {
  if (!state.playing && state.step >= nFrames - 1) state.step = 0;
  state.playing = !state.playing;
  dirty = true;
}
function setStep(s) { state.step = Math.max(0, Math.min(nFrames - 1, s)); dirty = true; }

// ------------------------------------------------------------------------------------ 3D
const renderer = new THREE.WebGLRenderer({ canvas: canvas3d, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const views3d = []; // lazily built per replay index
function view3d(i) { return views3d[i] || (views3d[i] = new View3D(reps[i])); }

// master camera + orbit controls; pane cameras copy / offset from it
const master = new THREE.PerspectiveCamera(50, 1, 0.1, 5000);
const controls = new OrbitControls(master, canvas3d);
controls.enableDamping = false;
controls.screenSpacePanning = true;
controls.maxPolarAngle = Math.PI * 0.495;
controls.addEventListener('change', () => { dirty = true; });

function mapCentre() { const m = reps[state.cur].map; return new THREE.Vector3(m.width / 2, 0, m.height / 2); }
function paneAspect() {
  const w = stage.clientWidth / paneReps().length, h = stage.clientHeight;
  return w / Math.max(1, h);
}

/** Switch camera mode and place the camera at a sensible preset. */
function setCamera(name, agentIdx, view = {}) {
  view = view || {};
  if (!ALL_CAMS.includes(name)) name = 'overview';
  state.cam = name;
  if (name !== 'free') { master.fov = 50; master.updateProjectionMatrix(); }
  if (agentIdx !== undefined && agentIdx !== null && agentIdx >= 0) { state.agent = agentIdx | 0; state.selected = true; }
  const m = reps[state.cur].map;
  const D = Math.max(m.width, m.height);
  controls.enabled = !['chase', 'onboard', 'tour', 'shot'].includes(name);
  controls.enableRotate = name !== 'top';
  controls.minPolarAngle = 0;
  if (name === 'overview') {
    const c = mapCentre(), R = Math.hypot(m.width, m.height) / 2;
    const dist = view.dist ?? (R / Math.sin(THREE.MathUtils.degToRad(master.fov / 2))) * 0.66 + 4;
    const pol = THREE.MathUtils.degToRad(90 - (view.el ?? 40)), az = THREE.MathUtils.degToRad(view.az ?? -28);
    controls.target.copy(c);
    master.position.set(c.x + dist * Math.sin(pol) * Math.sin(az), dist * Math.cos(pol), c.z + dist * Math.sin(pol) * Math.cos(az));
  } else if (name === 'top') {
    const c = mapCentre(), asp = paneAspect();
    const fov = THREE.MathUtils.degToRad(master.fov);
    const h = (Math.max(m.height, m.width / asp) * 1.04) / (2 * Math.tan(fov / 2));
    controls.target.copy(c);
    master.position.set(c.x, h, c.z + 0.001);
  } else if (name === 'follow') {
    // orbit offset relative to the robot: az = 0 behind it, 90 = its left side; el = elevation
    updateViews(); // make sure agent states exist
    const v = view3d(state.cur), ai = clampAgent(v), p = v.agentPos(ai);
    const s = v.states[ai] || { h: 0 };
    const az = THREE.MathUtils.degToRad(view.az ?? 25), el = THREE.MathUtils.degToRad(view.el ?? 38);
    const dist = view.dist ?? 9;
    const a = s.h + Math.PI + az; // direction from robot to camera (map frame)
    controls.target.copy(p);
    master.position.set(p.x + Math.cos(a) * Math.cos(el) * dist, p.y + Math.sin(el) * dist, p.z + Math.sin(a) * Math.cos(el) * dist);
  } else if (name === 'free' && view.pos) {
    // scripted pose (window.viewer.setCameraPose): [x, h, y] map coords = three (X, Y, Z)
    master.position.set(view.pos[0], view.pos[1], view.pos[2]);
    controls.target.set(view.target[0], view.target[1], view.target[2]);
    if (view.fov) { master.fov = view.fov; master.updateProjectionMatrix(); }
  }
  master.up.set(0, 1, 0);
  controls.update();
  updateUI();
  dirty = true;
}
function clampAgent(v) { return Math.max(0, Math.min(v.rep.agents.length - 1, state.agent)); }

function updateViews() {
  const scripted = ['chase', 'onboard', 'tour', 'shot'].includes(state.cam);
  const opts = { targets: state.targets, agent: state.agent, showSel: state.selected && state.sel && !scripted };
  for (const i of paneReps()) view3d(i).update(state.step, opts);
}

const _v = new THREE.Vector3(), _d = new THREE.Vector3();
/** Place pane camera `cam` for view `v` according to the camera mode. */
function poseCamera(v, cam, aspect) {
  cam.fov = master.fov; cam.aspect = aspect; cam.near = 0.1; cam.far = master.far;
  if ((state.cam === 'tour' || state.cam === 'shot') && state.pose) {
    // director camera: pose computed once per frame from the first pane (same camera in both panes)
    const p = state.pose;
    cam.fov = p.fov || 50;
    cam.position.set(p.pos[0], p.pos[1], p.pos[2]);
    cam.lookAt(_v.set(p.target[0], p.target[1], p.target[2]));
    v.shadowFocus(p.agent >= 0 ? v.agentPos(Math.min(p.agent, v.rep.agents.length - 1), _d) : _v);
  } else if (state.cam === 'chase') {
    const ai = clampAgent(v), s = v.states[ai], type = v.rep.agents[ai].type;
    const dist0 = type === 'forklift' ? 5.2 : type === 'amr' ? 3.6 : 3.2, eye = type === 'forklift' ? 2.7 : 1.75;
    // pull in when racks / walls are behind the robot (window-smoothed, so no popping)
    const dist = chaseDistance(v.rep, ai, state.step, dist0, eye);
    const dir = _d.set(Math.cos(s.h), 0, Math.sin(s.h));
    cam.position.set(s.x, eye, s.y).addScaledVector(dir, -dist);
    cam.lookAt(_v.set(s.x, type === 'forklift' ? 1.3 : 0.9, s.y).addScaledVector(dir, 4));
    v.shadowFocus(_v);
  } else if (state.cam === 'onboard') {
    // onboard camera: forklift = on the carriage looking along the forks (above the load when loaded),
    // AMR = front bumper, person = eye level
    const ai = clampAgent(v), s = v.states[ai], type = v.rep.agents[ai].type;
    const c = Math.cos(s.h), sn = Math.sin(s.h);
    let fwd = 0.55, h = 0.45, lookH = 0.35;
    if (type === 'forklift') { fwd = 1.3; h = Math.max(0, s.fz) + (s.loaded ? 1.4 : 0.45); lookH = Math.max(0, s.fz) + (s.loaded ? 0.6 : 0.1); }
    else if (type === 'ped') { fwd = 0.12; h = 1.65; lookH = 1.3; }
    cam.near = 0.05; cam.fov = 62;
    cam.position.set(s.x + c * fwd, h, s.y + sn * fwd);
    cam.lookAt(_v.set(s.x + c * (fwd + 6), lookH, s.y + sn * (fwd + 6)));
    v.shadowFocus(_d.set(s.x, 0, s.y));
  } else if (state.cam === 'follow') {
    const p = v.agentPos(clampAgent(v), _v);
    cam.position.copy(p).add(_d.copy(master.position).sub(controls.target));
    cam.quaternion.copy(master.quaternion);
    v.shadowFocus(p);
  } else {
    cam.position.copy(master.position);
    cam.quaternion.copy(master.quaternion);
    v.shadowFocus(controls.target);
  }
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld();
}

/** Director pose for 'tour' / 'shot' at the current step (null for other cameras). */
function directorPose() {
  const rep = reps[paneReps()[0]];
  if (state.cam === 'tour') return tourCamera(rep, state.step, null, paneAspect());
  if (state.cam === 'shot' && state.shot) return shotPose(rep, state.shot, state.step, paneAspect());
  return null;
}

function render3d() {
  updateViews();
  const ids = paneReps();
  state.pose = directorPose();
  // follow cam: keep the orbit target on the selected agent of the first pane
  if (state.cam === 'follow') {
    const p = view3d(ids[0]).agentPos(clampAgent(view3d(ids[0])), new THREE.Vector3());
    const delta = p.clone().sub(controls.target);
    if (delta.lengthSq() > 1e-10) { master.position.add(delta); controls.target.copy(p); }
  }
  master.updateMatrixWorld();
  const W = stage.clientWidth, H = stage.clientHeight, pw = W / ids.length;
  renderer.setScissorTest(true);
  ids.forEach((ri, k) => {
    const v = view3d(ri);
    poseCamera(v, v.camera, pw / Math.max(1, H));
    v.updateMarkers(v.camera, state.markers);
    const x = Math.round(k * pw);
    renderer.setViewport(x, 0, Math.round(pw), H);
    renderer.setScissor(x, 0, Math.round(pw), H);
    renderer.render(v.scene, v.camera);
  });
  renderer.setScissorTest(false);
}

// click a robot to select it (3D raycast)
const ray = new THREE.Raycaster();
let downXY = null;
canvas3d.addEventListener('pointerdown', (e) => { downXY = [e.clientX, e.clientY]; });
canvas3d.addEventListener('pointerup', (e) => {
  if (!downXY || Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 5 || e.button !== 0) return;
  const r = canvas3d.getBoundingClientRect();
  const ids = paneReps(), pw = r.width / ids.length;
  const k = Math.min(ids.length - 1, Math.floor((e.clientX - r.left) / pw));
  const v = view3d(ids[k]);
  const nx = ((e.clientX - r.left - k * pw) / pw) * 2 - 1, ny = -((e.clientY - r.top) / r.height) * 2 + 1;
  ray.setFromCamera(new THREE.Vector2(nx, ny), v.camera);
  const hit = ray.intersectObjects(v.pickables, false)[0];
  if (hit) selectAgent(hit.object.userData.agent);
});

function selectAgent(i) {
  state.agent = i; state.selected = true;
  dirty = true;
}

// ------------------------------------------------------------------------------------ 2D
const shared2d = { zoom: 1, panX: 0, panY: 0 };
let paneEls = [];
let views2d = [];

function build2dInteraction(cv, k) {
  let drag = null;
  cv.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, px: shared2d.panX, py: shared2d.panY, moved: false }; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (drag.moved) { shared2d.panX = drag.px + dx; shared2d.panY = drag.py + dy; dirty = true; }
  });
  cv.addEventListener('pointerup', (e) => {
    if (drag && !drag.moved) {
      const r = cv.getBoundingClientRect();
      const i = views2d[k] && views2d[k].pick(e.clientX - r.left, e.clientY - r.top);
      if (i >= 0) selectAgent(i);
    }
    drag = null;
  });
  cv.addEventListener('wheel', (e) => {
    e.preventDefault();
    const v = views2d[k]; if (!v) return;
    const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const [mx, my] = v.toMap(px, py);
    shared2d.zoom = Math.max(0.3, Math.min(40, shared2d.zoom * Math.exp(-e.deltaY * 0.0015)));
    const { k: kk, ox, oy } = v.transform();
    const dpr = cv.width / cv.clientWidth;
    shared2d.panX += px - (mx * kk + ox) / dpr;
    shared2d.panY += py - (my * kk + oy) / dpr;
    dirty = true;
  }, { passive: false });
  cv.addEventListener('dblclick', () => { shared2d.zoom = 1; shared2d.panX = shared2d.panY = 0; dirty = true; });
}

function render2d() {
  const opts = { targets: state.targets, agent: state.agent, showSel: state.selected };
  views2d.forEach((v) => v && v.draw(state.step, opts));
}

// ------------------------------------------------------------------------------------ layout / overlays
function layout() {
  const ids = paneReps();
  panesEl.innerHTML = '';
  paneEls = ids.map((ri, k) => {
    const d = document.createElement('div');
    d.className = 'pane';
    d.style.left = `${(100 * k) / ids.length}%`;
    d.style.width = `${100 / ids.length}%`;
    d.innerHTML = `${state.mode === '2d' ? '<canvas class="c2d"></canvas>' : ''}<div class="plabel"></div><div class="info"></div>`;
    panesEl.appendChild(d);
    return d;
  });
  views2d = [];
  if (state.mode === '2d') {
    paneEls.forEach((d, k) => {
      const cv = d.querySelector('canvas');
      views2d[k] = new View2D(reps[ids[k]], cv, shared2d);
      build2dInteraction(cv, k);
    });
  }
  canvas3d.style.display = state.mode === '3d' ? 'block' : 'none';
  document.body.classList.toggle('mode2d', state.mode === '2d');
  document.body.classList.toggle('sbs', state.sbs);
  resize();
  if (state.cam === 'top') setCamera('top');
  buildMarks();
  updateUI();
  dirty = true;
}

function resize() {
  const W = stage.clientWidth, H = stage.clientHeight;
  if (state.mode === '3d') renderer.setSize(W, H, false);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  for (const d of paneEls) {
    const cv = d.querySelector('canvas.c2d');
    if (cv) { cv.width = Math.max(1, Math.round(d.clientWidth * dpr)); cv.height = Math.max(1, Math.round(d.clientHeight * dpr)); }
  }
  dirty = true;
}
new ResizeObserver(() => resize()).observe(stage);

function fmtTime(s) {
  const t = s * dt, m = Math.floor(t / 60), sec = t - m * 60;
  return `${m}:${sec.toFixed(1).padStart(4, '0')}`;
}

function infoText(rep, i, step) {
  if (!rep.agents[i]) return '';
  const a = rep.agents[i], s = rep.sample(i, step);
  const parts = [`#${a.id} ${TYPE_NAME[a.type] || a.type}`, `${Math.abs(s.v).toFixed(2)} m/s`,
    s.phase ? 'to drop' : 'to pick', s.loaded ? 'loaded' : 'empty'];
  let px = s.x, py = s.y;
  if (a.type === 'forklift') {
    parts.push(`forks ${s.fz.toFixed(2)} m`);
    px += Math.cos(s.h) * 1.75; py += Math.sin(s.h) * 1.75; // distance measured from the load centre
  }
  if (s.handling) {
    const dz = s.fzNext - s.fzPrev;
    const what = dz > 0.005 ? 'lifting' : dz < -0.005 ? 'lowering' : 'handling';
    parts.push(`${s.phase ? 'drop' : 'pick'}: ${a.type === 'forklift' ? what : 'handling'}`);
  }
  if (a.type !== 'ped') parts.push(`target ${Math.hypot(s.tx - px, s.ty - py).toFixed(1)} m away`);
  if (rep.collisionRecency(step, i, 2) > 0) parts.push('COLLISION');
  return parts.join(' · ');
}

/** Side-by-side scoreboard: orders delivered so far by each replay as racing bars, collisions below. */
function updateScore() {
  const el = $('score');
  const ids = paneReps();
  const show = state.score && state.sbs && ids.length > 1;
  el.style.display = show ? '' : 'none';
  if (!show) return;
  const cs = ids.map((i) => reps[i].counters(state.step));
  const fin = ids.map((i) => reps[i].counters(nFrames - 1).orders);
  const max = Math.max(4, ...fin);
  el.innerHTML = '<div class="st">Orders delivered</div>' + ids.map((i, k) => {
    const r = reps[i], pol = (r.meta.policy || '').toLowerCase();
    const name = pol === 'ppo' ? 'PPO policy' : (r.label.match(/\(([^)]+)\)/) || [, r.label])[1];
    return `<div class="row"><span class="nm">${name}</span><span class="bar"><i style="width:${(100 * cs[k].orders) / max}%;` +
      `background:${POLICY_DOT[pol] || '#777'}"></i></span><b>${cs[k].orders}</b><span class="cl">${cs[k].collisions} coll.</span></div>`;
  }).join('');
}

function updateUI() {
  updateScore();
  for (const b of repSeg.children) b.classList.toggle('on', !state.sbs && +[...repSeg.children].indexOf(b) === state.cur);
  $('sbsBtn').classList.toggle('on', state.sbs);
  for (const b of $('modeSeg').children) b.classList.toggle('on', b.dataset.m === state.mode);
  for (const b of $('camSeg').children) b.classList.toggle('on', b.dataset.c === state.cam);
  $('hint').style.display = state.sbs || ['chase', 'onboard', 'tour', 'shot'].includes(state.cam) ? 'none' : '';
  $('hint').textContent = state.mode === '2d' ? 'Drag to pan · wheel to zoom · double-click to reset · click a robot'
    : 'Drag to rotate · right-drag or two fingers to pan · wheel or pinch to zoom · click a robot · keys 1-6 cameras, m next moment';
  $('playBtn').innerHTML = state.playing ? '&#10074;&#10074;' : '&#9654;';
  $('scrub').value = String(state.step);
  $('timeTxt').textContent = `${fmtTime(state.step)} / ${fmtTime(nFrames - 1)}`;
  const ids = paneReps();
  paneEls.forEach((d, k) => {
    const rep = reps[ids[k]], c = rep.counters(state.step);
    const dot = POLICY_DOT[(rep.meta.policy || '').toLowerCase()] || '#777';
    d.querySelector('.plabel').innerHTML =
      `<span class="dot" style="background:${dot}"></span><b></b> <span class="k">·</span> ${c.orders} delivered ` +
      `<span class="k">·</span> ${c.collisions} collisions <span class="k">·</span> ${fmtTime(state.step)}`;
    d.querySelector('.plabel b').textContent = rep.label;
    let infoAgent = state.agent, showInfo = state.selected || ['follow', 'chase', 'onboard'].includes(state.cam);
    if (state.cam === 'tour' || state.cam === 'shot') {
      const p = directorPose();
      infoAgent = p ? p.agent : -1; showInfo = infoAgent >= 0;
    }
    showInfo = showInfo && state.info;
    d.querySelector('.info').textContent = showInfo ? infoText(rep, Math.min(infoAgent, rep.agents.length - 1), state.step) : '';
  });
}

// ------------------------------------------------------------------------------------ main loop
function renderNow() {
  updateUI();
  if (state.mode === '3d') render3d(); else render2d();
  dirty = false;
}

let last = performance.now();
function loop(now) {
  const el = Math.min(0.25, (now - last) / 1000);
  last = now;
  if (state.playing) {
    state.step += (el * state.speed) / dt;
    if (state.step >= nFrames - 1) { state.step = nFrames - 1; state.playing = false; }
    dirty = true;
  }
  if (dirty) renderNow();
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------------------------ automation API
window.viewer = {
  /** Set the playback position in (fractional) simulation steps. */
  setTime(step) { state.playing = false; setStep(+step); },
  /** Fork audit (tools/audit_forks.mjs): pose replay `ri` at step s and list drawn tines / loads inside solid geometry. */
  auditForks(ri, s, tol, bodies) { const v = view3d(ri); v.update(s, { targets: false }); return v.auditForks(s, tol, bodies); },
  /** Event-derived pallets standing at stations [{x, y, z, t0, t1}] (debug / audit). */
  loosePallets(ri) { return reps[ri].loosePallets; },
  /** Side-by-side scoreboard on / off (hash score=1). */
  setScore(on) { state.score = !!on; updateUI(); },
  /** Number of replays in this player. */
  nReplays: reps.length,
  /** Render synchronously (3D or 2D) with the current state. */
  render() { renderNow(); },
  /** Camera: 'overview' | 'top' | 'follow' | 'chase' | 'onboard' | 'tour'; agentIdx selects the robot;
   *  view = {az, el, dist} (degrees / m) optional orbit preset for overview and follow. */
  setCamera(name, agentIdx, view) { setCamera(name, agentIdx, view); },
  /** Scripted camera: {pos: [x, h, y], target: [x, h, y], fov} in map coords (h = height). Orbit controls stay usable. */
  setCameraPose(p) { setCamera('free', undefined, p); },
  /** Director shot (see director.js makeShot): {kind: 'orbit'|'dolly'|'hero'|'crane'|'overview', agent, t0, t1 (s), az?, el?, dist?}. */
  setShot(sh) {
    const rep = reps[paneReps()[0]];
    state.shot = makeShot(rep, sh.kind, sh.agent ?? -1, sh.t0 / dt, sh.t1 / dt, paneAspect(),
      Object.fromEntries(['az', 'el', 'dist', 'fov', 'other', 'hRef'].filter((k) => sh[k] !== undefined).map((k) => [k, sh[k]])));
    setCamera('shot');
    return state.shot;
  },
  /** Interesting moments of replay i (director.js findMoments; t0/t1 in steps). */
  moments(i = state.cur) { return findMoments(reps[clampInt(i, 0, reps.length - 1)]); },
  /** Tour shot plan of the current replay (debugging / shot lists). */
  tourPlan() { return tourPlan(reps[paneReps()[0]], paneAspect()); },
  /** Lower-third caption overlay: html string, or null to hide. */
  setCaption(html) { const c = $('caption'); c.innerHTML = html || ''; c.classList.toggle('on', !!html); },
  setInfo(on) { state.info = !!on; dirty = true; },
  setReplay(i) { state.cur = clampInt(i, 0, reps.length - 1); state.sbs = false; layout(); },
  setSideBySide(on) { state.sbs = !!on && reps.length > 1; layout(); },
  setMode(m) { state.mode = m === '2d' ? '2d' : '3d'; layout(); },
  setTargets(on) { state.targets = !!on; dirty = true; },
  /** Overview markers above agents: 'auto' (far cameras only), 'on' or 'off'. */
  setMarkers(mode) { state.markers = ['on', 'off'].includes(mode) ? mode : 'auto'; dirty = true; },
  play(on = true) { state.playing = !!on; dirty = true; },
  nFrames, dt,
  get state() { return { ...state }; },
  replays: reps,
};

layout();
const hashView = {};
for (const k of ['az', 'el', 'dist']) if (hp[k] !== undefined && !Number.isNaN(+hp[k])) hashView[k] = +hp[k];
setCamera(state.cam, hp.agent !== undefined ? state.agent : undefined, hashView);
renderNow();
window.viewer.ready = true;
requestAnimationFrame(loop);
