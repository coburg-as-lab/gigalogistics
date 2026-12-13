// 2D top-down canvas view of one replay. Map coords: x right, y down (same as the canvas).

import { rackLayout } from './scene3d.js';

const ZONE = { 0: '#ece5d8', 1: '#9a9c9f', 2: '#9cc483', 3: '#ddd8cc' };
const RECT = { 1: '#8d877c', 2: '#f4f4f1', 3: '#c39a62', 4: '#bdb6aa', 5: '#6c7075', 7: 'rgba(120,120,116,0.35)', 8: '#5d6166' };
const AGENT = { forklift: '#e2701c', amr: '#2f62d4', ped: '#b5d62a' };

export class View2D {
  constructor(rep, canvas, shared) {
    this.rep = rep;
    this.cv = canvas;
    this.ctx = canvas.getContext('2d');
    this.shared = shared; // {zoom, panX, panY} shared between side-by-side panes
    this._hatch = null;
  }

  /** Map -> canvas transform (fit + shared zoom/pan). */
  transform() {
    const { width: W, height: H } = this.rep.map;
    const cw = this.cv.width, ch = this.cv.height;
    const fit = Math.min((cw * 0.94) / W, (ch * 0.94) / H);
    const k = fit * this.shared.zoom;
    const ox = cw / 2 - (W / 2) * k + this.shared.panX * (cw / this.cv.clientWidth || 1);
    const oy = ch / 2 - (H / 2) * k + this.shared.panY * (ch / this.cv.clientHeight || 1);
    return { k, ox, oy };
  }

  /** canvas css px -> map coords */
  toMap(px, py) {
    const { k, ox, oy } = this.transform();
    const dpr = this.cv.width / (this.cv.clientWidth || 1);
    return [(px * dpr - ox) / k, (py * dpr - oy) / k];
  }

  hatch() {
    if (this._hatch) return this._hatch;
    const c = document.createElement('canvas');
    c.width = c.height = 16;
    const g = c.getContext('2d');
    g.fillStyle = 'rgba(242,196,0,0.55)'; g.fillRect(0, 0, 16, 16);
    g.strokeStyle = 'rgba(20,20,20,0.6)'; g.lineWidth = 4;
    g.beginPath(); g.moveTo(-4, 20); g.lineTo(20, -4); g.moveTo(-4 + 16, 20 + 16); g.lineTo(20 + 16, -4 + 16);
    g.moveTo(-4 - 16, 20 - 16); g.lineTo(20 - 16, -4 - 16); g.stroke();
    this._hatch = this.ctx.createPattern(c, 'repeat');
    return this._hatch;
  }

  draw(step, opts) {
    const { ctx, rep } = this;
    const map = rep.map;
    const cw = this.cv.width, ch = this.cv.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#f3f0ea';
    ctx.fillRect(0, 0, cw, ch);
    const { k, ox, oy } = this.transform();
    ctx.setTransform(k, 0, 0, k, ox, oy);
    const px = 1 / k; // one device pixel in metres

    ctx.fillStyle = '#d6d1c7';
    ctx.fillRect(0, 0, map.width, map.height);
    for (const [x0, y0, x1, y1, kind] of map.zones) {
      ctx.fillStyle = ZONE[kind] || ZONE[0];
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      if (kind === 2 || kind === 3) {
        ctx.strokeStyle = '#e9b824'; ctx.lineWidth = Math.max(0.1, 1.5 * px);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
    // racks
    for (const r of map.racks) {
      const L = rackLayout(r);
      ctx.fillStyle = '#cfc9bd';
      ctx.fillRect(L.x0, L.y0, L.x1 - L.x0, L.y1 - L.y0);
      ctx.strokeStyle = '#3d4043'; ctx.lineWidth = Math.max(0.05, 1.2 * px);
      ctx.strokeRect(L.x0, L.y0, L.x1 - L.x0, L.y1 - L.y0);
      ctx.beginPath();
      for (let i = 1; i < L.nBays; i++) {
        const [a0, b0] = L.toXY(i * L.pitch, 0), [a1, b1] = L.toXY(i * L.pitch, L.depth);
        ctx.moveTo(a0, b0); ctx.lineTo(a1, b1);
      }
      ctx.stroke();
    }
    // rects (overhead obstacles last, hatched and translucent)
    const rects = map.rects.slice().sort((a, b) => (a[4] === 6) - (b[4] === 6));
    for (const [x0, y0, x1, y1, kind] of rects) {
      if (kind === 6) {
        ctx.fillStyle = this.hatch();
        ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.beginPath(); ctx.rect(ox + x0 * k, oy + y0 * k, (x1 - x0) * k, (y1 - y0) * k); ctx.fill();
        ctx.restore();
        continue;
      }
      ctx.fillStyle = RECT[kind] || '#aaa';
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      if (kind === 2 || kind === 4 || kind === 3) {
        ctx.strokeStyle = '#55585c'; ctx.lineWidth = Math.max(0.04, px);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
    // stations: dots coloured by level height
    for (const [x, y, kind, z] of map.stations) {
      const lvl = Math.min(1, z / 6);
      ctx.fillStyle = kind === 0 ? `hsl(215, 60%, ${62 - lvl * 35}%)` : kind === 2 ? '#7a4fb0' : kind === 3 ? '#8a6a3a' : '#2f8f5b';
      ctx.beginPath(); ctx.arc(x, y, Math.max(0.16, 2.5 * px), 0, Math.PI * 2); ctx.fill();
      if (kind === 0 && z > 0.01) {
        // small ticks: one per ~1.5 m of level height
        const n = Math.min(5, Math.round(z / 1.5));
        ctx.fillStyle = '#1f2f4a';
        for (let j = 0; j < n; j++) ctx.fillRect(x - 0.25 + j * 0.13, y + 0.25, 0.08, 0.08);
      }
    }
    // loose pallets
    const st = Math.floor(rep.clampStep(step));
    ctx.fillStyle = '#b98a55';
    for (const p of rep.loosePallets) if (st >= p.t0 && st < p.t1) {
      ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.face); ctx.fillRect(-0.6, -0.4, 1.2, 0.8); ctx.restore();
    }

    // agents
    const states = rep.agents.map((_, i) => rep.sample(i, step));
    if (opts.targets) {
      ctx.lineWidth = Math.max(0.04, 1.2 * px);
      ctx.setLineDash([0.4, 0.3]);
      rep.agents.forEach((a, i) => {
        const s = states[i];
        if (Math.abs(s.tx - s.x) + Math.abs(s.ty - s.y) < 0.3) return;
        ctx.strokeStyle = a.type === 'ped' ? 'rgba(110,130,20,0.55)' : 'rgba(40,40,40,0.45)';
        ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(s.tx, s.ty); ctx.stroke();
      });
      ctx.setLineDash([]);
    }
    rep.agents.forEach((a, i) => {
      const s = states[i];
      ctx.save();
      ctx.translate(s.x, s.y); ctx.rotate(s.h);
      ctx.lineWidth = Math.max(0.03, px);
      ctx.strokeStyle = '#202225';
      if (a.type === 'forklift') {
        ctx.fillStyle = AGENT.forklift; ctx.fillRect(-1.1, -0.55, 2.2, 1.1); ctx.strokeRect(-1.1, -0.55, 2.2, 1.1);
        ctx.fillStyle = '#202225'; ctx.fillRect(-0.7, -0.5, 1.25, 1.0); // overhead guard
        ctx.fillStyle = '#4a4d52'; ctx.fillRect(1.15, -0.31, 1.1, 0.12); ctx.fillRect(1.15, 0.19, 1.1, 0.12);
        if (s.loaded) { ctx.fillStyle = '#c9a16a'; ctx.fillRect(1.16, -0.4, 1.2, 0.8); ctx.strokeRect(1.16, -0.4, 1.2, 0.8); }
      } else if (a.type === 'amr') {
        ctx.fillStyle = AGENT.amr; ctx.fillRect(-0.5, -0.35, 1.0, 0.7); ctx.strokeRect(-0.5, -0.35, 1.0, 0.7);
        if (s.loaded) { ctx.fillStyle = '#c9a16a'; ctx.fillRect(-0.36, -0.24, 0.72, 0.48); ctx.strokeRect(-0.36, -0.24, 0.72, 0.48); }
        ctx.fillStyle = '#ffffff'; ctx.fillRect(0.4, -0.2, 0.07, 0.4);
      } else {
        ctx.fillStyle = AGENT.ped; ctx.beginPath(); ctx.arc(0, 0, 0.25, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(0.35, 0); ctx.stroke();
      }
      ctx.restore();
      // collision ring
      const rc = rep.collisionRecency(step, i);
      if (rc > 0) {
        ctx.strokeStyle = `rgba(229,57,53,${0.3 + 0.7 * rc})`; ctx.lineWidth = Math.max(0.12, 2.5 * px);
        ctx.beginPath(); ctx.arc(s.x, s.y, a.type === 'forklift' ? 1.8 : a.type === 'amr' ? 1.0 : 0.7, 0, Math.PI * 2); ctx.stroke();
      }
      if (i === opts.agent && opts.showSel) {
        ctx.strokeStyle = '#2f6fe4'; ctx.lineWidth = Math.max(0.1, 2 * px);
        ctx.beginPath(); ctx.arc(s.x, s.y, a.type === 'forklift' ? 2.0 : a.type === 'amr' ? 1.1 : 0.8, 0, Math.PI * 2); ctx.stroke();
      }
      // index label when zoomed in enough
      if (k > 9) {
        ctx.fillStyle = '#202225';
        ctx.font = `${11 * px}px system-ui, sans-serif`;
        ctx.fillText(String(i), s.x + 0.5, s.y - 0.6);
      }
    });
    this.states = states;
  }

  /** Index of the agent nearest to css-pixel (px, py), or -1. */
  pick(px, py) {
    const [mx, my] = this.toMap(px, py);
    let best = -1, bd = 2.0;
    (this.states || []).forEach((s, i) => {
      const d = Math.hypot(s.x - mx, s.y - my);
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  }
}
