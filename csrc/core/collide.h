// core/collide.h: collision tests against the static world and between agents.
//
// Static geometry lives on the 0.25 m collision grid (Env.occ / ovh / rk). A footprint box is
// sampled on a 0.2 m lattice (box_cells) and each sample cell is tested against a vertical span
// (VSpan): in 2.5d a cell blocks only if its floor obstacle top is above the span's bottom or
// its overhead obstacle bottom is below the span's top. Agent-agent tests use oriented boxes
// (obb_overlap, separating-axis test).
#pragma once

// per-cell test used by box_cells: g = collision-grid index, ctx = caller data; returns 0 = free,
// else 1 + collision kind
typedef int (*cell_fn)(Env *, int g, void *ctx);

// Sample a box (centre cx, cy; heading h; length L along the heading, width Wd, all in m) on a
// lattice of at most 0.2 m spacing and test the cell under each sample with fn. Returns the
// first non-zero result; a sample outside the grid is a static collision (1 + CW_STATIC).

static int box_cells(Env *e, float cx, float cy, float h, float L, float Wd, cell_fn fn, void *ctx) {
    float c = cosf(h), s = sinf(h);
    int nl = (int)ceilf(L / 0.2f), nw = (int)ceilf(Wd / 0.2f);
    for (int i = 0; i <= nl; i++) {
        float u = -L / 2 + L * i / nl;
        for (int j = 0; j <= nw; j++) {
            float v = -Wd / 2 + Wd * j / nw;
            float px = cx + c * u - s * v, py = cy + s * u + c * v;
            int gx = gx_of(px), gy = gx_of(py);
            if (!in_grid(e, gx, gy)) return CW_STATIC + 1;
            int r = fn(e, gidx(gx, gy), ctx);
            if (r) return r;
        }
    }
    return 0;
}

// vertical extent of the part of an agent being tested (body or forks / load), passed to cell_hit
typedef struct {
    float zlo, zhi;  // bottom and top of the part (m)
    int mode;        // Env.mode (0 = 2d: any floor obstacle blocks, heights are ignored)
    int forks;       // 1 = the forks / load box (may not enter rack-like cells)
    float fork_z;    // fork height (m)
    int loaded;      // carries a pallet
} VSpan;

// cell_fn for box_cells: does the span (VSpan *vctx) hit cell g? Returns 0, or 1 + CW_STATIC /
// CW_RACK (floor obstacle reaching into the span) / CW_OVERHEAD (overhead obstacle below its top).
static int cell_hit(Env *e, int g, void *vctx) {
    VSpan *v = (VSpan *)vctx;
    float occ = e->occ[g] * 0.1f, ovh = e->ovh[g] * 0.1f;
    int rk = e->rk[g];
    // forks and load are solid: outside the load-handling assist (which inserts straight into the
    // served slot and is not collision-checked) they may not enter racks, stacks or trailers
    if (v->mode == 0) return e->occ[g] > 0 ? 1 + (rk >= 0 && v->forks ? CW_RACK : CW_STATIC) : 0;
    if (v->forks && rk >= 0) {
        Rack *r = &e->racks[rk];
        if (r->kind == ST_BLOCK && v->fork_z >= r->nlev * BLOCK_LEV_H + 0.05f) {  // forks carried above a block stack
            if (v->zhi > ovh) return 1 + CW_OVERHEAD;
            return 0;
        }
        return 1 + CW_RACK;
    }
    if (occ > 0 && v->zlo < occ) return 1 + (rk >= 0 ? CW_RACK : CW_STATIC);
    if (v->zhi > ovh) return 1 + CW_OVERHEAD;
    return 0;
}

// Separating-axis gap between two oriented boxes (same box arguments as obb_overlap): the largest
// separation along the four box axes, 0 if they overlap. A lower bound of the true distance (m).
static float obb_gap(float ax, float ay, float ah, float al, float aw, float bx, float by, float bh, float bl,
                     float bw) {
    float axs[4][2] = {{cosf(ah), sinf(ah)}, {-sinf(ah), cosf(ah)}, {cosf(bh), sinf(bh)}, {-sinf(bh), cosf(bh)}};
    float dx = bx - ax, dy = by - ay, g = 0.0f;
    for (int k = 0; k < 4; k++) {
        float ux = axs[k][0], uy = axs[k][1];
        float ra =
            0.5f * al * fabsf(axs[0][0] * ux + axs[0][1] * uy) + 0.5f * aw * fabsf(axs[1][0] * ux + axs[1][1] * uy);
        float rb =
            0.5f * bl * fabsf(axs[2][0] * ux + axs[2][1] * uy) + 0.5f * bw * fabsf(axs[3][0] * ux + axs[3][1] * uy);
        float gk = fabsf(dx * ux + dy * uy) - ra - rb;
        if (gk > g) g = gk;
    }
    return g;
}

// Oriented box overlap by the separating-axis test. Box a: centre (ax, ay), heading ah, length al
// along the heading, width aw; box b likewise. Returns 1 if the boxes overlap (touching counts).
static int obb_overlap(float ax, float ay, float ah, float al, float aw, float bx, float by, float bh, float bl,
                       float bw) {
    float axs[4][2] = {{cosf(ah), sinf(ah)}, {-sinf(ah), cosf(ah)}, {cosf(bh), sinf(bh)}, {-sinf(bh), cosf(bh)}};
    float dx = bx - ax, dy = by - ay;
    for (int k = 0; k < 4; k++) {
        float nx = axs[k][0], ny = axs[k][1];
        float ra = al / 2 * fabsf(axs[0][0] * nx + axs[0][1] * ny) + aw / 2 * fabsf(axs[1][0] * nx + axs[1][1] * ny);
        float rb = bl / 2 * fabsf(axs[2][0] * nx + axs[2][1] * ny) + bw / 2 * fabsf(axs[3][0] * nx + axs[3][1] * ny);
        if (fabsf(dx * nx + dy * ny) > ra + rb) return 0;
    }
    return 1;
}

// Agent footprint used for agent-agent checks: box centre (cx, cy), length L along the heading and
// width Wd (m). A forklift's box includes the forks (or the load) in front of the body; a loaded
// AMR's box is the load (1.2 x 0.8 m).
static void agent_box(Env *e, Agent *a, float *cx, float *cy, float *L, float *Wd) {
    *cx = a->x;
    *cy = a->y;
    *L = agent_len(a);
    *Wd = agent_wid(a);
    if (a->type == FORK) {
        float ext = a->loaded ? (FK_LOAD_OFF + LOAD_LEN / 2 - FK_LEN / 2) : FK_FORK_LEN;
        *L = FK_LEN + ext;
        *cx = a->x + cosf(a->h) * ext / 2;
        *cy = a->y + sinf(a->h) * ext / 2;
    } else if (a->type == AMR && a->loaded) {
        *L = LOAD_LEN;
        *Wd = 0.8f;
    }
    (void)e;
}

// Station index of the standing floor pallet hit by the last static_collision call on this thread
// (-1 = none / other geometry). env_step reads it to let a robot drive off a pallet it already
// overlapped (Agent.ghost_st).
static __thread int g_hit_pallet = -9;

// Static collision test for agent a at its current pose (pedestrians never collide statically).
// Checks the body against the grid with its vertical span, then for a forklift the forks / load
// box (span fork_z .. top of fork or load), then standing floor pallets (not the one at the own
// pick station, the one just set down, or Agent.ghost_st). Returns 0 or 1 + collision kind and
// sets g_hit_pallet.

static int static_collision(Env *e, Agent *a) {
    g_hit_pallet = -1;
    VSpan v;
    v.mode = e->mode;
    v.forks = 0;
    v.fork_z = a->fork_z;
    v.loaded = a->loaded;
    v.zlo = 0.0f;
    v.zhi = agent_top(e, a);
    float L = agent_len(a), Wd = agent_wid(a);
    if (a->type == PED) return 0;
    int r = box_cells(e, a->x, a->y, a->h, L - 0.05f, Wd - 0.05f, cell_hit, &v);
    if (r) return r;
    if (a->type == FORK) {
        // forks / load box in front of the body
        float fl = a->loaded ? LOAD_LEN : FK_FORK_LEN, fw = a->loaded ? LOAD_WID : 0.75f;
        float off = FK_LEN / 2 + fl / 2 + 0.05f;
        if (a->loaded) off = FK_LOAD_OFF;
        VSpan f = v;
        f.forks = 1;
        f.zlo = a->fork_z;
        f.zhi = a->fork_z + (a->loaded ? 0.15f + LOAD_H : 0.06f);
        float fx = a->x + cosf(a->h) * off, fy = a->y + sinf(a->h) * off;
        r = box_cells(e, fx, fy, a->h, fl - 0.05f, fw - 0.05f, cell_hit, &f);
        if (r) return r;
        // pallets standing at floor / dock stations (pending pick or dropped there) are solid for the truck, its forks
        // and its load (except at the station it is serving, where the handling assist takes over)
        for (int k = 0; k < e->nst; k++) {
            Station *s = &e->st[k];
            if (s->rack >= 0 || !s->pal || (k == a->target && a->phase == 0) || k == a->last_st || k == a->ghost_st)
                continue;
            float dx = s->x - a->x, dy = s->y - a->y;
            if (dx * dx + dy * dy > 16.0f) continue;
            if (obb_overlap(fx, fy, a->h, fl - 0.05f, fw - 0.05f, s->x, s->y, s->face, LOAD_LEN - 0.1f,
                            LOAD_WID - 0.1f) ||
                obb_overlap(a->x, a->y, a->h, L - 0.05f, Wd - 0.05f, s->x, s->y, s->face, LOAD_LEN - 0.1f,
                            LOAD_WID - 0.1f)) {
                g_hit_pallet = k;
                return 1 + CW_STATIC;
            }
        }
    }
    if (a->type == AMR) {
        // AMRs (and the load they carry) are blocked by standing pallets too, except at their own station
        float bx, by, bl, bw;
        agent_box(e, a, &bx, &by, &bl, &bw);
        for (int k = 0; k < e->nst; k++) {
            Station *s = &e->st[k];
            if (s->rack >= 0 || !s->pal || (k == a->target && a->phase == 0) || k == a->last_st || k == a->ghost_st)
                continue;
            float dx = s->x - a->x, dy = s->y - a->y;
            if (dx * dx + dy * dy > 9.0f) continue;
            if (obb_overlap(bx, by, a->h, bl - 0.05f, bw - 0.05f, s->x, s->y, s->face, LOAD_LEN - 0.1f,
                            LOAD_WID - 0.1f)) {
                g_hit_pallet = k;
                return 1 + CW_STATIC;
            }
        }
    }
    return 0;
}
