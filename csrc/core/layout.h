// core/layout.h: custom map layouts (sim_set_layout). Python parses a YAML layout (gigalog/layout.py,
// docs/LAYOUTS.md) into a flat float buffer; an environment with a layout builds its map from that
// buffer instead of the procedural generator, then runs the same rasterisation and station checks
// (map_finish). Spawn zones / points and people goal zones from the buffer are used by lay_spawn
// (core/episode.h) and ped_new_goal (core/peds.h).
//
// Buffer layout (floats; counts and kinds stored as floats):
//   header[LAY_HDR]: version (LAY_VERSION, or LAY_PROC for "procedural map of family f"), family, W, H,
//                    nzones, nrects, nracks, nst, nspawn_zones, nspawn_points, ngoals, 0...
//   zones          x0 y0 x1 y1 kind                       (LAY_ZONE floats each)
//   rects          x0 y0 x1 y1 kind zb zt                 (LAY_RECT)
//   racks          x0 y0 x1 y1 kind nlev lev[6]           (LAY_RACK)
//   stations       x y kind z face rack                   (LAY_ST; rack = index into the racks or -1)
//   spawn zones    x0 y0 x1 y1 type_mask                  (LAY_SPZ; bit 1 << AMR / FORK / PED)
//   spawn points   x y heading type_mask                  (LAY_SPP; heading > LAY_ANY_H: random)
//   people goals   x0 y0 x1 y1                            (LAY_GOAL)
// A LAY_PROC buffer is only the header: the environment keeps procedural maps but of a fixed family.
#pragma once

#define LAY_HDR     16
#define LAY_VERSION 1
#define LAY_PROC    (-1)
#define LAY_ZONE    5
#define LAY_RECT    7
#define LAY_RACK    12
#define LAY_ST      6
#define LAY_SPZ     5
#define LAY_SPP     4
#define LAY_GOAL    4
#define LAY_ANY_H   50.0f  // spawn point heading above this: random heading
#define LAY_MAX_SP  64     // spawn zones / points / people goal zones per layout

// header field k of the layout of e (as int)
static inline int lay_n(const Env *e, int k) {
    return (int)e->lay[k];
}

// start of section s (0 zones, 1 rects, 2 racks, 3 stations, 4 spawn zones, 5 spawn points, 6 goals)
static const float *lay_sec(const Env *e, int s) {
    static const int width[7] = {LAY_ZONE, LAY_RECT, LAY_RACK, LAY_ST, LAY_SPZ, LAY_SPP, LAY_GOAL};
    const float *p = e->lay + LAY_HDR;
    for (int k = 0; k < s; k++) p += lay_n(e, 4 + k) * width[k];
    return p;
}

// Check a layout buffer of n floats: 0 if it is valid, else a negative code (-1 header / version, -2 size,
// -3 counts above the C limits, -4 length does not match the counts, -5 bad rack level count, -6 station
// rack index out of range, -7 a kind out of range).
static int lay_check(const float *b, int n) {
    if (!b || n < LAY_HDR) return -1;
    int ver = (int)b[0], fam = (int)b[1];
    if (fam < 0 || fam > 2) return -1;
    if (ver == LAY_PROC) return n == LAY_HDR ? 0 : -4;
    if (ver != LAY_VERSION) return -1;
    if (!(b[2] >= 4.0f && b[2] <= MAXW && b[3] >= 4.0f && b[3] <= MAXH)) return -2;
    int c[7];
    for (int k = 0; k < 7; k++) c[k] = (int)b[4 + k];
    const int lim[7] = {MAX_ZONES, MAX_RECTS, MAX_RACKS, MAX_ST, LAY_MAX_SP, LAY_MAX_SP, LAY_MAX_SP};
    for (int k = 0; k < 7; k++)
        if (c[k] < 0 || c[k] > lim[k]) return -3;
    long need = LAY_HDR + (long)c[0] * LAY_ZONE + (long)c[1] * LAY_RECT + (long)c[2] * LAY_RACK + (long)c[3] * LAY_ST +
                (long)c[4] * LAY_SPZ + (long)c[5] * LAY_SPP + (long)c[6] * LAY_GOAL;
    if (need != n) return -4;
    const float *p = b + LAY_HDR;
    for (int i = 0; i < c[0]; i++, p += LAY_ZONE)
        if ((int)p[4] < Z_INDOOR || (int)p[4] > Z_APRON) return -7;
    for (int i = 0; i < c[1]; i++, p += LAY_RECT)
        if ((int)p[4] < R_RACK || (int)p[4] > R_COLUMN) return -7;
    for (int i = 0; i < c[2]; i++, p += LAY_RACK) {
        if ((int)p[5] < 1 || (int)p[5] > 6) return -5;
        if ((int)p[4] < ST_RACK || (int)p[4] > ST_BLOCK) return -7;
    }
    for (int i = 0; i < c[3]; i++, p += LAY_ST) {
        if ((int)p[5] < -1 || (int)p[5] >= c[2]) return -6;
        if ((int)p[2] < ST_RACK || (int)p[2] > ST_BLOCK) return -7;
    }
    return 0;
}

// Build the map of e from its layout (same helpers and downstream steps as gen_map; draws no random numbers)
static void lay_map(Env *e) {
    e->nrects = e->nracks = e->nst = e->nzones = 0;
    e->W = e->lay[2];
    e->H = e->lay[3];
    const float *p = lay_sec(e, 0);
    for (int i = 0; i < lay_n(e, 4); i++, p += LAY_ZONE) add_zone(e, p[0], p[1], p[2], p[3], (int)p[4]);
    for (int i = 0; i < lay_n(e, 5); i++, p += LAY_RECT) add_rect(e, p[0], p[1], p[2], p[3], (int)p[4], p[5], p[6]);
    for (int i = 0; i < lay_n(e, 6); i++, p += LAY_RACK)
        add_rack(e, p[0], p[1], p[2], p[3], (int)p[4], (int)p[5], p + 6);
    for (int i = 0; i < lay_n(e, 7); i++, p += LAY_ST) add_station(e, p[0], p[1], (int)p[2], p[3], p[4], (int)p[5]);
    map_finish(e);
}

// Nav cells whose centres lie inside [x0, x1] x [y0, y1] (at least the cell of the rectangle's centre):
// first column / row and counts
static void lay_cells(const Env *e, const float *r, int *nx0, int *ny0, int *cx, int *cy) {
    int a0 = (int)ceilf(r[0] / NRES - 0.5f), a1 = (int)floorf(r[2] / NRES - 0.5f);
    int b0 = (int)ceilf(r[1] / NRES - 0.5f), b1 = (int)floorf(r[3] / NRES - 0.5f);
    if (a1 < a0) a0 = a1 = (int)((r[0] + r[2]) * 0.5f / NRES);
    if (b1 < b0) b0 = b1 = (int)((r[1] + r[3]) * 0.5f / NRES);
    if (a0 < 0) a0 = 0;
    if (b0 < 0) b0 = 0;
    if (a1 > e->nw - 1) a1 = e->nw - 1;
    if (b1 > e->nh - 1) b1 = e->nh - 1;
    *nx0 = a0;
    *ny0 = b0;
    *cx = a1 >= a0 ? a1 - a0 + 1 : 0;
    *cy = b1 >= b0 ? b1 - b0 + 1 : 0;
}

// Draw a random nav cell inside one of the nr rectangles r (stride floats apart), weighted by cell count;
// writes its centre. Returns 0 if the rectangles hold no cell.
static int lay_draw_cell(Env *e, const float *r, int nr, int stride, float *x, float *y) {
    int total = 0;
    for (int k = 0; k < nr; k++) {
        int a, b, cx, cy;
        lay_cells(e, r + k * stride, &a, &b, &cx, &cy);
        total += cx * cy;
    }
    if (total <= 0) return 0;
    int pick = rnd_i(&e->rng, total);
    for (int k = 0; k < nr; k++) {
        int a, b, cx, cy;
        lay_cells(e, r + k * stride, &a, &b, &cx, &cy);
        if (pick < cx * cy) {
            *x = (a + pick % cx + 0.5f) * NRES;
            *y = (b + pick / cx + 0.5f) * NRES;
            return 1;
        }
        pick -= cx * cy;
    }
    return 0;
}

// Pick a walking goal for pedestrian a inside the layout's people goal zones: a random free PED-layer
// cell, at least 10 m away during the first 100 draws. Keeps the old goal if 200 draws fail.
static void lay_ped_goal(Env *e, Agent *a) {
    const float *g = lay_sec(e, 6);
    for (int tries = 0; tries < 200; tries++) {
        float x, y;
        if (!lay_draw_cell(e, g, lay_n(e, 10), LAY_GOAL, &x, &y)) return;
        int nx = (int)(x / NRES), ny = (int)(y / NRES);
        if (nx < 0 || ny < 0 || nx >= e->nw || ny >= e->nh || e->nav[PED][nidx(nx, ny)]) continue;
        if (tries < 100 && sqr(x - a->x) + sqr(y - a->y) < 100.0f) continue;
        a->pgx = x;
        a->pgy = y;
        return;
    }
}
