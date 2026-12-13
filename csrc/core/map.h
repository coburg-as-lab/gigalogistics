// core/map.h: procedural map generator for the three families (hall, yard, site = hall + yard),
// and rasterisation of the generated rectangles into the collision grid and the three
// navigation layers.
//
// The generator fills Env.rects (solid / overhead boxes), Env.racks (rack-like storage:
// racks, trailers, block stacks), Env.st (stations = pallet locations) and Env.zones; gen_map
// then drops stations a forklift or AMR cannot actually serve.
#pragma once

// ---------------------------------------------------------------- map objects
// append an obstacle box (corners in any order; zb > 0.05 m makes it an overhead obstacle)
static void add_rect(Env *e, float x0, float y0, float x1, float y1, int kind, float zb, float zt) {
    if (e->nrects >= MAX_RECTS) return;
    Rect *r = &e->rects[e->nrects++];
    r->x0 = fminf(x0, x1);
    r->x1 = fmaxf(x0, x1);
    r->y0 = fminf(y0, y1);
    r->y1 = fmaxf(y0, y1);
    r->kind = kind;
    r->zb = zb;
    r->zt = zt;
}

// append a zone (Z_*); later zones overwrite earlier ones when rasterised
static void add_zone(Env *e, float x0, float y0, float x1, float y1, int kind) {
    if (e->nzones >= MAX_ZONES) return;
    Zone *z = &e->zones[e->nzones++];
    z->x0 = x0;
    z->y0 = y0;
    z->x1 = x1;
    z->y1 = y1;
    z->kind = kind;
}

// append a rack-like storage object with nlev level heights; returns its index, -1 when full
static int add_rack(Env *e, float x0, float y0, float x1, float y1, int kind, int nlev, const float *lev) {
    if (e->nracks >= MAX_RACKS) return -1;
    Rack *r = &e->racks[e->nracks];
    r->x0 = fminf(x0, x1);
    r->x1 = fmaxf(x0, x1);
    r->y0 = fminf(y0, y1);
    r->y1 = fmaxf(y0, y1);
    r->kind = kind;
    r->nlev = nlev;
    for (int i = 0; i < nlev; i++) r->lev[i] = lev[i];
    return e->nracks++;
}

static float find_pd(Env *e, Agent *a, Station *s, int hk, float zend);  // core/handling.h

// Append a station: load centre (x, y) at handling height z; face = heading of a forklift
// engaging it; rack = rack index or -1 for a floor spot. The approach point (ax, ay) is the
// forklift body centre FK_LOAD_OFF behind the load centre along the face direction.
static void add_station(Env *e, float x, float y, int kind, float z, float face, int rack) {
    if (e->nst >= MAX_ST) return;
    Station *s = &e->st[e->nst++];
    s->pal = 0;
    s->x = x;
    s->y = y;
    s->kind = kind;
    s->z = z;
    s->face = face;
    s->rack = rack;
    s->ax = x - cosf(face) * FK_LOAD_OFF;
    s->ay = y - sinf(face) * FK_LOAD_OFF;
}

// A rack (block of bays 2.7 m wide or more) along x from x0 to x1, depth along +y from y0, with
// stations on the aisle faces (face_up: the -y face, face_down: the +y face), each bay getting
// a station with probability p_station at a random level. A single-deep rack (depth < 2 m)
// serves each bay from one face only.
static void rack_row(Env *e, float x0, float x1, float y0, float depth, int nlev, const float *lev, int face_up,
                     int face_down, float p_station) {
    int ri = add_rack(e, x0, y0, x1, y0 + depth, ST_RACK, nlev, lev);
    float top = lev[nlev - 1] + 1.4f;
    add_rect(e, x0, y0, x1, y0 + depth, R_RACK, 0, top);
    int nb = (int)((x1 - x0) / 2.7f);
    if (nb < 1) return;
    float bw = (x1 - x0) / nb;
    for (int b = 0; b < nb; b++) {
        float cx = x0 + (b + 0.5f) * bw;
        int added = 0;
        for (int side = 0; side < 2; side++) {
            if ((side == 0 && !face_up) || (side == 1 && !face_down)) continue;
            if (rnd_f(&e->rng) > p_station) continue;
            // a single-deep rack has one pallet position per bay: only one face may serve it (else two
            // station entries share one physical slot and occupancy/restock treat them as separate)
            if (depth < 2.0f && added) continue;
            added = 1;
            int li = rnd_i(&e->rng, nlev);
            if (side == 0)
                add_station(e, cx, y0 + 0.6f, ST_RACK, lev[li], PI_F / 2,
                            ri);  // forks point +y (down) into rack from above
            else
                add_station(e, cx, y0 + depth - 0.6f, ST_RACK, lev[li], -PI_F / 2, ri);
        }
    }
}

// Horizontal wall from x0 to x1 at y (thickness th, height hgt) with ng gaps centred at gx[i],
// gwid[i] wide; a gap gets a lintel (overhead obstacle from height `lintel` up) if lintel > 0.
static void wall_h(Env *e, float x0, float x1, float y, float th, float hgt, int ng, const float *gx, const float *gwid,
                   float lintel) {
    float cur = x0;
    for (int i = 0; i <= ng; i++) {
        float end = (i < ng) ? gx[i] - gwid[i] / 2 : x1;
        if (end > cur) add_rect(e, cur, y, end, y + th, R_WALL, 0, hgt);
        if (i < ng) {
            if (lintel > 0) add_rect(e, gx[i] - gwid[i] / 2, y, gx[i] + gwid[i] / 2, y + th, R_OVERHEAD, lintel, hgt);
            cur = gx[i] + gwid[i] / 2;
        }
    }
}

// vertical wall from y0 to y1 at x, gaps centred at gy[i]; every gap gets a lintel
static void wall_v(Env *e, float y0, float y1, float x, float th, float hgt, int ng, const float *gy, const float *gwid,
                   float lintel) {
    float cur = y0;
    for (int i = 0; i <= ng; i++) {
        float end = (i < ng) ? gy[i] - gwid[i] / 2 : y1;
        if (end > cur) add_rect(e, x, cur, x + th, end, R_WALL, 0, hgt);
        if (i < ng) {
            add_rect(e, x, gy[i] - gwid[i] / 2, x + th, gy[i] + gwid[i] / 2, R_OVERHEAD, lintel, hgt);
            cur = gy[i] + gwid[i] / 2;
        }
    }
}

// a hall (racks, docks, mezzanine with conveyor stations, ducts) inside [ox, ox+w] x [oy, oy+h]
// gate_side: 0 none (dock doors on the bottom wall only), 1 right wall has gates to a yard
static void gen_hall(Env *e, float ox, float oy, float w, float h, int gate_side) {
    uint32_t *r = &e->rng;
    float th = 0.3f, wh = 8.0f;
    add_zone(e, ox, oy, ox + w, oy + h, Z_INDOOR);
    // walkway along the left wall
    add_zone(e, ox + th, oy + th, ox + th + 1.2f, oy + h - th, Z_WALK);
    // walls
    float dg[4] = {ox + w * 0.22f, ox + w * 0.42f, ox + w * 0.62f, ox + w * 0.82f}, dw[3] = {3.2f, 3.2f, 3.2f};
    wall_h(e, ox, ox + w, oy, th, wh, 0, NULL, NULL, 0);
    wall_h(e, ox, ox + w, oy + h - th, th, wh, 0, NULL, NULL, 0);
    wall_v(e, oy + th, oy + h - th, ox, th, wh, 0, NULL, NULL, 0);
    if (gate_side == 1) {
        float gy[2] = {oy + h * 0.3f, oy + h * 0.72f}, gwd[2] = {4.0f, 4.0f};
        wall_v(e, oy + th, oy + h - th, ox + w - th, th, wh, 2, gy, gwd, rnd_r(r, 3.3f, 3.8f));
    } else {
        wall_v(e, oy + th, oy + h - th, ox + w - th, th, wh, 0, NULL, NULL, 0);
    }
    // dock strip along the bottom wall: floor stations (pallet drop/pick spots)
    float dock_y = oy + h - th - 1.0f;
    add_zone(e, ox + 2.0f, oy + h - th - 2.2f, ox + w - 2.0f, oy + h - th, Z_APRON);
    for (int i = 0; i < 4; i++) {
        float dx = dg[i] + rnd_r(r, -0.8f, 0.8f);
        (void)dw;
        add_station(e, dx - 1.0f, dock_y, ST_FLOOR, 0.0f, PI_F / 2, -1);
        add_station(e, dx + 1.0f, dock_y, ST_FLOOR, 0.0f, PI_F / 2, -1);
    }
    // mezzanine with conveyor ends (AMR stations) in the top-right corner
    float mz_w = rnd_r(r, 7.0f, 10.0f), mz_h = rnd_r(r, 5.0f, 6.5f);
    float mx0 = ox + w - th - mz_w, my0 = oy + th;
    if (gate_side == 1) {
        mx0 = ox + w * 0.42f;
    }
    float mzb = rnd_r(r, 2.5f, 2.8f);
    add_rect(e, mx0, my0, mx0 + mz_w, my0 + mz_h, R_MEZZ, mzb, mzb + 0.3f);
    add_rect(e, mx0 + 0.2f, my0 + mz_h - 0.5f, mx0 + 0.5f, my0 + mz_h - 0.2f, R_COLUMN, 0, mzb);
    add_rect(e, mx0 + mz_w - 0.5f, my0 + mz_h - 0.5f, mx0 + mz_w - 0.2f, my0 + mz_h - 0.2f, R_COLUMN, 0, mzb);
    int nconv = 3;
    for (int i = 0; i < nconv; i++) {
        float cx = mx0 + mz_w * (i + 0.7f) / (nconv + 0.4f);
        add_rect(e, cx - 0.4f, my0, cx + 0.4f, my0 + 1.6f, R_BUILDING, 0, 0.9f);  // conveyor stub
        add_station(e, cx, my0 + 2.4f, ST_FLOOR, 0.0f, -PI_F / 2, -1);
    }
    // rack rows between y = my0 + mz_h + 3.2 and dock_y - 3.5, x from ox+2.5 to (mezz or wall) - 2
    float lev3[3] = {0.0f, 1.5f, 3.0f}, lev4[4] = {0.0f, 1.6f, 3.2f, 4.8f};
    int nl = rnd_f(r) < 0.5f ? 3 : 4;
    const float *lev = nl == 3 ? lev3 : lev4;
    float rx0 = ox + th + 1.6f + 2.4f, rx1 = ox + w - th - 3.0f;
    float ry = oy + th + mz_h + 4.4f, ry_end = oy + h - th - 2.2f - 4.6f;
    if (gate_side == 1) rx1 = ox + w - th - 4.2f;
    float aisle =
        rnd_r(r, 5.6f, 6.2f);  // wide aisles (12 Dec: 4.0-4.5 m made opposing docking forklifts block each other)
    // cross aisle position(s)
    int ncross = (rx1 - rx0) > 28 ? 2 : 1;
    float seg_x[4];
    int nseg = ncross + 1;
    float span = rx1 - rx0, cw = 4.6f, segl = (span - ncross * cw) / nseg;
    for (int i = 0; i <= nseg; i++) seg_x[i] = rx0 + i * (segl + cw);
    int first = 1;
    int ducts = 0;
    while (ry + 1.2f < ry_end) {
        int b2b = !first && (ry + 2.4f < ry_end) && rnd_f(r) < 0.7f;
        float depth = b2b ? 2.4f : 1.2f;
        for (int s = 0; s < nseg; s++) {
            float x0 = seg_x[s], x1 = x0 + segl;
            int up = 1, down = 1;
            rack_row(e, x0, x1, ry, depth, nl, lev, up, down, 0.45f);
        }
        float aisle_y = ry + depth;
        // ducts across some aisles (2.5d obstacle)
        if (ducts < 2 && rnd_f(r) < 0.5f && aisle_y + aisle < ry_end) {
            float dz = rnd_r(r, 2.6f, 3.3f);
            float cxs = seg_x[1] - cw;  // in the first cross aisle
            add_rect(e, cxs, aisle_y, cxs + cw, aisle_y + 0.5f, R_OVERHEAD, dz, dz + 0.45f);
            ducts++;
        }
        ry = aisle_y + aisle;
        first = 0;
    }
    // a pipe bridge crossing the main aisle under the mezzanine edge
    float pz = rnd_r(r, 3.0f, 3.6f);
    add_rect(e, ox + th + 1.3f, oy + th + mz_h + 1.0f, ox + w * 0.35f, oy + th + mz_h + 1.4f, R_OVERHEAD, pz,
             pz + 0.4f);
}

// An outdoor yard inside [ox, ox+w] x [oy, oy+h]: fence with a gate at the bottom, a trailer row
// along the top (stations on the trailer beds), a dock apron with a canopy, a pipe bridge,
// block-storage rows, a container, light poles, marshalling and buffer floor stations, and a
// walkway along the bottom fence. fence_left: close the left side too (standalone yard).
static void gen_yard(Env *e, float ox, float oy, float w, float h, int fence_left) {
    uint32_t *r = &e->rng;
    add_zone(e, ox, oy, ox + w, oy + h, Z_OUTDOOR);
    float fh = 2.0f, ft = 0.15f;
    // fence: top, bottom, right; left only if standalone yard
    float gxp[1] = {ox + w * 0.5f}, gwid[1] = {6.0f};
    add_rect(e, ox, oy, ox + w, oy + ft, R_FENCE, 0, fh);
    wall_h(e, ox, ox + w, oy + h - ft, ft, fh, 1, gxp, gwid, -1.0f);  // open gate, no lintel
    add_rect(e, ox + w - ft, oy, ox + w, oy + h, R_FENCE, 0, fh);
    if (fence_left) add_rect(e, ox, oy, ox + ft, oy + h, R_FENCE, 0, fh);
    // trailer row along the top: trailers oriented vertically, rear (doors) facing down
    int ntr = (int)((w - 6.0f) / 4.2f);
    if (ntr > 7) ntr = 7;
    float tw = 2.5f, tl = rnd_r(r, 10.5f, 13.6f);
    float tx0 = ox + w - 3.0f - ntr * 4.2f;
    float bed = 1.2f, lv[1] = {1.2f};
    add_zone(e, tx0 - 1.0f, oy + ft + tl, ox + w - 2.0f, oy + ft + tl + 4.0f, Z_APRON);
    for (int i = 0; i < ntr; i++) {
        float cx = tx0 + i * 4.2f + 2.1f;
        if (rnd_f(r) < 0.2f) continue;  // empty bay
        float y0 = oy + ft + 0.6f, y1 = y0 + tl;
        int ri = add_rack(e, cx - tw / 2, y0, cx + tw / 2, y1, ST_TRAILER, 1, lv);
        add_rect(e, cx - tw / 2, y0, cx + tw / 2, y1, R_TRAILER, 0, 4.0f);
        add_station(e, cx, y1 - 0.65f, ST_TRAILER, bed, -PI_F / 2, ri);
    }
    // canopy over the dock apron (high) and a pipe bridge across the yard (low-ish)
    add_rect(e, tx0 - 1.0f, oy + ft + tl - 1.0f, ox + w - 2.0f, oy + ft + tl + 2.5f, R_OVERHEAD, rnd_r(r, 4.6f, 5.2f),
             5.6f);
    float pby = oy + h * rnd_r(r, 0.55f, 0.65f), pbz = rnd_r(r, 3.2f, 3.8f);
    add_rect(e, ox + 1.0f, pby, ox + w * 0.45f, pby + 0.6f, R_OVERHEAD, pbz, pbz + 0.5f);
    add_rect(e, ox + 1.0f, pby - 0.1f, ox + 1.4f, pby + 0.7f, R_COLUMN, 0, pbz);
    add_rect(e, ox + w * 0.45f - 0.4f, pby - 0.1f, ox + w * 0.45f, pby + 0.7f, R_COLUMN, 0, pbz);
    // block storage: rows of pallet stacks (1-3 high) with stations on the front face
    float by0 = oy + ft + tl + 5.0f;
    int nrow = 2;
    for (int rr = 0; rr < nrow; rr++) {
        float y0 = by0 + rr * 6.4f;
        if (y0 + 2.4f > oy + h - 5.0f) break;
        float x = ox + (fence_left ? 3.0f : 4.0f) + rnd_r(r, 0, 2);
        while (x + 2.6f < tx0 - 3.0f && x + 2.6f < ox + w - 6.0f) {
            float bw = 2.6f;
            int nh = 1 + rnd_i(r, 3);
            float lvs[3] = {0.0f, BLOCK_LEV_H, 2 * BLOCK_LEV_H};
            int ri = add_rack(e, x, y0, x + bw, y0 + 2.4f, ST_BLOCK, nh, lvs);
            add_rect(e, x, y0, x + bw, y0 + 2.4f, R_STACK, 0, nh * BLOCK_LEV_H);
            // pick the top pallet from the front (bottom face), forklift faces up (-y)
            add_station(e, x + bw / 2, y0 + 2.4f - 0.6f, ST_BLOCK, (nh - 1) * BLOCK_LEV_H, -PI_F / 2, ri);
            x += bw + rnd_r(r, 0.3f, 3.5f);
        }
    }
    // containers / sheds and light poles
    float cx0 = ox + w - 8.0f, cy0 = oy + h - 9.0f;
    add_rect(e, cx0, cy0, cx0 + 6.0f, cy0 + 2.4f, R_BUILDING, 0, 2.6f);
    for (int i = 0; i < 3; i++) {
        float px = ox + w * (0.25f + 0.25f * i), py = oy + h - 3.2f;
        add_rect(e, px, py, px + 0.3f, py + 0.3f, R_COLUMN, 0, 8.0f);
    }
    // marshalling floor stations (AMR + forklift)
    for (int i = 0; i < 6; i++) {
        float sx = ox + w * (0.12f + 0.14f * i), sy = oy + h - 6.0f;
        add_station(e, sx, sy, ST_FLOOR, 0.0f, PI_F / 2, -1);
    }
    // buffer lane in front of the trailers (pallets staged for loading)
    for (int i = 0; i < 4; i++) {
        float sx = tx0 + 2.0f + i * 4.2f, sy = oy + ft + tl + 3.2f;
        if (sx < ox + w - 3.0f) add_station(e, sx, sy, ST_FLOOR, 0.0f, -PI_F / 2, -1);
    }
    add_zone(e, ox + ft, oy + h - 2.2f, ox + w - ft, oy + h - 1.0f, Z_WALK);
}

// Rasterise the map objects into the collision grid (floor obstacle top Env.occ, overhead
// obstacle bottom Env.ovh, rack index Env.rk, zone Env.zn; the map border is solid) and build the
// three nav layers: a 0.5 m cell is blocked for a layer if a floor obstacle lies within the
// layer's inflation radius (AMR 0.55 m, FORK 0.95 m, PED 0.3 m) or, in 2.5d, an overhead
// obstacle hangs below the layer's travel height (AMR 1.6 m, FORK 2.3 m, PED 1.9 m).
static void rasterize(Env *e) {
    e->gw = (int)ceilf(e->W / RES);
    e->gh = (int)ceilf(e->H / RES);
    e->nw = (int)ceilf(e->W / NRES);
    e->nh = (int)ceilf(e->H / NRES);
    memset(e->occ, 0, sizeof(e->occ));
    memset(e->ovh, NO_OVH, sizeof(e->ovh));
    memset(e->rk, -1, sizeof(e->rk));
    memset(e->zn, Z_OUTDOOR, sizeof(e->zn));
    for (int i = 0; i < e->nzones; i++) {
        Zone *z = &e->zones[i];
        for (int gy = gx_of(z->y0); gy < (int)ceilf(z->y1 / RES); gy++)
            for (int gx = gx_of(z->x0); gx < (int)ceilf(z->x1 / RES); gx++)
                if (in_grid(e, gx, gy)) e->zn[gidx(gx, gy)] = z->kind;
    }
    for (int i = 0; i < e->nrects; i++) {
        Rect *r = &e->rects[i];
        int x0 = (int)floorf(r->x0 / RES + 0.01f), x1 = (int)ceilf(r->x1 / RES - 0.01f);
        int y0 = (int)floorf(r->y0 / RES + 0.01f), y1 = (int)ceilf(r->y1 / RES - 0.01f);
        for (int gy = y0; gy < y1; gy++)
            for (int gx = x0; gx < x1; gx++) {
                if (!in_grid(e, gx, gy)) continue;
                int g = gidx(gx, gy);
                if (r->zb > 0.05f) {  // overhead
                    int b = (int)(r->zb * 10);
                    if (b < e->ovh[g]) e->ovh[g] = (uint8_t)b;
                } else {
                    int t = (int)ceilf(r->zt * 10);
                    if (t > 250) t = 250;
                    if (t > e->occ[g]) e->occ[g] = (uint8_t)t;
                }
            }
    }
    for (int i = 0; i < e->nracks; i++) {
        Rack *r = &e->racks[i];
        int x0 = (int)floorf(r->x0 / RES + 0.01f), x1 = (int)ceilf(r->x1 / RES - 0.01f);
        int y0 = (int)floorf(r->y0 / RES + 0.01f), y1 = (int)ceilf(r->y1 / RES - 0.01f);
        for (int gy = y0; gy < y1; gy++)
            for (int gx = x0; gx < x1; gx++)
                if (in_grid(e, gx, gy)) e->rk[gidx(gx, gy)] = (int8_t)i;
    }
    // out-of-map border is solid
    for (int gx = 0; gx < e->gw; gx++) {
        e->occ[gidx(gx, 0)] = 250;
        e->occ[gidx(gx, e->gh - 1)] = 250;
    }
    for (int gy = 0; gy < e->gh; gy++) {
        e->occ[gidx(0, gy)] = 250;
        e->occ[gidx(e->gw - 1, gy)] = 250;
    }
    // nav layers: inflate floor obstacles; overhead below the agent's travel height blocks it
    const float infl[3] = {0.55f, 0.95f, 0.3f};
    const float clr[3] = {1.6f, 2.3f, 1.9f};
    for (int L = 0; L < 3; L++) {
        int ir = (int)ceilf(infl[L] / RES);
        for (int ny = 0; ny < e->nh; ny++)
            for (int nx = 0; nx < e->nw; nx++) {
                int blocked = 0;
                float cx = (nx + 0.5f) * NRES, cy = (ny + 0.5f) * NRES;
                int cgx = gx_of(cx), cgy = gx_of(cy);
                for (int dy = -ir; dy <= ir && !blocked; dy++)
                    for (int dx = -ir; dx <= ir && !blocked; dx++) {
                        int gx = cgx + dx, gy = cgy + dy;
                        if (!in_grid(e, gx, gy)) {
                            blocked = 1;
                            break;
                        }
                        float px = (gx + 0.5f) * RES, py = (gy + 0.5f) * RES;
                        if (sqr(px - cx) + sqr(py - cy) > sqr(infl[L] + RES * 0.5f)) continue;
                        int g = gidx(gx, gy);
                        if (e->occ[g] > 0) blocked = 1;
                        if (e->mode == 1 && e->ovh[g] < clr[L] * 10) blocked = 1;
                    }
                e->nav[L][nidx(nx, ny)] = (uint8_t)blocked;
            }
    }
}

// Rasterise the map objects (procedural, or a custom layout from core/layout.h) and build the station
// lists per robot type. A station is dropped for forklifts if its approach point is not reachable, the
// mast would hit an overhead obstacle at the handling height, or no pre-dock pose fits (find_pd); floor
// spots in the approach lane of a rack slot or trailer are not used. AMRs serve floor spots whose centre
// is free on the AMR nav layer.
static void map_finish(Env *e) {
    rasterize(e);
    // station lists per robot type; drop unreachable stations
    e->n_st_amr = e->n_st_fork = 0;
    for (int i = 0; i < e->nst; i++) {
        Station *s = &e->st[i];
        if (s->rack < 0) {
            // a floor spot whose pallet would stand in the approach lane of a rack slot or trailer
            // (the lane a forklift needs to line up and back out) is not used for storage
            int blocks = 0;
            for (int k = 0; k < e->nst && !blocks; k++) {
                Station *q = &e->st[k];
                if (q->rack < 0) continue;
                float cq = cosf(q->face), sq = sinf(q->face);
                if (sqr(q->ax - s->x) + sqr(q->ay - s->y) > 25.0f) continue;
                if (obb_overlap(q->ax - cq * 1.75f, q->ay - sq * 1.75f, q->face, 3.5f, 1.6f, s->x, s->y, s->face,
                                LOAD_LEN, LOAD_WID))
                    blocks = 1;
            }
            if (blocks) continue;
        }
        int nx = (int)(s->ax / NRES), ny = (int)(s->ay / NRES);
        int okf = nx >= 0 && ny >= 0 && nx < e->nw && ny < e->nh;
        if (okf) {
            // approach point may sit in an inflated cell; accept if a free cell is within 1 m
            int found = 0;
            for (int dy = -2; dy <= 2 && !found; dy++)
                for (int dx = -2; dx <= 2 && !found; dx++) {
                    int x = nx + dx, y = ny + dy;
                    if (x >= 0 && y >= 0 && x < e->nw && y < e->nh && !e->nav[FORK][nidx(x, y)]) found = 1;
                }
            // a slot whose handling height would put the mast into an overhead obstacle (canopy,
            // pipe bridge, duct) at the approach point is not a valid forklift location
            float cf = cosf(s->face), sf = sinf(s->face), clear = 99.0f;
            for (float u = -1.2f; u <= 2.4f; u += 0.25f)
                for (float v = -0.6f; v <= 0.61f; v += 0.3f) {
                    int gx = gx_of(s->ax + cf * u - sf * v), gy = gx_of(s->ay + sf * u + cf * v);
                    if (in_grid(e, gx, gy)) clear = fminf(clear, e->ovh[gidx(gx, gy)] * 0.1f);
                }
            if (mast_top_of(s->z + 0.32f) + 0.1f > clear) found = 0;
            // the staged handling must fit: a pre-dock pose in the lane where the truck stands clear
            // empty, loaded, and with the forks at the handling level (pick and drop)
            if (found) {
                Agent t;
                memset(&t, 0, sizeof t);
                t.type = FORK;
                t.target = -1;
                t.last_st = -1;
                t.ghost_st = -1;
                if (find_pd(e, &t, s, 1, s->z + 0.17f) < 0 || find_pd(e, &t, s, 2, s->z + 0.03f) < 0) found = 0;
            }
            if (found) e->st_fork[e->n_st_fork++] = i;
        }
        if (s->kind == ST_FLOOR) {
            int ax = (int)(s->x / NRES), ay = (int)(s->y / NRES);
            if (ax >= 0 && ay >= 0 && ax < e->nw && ay < e->nh && !e->nav[AMR][nidx(ax, ay)])
                e->st_amr[e->n_st_amr++] = i;
        }
    }
}

// Generate the map of Env.family from Env.rng (hall 40-50 x 36-44 m, yard 48-60 x 38-46 m,
// site 86-96 x 48-56 m = hall on the left, yard on the right), then rasterise it and build the
// station lists per robot type (map_finish).
static void gen_map(Env *e) {
    e->nrects = e->nracks = e->nst = e->nzones = 0;
    uint32_t *r = &e->rng;
    if (e->family == FAM_HALL) {
        e->W = rnd_r(r, 40, 50);
        e->H = rnd_r(r, 36, 44);
        gen_hall(e, 0, 0, e->W, e->H, 0);
    } else if (e->family == FAM_YARD) {
        e->W = rnd_r(r, 48, 60);
        e->H = rnd_r(r, 38, 46);
        gen_yard(e, 0, 0, e->W, e->H, 1);
    } else {
        e->W = rnd_r(r, 86, 96);
        e->H = rnd_r(r, 48, 56);
        float hw = e->W * rnd_r(r, 0.42f, 0.48f);
        gen_hall(e, 0, 0, hw, e->H, 1);
        // a walkway crossing in front of the gates (outdoor)
        gen_yard(e, hw, 0, e->W - hw, e->H, 0);
        add_zone(e, hw + 0.2f, 1.0f, hw + 1.4f, e->H - 1.0f, Z_WALK);
    }
    map_finish(e);
}
