// core/nav.h: route fields on the 0.5 m navigation grid.
//
// nav_field runs Dijkstra from a goal over one nav layer (AMR, FORK or PED inflation) and
// writes, per cell, the route distance to the goal in decimetres (uint16, 65535 = unreachable;
// straight step 5 dm, diagonal 7 dm). Agents follow the field by steepest descent (nav_follow).
#pragma once

// binary min-heap entry for Dijkstra: key = distance (dm), idx = nav cell
typedef struct {
    uint32_t key;
    int idx;
} HeapItem;

// push (key, idx); the heap array must have room
static void heap_push(HeapItem *h, int *n, uint32_t key, int idx) {
    int i = (*n)++;
    h[i].key = key;
    h[i].idx = idx;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (h[p].key <= h[i].key) break;
        HeapItem t = h[p];
        h[p] = h[i];
        h[i] = t;
        i = p;
    }
}

// pop the entry with the smallest key (*n > 0)
static HeapItem heap_pop(HeapItem *h, int *n) {
    HeapItem top = h[0];
    h[0] = h[--(*n)];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < *n && h[l].key < h[m].key) m = l;
        if (r < *n && h[r].key < h[m].key) m = r;
        if (m == i) break;
        HeapItem t = h[m];
        h[m] = h[i];
        h[i] = t;
        i = m;
    }
    return top;
}

// Route field to the goal (gxw, gyw) (m) on nav layer `layer`: Dijkstra over the 8-connected nav
// grid (no corner cutting past blocked cells), written into dist (NW * NH, decimetres, 65535 =
// unreachable). Seeds: the goal cell and free cells within 1 m of it (the goal may lie in an
// inflated cell). Standing floor pallets more than 2.5 m from the goal block the route,
// inflated by 0.5 m.
static void nav_field(Env *e, int layer, float gxw, float gyw, uint16_t *dist) {
    int n = e->nw * e->nh;
    for (int i = 0; i < NW * NH; i++) dist[i] = 65535;
    int gx = (int)(gxw / NRES), gy = (int)(gyw / NRES);
    gx = gx < 0 ? 0 : (gx >= e->nw ? e->nw - 1 : gx);
    gy = gy < 0 ? 0 : (gy >= e->nh ? e->nh - 1 : gy);
    HeapItem *h = (HeapItem *)malloc(sizeof(HeapItem) * NW * NH * 4);
    int hn = 0;
    // standing floor pallets (not the one at the goal) block routes, inflated by 0.5 m
    uint8_t *pmask = NULL;
    for (int k = 0; k < e->nst; k++) {
        Station *s = &e->st[k];
        if (s->rack >= 0 || !s->pal) continue;
        if (sqr(s->x - gxw) + sqr(s->y - gyw) < sqr(2.5f)) continue;
        if (!pmask) pmask = (uint8_t *)calloc(NW * NH, 1);
        float r = 0.5f * LOAD_LEN + 0.5f;
        for (float yy = s->y - r; yy <= s->y + r; yy += NRES * 0.5f)
            for (float xx = s->x - r; xx <= s->x + r; xx += NRES * 0.5f) {
                int cx = (int)(xx / NRES), cy = (int)(yy / NRES);
                if (cx >= 0 && cy >= 0 && cx < e->nw && cy < e->nh) pmask[nidx(cx, cy)] = 1;
            }
    }
    (void)n;
    // seed: goal cell and free cells within 1 m (goal may lie in an inflated cell)
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++) {
            int x = gx + dx, y = gy + dy;
            if (x < 0 || y < 0 || x >= e->nw || y >= e->nh) continue;
            if (e->nav[layer][nidx(x, y)] && !(dx == 0 && dy == 0)) continue;
            uint32_t d0 = (uint32_t)(sqrtf((float)(dx * dx + dy * dy)) * 5.0f);
            dist[nidx(x, y)] = (uint16_t)d0;
            heap_push(h, &hn, d0, nidx(x, y));
        }
    static const int ddx[8] = {1, -1, 0, 0, 1, 1, -1, -1}, ddy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    static const int cost[8] = {5, 5, 5, 5, 7, 7, 7, 7};
    while (hn > 0) {
        HeapItem it = heap_pop(h, &hn);
        if (it.key > dist[it.idx]) continue;
        int x = it.idx % NW, y = it.idx / NW;
        for (int k = 0; k < 8; k++) {
            int nx = x + ddx[k], ny = y + ddy[k];
            if (nx < 0 || ny < 0 || nx >= e->nw || ny >= e->nh) continue;
            int j = nidx(nx, ny);
            if (e->nav[layer][j]) continue;
            if (pmask && pmask[j]) continue;
            if (k >= 4 && (e->nav[layer][nidx(x + ddx[k], y)] || e->nav[layer][nidx(x, y + ddy[k])])) continue;
            uint32_t nd = it.key + cost[k];
            if (nd < dist[j]) {
                dist[j] = (uint16_t)nd;
                if (hn < NW * NH * 4 - 1) heap_push(h, &hn, nd, j);
            }
        }
    }
    free(h);
    free(pmask);
}

// Route distance (m) from (x, y) to the field's goal: the field value at the cell, or (if that
// cell is unreachable) at the nearest reachable cell within 3 rings plus 0.5 m per ring;
// 1e9 if none. `layer` is unused.
static float nav_dist_at(Env *e, uint16_t *dist, float x, float y, int layer) {
    int nx = (int)(x / NRES), ny = (int)(y / NRES);
    float best = 1e9f;
    for (int r = 0; r <= 3 && best > 1e8f; r++)
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++) {
                if (abs(dx) != r && abs(dy) != r) continue;
                int x2 = nx + dx, y2 = ny + dy;
                if (x2 < 0 || y2 < 0 || x2 >= e->nw || y2 >= e->nh) continue;
                uint16_t d = dist[nidx(x2, y2)];
                if (d < 65535) {
                    float v = d * 0.1f + r * NRES;
                    if (v < best) best = v;
                }
            }
    (void)layer;
    return best;
}

// Follow the field's steepest descent for `steps` cells from (x, y) and write the end cell centre
// to (ox, oy): the waypoint `steps` cells ahead on the route. From an unreachable cell, the
// descent starts at the nearest reachable cell within 8 rings.
static void nav_follow(Env *e, uint16_t *dist, float x, float y, int steps, float *ox, float *oy) {
    int nx = (int)(x / NRES), ny = (int)(y / NRES);
    nx = nx < 0 ? 0 : (nx >= e->nw ? e->nw - 1 : nx);
    ny = ny < 0 ? 0 : (ny >= e->nh ? e->nh - 1 : ny);
    if (dist[nidx(nx, ny)] == 65535) {
        // standing inside a masked cell (e.g. wedged between two standing pallets after a drop): start the
        // descent from the nearest reachable cell, so the route still points the way out
        int bx = nx, by = ny;
        float bv = 1e9f;
        for (int r = 1; r <= 8 && bv > 1e8f; r++)
            for (int dy = -r; dy <= r; dy++)
                for (int dx = -r; dx <= r; dx++) {
                    if (abs(dx) != r && abs(dy) != r) continue;
                    int x2 = nx + dx, y2 = ny + dy;
                    if (x2 < 0 || y2 < 0 || x2 >= e->nw || y2 >= e->nh) continue;
                    uint16_t d = dist[nidx(x2, y2)];
                    if (d < 65535) {
                        float v = d * 0.1f + sqrtf((float)(dx * dx + dy * dy)) * NRES;
                        if (v < bv) {
                            bv = v;
                            bx = x2;
                            by = y2;
                        }
                    }
                }
        nx = bx;
        ny = by;
    }
    for (int s = 0; s < steps; s++) {
        int bx = nx, by = ny;
        uint16_t bd = dist[nidx(nx, ny)];
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                int x2 = nx + dx, y2 = ny + dy;
                if (x2 < 0 || y2 < 0 || x2 >= e->nw || y2 >= e->nh) continue;
                uint16_t d = dist[nidx(x2, y2)];
                if (d < bd) {
                    bd = d;
                    bx = x2;
                    by = y2;
                }
            }
        if (bx == nx && by == ny) break;
        nx = bx;
        ny = by;
    }
    *ox = (nx + 0.5f) * NRES;
    *oy = (ny + 0.5f) * NRES;
}

// nav layer of an agent (Env.nav index): its type
static int agent_layer(Agent *a) {
    return a->type;
}

// the goal point of the navigation: AMR -> station; forklift -> approach point; ped -> spot
static void agent_goal(Env *e, Agent *a, float *gx, float *gy) {
    if (a->type == PED) {
        *gx = a->pgx;
        *gy = a->pgy;
        return;
    }
    Station *s = &e->st[a->target];
    if (a->type == FORK) {
        *gx = s->ax;
        *gy = s->ay;
    } else {
        *gx = s->x;
        *gy = s->y;
    }
}

// recompute the agent's route field to its goal, its route distance (200 m if unreachable) and
// its waypoint (forklift 5 cells ahead, others 4)
static void agent_replan(Env *e, Agent *a) {
    float gx, gy;
    agent_goal(e, a, &gx, &gy);
    nav_field(e, agent_layer(a), gx, gy, a->dist);
    a->prev_dist = nav_dist_at(e, a->dist, a->x, a->y, agent_layer(a));
    if (a->prev_dist > 1e8f) a->prev_dist = 200.0f;
    a->route_left = a->prev_dist;
    nav_follow(e, a->dist, a->x, a->y, a->type == FORK ? 5 : 4, &a->wpx, &a->wpy);
}
