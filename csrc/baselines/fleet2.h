// baselines/fleet2.h: CTRL_FLEET2, a stronger central fleet manager, as used by current
// multi-vendor fleet managers / MAPF research:
//  * prioritized planning with space-time reservations (0.5 m tiles): every managed robot, in
//    priority order, reserves the tiles its footprint sweeps along its planned route over a
//    horizon, with entry/exit time windows. A lower-priority robot may use a reserved tile only
//    outside the higher robot's window (+ margin), otherwise it waits before it (SIPP on a path).
//    Current footprints of all robots (managed or not) are hard reservations.
//  * conflict resolution by priority: when a higher-priority robot is blocked by a lower one, the
//    lower one evades (detour to its goal that avoids the higher robot's path, else the nearest
//    side pocket off that path), PIBT-style. Waiting robots re-route around persistent blockers.
//  * station slot management as in CTRL_FLEET; task assignment by the dispatcher (Env.dispatch).
// fleet2_plan runs once per step (from env_step) and leaves per robot the allowed travel distance
// (Agent.f2_allow) and evasion requests; baseline_ctrl acts on them.
//
// The reservation table is thread-local scratch (one environment per thread at a time).
#pragma once

#define F2T   0.5f  // reservation tile size (m)
#define F2W   NW
#define F2H   NH
#define F2K   4     // claims kept per tile (the last slot merges further claims)
#define F2INF 1e9f  // exit time of a hard reservation (s)
#define F2NP  48    // route samples per robot

// claims on one tile: robot own[k] holds it from tin[k] to tout[k] (s from now)
typedef struct {
    int8_t n;
    int8_t own[F2K];
    float tin[F2K], tout[F2K];
} F2Cell;

static __thread F2Cell f2c[F2H * F2W];     // reservation table
static __thread int f2touched[F2H * F2W];  // tiles with claims, cleared at the next plan
static __thread int f2nt;
static __thread float f2px[MAX_AG][F2NP], f2py[MAX_AG][F2NP];  // sampled route ahead per robot (m)
static __thread int f2np[MAX_AG];                              // route samples per robot

// claim tile `cell` for robot own from tin to tout (merged with an existing claim of the same robot)
static void f2_add(int cell, int own, float tin, float tout) {
    F2Cell *c = &f2c[cell];
    for (int k = 0; k < c->n; k++)
        if (c->own[k] == own) {
            c->tin[k] = fminf(c->tin[k], tin);
            c->tout[k] = fmaxf(c->tout[k], tout);
            return;
        }
    if (c->n == 0) f2touched[f2nt++] = cell;
    if (c->n < F2K) {
        c->own[c->n] = (int8_t)own;
        c->tin[c->n] = tin;
        c->tout[c->n] = tout;
        c->n++;
    } else {
        int k = F2K - 1;
        c->own[k] = (int8_t)own;
        c->tin[k] = fminf(c->tin[k], tin);
        c->tout[k] = fmaxf(c->tout[k], tout);
    }
}

// latest exit time among others' claims overlapping [tin, tout] (+margin); -1 if none; who = owner
static float f2_conf(int cell, int self, float tin, float tout, float m, int *who) {
    F2Cell *c = &f2c[cell];
    float r = -1.0f;
    for (int k = 0; k < c->n; k++) {
        if (c->own[k] == self) continue;
        if (tin < c->tout[k] + m && c->tin[k] < tout + m) {
            if (c->tout[k] > r) {
                r = c->tout[k];
                *who = c->own[k];
            }
        }
    }
    return r;
}

// write the tiles touched by the disc (x, y, radius r) to out; returns their number
static int f2_disc(float x, float y, float r, int *out) {
    int n = 0;
    int x0 = (int)floorf((x - r) / F2T), x1 = (int)floorf((x + r) / F2T), y0 = (int)floorf((y - r) / F2T),
        y1 = (int)floorf((y + r) / F2T);
    for (int ty = y0; ty <= y1; ty++)
        for (int tx = x0; tx <= x1; tx++) {
            if (tx < 0 || ty < 0 || tx >= F2W || ty >= F2H) continue;
            float cx = fminf(fmaxf(x, tx * F2T), (tx + 1) * F2T), cy = fminf(fmaxf(y, ty * F2T), (ty + 1) * F2T);
            if (sqr(cx - x) + sqr(cy - y) > r * r) continue;
            out[n++] = ty * F2W + tx;
        }
    return n;
}

// write the tiles under agent a's footprint padded by pad (m) to out (at most 150); returns their number
static int f2_box(Env *e, Agent *a, float pad, int *out) {
    float cx, cy, L, Wd;
    agent_box(e, a, &cx, &cy, &L, &Wd);
    float c = cosf(a->h), s = sinf(a->h);
    int n = 0;
    L += 2 * pad;
    Wd += 2 * pad;
    int nl = (int)ceilf(L / 0.25f), nw = (int)ceilf(Wd / 0.25f);
    for (int i = 0; i <= nl; i++)
        for (int j = 0; j <= nw; j++) {
            float u = -L / 2 + L * i / nl, v = -Wd / 2 + Wd * j / nw;
            int tx = (int)floorf((cx + c * u - s * v) / F2T), ty = (int)floorf((cy + s * u + c * v) / F2T);
            if (tx < 0 || ty < 0 || tx >= F2W || ty >= F2H) continue;
            int id = ty * F2W + tx, dup = 0;
            for (int k = 0; k < n; k++)
                if (out[k] == id) {
                    dup = 1;
                    break;
                }
            if (!dup && n < 150) out[n++] = id;
        }
    return n;
}

// robot is docking or handling (its dock area is hard-reserved)
static int f2_docking(Agent *a) {
    return a->handling || (a->bl_state >= 1 && a->bl_state <= 4);
}

// priority key (higher plans first): evading > docking > loaded > empty, +1 class after 30 s of waiting,
// then older orders first
static float f2_key(Env *e, int i) {
    Agent *a = &e->ag[i];
    float cls = a->f2_evade_t > 0 ? 5 : (f2_docking(a) ? 4 : (a->loaded ? 2 : 1));
    if (a->f2_wait > 150 && cls < 4) cls += 1;  // anti-starvation
    return cls * 1e6f - (float)a->order_t;
}

// sample robot i's route ahead (nav cell steps) up to BP_F2_HORIZON + 2 s of travel into f2px / f2py
static void f2_path(Env *e, int i) {
    Agent *a = &e->ag[i];
    float x = a->x, y = a->y;
    int n = 0;
    f2px[i][n] = x;
    f2py[i][n] = y;
    n++;
    float hor = BP(a, BP_F2_HORIZON) + 2.0f * fabsf(a->v), sacc = 0;
    while (n < F2NP && sacc < hor) {
        float nx, ny;
        nav_follow(e, a->dist, x, y, 1, &nx, &ny);
        float d = sqrtf(sqr(nx - x) + sqr(ny - y));
        if (d < 1e-3f) break;
        sacc += d;
        x = nx;
        y = ny;
        f2px[i][n] = x;
        f2py[i][n] = y;
        n++;
    }
    f2np[i] = n;
}

// station slot management: hold BP_FL_QUEUE before the goal while another robot docks at / next to it
static float f2_station_allow(Env *e, int self) {
    Agent *a = &e->ag[self];
    float allow = 99.0f;
    Station *s = &e->st[a->target];
    float gx = a->type == FORK ? s->ax : s->x, gy = a->type == FORK ? s->ay : s->y;
    if (a->route_left < BP(a, BP_FL_NEAR)) {
        for (int j = 0; j < e->nrob; j++) {
            if (j == self) continue;
            Agent *b = &e->ag[j];
            if (!(b->bl_state >= 1 || b->handling)) continue;
            Station *t = &e->st[b->target];
            float d = sqrtf(sqr(t->x - s->x) + sqr(t->y - s->y));
            float bd = sqrtf(sqr(b->x - gx) + sqr(b->y - gy));
            if (d < 1.5f || bd < 2.5f) allow = fminf(allow, fmaxf(0.0f, a->route_left - BP(a, BP_FL_QUEUE)));
        }
    }
    return allow;
}

// Fleet-2 hard reservations (for all time) of the current footprints of every robot; docking managed
// robots also hold their dock area and (forklifts) the pre-dock / back-out lane; unmanaged moving
// robots a 2 s constant-velocity projection.
static void f2_hard_reservations(Env *e) {
    int cells[200];
    // hard reservations: current footprints of every robot; docking robots also hold their dock area
    for (int i = 0; i < e->nrob; i++) {
        Agent *a = &e->ag[i];
        int n = f2_box(e, a, a->ctrl == CTRL_FLEET2 ? 0.1f : 0.3f, cells);
        for (int k = 0; k < n; k++) f2_add(cells[k], i, 0.0f, F2INF);
        if (a->ctrl == CTRL_FLEET2 && f2_docking(a)) {
            Station *s = &e->st[a->target];
            float dx = a->type == FORK ? s->ax : s->x, dy = a->type == FORK ? s->ay : s->y;
            n = f2_disc(dx, dy, a->type == FORK ? 1.4f : 0.8f, cells);
            for (int k = 0; k < n; k++) f2_add(cells[k], i, 0.0f, F2INF);
            if (a->type == FORK) {  // pre-dock / back-out lane on the station axis
                for (float u = 0.8f; u <= 3.0f; u += 0.7f) {
                    n = f2_disc(s->ax - cosf(s->face) * u, s->ay - sinf(s->face) * u, 0.9f, cells);
                    for (int k = 0; k < n; k++) f2_add(cells[k], i, 0.0f, F2INF);
                }
            }
        }
        if (a->ctrl != CTRL_FLEET2 && fabsf(a->v) > 0.1f) {  // unmanaged robot: short constant-velocity projection
            for (float tp = 0.5f; tp <= 2.0f; tp += 0.5f) {
                n = f2_disc(a->x + a->v * tp * cosf(a->h), a->y + a->v * tp * sinf(a->h), 0.9f, cells);
                for (int k = 0; k < n; k++) f2_add(cells[k], i, 0.0f, tp + 1.0f);
            }
        }
    }
}

// Fleet-2 robots in priority order (highest f2_key first; insertion sort, stable) into ord, their
// keys into key[robot]; clears their evasion requests. Returns the number of managed robots.
static int f2_priority_order(Env *e, int *ord, float *key) {
    int no = 0;
    for (int i = 0; i < e->nrob; i++)
        if (e->ag[i].ctrl == CTRL_FLEET2) {
            key[i] = f2_key(e, i);
            ord[no++] = i;
            e->ag[i].f2_evade_req = -1;
        }
    for (int a1 = 1; a1 < no; a1++) {
        int v = ord[a1], b1 = a1 - 1;
        while (b1 >= 0 && key[ord[b1]] < key[v]) {
            ord[b1 + 1] = ord[b1];
            b1--;
        }
        ord[b1 + 1] = v;
    }
    return no;
}

// Reserve the swept route of managed robot i with time windows (its extent front / back of the
// reference point and half-width rad, at the nominal speed). At the first conflicting claim the
// robot waits once for a passing robot (delays the rest of the route), else stops there:
// f2_allow = the free distance, f2_blk = the blocking robot, f2_inf = blocked for good.
static inline void f2_reserve_route(Env *e, int i, float front, float back, float rad) {
    Agent *a = &e->ag[i];
    int cells[200];
    float vnom = fmaxf(0.3f, BP(a, BP_F2_VNOM) * speed_limit(e, a));
    float m = BP(a, BP_F2_MARGIN), delay = 0.0f;
    int waited = 0, stop = 0;
    float s = 0.0f;
    for (int j = 1; j < f2np[i] && !stop; j++) {
        s += sqrtf(sqr(f2px[i][j] - f2px[i][j - 1]) + sqr(f2py[i][j] - f2py[i][j - 1]));
        if (s < back) continue;  // still under the own footprint (hard-reserved already)
        int n = f2_disc(f2px[i][j], f2py[i][j], rad, cells);
        for (int pass = 0; pass < 2; pass++) {
            float tin = fmaxf(0.0f, (s - front) / vnom) + delay, tout = (s + back) / vnom + delay + 0.5f;
            float worst = -1.0f;
            int who = -1;
            for (int k = 0; k < n; k++) {
                int w2 = -1;
                float c = f2_conf(cells[k], i, tin, tout, m, &w2);
                if (c > worst) {
                    worst = c;
                    who = w2;
                }
            }
            if (worst < 0.0f) {
                for (int k = 0; k < n; k++) f2_add(cells[k], i, tin, tout);
                break;
            }
            float wpos = fmaxf(0.0f, s - front - 0.3f);
            if (wpos < a->f2_allow) {
                a->f2_allow = wpos;
                a->f2_blk = who;
                a->f2_inf = worst >= F2INF * 0.5f;
            }
            if (worst >= F2INF * 0.5f || waited || pass == 1) {
                stop = 1;
                break;
            }
            // wait before this tile until the higher-priority robot has passed
            delay += worst + m - tin;
            waited = 1;
        }
    }
}

// Evasion requests of managed robot i (priority keys key[]): a docking robot stuck for 1.6 s asks
// the nearest non-docking managed robot to evade; a robot physically blocked by a lower-priority one
// asks that one to evade.
static inline void f2_request_evasions(Env *e, int i, const float *key) {
    Agent *a = &e->ag[i];
    if (f2_docking(a) && a->stuck_t > 8) {
        int bj = -1;
        float bd = 9.0f;
        for (int j = 0; j < e->nrob; j++) {
            Agent *b = &e->ag[j];
            if (j == i || b->ctrl != CTRL_FLEET2 || f2_docking(b) || b->f2_evade_t > 0) continue;
            float d = sqr(b->x - a->x) + sqr(b->y - a->y);
            if (d < bd) {
                bd = d;
                bj = j;
            }
        }
        if (bj >= 0 && e->ag[bj].f2_evade_req < 0) e->ag[bj].f2_evade_req = i;
    }
    // a lower-priority robot physically blocks us: ask it to evade
    if (a->f2_inf && a->f2_blk >= 0 && a->f2_blk < e->nrob && a->f2_allow < 1.5f &&
        (a->stuck_t > 3 || fabsf(a->v) < 0.2f)) {
        Agent *b = &e->ag[a->f2_blk];
        if (b->ctrl == CTRL_FLEET2 && key[a->f2_blk] < key[i] && !f2_docking(b) && b->f2_evade_t == 0 &&
            b->f2_evade_req < 0)
            b->f2_evade_req = i;
    }
}

// Plan one step of fleet manager 2 (no-op without CTRL_FLEET2 robots): hard-reserve all current
// footprints (docking robots also their dock area and back-out lane; unmanaged moving robots a 2 s
// constant-velocity projection), then, in priority order, reserve each managed robot's swept route
// with time windows. A robot that meets a conflicting claim gets f2_allow = the distance to it
// (after waiting once for a passing robot); a robot blocked by a lower-priority one asks it to evade.
static void fleet2_plan(Env *e) {
    int any = 0;
    for (int i = 0; i < e->nrob; i++)
        if (e->ag[i].ctrl == CTRL_FLEET2) {
            any = 1;
            break;
        }
    if (!any) return;
    for (int k = 0; k < f2nt; k++) f2c[f2touched[k]].n = 0;
    f2nt = 0;
    f2_hard_reservations(e);
    // priority order
    int ord[MAX_AG];
    float key[MAX_AG];
    int no = f2_priority_order(e, ord, key);
    for (int oi = 0; oi < no; oi++) {
        int i = ord[oi];
        Agent *a = &e->ag[i];
        f2_path(e, i);
        a->f2_allow = 99.0f;
        a->f2_blk = -1;
        a->f2_inf = 0;
        if (a->handling) continue;
        float front, back, rad;
        if (a->type == FORK) {
            front = a->loaded ? FK_LOAD_OFF + LOAD_LEN / 2 : FK_LEN / 2 + FK_FORK_LEN;
            back = FK_LEN / 2;
            rad = FK_WID / 2 + BP(a, BP_F2_PAD);
        } else {
            front = back = (a->loaded ? LOAD_LEN : AMR_LEN) / 2;
            rad = (a->loaded ? 0.4f : AMR_WID / 2) + BP(a, BP_F2_PAD);
        }
        f2_reserve_route(e, i, front, back, rad);
        f2_request_evasions(e, i, key);
    }
}

// evasion for robot i (lower priority) that blocks robot h: re-route to the goal avoiding h's path,
// or else go to the nearest spot off h's path and wait there
static void f2_evade(Env *e, int i, int h) {
    Agent *a = &e->ag[i];
    Agent *b = &e->ag[h];
    int L = agent_layer(a);
    float rr = (b->type == FORK ? 1.2f : 0.7f) + (a->type == FORK ? 1.3f : 0.7f);
    static __thread int saved[NW * NH / 4];
    int ns = 0;
    static __thread uint8_t pm[NW * NH];
    memset(pm, 0, sizeof(pm));
    // h's path, plus its current footprint
    for (int j = 0; j < f2np[h]; j++) {
        int r = (int)ceilf(rr / NRES);
        int cx = (int)(f2px[h][j] / NRES), cy = (int)(f2py[h][j] / NRES);
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++) {
                int x = cx + dx, y = cy + dy;
                if (x < 0 || y < 0 || x >= e->nw || y >= e->nh) continue;
                float wx = (x + 0.5f) * NRES, wy = (y + 0.5f) * NRES;
                if (sqr(wx - f2px[h][j]) + sqr(wy - f2py[h][j]) > rr * rr) continue;
                if (sqr(wx - a->x) + sqr(wy - a->y) < 0.8f) continue;
                int id = nidx(x, y);
                if (e->nav[L][id] || ns >= NW * NH / 4) continue;
                e->nav[L][id] = 1;
                saved[ns++] = id;
                pm[id] = 1;
            }
    }
    float gx, gy;
    agent_goal(e, a, &gx, &gy);
    float rl0 = a->route_left;
    nav_field(e, L, gx, gy, a->dist);
    int sx0 = (int)(a->x / NRES), sy0 = (int)(a->y / NRES);
    float d = (sx0 >= 0 && sy0 >= 0 && sx0 < e->nw && sy0 < e->nh && a->dist[nidx(sx0, sy0)] < 65535)
                  ? a->dist[nidx(sx0, sy0)] * 0.1f
                  : 1e9f;
    int ok = d < 1e8f && d < rl0 + BP(a, BP_DETOUR_MAX), pocket = 0;
    if (!ok) {
        // nearest pocket: BFS on the nav grid with h's path blocked
        static __thread int q[NW * NH];
        static __thread uint8_t seen[NW * NH];
        memset(seen, 0, sizeof(seen));
        int sx = (int)(a->x / NRES), sy = (int)(a->y / NRES), qh = 0, qt = 0, found = -1;
        if (sx >= 0 && sy >= 0 && sx < e->nw && sy < e->nh) {
            q[qt++] = nidx(sx, sy);
            seen[nidx(sx, sy)] = 1;
        }
        while (qh < qt && qt < 3000) {
            int id = q[qh++];
            int x = id % NW, y = id / NW;
            float wx = (x + 0.5f) * NRES, wy = (y + 0.5f) * NRES;
            if (!e->nav[L][id] && sqr(wx - a->x) + sqr(wy - a->y) > 1.0f) {
                // free spot: clear of h's path by a margin (cells around are free too)
                int clear = 1;
                for (int dy = -1; dy <= 1 && clear; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int x2 = x + dx, y2 = y + dy;
                        if (x2 < 0 || y2 < 0 || x2 >= e->nw || y2 >= e->nh || e->nav[L][nidx(x2, y2)]) {
                            clear = 0;
                            break;
                        }
                    }
                if (clear) {
                    found = id;
                    break;
                }
            }
            static const int ddx[4] = {1, -1, 0, 0}, ddy[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; k++) {
                int x2 = x + ddx[k], y2 = y + ddy[k];
                if (x2 < 0 || y2 < 0 || x2 >= e->nw || y2 >= e->nh) continue;
                int j2 = nidx(x2, y2);
                if (seen[j2]) continue;
                seen[j2] = 1;
                // static obstacles block the search; h's path cells may be crossed (we start on it)
                if (e->nav[L][j2] && !pm[j2]) continue;
                q[qt++] = j2;
            }
        }
        for (int k = 0; k < ns; k++) e->nav[L][saved[k]] = 0;
        ns = 0;
        if (found >= 0) {
            nav_field(e, L, (found % NW + 0.5f) * NRES, (found / NW + 0.5f) * NRES, a->dist);
            ok = 1;
            pocket = 1;
        } else
            agent_replan(e, a);
    }
    for (int k = 0; k < ns; k++) e->nav[L][saved[k]] = 0;
    if (ok) {
        a->f2_evade_t = (int)BP(a, BP_F2_EVADE);
        a->f2_pocket = pocket;
        a->route_left = a->prev_dist = nav_dist_at(e, a->dist, a->x, a->y, L);
        a->bl_state = 0;
        a->bl_t = 0;
    }
}
