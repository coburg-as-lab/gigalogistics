// core/orders.h: transport orders: event recording, the random order generator, the optional
// central dispatcher (order pool + Hungarian re-assignment) and drop re-targeting.
//
// An order is a (pick station, drop station) pair. Agent.phase 0 = driving empty to the pick,
// phase 1 = driving loaded to the drop. Station.pal marks a pallet standing at the location.
#pragma once

// append an event to the replay record (only while Env.record is set, at most MAX_EV)
static void emit(Env *e, int type, int agent, int with, float x, float y, float z, int a, int b) {
    if (!e->record || e->nev >= MAX_EV) return;
    Event *v = &e->ev[e->nev++];
    v->t = e->t;
    v->type = type;
    v->agent = agent;
    v->with = with;
    v->x = x;
    v->y = y;
    v->z = z;
    v->a = a;
    v->b = b;
}

// warehouse-management location lock: a station that is the open pick or drop of another
// robot's order is not handed out again (avoids two trucks queuing at one slot).
static int station_busy(Env *e, int i, int st) {
    for (int j = 0; j < e->nrob; j++) {
        if (j == i) continue;
        Agent *b = &e->ag[j];
        if ((b->phase == 0 && b->st_pick == st) || b->st_drop == st) return 1;
    }
    if (e->dispatch)
        for (int t = 0; t < 2; t++)
            for (int k = 0; k < e->pool_n[t]; k++)
                if (e->pool_p[t][k] == st || e->pool_d[t][k] == st) return 1;
    return 0;
}

// a robot or person stands on the spot (a pallet must not appear under it)
static int near_agent(Env *e, int st) {
    for (int j = 0; j < e->nag; j++)
        if (sqr(e->ag[j].x - e->st[st].x) + sqr(e->ag[j].y - e->st[st].y) < sqr(3.0f)) return 1;
    return 0;
}

// Random order generator (unchanged v1-v3 logic): pick and drop station for robot i (-1 = for the
// dispatcher pool) of the given type. The pick avoids busy stations and empty floor spots next to an
// agent; the drop avoids busy stations and stations holding a pallet (relaxed after 45 / 48 tries),
// and forklift orders move goods between storage (racks, blocks) and docks / trailers (relaxed after
// 40 tries). Returns 0 if the type has fewer than two stations.
static int gen_order(Env *e, int i, int type, int *pp, int *dd) {
    int *lst = type == AMR ? e->st_amr : e->st_fork;
    int n = type == AMR ? e->n_st_amr : e->n_st_fork;
    if (n < 2) return 0;
    int p = lst[rnd_i(&e->rng, n)], d = p;
    for (int tries = 0;
         tries < 60 && (station_busy(e, i, p) || (e->st[p].rack < 0 && !e->st[p].pal && near_agent(e, p))); tries++)
        p = lst[rnd_i(&e->rng, n)];
    for (int tries = 0; tries < 50; tries++) {
        d = lst[rnd_i(&e->rng, n)];
        if (d == p) continue;
        if (tries < 45 && station_busy(e, i, d)) continue;
        if (tries < 48 && e->st[d].pal) continue;  // no drop onto a spot, slot or stack position that holds a pallet
        if (type == FORK) {
            int kp = e->st[p].kind, kd = e->st[d].kind;
            // forklift orders move goods between storage (racks, blocks) and docks / trailers
            int store_p = (kp == ST_RACK || kp == ST_BLOCK), store_d = (kd == ST_RACK || kd == ST_BLOCK);
            if (store_p == store_d && tries < 40) continue;
        }
        break;
    }
    *pp = p;
    *dd = d;
    return 1;
}

// A warehouse-management / fleet-manager dispatcher: open orders wait in a pool (one per robot of
// the type); a free robot takes the order with the shortest empty drive to its pick (minus an
// ageing bonus so no order starves), and every DISP_EVERY steps all robots still driving empty to
// a pick are re-assigned jointly by the Hungarian method (min total empty travel).
#define DISP_EVERY 25                            // steps between two joint re-assignments
#define DISP_AGE_W 0.2f                          // m of empty travel per s of order age
#define DISP_KEEP  15.0f                         // m: a robot keeps its order unless the joint assignment saves more
static __thread uint16_t disp_buf[16][NW * NH];  // route fields from up to 16 robots (per thread)

// route distance (m) on field f to the goal of station st for a robot of the given type
static float disp_goal_dist(Env *e, uint16_t *f, int type, int st) {
    Station *s = &e->st[st];
    return nav_dist_at(e, f, type == FORK ? s->ax : s->x, type == FORK ? s->ay : s->y, type);
}

// a pool order whose pick pallet would appear next to a robot or person cannot be handed out now
static int pick_blocked(Env *e, int p) {
    return e->st[p].rack < 0 && !e->st[p].pal && near_agent(e, p);
}

// top the pool of the type up to one open order per robot of the type (at most 16)
static void pool_fill(Env *e, int i, int type) {
    (void)i;
    int want = 0;
    for (int j = 0; j < e->nrob; j++)
        if (e->ag[j].type == type) want++;
    if (want > 16) want = 16;
    while (e->pool_n[type] < want) {
        int p, d;
        if (!gen_order(e, -1, type, &p, &d)) return;
        int k = e->pool_n[type]++;
        e->pool_p[type][k] = p;
        e->pool_d[type][k] = d;
        e->pool_t[type][k] = e->t;
        // the pick pallet appears when the order is handed to a robot (as without the dispatcher),
        // so the pool does not put extra pallets on the floor
    }
}

// hand order (p, d), created at step t0, to robot i: the pick pallet appears, the route is planned
static void assign_order(Env *e, int i, int p, int d, int t0) {
    Agent *a = &e->ag[i];
    a->st_pick = p;
    a->st_drop = d;
    a->phase = 0;
    a->loaded = 0;
    a->target = p;
    a->order_t = t0;
    e->st[p].pal = 1;
    a->bl_state = 0;
    a->bl_t = 0;
    agent_replan(e, a);
    emit(e, EV_ORDER, i, 0, e->st[p].x, e->st[p].y, e->st[p].z, p, d);
}

// Hungarian method (rows <= cols, nr <= 16, nc <= 32), cost[r*nc+c]; writes the column of each row
// to rowcol (minimum total cost assignment)
static void hungarian(int nr, int nc, const double *cost, int *rowcol) {
    double u[17] = {0}, v[33] = {0}, minv[33];
    int p[33] = {0}, way[33] = {0};
    uint8_t used[33];
    for (int i = 1; i <= nr; i++) {
        p[0] = i;
        int j0 = 0;
        for (int j = 0; j <= nc; j++) {
            minv[j] = 1e18;
            used[j] = 0;
        }
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            double delta = 1e18;
            for (int j = 1; j <= nc; j++)
                if (!used[j]) {
                    double cur = cost[(i0 - 1) * nc + (j - 1)] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            for (int j = 0; j <= nc; j++)
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else
                    minv[j] -= delta;
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    for (int j = 1; j <= nc; j++)
        if (p[j]) rowcol[p[j] - 1] = j - 1;
}

// Joint re-assignment (dispatch 1, every DISP_EVERY steps): per robot type, the robots still driving
// empty to a pick (more than 6 m away, not docking, evading or detouring) and the pool orders are
// matched by the Hungarian method on empty travel minus the age bonus; a robot keeps its own
// order unless the switch saves more than DISP_KEEP. Unmatched orders go back to the pool.
static void dispatch_reassign(Env *e) {
    for (int type = 0; type < 2; type++) {
        int R[16], nr = 0;
        for (int j = 0; j < e->nrob && nr < 16; j++) {
            Agent *a = &e->ag[j];
            if (a->type != type || a->phase != 0 || a->loaded || a->handling || a->bl_state != 0 ||
                a->route_left < 6.0f)
                continue;
            if (a->f2_evade_t > 0 || a->fl_cool > 0) continue;
            R[nr++] = j;
        }
        if (nr == 0 || e->pool_n[type] == 0) continue;
        int OP[32], OD[32], OT[32], no = 0;
        for (int r = 0; r < nr; r++) {
            Agent *a = &e->ag[R[r]];
            OP[no] = a->st_pick;
            OD[no] = a->st_drop;
            OT[no] = a->order_t;
            no++;
        }
        for (int k = 0; k < e->pool_n[type]; k++) {
            OP[no] = e->pool_p[type][k];
            OD[no] = e->pool_d[type][k];
            OT[no] = e->pool_t[type][k];
            no++;
        }
        static __thread double cost[16 * 32];
        for (int r = 0; r < nr; r++) {
            Agent *a = &e->ag[R[r]];
            nav_field(e, type, a->x, a->y, disp_buf[r]);
            for (int o = 0; o < no; o++) {
                float d = disp_goal_dist(e, disp_buf[r], type, OP[o]);
                if (d > 1e8f) d = 1000.0f;
                cost[r * no + o] = d - DISP_AGE_W * (e->t - OT[o]) * DT;
                if (OP[o] != a->st_pick && pick_blocked(e, OP[o])) cost[r * no + o] += 1e5;
                if (o == r) cost[r * no + o] -= DISP_KEEP;  // hysteresis: switch only for a clear gain
            }
        }
        int rc[16];
        hungarian(nr, no, cost, rc);
        uint8_t taken[32] = {0};
        for (int r = 0; r < nr; r++) {
            int o = rc[r];
            taken[o] = 1;
            Agent *a = &e->ag[R[r]];
            if (OP[o] != a->st_pick || OD[o] != a->st_drop) assign_order(e, R[r], OP[o], OD[o], OT[o]);
        }
        int k = 0;
        for (int o = 0; o < no; o++)
            if (!taken[o] && k < 16) {
                e->pool_p[type][k] = OP[o];
                e->pool_d[type][k] = OD[o];
                e->pool_t[type][k] = OT[o];
                k++;
            }
        e->pool_n[type] = k;
    }
}

// Give robot i its next order: from the pool (dispatcher: the pool order with the shortest empty
// drive minus the age bonus) or from gen_order. Without any order the robot targets station 0.
static void new_order(Env *e, int i) {
    Agent *a = &e->ag[i];
    if (e->dispatch) {
        int type = a->type;
        pool_fill(e, i, type);
        if (e->pool_n[type] == 0) {
            a->st_pick = a->st_drop = a->target = 0;
            return;
        }
        nav_field(e, type, a->x, a->y, disp_buf[0]);
        int best = 0;
        float bc = 1e18f;
        for (int k = 0; k < e->pool_n[type]; k++) {
            float d = disp_goal_dist(e, disp_buf[0], type, e->pool_p[type][k]);
            if (d > 1e8f) d = 1000.0f;
            float c = d - DISP_AGE_W * (e->t - e->pool_t[type][k]) * DT;
            if (pick_blocked(e, e->pool_p[type][k])) c += 1e5f;
            if (c < bc) {
                bc = c;
                best = k;
            }
        }
        int p = e->pool_p[type][best], d = e->pool_d[type][best], t0 = e->pool_t[type][best];
        e->pool_n[type]--;
        e->pool_p[type][best] = e->pool_p[type][e->pool_n[type]];
        e->pool_d[type][best] = e->pool_d[type][e->pool_n[type]];
        e->pool_t[type][best] = e->pool_t[type][e->pool_n[type]];
        a->st_pick = p;
        a->st_drop = d;
        a->phase = 0;  // so the refill does not hand out the same stations
        pool_fill(e, i, type);
        assign_order(e, i, p, d, t0);
        return;
    }
    int p, d;
    if (!gen_order(e, i, a->type, &p, &d)) {
        a->st_pick = a->st_drop = a->target = 0;
        return;
    }
    a->st_pick = p;
    a->st_drop = d;
    a->phase = 0;
    a->loaded = 0;
    a->target = p;
    a->order_t = e->t;
    e->st[p].pal = 1;
    a->bl_state = 0;
    a->bl_t = 0;
    agent_replan(e, a);
    emit(e, EV_ORDER, i, 0, e->st[p].x, e->st[p].y, e->st[p].z, p, d);
}

// a floor drop spot that got a pallet after the order was handed out (another robot set one down
// there, or a new pick pallet appeared) is swapped for a free spot of the same kind of goods flow
static void retarget_drop(Env *e, int i) {
    Agent *a = &e->ag[i];
    Station *cur = &e->st[a->st_drop];
    if (!cur->pal) return;
    int *lst = a->type == AMR ? e->st_amr : e->st_fork;
    int n = a->type == AMR ? e->n_st_amr : e->n_st_fork;
    int kd0 = cur->kind, store0 = (kd0 == ST_RACK || kd0 == ST_BLOCK);
    for (int tries = 0; tries < 60; tries++) {
        int d = lst[rnd_i(&e->rng, n)];
        if (d == a->st_drop || d == a->st_pick) continue;
        if (e->st[d].pal) continue;
        if (station_busy(e, i, d)) continue;
        if (a->type == FORK) {
            int kd = e->st[d].kind;
            if ((kd == ST_RACK || kd == ST_BLOCK) != store0) continue;
        }
        a->st_drop = d;
        if (a->phase == 1) {
            a->target = d;
            agent_replan(e, a);
        }
        return;
    }
}
