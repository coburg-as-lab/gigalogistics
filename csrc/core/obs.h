// core/obs.h: per-robot observation vector (OBS_DIM floats), see docs/SIM_RULES.md.
//
// Layout: ego state (OBS_EGO), task (OBS_TASK), NRAY rays x NSLICE height slices of free
// distance, NCLR overhead clearances along the route ahead, and the NPART nearest visible
// agents (OBS_PART each). All values are normalised to roughly [-1, 1] / [0, 1].
#pragma once

// Cast one ray from (x, y) at angle ang (rad) in RES steps from 0.3 m to RAY_RANGE and write,
// per height slice zs[k] (m), the distance to the first blocking cell (RAY_RANGE if none) to out.
// 2d: any floor obstacle blocks. 2.5d: a cell blocks a slice if its floor obstacle is taller or its
// overhead obstacle lower than the slice height; in slice forks_slice (-1 = none) an open rack
// slot (slice height just above a level, not a block stack) is free. Returns 0.
static float ray_cast(Env *e, float x, float y, float ang, float zs[NSLICE], int forks_slice, float out[NSLICE]) {
    float c = cosf(ang), s = sinf(ang);
    for (int k = 0; k < NSLICE; k++) out[k] = RAY_RANGE;
    int done = 0;
    for (float d = 0.3f; d < RAY_RANGE && done < NSLICE; d += RES) {
        int gx = gx_of(x + c * d), gy = gx_of(y + s * d);
        if (!in_grid(e, gx, gy)) {
            for (int k = 0; k < NSLICE; k++)
                if (out[k] >= RAY_RANGE) out[k] = d;
            break;
        }
        int g = gidx(gx, gy);
        float occ = e->occ[g] * 0.1f, ovh = e->ovh[g] * 0.1f;
        for (int k = 0; k < NSLICE; k++) {
            if (out[k] < RAY_RANGE) continue;
            int hit;
            if (e->mode == 0)
                hit = e->occ[g] > 0;
            else {
                hit = (occ > zs[k]) || (ovh < zs[k]);
                if (k == forks_slice && e->rk[g] >= 0 && occ > zs[k]) {
                    // at fork height a rack slot opening is free space
                    Rack *r = &e->racks[(int)e->rk[g]];
                    for (int i = 0; i < r->nlev; i++)
                        if (zs[k] - 0.05f >= r->lev[i] && zs[k] - 0.05f <= r->lev[i] + 0.32f && r->kind != ST_BLOCK)
                            hit = 0;
                }
            }
            if (hit) {
                out[k] = d;
                done++;
            }
        }
    }
    return 0;
}

// 1 if no floor obstacle taller than 1.6 m lies on the segment (sampled every 0.4 m)
static int line_of_sight(Env *e, float x0, float y0, float x1, float y1) {
    float dx = x1 - x0, dy = y1 - y0, d = sqrtf(dx * dx + dy * dy);
    int n = (int)(d / 0.4f);
    for (int i = 1; i < n; i++) {
        float t = (float)i / n;
        int gx = gx_of(x0 + dx * t), gy = gx_of(y0 + dy * t);
        if (!in_grid(e, gx, gy)) return 0;
        if (e->occ[gidx(gx, gy)] > 16) return 0;  // taller than 1.6 m blocks the view
    }
    return 1;
}

// Observation of robot ai, written to o[0..OBS_DIM). Vectors are in the robot frame (x forward,
// y to the side), distances scaled to order 1.
//  ego  [0, 16):  speed / 4 (forklift: drive-axle speed), yaw rate / 1.2, is AMR, is forklift,
//                 docking strictness, loaded, phase, fork_z / 5, mast_top / 6, mode, indoor,
//                 speed limit / 4, caution, handling, stuck time (50 steps = 1), people cap / 4
//  task [16, 28): waypoint / 5 (2), route left / 50 (<= 2), target / 5 (2; forklift: from the
//                 load centre), cos / sin of the station face relative to the heading, station
//                 z / 5, (station z - fork_z) / 2, is rack slot, is trailer or block, within 2 m
//  rays [28, 100): NRAY rays from the heading counter-clockwise, NSLICE slices each (0.3 m,
//                 fork or load height, top of the agent - 0.05 m), distance / RAY_RANGE
//  clearance [100, 108): lowest overhead obstacle (/ 6 m, within 0.5 m) at 1 m steps along the
//                 route; 1 in 2d
//  partners [108, 220): the NPART nearest agents within PART_RANGE (beyond 3 m only with line of
//                 sight), OBS_PART each: position / 15 (2), cos / sin relative heading, relative
//                 velocity / 4 (2), type one-hot (3), box length / 4, width / 2, loaded,
//                 fork_z / 5, distance / 15; unused slots are 0
static void compute_obs(Env *e, int ai, float *o) {
    Agent *a = &e->ag[ai];
    memset(o, 0, sizeof(float) * OBS_DIM);
    float c = cosf(a->h), s = sinf(a->h);
    float vmax = speed_limit(e, a);
    Station *st = &e->st[a->target];
    // ego
    int k = 0;
    o[k++] = (a->type == FORK ? a->v * cosf(a->steer) : a->v) / 4.0f;
    o[k++] = a->w / 1.2f;
    o[k++] = a->type == AMR;
    o[k++] = a->type == FORK;
    o[k++] = e->dock_r > 0 ? 1.0f - fminf(e->dock_h / 3.14159f, 1.0f) : 0.0f;  // docking strictness
    o[k++] = a->loaded;
    o[k++] = a->phase;
    o[k++] = a->fork_z / 5.0f;
    o[k++] = a->mast_top / 6.0f;
    o[k++] = e->mode;
    o[k++] = is_indoor(e, a->x, a->y);
    o[k++] = vmax / 4.0f;
    o[k++] = a->caution;
    o[k++] = a->handling;
    o[k++] = (float)a->stuck_t / 50.0f > 1 ? 1 : (float)a->stuck_t / 50.0f;
    o[k++] = e->ped_obs ? fminf(ped_vcap_of(ped_dist_pred(e, a)), 4.0f) / 4.0f : 1.0f;
    // task
    k = OBS_EGO;
    float wx = a->wpx - a->x, wy = a->wpy - a->y;
    o[k++] = (c * wx + s * wy) / 5.0f;
    o[k++] = (-s * wx + c * wy) / 5.0f;
    o[k++] = clampf(a->route_left / 50.0f, 0, 2);
    float sx = st->x - a->x, sy = st->y - a->y;
    if (a->type == FORK) {
        sx = st->x - (a->x + c * FK_LOAD_OFF);
        sy = st->y - (a->y + s * FK_LOAD_OFF);
    }
    float lx = c * sx + s * sy, ly = -s * sx + c * sy;
    o[k++] = clampf(lx / 5.0f, -3, 3);
    o[k++] = clampf(ly / 5.0f, -3, 3);
    float fr = wrap(st->face - a->h);
    o[k++] = cosf(fr);
    o[k++] = sinf(fr);
    o[k++] = st->z / 5.0f;
    o[k++] = (st->z - a->fork_z) / 2.0f;
    o[k++] = st->kind == ST_RACK;
    o[k++] = st->kind == ST_TRAILER || st->kind == ST_BLOCK;
    o[k++] = (sqrtf(sx * sx + sy * sy) < 2.0f);
    // rays at 3 heights: 0.3 m, fork / load height, top of the agent
    k = OBS_EGO + OBS_TASK;
    float zs[NSLICE] = {0.3f, a->fork_z + (a->loaded ? 0.6f : 0.08f), agent_top(e, a) - 0.05f};
    if (a->type != FORK) zs[1] = a->loaded ? 1.0f : 0.3f;
    float rr[NSLICE];
    for (int i = 0; i < NRAY; i++) {
        float ang = a->h + 2 * PI_F * i / NRAY;
        ray_cast(e, a->x, a->y, ang, zs, a->type == FORK ? 1 : -1, rr);
        for (int j = 0; j < NSLICE; j++) o[k + i * NSLICE + j] = rr[j] / RAY_RANGE;
    }
    // overhead clearance along the route ahead (1 m spacing)
    k = OBS_EGO + OBS_TASK + NRAY * NSLICE;
    {
        float px = a->x, py = a->y;
        for (int i = 0; i < NCLR; i++) {
            float nx2, ny2;
            nav_follow(e, a->dist, px, py, 2, &nx2, &ny2);
            px = nx2;
            py = ny2;
            int gx = gx_of(px), gy = gx_of(py);
            float ov = 6.0f;
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = -2; dx <= 2; dx++)
                    if (in_grid(e, gx + dx, gy + dy)) ov = fminf(ov, e->ovh[gidx(gx + dx, gy + dy)] * 0.1f);
            o[k + i] = e->mode == 1 ? ov / 6.0f : 1.0f;
        }
    }
    // partners: 8 nearest visible agents
    k = OBS_EGO + OBS_TASK + NRAY * NSLICE + NCLR;
    int idx[MAX_AG];
    float dd[MAX_AG];
    int n = 0;
    for (int j = 0; j < e->nag; j++) {
        if (j == ai) continue;
        Agent *b = &e->ag[j];
        float d2 = sqr(b->x - a->x) + sqr(b->y - a->y);
        if (d2 > PART_RANGE * PART_RANGE) continue;
        idx[n] = j;
        dd[n] = d2;
        n++;
    }
    for (int i = 1; i < n; i++) {
        int t = idx[i];
        float td = dd[i];
        int j = i - 1;
        while (j >= 0 && dd[j] > td) {
            dd[j + 1] = dd[j];
            idx[j + 1] = idx[j];
            j--;
        }
        dd[j + 1] = td;
        idx[j + 1] = t;
    }
    int m = 0;
    for (int i = 0; i < n && m < NPART; i++) {
        Agent *b = &e->ag[idx[i]];
        if (dd[i] > 9.0f && !line_of_sight(e, a->x, a->y, b->x, b->y)) continue;
        float *p = o + k + m * OBS_PART;
        float bl, bw, bcx, bcy;
        agent_box(e, b, &bcx, &bcy, &bl, &bw);
        // obs_v2: the neighbour is seen at its footprint centre (forks/load included)
        float rx = (e->obs_v2 ? bcx : b->x) - a->x, ry = (e->obs_v2 ? bcy : b->y) - a->y;
        p[0] = (c * rx + s * ry) / PART_RANGE;
        p[1] = (-s * rx + c * ry) / PART_RANGE;
        float rh = wrap(b->h - a->h);
        p[2] = cosf(rh);
        p[3] = sinf(rh);
        float vx = b->v * cosf(b->h) - a->v * c, vy = b->v * sinf(b->h) - a->v * s;
        p[4] = (c * vx + s * vy) / 4.0f;
        p[5] = (-s * vx + c * vy) / 4.0f;
        p[6] = b->type == AMR;
        p[7] = b->type == FORK;
        p[8] = b->type == PED;
        p[9] = bl / 4.0f;
        p[10] = bw / 2.0f;
        p[11] = b->loaded;
        p[12] = b->fork_z / 5.0f;
        if (e->obs_v2) {  // edge-to-edge gap, capped at 5 m
            float acx, acy, al, aw;
            agent_box(e, a, &acx, &acy, &al, &aw);
            p[13] = fminf(obb_gap(acx, acy, a->h, al, aw, bcx, bcy, b->h, bl, bw), 5.0f) / 5.0f;
        } else
            p[13] = sqrtf(dd[i]) / PART_RANGE;
        m++;
    }
}
