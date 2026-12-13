// baselines/motion.h: building blocks of the scripted controllers: footprint overlap with
// prediction, forward rollouts of a command, pure-pursuit path tracking, the route lookahead
// target with a keep-right offset, and global re-planning around other robots.
#pragma once

// nav cell under (x, y) is free on layer `layer`
static int nav_free(Env *e, int layer, float x, float y) {
    int nx = (int)floorf(x / NRES), ny = (int)floorf(y / NRES);
    return nx >= 0 && ny >= 0 && nx < e->nw && ny < e->nh && !e->nav[layer][nidx(nx, ny)];
}

// Overlap of agent copy t (a predicted pose of agent self) with any other agent j != self, other
// vehicles moved on at their current speed and yaw rate for min(tpred, 1 s); pad (m) inflates both
// footprints (+0.2 m around people). With ref (self's current pose): an agent already inside the
// padded zone only counts if the motion closes in on it. Returns 1 on overlap and sets *who.
static int agents_overlap(Env *e, int self, Agent *t, Agent *ref, float pad, float tpred, int *who) {
    float ax, ay, al, aw;
    agent_box(e, t, &ax, &ay, &al, &aw);
    for (int j = 0; j < e->nag; j++) {
        if (j == self) continue;
        Agent *b0 = &e->ag[j];
        Agent bb = *b0, *b = &bb;
        float p = pad + (b->type == PED ? 0.2f : 0.0f);
        if (tpred > 0 && b->type != PED && (fabsf(b->v) > 0.05f || fabsf(b->w) > 0.05f)) {
            // constant speed / yaw-rate prediction of the other vehicle (tracked by the scanner)
            float tp = fminf(tpred, 1.0f);
            float hm = b->h + 0.5f * b->w * tp;
            b->x += b->v * tp * cosf(hm);
            b->y += b->v * tp * sinf(hm);
            b->h = wrap(b->h + b->w * tp);
        }
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        if (sqr(ax - bx) + sqr(ay - by) > sqr((al + bl) * 0.5f + 2 * p + 0.6f)) continue;
        if (!obb_overlap(ax, ay, t->h, al + 2 * p, aw + 2 * p, bx, by, b->h, bl + 2 * p, bw + 2 * p)) continue;
        if (ref) {
            // already inside this agent's zone: only a motion that does not close in counts as free
            float rx, ry, rl, rw;
            agent_box(e, ref, &rx, &ry, &rl, &rw);
            float b0x, b0y, b0l, b0w;
            agent_box(e, b0, &b0x, &b0y, &b0l, &b0w);
            const float m = 0.15f;
            int real_new = obb_overlap(ax, ay, t->h, al + m, aw + m, bx, by, b->h, bl + m, bw + m);
            int real_ref = obb_overlap(rx, ry, ref->h, rl + m, rw + m, b0x, b0y, b0->h, b0l + m, b0w + m);
            int pad_ref =
                obb_overlap(rx, ry, ref->h, rl + 2 * p, rw + 2 * p, b0x, b0y, b0->h, b0l + 2 * p, b0w + 2 * p);
            int away = sqr(ax - b0x) + sqr(ay - b0y) > sqr(rx - b0x) + sqr(ry - b0y) + 1e-3f;
            if (real_new ? (real_ref && away) : (pad_ref && away)) continue;
        }
        if (who) *who = j;
        return 1;
    }
    return 0;
}

// Rollout of robot self: apply c for n1 steps, then (if brake) brake at bdec (m/s^2) with the same
// steering command until stopped, at most 40 steps in all. what bit 1: static check, bit 2: agent
// check (agents_overlap with padding pad). Returns 1 on a hit.
static int rollout(Env *e, int self, Ctrl *c, int n1, int brake, float bdec, int what, float pad, int *who) {
    Agent t = e->ag[self];
    Ctrl cc = *c;
    cc.interact = 0;
    for (int k = 0; k < 40; k++) {
        if (k >= n1) {
            if (!brake || fabsf(t.v) < 0.02f) break;
            cc.acc = clampf(-t.v / DT, -bdec, bdec);
            if (t.type == AMR) cc.steer = c->steer;
        }
        integrate(e, &t, &cc);
        if ((what & 1) && static_collision(e, &t)) return 1;
        if ((what & 2) && agents_overlap(e, self, &t, &e->ag[self], pad, (k + 1) * DT, who)) return 1;
    }
    return 0;
}

// route distance (m) from agent t's pose to its goal; 300 if unreachable
static float route_cost(Env *e, Agent *t) {
    float d = nav_dist_at(e, t->dist, t->x, t->y, agent_layer(t));
    return d > 1e8f ? 300.0f : d;
}

// Pure pursuit toward (tx, ty) at desired speed vdes (reverse: drive backward); writes c. For the
// 3-wheel forklift the drive axle (0.5 m ahead of the body centre) is the non-holonomic reference
// point, so it is the point we steer along the path; past 1 rad of heading error it pivots.
static void pursue(Agent *a, float tx, float ty, float vdes, int reverse, Ctrl *c) {
    if (a->type == AMR) {
        float dx = tx - a->x, dy = ty - a->y;
        float err = wrap(atan2f(dy, dx) - a->h);
        if (reverse) err = wrap(err - PI_F);
        c->steer = clampf(2.2f * err, -1.2f, 1.2f);
        float v = vdes * fmaxf(0.0f, cosf(err));
        if (fabsf(err) > 0.7f) v = 0.0f;
        if (reverse) v = -fminf(vdes, 0.3f) * fmaxf(0.0f, cosf(err));
        c->acc = clampf((v - a->v) / DT, -1.5f, 1.0f);
        return;
    }
    float px = a->x + cosf(a->h) * FK_AXLE_OFF, py = a->y + sinf(a->h) * FK_AXLE_OFF;
    float dx = tx - px, dy = ty - py;
    float err = wrap(atan2f(dy, dx) - a->h);
    if (reverse) err = wrap(err - PI_F);
    float ld = fmaxf(sqrtf(dx * dx + dy * dy), 0.6f);
    float kappa = 2.0f * sinf(err) / ld;
    float st = atanf(kappa * FK_WB);
    float v = vdes * clampf(1.0f - fabsf(err) * 0.9f, 0.2f, 1.0f);
    if (fabsf(err) > 1.0f) {
        st = err > 0 ? 1.4f : -1.4f;
        v = fminf(vdes, 0.6f);
    }  // pivot about the axle
    if (reverse) {
        st = -st;
        v = -fminf(vdes, 1.0f);
        if (fabsf(err) > 1.0f) v = -0.5f;
    }
    // do not drive on while the rear wheel is still far from the commanded angle
    if (fabsf(a->steer - st) > 0.7f) v *= 0.3f;
    c->steer = clampf(st, -1.4f, 1.4f);
    c->acc = clampf((v - a->v) / DT, -2.5f, 1.5f);
}

// Lookahead point on the route (BP_LOOK_* cells ahead of the drive axle) written to (tx, ty), plus a
// keep-right lane offset (0.25 m steps up to BP_LANE) where the aisle is wide enough
static void route_target(Env *e, Agent *a, float *tx, float *ty, int keep_right) {
    float rx = a->x, ry = a->y;
    if (a->type == FORK) {
        rx += cosf(a->h) * FK_AXLE_OFF;
        ry += sinf(a->h) * FK_AXLE_OFF;
    }
    int steps = (int)BP(a, BP_LOOK_BASE) + (int)(fabsf(a->v) * BP(a, BP_LOOK_GAIN));
    if (steps > 8) steps = 8;
    if (steps < 2) steps = 2;
    nav_follow(e, a->dist, rx, ry, steps, tx, ty);
    if (!keep_right || a->route_left < 4.0f || BP(a, BP_LANE) < 0.2f) return;
    float nx2, ny2;
    nav_follow(e, a->dist, rx, ry, 1, &nx2, &ny2);
    float dx = *tx - nx2, dy = *ty - ny2, dl = sqrtf(dx * dx + dy * dy);
    if (dl < 0.5f) return;
    float qx = -dy / dl, qy = dx / dl;  // y down: (-dy, dx) is the right side
    float off = 0.0f, hw = agent_wid(a) * 0.5f + 0.3f, omax = (a->type == AMR ? 1.2f : 1.0f) * BP(a, BP_LANE);
    for (float o = 0.25f; o <= omax + 0.01f; o += 0.25f) {
        int ok = 1;
        for (int k = 0; k < 3 && ok; k++) {
            float bx = k == 0 ? nx2 : (k == 1 ? *tx : 0.5f * (nx2 + *tx)),
                  by = k == 0 ? ny2 : (k == 1 ? *ty : 0.5f * (ny2 + *ty));
            for (float w = -hw; w <= hw + 0.01f; w += hw) {
                int gx = gx_of(bx + qx * (o + w)), gy = gx_of(by + qy * (o + w));
                if (!in_grid(e, gx, gy) || e->occ[gidx(gx, gy)] > 0) ok = 0;
            }
            if (e->mode == 1 && a->type == FORK) {
                int gx = gx_of(bx + qx * o), gy = gx_of(by + qy * o);
                if (in_grid(e, gx, gy) && e->ovh[gidx(gx, gy)] < 25) ok = 0;
            }
        }
        if (ok)
            off = o;
        else
            break;
    }
    *tx += qx * off;
    *ty += qy * off;
}

// Global re-plan of robot self with the other robots within `radius` (m) (only_slow: only those
// slower than 0.3 m/s) as temporary obstacles, inflated like the static map. Restores the static nav
// layer afterwards. Keeps the detour only if it exists and is at most BP_DETOUR_MAX longer (else
// re-plans normally). Returns 1 if a detour route is now active.
static int replan_around(Env *e, int self, float radius, int only_slow) {
    Agent *a = &e->ag[self];
    int L = agent_layer(a);
    static __thread int saved[NW * NH / 2];
    int ns = 0;
    float infl = a->type == FORK ? 0.95f : 0.55f;
    for (int j = 0; j < e->nag; j++) {
        if (j == self) continue;
        Agent *b = &e->ag[j];
        if (b->type == PED) continue;
        if (only_slow && fabsf(b->v) > 0.3f) continue;
        if (sqr(b->x - a->x) + sqr(b->y - a->y) > radius * radius) continue;
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        float rr = 0.5f * sqrtf(bl * bl + bw * bw) + infl;
        int r = (int)ceilf(rr / NRES);
        int cx = (int)(bx / NRES), cy = (int)(by / NRES);
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++) {
                int x = cx + dx, y = cy + dy;
                if (x < 0 || y < 0 || x >= e->nw || y >= e->nh) continue;
                float wx = (x + 0.5f) * NRES, wy = (y + 0.5f) * NRES;
                if (sqr(wx - bx) + sqr(wy - by) > rr * rr) continue;
                if (sqr(wx - a->x) + sqr(wy - a->y) < 1.0f) continue;
                int id = nidx(x, y);
                if (e->nav[L][id] || ns >= NW * NH / 2) continue;
                e->nav[L][id] = 1;
                saved[ns++] = id;
            }
    }
    if (ns == 0) return 0;
    float gx, gy;
    agent_goal(e, a, &gx, &gy);
    nav_field(e, L, gx, gy, a->dist);
    for (int k = 0; k < ns; k++) e->nav[L][saved[k]] = 0;
    float d = nav_dist_at(e, a->dist, a->x, a->y, L);
    // keep the detour only if it exists and is not absurdly long
    if (d > 1e8f || d > a->route_left + BP(a, BP_DETOUR_MAX)) {
        agent_replan(e, a);
        return 0;
    }
    a->prev_dist = d;
    a->route_left = d;
    return 1;
}

// command: brake to a stop (AMR: also stop turning)
static void brake_now(Agent *a, Ctrl *c) {
    c->acc = clampf(-a->v / DT, -2.5f, 2.5f);
    if (a->type == AMR) c->steer = 0;
}
