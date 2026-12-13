// core/speed.h: speed rules: site speed limits by zone and vehicle state, and the people
// speed cap (predicted distance to the nearest person -> allowed speed) used by the
// observation, the people governor, the people cost and the baselines' people field.
#pragma once

// Speed limit of an agent at its position (m/s). Indoor (indoor zone, or a walkway in the hall half
// of a hall / site map): AMR 1.5, forklift 2.8; outdoor: AMR 2.0, forklift 4.2. A loaded forklift
// drives at 80 %, and at most 1.0 m/s with the forks above 0.5 m. Pedestrians: 1.4 m/s.
static float speed_limit(Env *e, Agent *a) {
    int gx = gx_of(a->x), gy = gx_of(a->y);
    int indoor = in_grid(e, gx, gy) ? (e->zn[gidx(gx, gy)] == Z_INDOOR ||
                                       (e->zn[gidx(gx, gy)] == Z_WALK && e->family != FAM_YARD && a->x < e->W * 0.5f))
                                    : 0;
    float vmax;
    if (a->type == AMR)
        vmax = indoor ? 1.5f : 2.0f;
    else if (a->type == FORK) {
        vmax = indoor ? 2.8f : 4.2f;
        if (a->loaded) vmax *= 0.8f;
        if (a->fork_z > 0.5f) vmax = fminf(vmax, 1.0f);
    } else
        vmax = 1.4f;
    return vmax;
}

// position inside an indoor zone (observation flag)
static int is_indoor(Env *e, float x, float y) {
    int gx = gx_of(x), gy = gx_of(y);
    return in_grid(e, gx, gy) && e->zn[gidx(gx, gy)] == Z_INDOOR;
}

// People stream: predicted distance to the nearest person (m, centre to centre): the closest
// approach over the next 1.6 s (0.4 s samples) with robot and people at constant velocity; 1e9 if
// there are no people. ped_vcap_of turns it into the people speed cap.
static float ped_dist_pred(Env *e, Agent *a) {
    float best = 1e9f;
    float rvx = a->v * cosf(a->h), rvy = a->v * sinf(a->h);
    for (int j = 0; j < e->nag; j++) {
        Agent *b = &e->ag[j];
        if (b->type != PED) continue;
        float pvx = b->v * cosf(b->h), pvy = b->v * sinf(b->h);
        for (int q = 0; q <= 4; q++) {
            float t = 0.4f * q;
            float dx = (b->x + pvx * t) - (a->x + rvx * t), dy = (b->y + pvy * t) - (a->y + rvy * t);
            float d = sqrtf(dx * dx + dy * dy);
            if (d < best) best = d;
        }
    }
    return best;
}

// People speed cap (m/s) for a person at distance d (m): 0.6 within 3 m, rising linearly to 1.2
// at 6 m, then by 0.5 per m. Same shape as the baselines' people field (BP_PED_*), made continuous.
static float ped_vcap_of(float d) {
    if (d <= 3.0f) return 0.6f;
    if (d <= 6.0f) return 0.6f + 0.2f * (d - 3.0f);
    return 1.2f + 0.5f * (d - 6.0f);
}

// current distance to the nearest person (m, centre to centre); 1e9 if there are no people
static float nearest_ped(Env *e, Agent *a) {
    float best = 1e9f;
    for (int j = 0; j < e->nag; j++)
        if (e->ag[j].type == PED) {
            float d = sqrtf(sqr(e->ag[j].x - a->x) + sqr(e->ag[j].y - a->y));
            if (d < best) best = d;
        }
    return best;
}

// People stream: governor stop zone for a vehicle about to drive at speed vn (m/s, sign = direction).
// Returns 1 if a person is within 1.0 m (+ 0.25 m person radius) of the footprint edge in the direction
// of travel, in a corridor 0.5 m wider than the body on each side, now or 0.6 s ahead at constant
// velocities.
static int ped_stop_zone(Env *e, Agent *a, float vn) {
    if (fabsf(vn) < 0.02f) return 0;
    float cx, cy, L, W;
    agent_box(e, a, &cx, &cy, &L, &W);
    float c = cosf(a->h), s = sinf(a->h), dir = vn > 0 ? 1.0f : -1.0f;
    for (int j = 0; j < e->nag; j++) {
        Agent *b = &e->ag[j];
        if (b->type != PED) continue;
        for (int q = 0; q <= 1; q++) {
            float t = 0.6f * q;
            float px = b->x + b->v * cosf(b->h) * t - (cx + vn * c * t),
                  py = b->y + b->v * sinf(b->h) * t - (cy + vn * s * t);
            float lx = (c * px + s * py) * dir, ly = -s * px + c * py;
            if (lx > 0 && lx - L * 0.5f < 1.0f + 0.25f && fabsf(ly) < W * 0.5f + 0.5f) return 1;
        }
    }
    return 0;
}
