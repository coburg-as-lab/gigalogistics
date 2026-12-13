// baselines/recovery.h: the static footprint filter (collision monitor) and the escape
// manoeuvre used for back-off recovery.
#pragma once

// 1 if command c does not leave a static-collision-free path: one step then braking, or 3 steps
static int unsafe_static(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    float bdec = a->type == AMR ? 1.5f : 2.5f;
    if (rollout(e, i, c, 1, 1, bdec, 1, 0, NULL)) return 1;
    if (rollout(e, i, c, 3, 0, bdec, 1, 0, NULL)) return 1;
    return 0;
}

// Collision monitor: the command must leave a static-collision-free braking trajectory. If it does
// not, try nearby steering / slower speeds (scored by route progress); brake if nothing is free.
static void safe_filter(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (!unsafe_static(e, i, c)) return;
    float smax = a->type == AMR ? 1.2f : 1.4f;
    float lim = a->type == AMR ? 1.5f : 2.5f, up = a->type == AMR ? 1.0f : 1.5f;
    float cur_t = a->v + c->acc * DT;
    float vts[5] = {cur_t, 0.6f * cur_t, 0.3f * (cur_t >= 0 ? 1 : -1), 0.0f, a->type == AMR ? -0.25f : -0.5f};
    float best = 1e9f;
    Ctrl bc = *c;
    int found = 0;
    for (int vi = 0; vi < 5; vi++)
        for (int si = -6; si <= 6; si++) {
            Ctrl t = *c;
            t.steer = clampf(c->steer + si * smax / 4.0f, -smax, smax);
            t.acc = clampf((vts[vi] - a->v) / DT, -lim, up);
            if (unsafe_static(e, i, &t)) continue;
            Agent q = *a;
            for (int k = 0; k < 4; k++) integrate(e, &q, &t);
            float sc =
                route_cost(e, &q) + 0.15f * fabsf(t.steer - c->steer) + (vi == 4 ? 0.6f : 0) + (vi == 3 ? 0.3f : 0);
            if (sc < best) {
                best = sc;
                bc = t;
                found = 1;
            }
        }
    if (found) {
        *c = bc;
        return;
    }
    c->acc = clampf(-a->v / DT, -2.5f, 2.5f);  // nothing free: stop
    if (a->type == AMR) c->steer = 0;
}

// approximate clearance (m) from pose t of robot self to the nearest other agent (at most 9)
static float min_clear(Env *e, int self, Agent *t) {
    float ax, ay, al, aw;
    agent_box(e, t, &ax, &ay, &al, &aw);
    float m = 9.0f;
    for (int j = 0; j < e->nag; j++) {
        if (j == self) continue;
        Agent *b = &e->ag[j];
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        float d = sqrtf(sqr(ax - bx) + sqr(ay - by)) - 0.5f * (al + bl) * 0.6f - 0.5f * (aw + bw) * 0.4f;
        if (d < m) m = d;
    }
    return m;
}

// Recovery motion: among slow forward / reverse arcs that stay collision free for 0.8 s (static map
// and other agents), take the one that most increases the clearance to the nearest agent (reverse
// preferred); brake if none is free.
static void escape_ctrl(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    float vf = a->type == AMR ? 0.3f : 0.5f, vr = a->type == AMR ? -0.25f : -0.5f;
    float smax = a->type == AMR ? 1.2f : 1.4f;
    float vts[2] = {vr, vf};
    float base = min_clear(e, i, a), best = -1e9f;
    Ctrl bc = *c;
    int found = 0;
    for (int vi = 0; vi < 2; vi++)
        for (int si = -2; si <= 2; si++) {
            Ctrl t = {0, si * smax / 2.0f * (a->type == AMR ? 0.5f : 1.0f), 0, 0};
            t.acc = clampf((vts[vi] - a->v) / DT, -2.5f, 2.5f);
            Agent q = *a;
            int bad = 0;
            for (int k = 0; k < 4 && !bad; k++) {
                Ctrl u = t;
                u.acc = clampf((vts[vi] - q.v) / DT, -2.5f, 2.5f);
                integrate(e, &q, &u);
                if (static_collision(e, &q) || agents_overlap(e, i, &q, a, 0.1f, (k + 1) * DT, NULL)) bad = 1;
            }
            if (bad) continue;
            float sc = min_clear(e, i, &q) - base + (vi == 0 ? 0.15f : 0.0f) - 0.05f * fabsf(t.steer);
            if (sc > best) {
                best = sc;
                bc = t;
                found = 1;
            }
        }
    if (found)
        *c = bc;
    else {
        c->acc = clampf(-a->v / DT, -2.5f, 2.5f);
        c->steer = 0;
    }
}
