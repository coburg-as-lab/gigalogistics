// baselines/docking.h: forklift docking helpers: forks-in-rack test, overhead clearance above
// the truck, and the mast command with interlocks (no lifting into overhead or rack geometry).
#pragma once

// forks / load (sampled up to 0.3 m beyond their tip) still overlapping a rack-like cell or obstacle
static int forks_in_rack(Env *e, Agent *a) {
    float fl = a->loaded ? LOAD_LEN : FK_FORK_LEN;
    float off = a->loaded ? FK_LOAD_OFF : FK_LEN / 2 + fl / 2 + 0.05f;
    float c = cosf(a->h), s = sinf(a->h);
    for (float u = -fl / 2; u <= fl / 2 + 0.3f; u += 0.2f)
        for (float v = -0.45f; v <= 0.46f; v += 0.3f) {
            float px = a->x + c * (off + u) - s * v, py = a->y + s * (off + u) + c * v;
            int gx = gx_of(px), gy = gx_of(py);
            if (!in_grid(e, gx, gy)) return 1;
            int g = gidx(gx, gy);
            if (e->rk[g] >= 0 || e->occ[g] > 0) return 1;
        }
    return 0;
}

// lowest overhead obstacle (m) above the truck footprint (from 1.2 m behind to 2.4 m ahead of the
// centre, +-0.6 m wide); 99 if none
static float overhead_clear(Env *e, Agent *a) {
    float c = cosf(a->h), s = sinf(a->h), m = 99.0f;
    for (float u = -1.2f; u <= 2.4f; u += 0.25f)
        for (float v = -0.6f; v <= 0.61f; v += 0.3f) {
            int gx = gx_of(a->x + c * u - s * v), gy = gx_of(a->y + s * u + c * v);
            if (in_grid(e, gx, gy)) m = fminf(m, e->ovh[gidx(gx, gy)] * 0.1f);
        }
    return m;
}

// 2.5d mast command toward fork height z (m): stop within 3 cm, and never lift into an overhead
// obstacle (0.15 m margin) or move the forks / load into a rack, stack or overhead obstacle
static void mast_to(Env *e, Agent *a, Ctrl *c, float z) {
    if (e->mode != 1 || a->type != FORK) return;
    if (fabsf(a->fork_z - z) < 0.03f) {
        c->mast = 0;
        return;
    }
    if (z > a->fork_z && mast_top_of(fminf(z, a->fork_z + 0.15f)) + 0.15f > overhead_clear(e, a)) {
        c->mast = 0;
        return;
    }
    c->mast = a->fork_z < z ? 1.0f : -1.0f;
    // never move the forks / load into a rack, stack or overhead obstacle
    Agent t = *a;
    t.fork_z = clampf(a->fork_z + c->mast * 0.12f, 0.0f, 5.8f);
    t.mast_top = mast_top_of(t.fork_z);
    if (static_collision(e, &t)) c->mast = 0;
}
