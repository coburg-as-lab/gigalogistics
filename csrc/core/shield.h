// core/shield.h: the exact one-step guard used by the safety shield: predict the next pose with
// the real dynamics and stop if it would touch another agent or new static geometry, or if
// the vehicle could no longer stop clear of static geometry afterwards; and its static-only variant
// (static_exact_guard) for unshielded robots that keep the static guard.
#pragma once

// Does pose t of robot i touch (with 5 cm margin) another agent, also one moving on for one step at
// its current speed? Returns 1 for an agent, 2 for static geometry (static_collision), else 0.
static int pose_hits(Env *e, int i, Agent *t) {
    float ax, ay, al, aw;
    agent_box(e, t, &ax, &ay, &al, &aw);
    for (int j = 0; j < e->nag; j++) {
        if (j == i) continue;
        Agent *b = &e->ag[j];
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        if (sqr(ax - bx) + sqr(ay - by) > sqr((al + bl) * 0.5f + 1.2f)) continue;
        if (obb_overlap(ax, ay, t->h, al + 0.1f, aw + 0.1f, bx, by, b->h, bl, bw)) return 1;
        // the other robot keeps its speed for one step (both may move into the same gap)
        if (b->type != PED && fabsf(b->v) > 0.02f && !b->handling) {
            float vb = b->type == FORK ? b->v * cosf(b->steer) : b->v;
            float nx = bx + vb * cosf(b->h) * DT, ny = by + vb * sinf(b->h) * DT;
            if (obb_overlap(ax, ay, t->h, al + 0.1f, aw + 0.1f, nx, ny, b->h, bl, bw)) return 1;
        }
    }
    return static_collision(e, t) ? 2 : 0;
}

// squared centre distance to the closest agent whose footprint t touches (5 cm margin); 1e9 if none
static float min_gap_agents(Env *e, int i, Agent *t) {
    float ax, ay, al, aw;
    agent_box(e, t, &ax, &ay, &al, &aw);
    float m = 1e9f;
    for (int j = 0; j < e->nag; j++) {
        if (j == i) continue;
        Agent *b = &e->ag[j];
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        float d = sqr(ax - bx) + sqr(ay - by);
        if (d < m && obb_overlap(ax, ay, t->h, al + 0.1f, aw + 0.1f, bx, by, b->h, bl, bw)) m = d;
    }
    return m;
}

// after this step the robot must still be able to stop without touching static geometry
// (an AMR's turn rate, and a truck's speed, cannot be cancelled within one step)
static int stop_hits_static(Env *e, Agent *t) {
    if (fabsf(t->v) < 0.05f && fabsf(t->w) < 0.05f) return 0;
    Ctrl s;
    memset(&s, 0, sizeof s);
    s.acc = clampf(-t->v / DT, -6.0f, 6.0f);
    s.steer = t->type == AMR ? 0 : t->steer;
    Agent u = *t;
    integrate(e, &u, &s);
    return static_collision(e, &u) != 0;
}

// Exact one-step check used by the shield: predict this robot's next pose with the real dynamics
// and stop (brake, keep the wheel, hold the mast) if it would touch another robot (or a person) or
// a static obstacle, or could not stop clear of static geometry afterwards. A robot already in
// contact may still make a move that does not close the gap. Matches the collision test exactly,
// so a shielded robot never drives into contact.
static void exact_guard(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    Agent t = *a;
    integrate(e, &t, c);
    if (!pose_hits(e, i, &t) && !stop_hits_static(e, &t)) return;
    if (pose_hits(e, i, a)) {  // already close: only allow motion that opens the gap
        if (min_gap_agents(e, i, &t) >= min_gap_agents(e, i, a) && !static_collision(e, &t)) return;
    }
    Ctrl s = *c;
    s.acc = clampf(-a->v / DT, -6.0f, 6.0f);
    s.mast = 0;
    if (a->type == AMR)
        s.steer = 0;
    else
        s.steer = a->steer;
    *c = s;
}

// keep_static without the shield: the rack/obstacle part of exact_guard. Predict the next pose with the
// real dynamics and stop (brake, keep the wheel, hold the mast) if it would touch static geometry (racks,
// stacks, walls, pallets) or could not stop clear of it afterwards; other vehicles and people are not
// checked. A robot already touching static geometry may make a move that ends clear of it. The handling
// assist is collision-free by construction and is left alone.
static void static_exact_guard(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (a->handling) return;
    Agent t = *a;
    integrate(e, &t, c);
    if (!static_collision(e, &t) && !stop_hits_static(e, &t)) return;
    if (static_collision(e, a) && !static_collision(e, &t)) return;
    Ctrl s = *c;
    s.acc = clampf(-a->v / DT, -6.0f, 6.0f);
    s.mast = 0;
    if (a->type == AMR)
        s.steer = 0;
    else
        s.steer = a->steer;
    *c = s;
}
