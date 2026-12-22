// core/shield.h: the exact one-step guard used by the safety shield: predict the next pose with
// the real dynamics and stop if it would touch another agent or new static geometry, or if
// the vehicle could no longer stop clear of static geometry afterwards; and its static-only variant
// (static_exact_guard) for unshielded robots that keep the static guard.
#pragma once

// guard_twist: remember every agent's motion over the last step. Called once at the start of a step.
// A jump of more than 1.5 m (episode start) counts as no motion.
static void guard_track_motion(Env *e) {
    for (int j = 0; j < e->nag; j++) {
        Agent *b = &e->ag[j];
        float dx = b->x - e->lx[j], dy = b->y - e->ly[j], dh = wrap(b->h - e->lh[j]);
        int ok = e->t > 0 && sqr(dx) + sqr(dy) < sqr(1.5f);
        e->mx[j] = ok ? dx : 0.0f;
        e->my[j] = ok ? dy : 0.0f;
        e->mh[j] = ok ? dh : 0.0f;
        e->lx[j] = b->x;
        e->ly[j] = b->y;
        e->lh[j] = b->h;
    }
}

// guard_twist: robot i has decided its command c; the robots after it in this step's order see the motion it
// is about to make (robots broadcast their command) instead of its last one, so two neighbours cannot
// both move into the same gap in one step.
static void guard_commit_motion(Env *e, int i, const Ctrl *c) {
    Agent *a = &e->ag[i], t = *a;
    Ctrl k = *c;
    integrate(e, &t, &k);
    e->mx[i] = t.x - a->x;
    e->my[i] = t.y - a->y;
    e->mh[i] = wrap(t.h - a->h);
}

// pose_hits with guard_twist: the other agent stands still or repeats its last motion, turning and
// load handling included (a truck's tail or load swinging round is what the straight prediction misses).
// Margin GUARD_TWIST_PAD / 2 per side: covers what a neighbour can add within one step.
#define GUARD_TWIST_PAD 0.16f
// Returns 1 for an agent, 2 for static geometry, else 0; *gap2 (if not NULL) = smallest squared centre
// distance to an agent pose that t touches, 1e9 if none. pad = margin added to the length and width (m).
static int pose_hits_twist(Env *e, int i, Agent *t, float pad, float *gap2) {
    float ax, ay, al, aw;
    agent_box(e, t, &ax, &ay, &al, &aw);
    al += pad;
    aw += pad;
    float m = 1e9f;
    for (int j = 0; j < e->nag; j++) {
        if (j == i) continue;
        Agent *b = &e->ag[j];
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        if (sqr(ax - bx) + sqr(ay - by) > sqr((al + bl) * 0.5f + 1.2f)) continue;
        if (obb_overlap(ax, ay, t->h, al, aw, bx, by, b->h, bl, bw)) {
            if (!gap2) return 1;
            m = fminf(m, sqr(ax - bx) + sqr(ay - by));
        }
        if (b->type == PED || (e->mx[j] == 0.0f && e->my[j] == 0.0f && e->mh[j] == 0.0f)) continue;
        Agent n = *b;
        n.x += e->mx[j];
        n.y += e->my[j];
        n.h += e->mh[j];
        agent_box(e, &n, &bx, &by, &bl, &bw);
        if (obb_overlap(ax, ay, t->h, al, aw, bx, by, n.h, bl, bw)) {
            if (!gap2) return 1;
            m = fminf(m, sqr(ax - bx) + sqr(ay - by));
        }
    }
    if (gap2) *gap2 = m;
    if (m < 1e8f) return 1;
    return static_collision(e, t) ? 2 : 0;
}

// Does pose t of robot i touch (with 5 cm margin) another agent, also one moving on for one step at
// its current speed? Returns 1 for an agent, 2 for static geometry (static_collision), else 0.
static int pose_hits(Env *e, int i, Agent *t) {
    if (e->guard_twist) return pose_hits_twist(e, i, t, GUARD_TWIST_PAD, NULL);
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
    if (e->guard_twist) {
        float m;
        pose_hits_twist(e, i, t, GUARD_TWIST_PAD, &m);
        return m;
    }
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

// guard_twist: pose t, or the pose after the hardest stop that follows it, touches an agent (1 cm margin).
// An AMR's turn rate takes up to two steps to cancel, a fast truck up to three.
static int stop_hits_agent(Env *e, int i, Agent *t) {
    if (pose_hits_twist(e, i, t, 0.02f, NULL) == 1) return 1;
    Agent u = *t;
    for (int k = 0; k < 3; k++) {
        if (fabsf(u.v) < 0.05f && fabsf(u.w) < 0.05f) return 0;
        Ctrl s;
        memset(&s, 0, sizeof s);
        s.acc = clampf(-u.v / DT, -6.0f, 6.0f);
        s.steer = u.type == AMR ? 0 : u.steer;
        integrate(e, &u, &s);
        if (pose_hits_twist(e, i, &u, 0.02f, NULL) == 1) return 1;
    }
    return 0;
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
    if (!pose_hits(e, i, &t) && !stop_hits_static(e, &t) && !(e->guard_twist && stop_hits_agent(e, i, &t))) return;
    if (pose_hits(e, i, a)) {  // already close: only allow motion that opens the gap
        // guard_twist: a turn can open the centre distance and still swing a corner into the neighbour
        int swing = e->guard_twist && stop_hits_agent(e, i, &t) && pose_hits_twist(e, i, a, 0.0f, NULL) != 1;
        if (!swing && min_gap_agents(e, i, &t) >= min_gap_agents(e, i, a) && !static_collision(e, &t)) return;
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
