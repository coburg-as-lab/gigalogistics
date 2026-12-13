// core/peds.h: pedestrians: goal selection (walkways preferred) and a route-following walker
// that stops for moving vehicles, sidesteps standing ones and never steps into a footprint.
#pragma once

// Pick a new walking goal for pedestrian a: a random free cell on the PED layer at least 10 m away,
// walkways preferred (other cells are rejected with probability 0.6), and plan the route to it.
// Keeps the old goal if 200 draws fail. A custom layout with people goal zones draws there instead
// (lay_ped_goal).
static void ped_new_goal(Env *e, Agent *a) {
    if (e->lay && lay_n(e, 0) == LAY_VERSION && lay_n(e, 10) > 0)
        lay_ped_goal(e, a);  // custom layout with people goal zones
    else
        for (int tries = 0; tries < 200; tries++) {
            int nx = rnd_i(&e->rng, e->nw), ny = rnd_i(&e->rng, e->nh);
            if (e->nav[PED][nidx(nx, ny)]) continue;
            float x = (nx + 0.5f) * NRES, y = (ny + 0.5f) * NRES;
            int gx = gx_of(x), gy = gx_of(y);
            int walk = e->zn[gidx(gx, gy)] == Z_WALK;
            if (!walk && rnd_f(&e->rng) < 0.6f) continue;  // prefer walkways
            if (sqr(x - a->x) + sqr(y - a->y) < 100.0f) continue;
            a->pgx = x;
            a->pgy = y;
            break;
        }
    nav_field(e, PED, a->pgx, a->pgy, a->dist);
}

// number of the 4 points at +-PED_R around (x, y) that lie in an occupied (or off-grid) cell
static int ped_static_bad(Env *e, float x, float y) {
    int n = 0;
    for (int q = 0; q < 4; q++) {
        float ox = (q == 0 ? PED_R : (q == 1 ? -PED_R : 0)), oy = (q == 2 ? PED_R : (q == 3 ? -PED_R : 0));
        int gx = gx_of(x + ox), gy = gx_of(y + oy);
        if (!in_grid(e, gx, gy) || e->occ[gidx(gx, gy)] > 0) n++;
    }
    return n;
}

// Goal bookkeeping of pedestrian a: a person who has moved less than 0.6 m in 6 s, who reached the
// goal or who walked toward it for 120 s picks a new goal.
static inline void ped_goal_check(Env *e, Agent *a) {
    // a person who has moved less than 0.6 m in 6 s while wanting to walk (jostling in front of a vehicle)
    // gives up on that goal (people fields reuse hx0/hy0/h_wait, which only forklifts use for handling)
    if (++a->h_wait >= 30) {
        if (sqr(a->x - a->hx0) + sqr(a->y - a->hy0) < 0.36f) ped_new_goal(e, a);
        a->h_wait = 0;
        a->hx0 = a->x;
        a->hy0 = a->y;
    }
    if (sqr(a->x - a->pgx) + sqr(a->y - a->pgy) < 1.0f || a->h_t++ > 600) {
        a->h_t = 0;
        ped_new_goal(e, a);
    }
}

// Wanted velocity (*pvx, *pvy, m/s) of pedestrian a: along the route at 1.3 m/s, sidestepping a vehicle
// ahead (stopping if it moves) and pushed away from vehicles closer than 0.8 m, capped at 1.4 m/s.
// Returns the speed (0 when stopping).
static inline float ped_desired_velocity(Env *e, Agent *a, float *pvx, float *pvy) {
    float wx, wy;
    nav_follow(e, a->dist, a->x, a->y, 3, &wx, &wy);
    float dx = wx - a->x, dy = wy - a->y, d = sqrtf(dx * dx + dy * dy) + 1e-6f;
    float vx = dx / d * 1.3f, vy = dy / d * 1.3f;
    float stopd = a->ped_wait ? 0.8f : 1.6f;
    int stop = 0;
    for (int j = 0; j < e->nag; j++) {
        Agent *b = &e->ag[j];
        if (b == a || b->type == PED) continue;
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        float rx = bx - a->x, ry = by - a->y, rd = sqrtf(rx * rx + ry * ry);
        if (rd > 5.0f) continue;
        float clear = rd - 0.5f * bl;
        float ahead = (rx * vx + ry * vy) / 1.3f;
        if (ahead > -0.3f && clear < stopd + 0.4f) {
            // vehicle in front: stop if it's moving, else sidestep around it
            if (fabsf(b->v) > 0.2f) stop = 1;
            float side = (rx * -vy + ry * vx) > 0 ? -1.0f : 1.0f;
            vx += side * -vy * 0.6f;
            vy += side * vx * 0.6f;
        }
        if (clear < 0.8f) {
            vx -= rx / rd * 0.8f;
            vy -= ry / rd * 0.8f;
        }
    }
    float sp = sqrtf(vx * vx + vy * vy);
    if (sp > 1.4f) {
        vx *= 1.4f / sp;
        vy *= 1.4f / sp;
        sp = 1.4f;
    }
    if (stop) {
        vx = vy = 0;
        sp = 0;
    }
    *pvx = vx;
    *pvy = vy;
    return sp;
}

// Candidate step k (*mx, *my, m) of a pedestrian with wanted velocity vx, vy and speed sp: k = -1 the
// committed detour direction of pedestrian a, k = 0..10 the wish rotated by up to +-2.8 rad, k = 11..18
// the 8 compass directions, the ones closest to the wanted heading first.
static inline void ped_candidate(const Agent *a, int k, float vx, float vy, float sp, float *mx, float *my) {
    static const float rot[11] = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 1.6f, -1.6f, 2.2f, -2.2f, 2.8f, -2.8f};
    if (k < 0) {
        *mx = a->ped_dx * sp * DT;
        *my = a->ped_dy * sp * DT;
    } else if (k < 11) {
        float c = cosf(rot[k]), s = sinf(rot[k]);
        *mx = (c * vx - s * vy) * DT;
        *my = (s * vx + c * vy) * DT;
    } else {
        // compass directions, the ones closest to the wanted heading first
        float base = roundf(atan2f(vy, vx) / (0.25f * PI_F)) * 0.25f * PI_F;
        static const int ord[8] = {0, 1, -1, 2, -2, 3, -3, 4};
        float ang = base + ord[k - 11] * 0.25f * PI_F;
        *mx = cosf(ang) * sp * DT;
        *my = sinf(ang) * sp * DT;
    }
}

// 1 if pedestrian a (standing at heading h0, touching bad0 occupied cells) may step by mx, my to
// nx, ny: clear of static obstacles (or touching no more cells than now) and of every vehicle
// footprint (a person within the 5 cm margin may walk along or away; one touching may step away).
static inline int ped_step_ok(Env *e, Agent *a, float h0, int bad0, float mx, float my, float nx, float ny) {
    // static check on the coarse grid; a person already touching an occupied cell (squeezed against a rack)
    // may take a step that touches no more cells than now, so they can walk out along the rack
    int bad = ped_static_bad(e, nx, ny);
    int ok = bad == 0 || (bad0 > 0 && bad <= bad0 && in_grid(e, gx_of(nx), gx_of(ny)));
    for (int j = 0; j < e->nag && ok; j++) {
        Agent *b = &e->ag[j];
        if (b->type == PED) continue;
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        if (sqr(bx - nx) + sqr(by - ny) > sqr(0.5f * bl + 1.0f)) continue;
        float nh = atan2f(my, mx);
        if (!obb_overlap(bx, by, b->h, bl + 0.1f, bw + 0.1f, nx, ny, nh, 2 * PED_R, 2 * PED_R)) continue;
        int hit = obb_overlap(bx, by, b->h, bl, bw, nx, ny, nh, 2 * PED_R, 2 * PED_R);
        int was = obb_overlap(bx, by, b->h, bl, bw, a->x, a->y, h0, 2 * PED_R, 2 * PED_R);
        int near = obb_overlap(bx, by, b->h, bl + 0.1f, bw + 0.1f, a->x, a->y, h0, 2 * PED_R, 2 * PED_R);
        // within the 5 cm margin already: may walk along/away as long as it does not touch the vehicle;
        // touching already (vehicle drove up): may step away from it
        if (!hit && near) continue;
        if (was && sqr(bx - nx) + sqr(by - ny) > sqr(bx - a->x) + sqr(by - a->y)) continue;
        ok = 0;
    }
    return ok;
}

// Pedestrian a takes candidate step k (mx, my) to nx, ny (wanted velocity vx, vy, speed sp): a
// sidestep of 1 rad or more commits to that detour for 2 s; a person walking back the way it came
// picks another goal after a few such steps.
static inline void ped_take_step(Env *e, Agent *a, int k, float mx, float my, float nx, float ny, float vx, float vy,
                                 float sp) {
    a->x = nx;
    a->y = ny;
    a->h = atan2f(my, mx);
    float m = sqrtf(mx * mx + my * my) + 1e-6f, cw = (mx * vx + my * vy) / (m * (sp + 1e-6f));
    if (k < 0)
        a->ped_dt--;
    else if (k >= 3 && cw > -0.1f && cw < 0.6f) {  // sidestep of 1 rad or more: commit to this detour for 2 s
        a->ped_dx = mx / m;
        a->ped_dy = my / m;
        a->ped_dt = 10;
    }
    // walking back the way it came (way ahead blocked by a vehicle): after a few such steps pick another goal
    if (cw < -0.3f && ++a->ped_goal > 12) {
        a->ped_goal = 0;
        a->ped_dt = 0;
        ped_new_goal(e, a);
    }
}

// One step of pedestrian a: follow the route at 1.3 m/s; stop for a moving vehicle ahead (within
// the stop distance + 0.4 m) and sidestep a standing one; push away from vehicles closer than
// 0.8 m. The step is taken along the first of these headings that keeps clear of static obstacles
// and of every vehicle footprint: a committed detour direction, the wish rotated by up to
// +-2.8 rad, then the 8 compass directions. A person who keeps walking back or cannot move picks a
// new goal; a person who made less than 0.6 m in 6 s too.
static void ped_step(Env *e, Agent *a) {
    float h0 = a->h;  // heading of the pose the person is standing in (a->h is overwritten with the wish below)
    ped_goal_check(e, a);
    float vx, vy;
    float sp = ped_desired_velocity(e, a, &vx, &vy);
    a->v = sp;
    if (sp > 0.05f) a->h = atan2f(vy, vx);
    if (sp < 0.05f) return;
    // move; if the way is blocked by a static obstacle try turning away a little
    // candidate headings; a step must stay clear of static obstacles AND of every vehicle's footprint
    // (before, only static cells were checked and the collision pass reverted steps into a vehicle, so a person
    // whose goal lay behind a standing forklift froze next to it and the shielded forklift waited for the person)
    // then the 8 compass directions at walking speed (squeezed between a rack face and a vehicle, only a step
    // exactly along the rack is free)
    int moved = 0, bad0 = ped_static_bad(e, a->x, a->y);
    // k = -1: a detour direction chosen in the last steps is kept for a while (else the person paces back and
    // forth in front of a vehicle: one step aside, then straight at it again)
    for (int k = a->ped_dt > 0 ? -1 : 0; k < 19 && !moved; k++) {
        float mx, my;
        ped_candidate(a, k, vx, vy, sp, &mx, &my);
        float nx = a->x + mx, ny = a->y + my;
        if (ped_step_ok(e, a, h0, bad0, mx, my, nx, ny)) {
            ped_take_step(e, a, k, mx, my, nx, ny, vx, vy, sp);
            moved = 1;
        } else if (k < 0)
            a->ped_dt = 0;
    }
    if (!moved) {
        a->v = 0;
        if (++a->ped_goal > 25) {
            a->ped_goal = 0;
            ped_new_goal(e, a);
        }
    }
}
