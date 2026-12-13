// core/dynamics.h: vehicle kinematics (AMR unicycle, 3-wheel counterbalance forklift with a
// steered rear wheel and a mast) and the make-way manoeuvre planner built on them.
#pragma once

// Advance agent a (AMR or forklift) by one step DT under command c. Speed is clamped to
// [reverse limit, speed_limit] (reverse: AMR 0.3 m/s, forklift 1.8 m/s, 0.8 m/s with the forks
// above 0.5 m). AMR: unicycle, yaw rate slews toward c->steer at 3 rad/s^2. Forklift: rear-wheel
// angle slews toward c->steer at 2.5 rad/s (|steer| <= 1.4 rad), 3-wheel kinematics below; in
// 2.5d the forks move at c->mast * 0.4 m/s (0.3 m/s loaded) within 0..5.8 m, in 2d they stay at
// travel height.
static void integrate(Env *e, Agent *a, Ctrl *c) {
    float vmax = speed_limit(e, a);
    float vrev = a->type == AMR ? -0.3f : -1.8f;
    if (a->fork_z > 0.5f && a->type == FORK) vrev = -0.8f;
    a->v += c->acc * DT;
    a->v = clampf(a->v, vrev, vmax);
    if (fabsf(a->v) < 0.02f && fabsf(c->acc) < 1e-3f) a->v = 0;
    if (a->type == AMR) {
        float dw = clampf(c->steer - a->w, -3.0f * DT, 3.0f * DT);
        a->w += dw;
        a->h = wrap(a->h + a->w * DT);
        a->x += a->v * cosf(a->h) * DT;
        a->y += a->v * sinf(a->h) * DT;
    } else {
        float ds = clampf(c->steer - a->steer, -2.5f * DT, 2.5f * DT);
        a->steer = clampf(a->steer + ds, -1.4f, 1.4f);
        // 3-wheel counterbalance truck: v is the speed of the steered rear wheel. The drive
        // axle (0.5 m ahead of the body centre) moves at v*cos(steer) along the heading and
        // the truck yaws at v*sin(steer)/wheelbase, so at full lock it pivots about the axle.
        float fx = a->x + cosf(a->h) * FK_AXLE_OFF, fy = a->y + sinf(a->h) * FK_AXLE_OFF;
        float vf = a->v * cosf(a->steer);
        float yaw = a->v * sinf(a->steer) / FK_WB;
        a->w = yaw;
        fx += vf * cosf(a->h) * DT;
        fy += vf * sinf(a->h) * DT;
        a->h = wrap(a->h + yaw * DT);
        a->x = fx - cosf(a->h) * FK_AXLE_OFF;
        a->y = fy - sinf(a->h) * FK_AXLE_OFF;
        if (e->mode == 1) {
            float rate = a->loaded ? MAST_RATE_LOADED : MAST_RATE;
            a->fork_z = clampf(a->fork_z + c->mast * rate * DT, 0.0f, 5.8f);
        } else
            a->fork_z = a->loaded ? 0.15f : 0.1f;
        a->mast_top = mast_top_of(a->fork_z);
    }
}

// Make-way motion: among straight, arc and turn-on-the-spot motions at walking pace (0.5 m/s
// forward or backward), the one whose first 1.2 s (6 steps) stays clear of static geometry and of
// other agents (10 cm to vehicles, 30 cm to people, unless already that close and moving away), and
// that ends farthest from the point to clear (mx0, my0). Writes its first command to *out; returns
// 0 if no motion increases the distance.
static int mk_plan(Env *e, Agent *a, float mx0, float my0, Ctrl *out) {
    static const float VG[3] = {0.5f, -0.5f, 0.0f};
    static const float SA[5] = {0.0f, 1.0f, -1.0f, 2.0f, -2.0f};  // AMR yaw rate (rad/s)
    static const float SF[5] = {0.0f, 0.7f, -0.7f, 1.4f, -1.4f};  // forklift rear-wheel angle (rad)
    float d0 = sqrtf(sqr(a->x - mx0) + sqr(a->y - my0)), best = d0 + 0.1f;
    int ok = 0;
    for (int vi = 0; vi < 3; vi++)
        for (int si = 0; si < 5; si++) {
            if (vi == 2 && si == 0) continue;
            Agent t = *a;
            Ctrl c;
            memset(&c, 0, sizeof c);
            c.steer = a->type == AMR ? SA[si] : SF[si];
            float vg = VG[vi];
            if (vi == 2 && a->type == FORK) vg = 0.3f;  // a forklift turns with the wheel at full lock
            int bad = 0;
            Ctrl first = c;
            for (int k = 0; k < 6 && !bad; k++) {
                c.acc = clampf((vg - t.v) / DT, -1.5f, 1.5f);
                if (k == 0) first = c;
                integrate(e, &t, &c);
                if (static_collision(e, &t)) {
                    bad = 1;
                    break;
                }
                // the shield would stop a motion into another agent (vehicles 10 cm, people 30 cm): leave those out
                float tx, ty, tl, tw;
                agent_box(e, &t, &tx, &ty, &tl, &tw);
                float ax0, ay0, al0, aw0;
                agent_box(e, a, &ax0, &ay0, &al0, &aw0);
                for (int j = 0; j < e->nag && !bad; j++) {
                    Agent *o = &e->ag[j];
                    if (o == a) continue;
                    float ox, oy, ol, ow;
                    agent_box(e, o, &ox, &oy, &ol, &ow);
                    float pd = o->type == PED ? 0.6f : 0.2f;
                    if (sqr(tx - ox) + sqr(ty - oy) > sqr(0.5f * (tl + ol) + pd + 0.5f)) continue;
                    if (!obb_overlap(tx, ty, t.h, tl + pd, tw + pd, ox, oy, o->h, ol, ow)) continue;
                    if (obb_overlap(ax0, ay0, a->h, al0 + pd, aw0 + pd, ox, oy, o->h, ol, ow) &&
                        sqr(tx - ox) + sqr(ty - oy) > sqr(ax0 - ox) + sqr(ay0 - oy) + 1e-4f)
                        continue;
                    bad = 1;
                }
            }
            if (bad) continue;
            float d = sqrtf(sqr(t.x - mx0) + sqr(t.y - my0)) + 0.1f * fabsf(wrap(t.h - a->h));
            if (d > best) {
                best = d;
                *out = first;
                ok = 1;
            }
        }
    return ok;
}

// 1 if robot a has a make-way motion away from agent o
static int mk_can(Env *e, Agent *a, Agent *o) {
    Ctrl c;
    return mk_plan(e, a, o->x, o->y, &c);
}
