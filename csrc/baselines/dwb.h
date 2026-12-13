// baselines/dwb.h: Nav2 DWB-style local planner: samples (speed, steering) commands, rolls each
// out for 1.6 s and scores route progress, heading, clearance to other agents and costmap
// inflation; also samples the pure-pursuit command (RPP-style) and an optional rotation shim.
#pragma once

// DWB local planner for robot self with speed cap vmax (m/s); writes the best command to c (brakes if
// every sample collides with static geometry)
static void dwb_travel(Env *e, int self, float vmax, Ctrl *c) {
    Agent *a = &e->ag[self];
    int layer = agent_layer(a);
    float best = 1e18f;
    Ctrl bc = {0, 0, 0, 0};
    const int NV = 6, NS = 9;
    float smax = a->type == AMR ? 1.2f : 1.4f;
    float d0 = route_cost(e, a);
    // reference point on the route for the heading critic
    float tx, ty;
    route_target(e, a, &tx, &ty, 1);
    if (BP(a, BP_ROT_SHIM) > 0.0f) {
        // Nav2 RotationShimController: when the route heads away, rotate (forklift: pivot about the
        // drive axle) toward it before handing over to the local planner
        float rx = a->x, ry = a->y;
        if (a->type == FORK) {
            rx += cosf(a->h) * FK_AXLE_OFF;
            ry += sinf(a->h) * FK_AXLE_OFF;
        }
        float err = wrap(atan2f(ty - ry, tx - rx) - a->h);
        if (fabsf(err) > BP(a, BP_ROT_SHIM)) {
            pursue(a, tx, ty, fminf(vmax, 0.6f), 0, c);
            return;
        }
    }
    // the path-tracking (pure pursuit) command is sampled too (Nav2 RPP-style trajectory)
    Ctrl pp = {0, 0, 0, 0};
    {
        float ptx, pty;
        route_target(e, a, &ptx, &pty, 1);
        pursue(a, ptx, pty, vmax, 0, &pp);
    }
    for (int iv = 0; iv < NV; iv++)
        for (int is = 0; is < NS + (iv == 0); is++) {
            float vt = iv < 5 ? vmax * iv / 4.0f : (a->type == AMR ? -0.25f : -0.5f);
            float sv = (is - (NS - 1) / 2.0f) / ((NS - 1) / 2.0f);
            sv = sv * fabsf(sv) * smax;  // denser around straight
            int is_pp = is == NS;
            if (is_pp) {
                sv = pp.steer;
                vt = clampf(a->v + pp.acc * DT, 0.0f, vmax);
            }
            Ctrl cc = {0, sv, 0, 0};
            Agent t = *a;
            float score = 0, minclr = 9.0f;
            int bad = 0;
            for (int k = 0; k < 8; k++) {
                float lim = t.type == AMR ? 1.5f : 2.5f, up = t.type == AMR ? 1.0f : 1.5f;
                cc.acc = clampf((vt - t.v) / DT, -lim, up);
                integrate(e, &t, &cc);
                if (!nav_free(e, layer, t.x, t.y)) score += k < 4 ? 1.5f : 0.6f;  // inflation cost
                if ((k == 1 || k == 3 || k == 7) && static_collision(e, &t)) {
                    bad = 1;
                    break;
                }
                if (k < 6) {
                    for (int j = 0; j < e->nag; j++) {
                        if (j == self) continue;
                        Agent *b = &e->ag[j];
                        float dd = sqrtf(sqr(b->x - t.x) + sqr(b->y - t.y));
                        if (dd > 6.0f) continue;
                        float bx, by, bl, bw;
                        agent_box(e, b, &bx, &by, &bl, &bw);
                        float ax, ay, al, aw;
                        agent_box(e, &t, &ax, &ay, &al, &aw);
                        float clr = sqrtf(sqr(ax - bx) + sqr(ay - by)) - 0.5f * (al + bl) * 0.75f - 0.15f;
                        if (obb_overlap(ax, ay, t.h, al + 0.3f, aw + 0.3f, bx, by, b->h, bl + 0.3f, bw + 0.3f))
                            clr = -1.0f;
                        if (clr < minclr) minclr = clr;
                    }
                }
            }
            if (bad) continue;
            if (minclr < 0.0f)
                score += 60.0f;
            else
                score += BP(a, BP_DWB_CLR) / (minclr + 0.2f);
            float dist = route_cost(e, &t);
            score += BP(a, BP_DWB_PROG) * (dist - d0);  // progress along the global route
            float hx = tx - t.x, hy = ty - t.y;
            score += BP(a, BP_DWB_HEAD) * fabsf(wrap(atan2f(hy, hx) - t.h));  // heading toward the route
            score += 0.05f * fabsf(sv);
            if (is_pp) score -= (a->type == FORK ? 0.5f : 0.15f) * BP(a, BP_DWB_PP);
            if (fabsf(vt) < 0.05f) score += BP(a, BP_DWB_STOP);
            if (vt < 0) score += 1.5f;
            if (score < best) {
                best = score;
                bc = cc;
                bc.acc = clampf((vt - a->v) / DT, a->type == AMR ? -1.5f : -2.5f, a->type == AMR ? 1.0f : 1.5f);
            }
        }
    if (best > 1e17f) {
        c->acc = clampf(-a->v / DT, -2.5f, 2.5f);
        c->steer = a->type == AMR ? 0 : a->steer;
        return;
    }
    c->acc = bc.acc;
    c->steer = bc.steer;
}
