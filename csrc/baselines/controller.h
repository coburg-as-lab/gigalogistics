// baselines/controller.h: baseline_ctrl, the controller shared by all scripted baselines:
// evasion / back-off states, the docking state machine (bl_state 1..4), and route travel by
// pure pursuit (CTRL_SAFETY), DWB (CTRL_DWB) or DWB under fleet-manager traffic control.
#pragma once

#define BL_DOCK_MAX 220  // docking attempt timeout (steps)

// CTRL_FLEET2 evasion and fallback timers of robot i: start a requested evasion, drive to the
// evasion pocket and hold there (then resume the route), count down the CTRL_FLEET fallback.
// Returns 1 if c is final (the robot is evading in its pocket).
static inline int fleet2_evasion(Env *e, int i, float vmax, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (a->f2_evade_req >= 0 && !a->handling && a->bl_state == 0) {
        f2_evade(e, i, a->f2_evade_req);
        a->f2_evade_req = -1;
    }
    if (a->f2_evade_t > 0) {  // evasion: go to the pocket, hold there, then resume
        if (--a->f2_evade_t == 0)
            agent_replan(e, a);
        else {
            if (a->f2_pocket) {
                if (a->route_left < 0.6f) {
                    brake_now(a, c);
                    return 1;
                }
                dwb_travel(e, i, fminf(vmax, 1.0f), c);
                return 1;
            }
        }
    }
    if (a->f2_free > 0) a->f2_free--;
    return 0;
}

// Backing-out forklift i (bl_state 4, out of the rack): 1 if it must keep backing up so that it can
// pivot toward its next route (load out front) without hitting static geometry, and backing up is
// possible.
static inline int backout_needs_room(Env *e, int i) {
    Agent *a = &e->ag[i];
    int need_room = 0;
    float tx, ty;
    nav_follow(e, a->dist, a->x, a->y, 4, &tx, &ty);
    float axx = a->x + cosf(a->h) * FK_AXLE_OFF, axy = a->y + sinf(a->h) * FK_AXLE_OFF;
    float dh = wrap(atan2f(ty - axy, tx - axx) - a->h);
    if (fabsf(dh) > 0.5f) {
        int ns = (int)(fabsf(dh) / 0.15f) + 1;
        for (int k = 1; k <= ns && !need_room; k++) {
            Agent t = *a;
            t.h = wrap(a->h + dh * k / ns);
            t.x = axx - cosf(t.h) * FK_AXLE_OFF;
            t.y = axy - sinf(t.h) * FK_AXLE_OFF;
            if (static_collision(e, &t)) need_room = 1;
        }
        if (need_room) {
            Ctrl r = {clampf((-0.4f - a->v) / DT, -2.5f, 1.5f), 0, 0, 0};
            if (rollout(e, i, &r, 3, 0, 2.5f, 1, 0, NULL)) need_room = 0;
        }
    }
    return need_room;
}

// bl_state 4 of robot i: back out after handling until the forks are clear (and the truck can pivot),
// then lower the forks to travel_z; then back to bl_state 0. Returns 1 if c is final.
static inline int back_out(Env *e, int i, float travel_z, Ctrl *c) {
    Agent *a = &e->ag[i];
    a->bl_t++;
    int need_room = 0;
    if (a->type == FORK && !forks_in_rack(e, a) && a->bl_t >= 4 && a->bl_t < 40) need_room = backout_needs_room(e, i);
    if (a->type == FORK && (forks_in_rack(e, a) || a->bl_t < 4 || need_room) && a->bl_t < 40) {
        c->acc = clampf((-0.4f - a->v) / DT, -2.5f, 1.5f);
        c->steer = 0;
        mast_to(e, a, c, a->fork_z);
        return 1;
    }
    if (a->type == FORK && e->mode == 1 && fabsf(a->fork_z - travel_z) > 0.05f) {
        brake_now(a, c);
        c->mast = a->fork_z > travel_z ? -1.0f : 1.0f;
        return 1;
    }
    a->bl_state = 0;
    a->bl_t = 0;
    return 0;
}

// AMR docking: drive onto station s (straight, or along the route field until close), stop and
// interact within BP_AMR_TOL.
static inline void amr_dock(Env *e, Agent *a, Station *s, Ctrl *c) {
    float d = sqrtf(sqr(s->x - a->x) + sqr(s->y - a->y));
    if (d < BP(a, BP_AMR_TOL)) {
        brake_now(a, c);
        if (fabsf(a->v) < 0.15f) c->interact = 1;
        return;
    }
    if (d > BP(a, BP_AMR_ROUTE_D) || BP(a, BP_AMR_ROUTE_D) <= 0.0f)
        pursue(a, s->x, s->y, fminf(BP(a, BP_AMR_DOCK_V), 0.15f + d), 0, c);
    else {  // follow the route field (it keeps clear of standing pallets) until close, then straight in
        float tx, ty;
        nav_follow(e, a->dist, a->x, a->y, 2, &tx, &ty);
        if (d < 0.9f) {
            tx = s->x;
            ty = s->y;
        }
        pursue(a, tx, ty, fminf(BP(a, BP_AMR_DOCK_V), 0.15f + d), 0, c);
    }
}

// Pre-dock distance of forklift a at station s (face direction fc, fs): the first candidate from
// which the pivot of the drive axle onto the station axis sweeps free of static geometry (2.5d: at
// the current fork height, and at the handling height want_z at the end); 1.3 m if none does.
static inline float predock_distance(Env *e, Agent *a, Station *s, float fc, float fs, float want_z) {
    float bdist = 1.3f;
    static const float cand0[5] = {1.3f, 1.5f, 1.15f, 1.7f, 1.0f}, cand1[5] = {1.65f, 1.8f, 1.5f, 1.95f, 1.3f};
    const float *cand = e->mode == 1 ? cand1 : cand0;
    float h0 = a->h, dh = wrap(s->face - h0);
    for (int ci = 0; ci < 5; ci++) {
        int ok = 1;
        float axl = s->ax - fc * (cand[ci] - 0.5f), ayl = s->ay - fs * (cand[ci] - 0.5f);
        int ns = (int)(fabsf(dh) / 0.15f) + 1;
        for (int k = 0; k <= ns && ok; k++) {
            Agent t = *a;
            t.h = wrap(h0 + dh * k / ns);
            t.x = axl - cosf(t.h) * FK_AXLE_OFF;
            t.y = ayl - sinf(t.h) * FK_AXLE_OFF;
            if (e->mode == 1) {
                t.fork_z = a->fork_z;
            }
            if (static_collision(e, &t)) ok = 0;
            if (k == ns && e->mode == 1 && ok) {
                t.fork_z = want_z;
                t.mast_top = mast_top_of(want_z);
                if (static_collision(e, &t)) ok = 0;
            }
        }
        if (ok) {
            bdist = cand[ci];
            break;
        }
    }
    return bdist;
}

// Forklift docking geometry relative to the target station (computed once per step)
typedef struct {
    float along;     // position along the station axis from the approach point (-1.3 at B, 0 at it)
    float lat;       // lateral offset from the station axis (m)
    float herr;      // heading error to the station face (rad)
    float want_z;    // fork height for the handling (m)
    float axx, axy;  // drive-axle position (m)
    float bfx, bfy;  // drive-axle target at the pre-dock point B (m)
    float dB;        // drive axle to B (m)
} DockGeom;

// bl_state 1 of forklift i: drive the drive axle to the pre-dock point B (backing up to it if B is
// behind), and start setting the forks when close. Returns 0 once at B (bl_state becomes 2, c not
// yet set), else 1 (c is final).
static inline int fork_dock_to_b(Env *e, Agent *a, const DockGeom *g, float travel_z, Ctrl *c) {
    if (g->dB < 0.35f) {
        a->bl_state = 2;
        return 0;
    }
    float err = wrap(atan2f(g->bfy - g->axy, g->bfx - g->axx) - a->h);
    if (g->dB < 1.6f && fabsf(err) > 1.9f)
        pursue(a, g->bfx, g->bfy, 0.5f, 1, c);  // behind: back up to it
    else
        pursue(a, g->bfx, g->bfy, fminf(BP(a, BP_DOCK_V), 0.25f + g->dB * 0.4f), 0, c);
    if (g->dB < 1.5f) mast_to(e, a, c, g->want_z > 0.6f && a->loaded ? travel_z : g->want_z);
    return 1;
}

// bl_state 2 of forklift a: pivot onto the station axis about the drive axle (rear wheel at full
// lock), then bl_state 3; back to 1 if it drifted more than 1 m from B.
static inline void fork_dock_pivot(Env *e, Agent *a, const DockGeom *g, Ctrl *c) {
    if (fabsf(g->herr) < 0.05f) {
        a->bl_state = 3;
        brake_now(a, c);
        mast_to(e, a, c, g->want_z);
        return;
    }
    float st = g->herr > 0 ? 1.4f : -1.4f;
    c->steer = st;
    float vt = fabsf(a->steer - st) < 0.15f ? BP(a, BP_DOCK_PIVOT) * fminf(1.0f, fabsf(g->herr) * 2.5f + 0.25f) : 0.0f;
    c->acc = clampf((vt - a->v) / DT, -2.5f, 1.5f);
    if (g->dB > 1.0f) a->bl_state = 1;
    if (!(a->loaded && g->want_z > 0.6f)) mast_to(e, a, c, g->want_z);
}

// bl_state 3 of forklift i: set the fork height (2.5d), then creep straight in along the axis and
// interact at the station (or earlier when the body would touch the rack face); back to bl_state 1
// when off the axis or blocked.
static inline void fork_dock_insert(Env *e, int i, const DockGeom *g, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (fabsf(g->herr) > 0.2f || fabsf(g->lat) > 0.3f) {
        a->bl_state = 1;
        return;
    }
    if (e->mode == 1 && fabsf(a->fork_z - g->want_z) > 0.035f) {
        brake_now(a, c);
        c->steer = 0;
        mast_to(e, a, c, g->want_z);
        return;
    }
    c->steer = clampf(-1.2f * g->lat + 1.5f * g->herr, -0.3f, 0.3f);
    float vt = fminf(BP(a, BP_DOCK_CREEP), 0.12f - g->along * 0.35f);
    if (fabsf(a->steer - c->steer) > 0.08f) vt = 0.0f;  // let the rear wheel settle first
    c->acc = clampf((vt - a->v) / DT, -2.5f, 1.5f);
    // stop at the station, or earlier when the body would touch the rack face
    Ctrl t = *c;
    int hit = rollout(e, i, &t, 2, 0, 2.5f, 1, 0, NULL);
    if (g->along > -0.12f || (hit && g->along > -0.44f)) {
        brake_now(a, c);
        c->steer = 0;
        if (fabsf(a->v) < 0.15f) c->interact = 1;
        return;
    }
    if (hit) {
        a->bl_state = 1;
        a->bl_rev = 5;
        brake_now(a, c);
        return;
    }
}

// Forklift docking at station s: drive the drive axle to the pre-dock point B (forks just outside
// the slot), pivot onto the station axis, set the fork height (2.5d), creep straight in.
static inline void fork_dock(Env *e, int i, Station *s, float travel_z, Ctrl *c) {
    Agent *a = &e->ag[i];
    DockGeom g;
    float fc = cosf(s->face), fs = sinf(s->face);
    float rx = a->x - s->ax, ry = a->y - s->ay;
    g.along = rx * fc + ry * fs;  // -1.3 at B, 0 at the approach point
    g.lat = -rx * fs + ry * fc;
    g.herr = wrap(s->face - a->h);
    g.want_z = a->phase == 0 ? s->z + 0.05f : s->z + 0.18f;
    g.axx = a->x + cosf(a->h) * FK_AXLE_OFF;
    g.axy = a->y + sinf(a->h) * FK_AXLE_OFF;
    float bdist = predock_distance(e, a, s, fc, fs, g.want_z);
    g.bfx = s->ax - fc * (bdist - 0.5f);  // axle target
    g.bfy = s->ay - fs * (bdist - 0.5f);
    g.dB = sqrtf(sqr(g.axx - g.bfx) + sqr(g.axy - g.bfy));
    if (a->bl_state == 1 && fork_dock_to_b(e, a, &g, travel_z, c)) return;  // go to B
    if (a->bl_state == 2) {                                                 // pivot onto the axis about the drive axle
        fork_dock_pivot(e, a, &g, c);
        return;
    }
    if (a->bl_state == 3) {  // fork height, then straight in
        fork_dock_insert(e, i, &g, c);
        return;
    }
    a->bl_state = 1;
}

// Docking state machine of robot i (bl_state 1..3, dock_d = distance to the docking point): give up
// after BL_DOCK_MAX steps (back off, re-plan) or when more than 6 m away, else dock (AMR / forklift).
static inline void dock(Env *e, int i, Station *s, float dock_d, float travel_z, Ctrl *c) {
    Agent *a = &e->ag[i];
    a->bl_t++;
    if (a->bl_t > BL_DOCK_MAX) {
        a->bl_state = 0;
        a->bl_t = 0;
        a->bl_rev = 10;
        agent_replan(e, a);
        return;
    }  // retry
    if (dock_d > 6.0f) {
        a->bl_state = 0;
        a->bl_t = 0;
        return;
    }
    if (a->type == AMR) {
        amr_dock(e, a, s, c);
        return;
    }
    fork_dock(e, i, s, travel_z, c);
}

// CTRL_FLEET2 travel of robot i at desired speed vdes under the space-time reservations
// (fleet2_plan ran at the start of the step): speed cap from the reservations, CTRL_FLEET fallback
// after a long wait, re-routing around a hard blocker; then DWB or a stop.
static inline void fleet2_travel(Env *e, int i, float vdes, Ctrl *c) {
    Agent *a = &e->ag[i];
    // a reservation wait that lasts too long (rare geometric deadlock): fall back to the
    // CTRL_FLEET behaviour (local planner + head-on resolution) for a while
    if (a->f2_wait > 3 * (int)BP(a, BP_F2_DETOUR_T)) {
        a->f2_free = 40;
        a->f2_wait = 0;
    }
    float allow = a->f2_free > 0 ? fleet_allow(e, i) : fminf(a->f2_allow, f2_station_allow(e, i));
    float br = a->type == AMR ? 1.2f : 2.0f;
    float vcap = sqrtf(2.0f * br * fmaxf(0.0f, allow - 0.2f));
    if (a->f2_evade_t > 0) vcap = 99.0f;
    int limited = vcap < vdes;
    vdes = fminf(vdes, vcap);
    a->fl_block = limited ? (a->f2_blk >= 0 ? a->f2_blk : 99) : -1;
    if (limited && fabsf(a->v) < 0.1f)
        a->f2_wait++;
    else
        a->f2_wait = 0;
    // waiting long behind a hard blocker (stopped robot, docking area): re-route around it
    int dt = (int)BP(a, BP_F2_DETOUR_T);
    if (dt < 5) dt = 5;
    if (a->f2_inf && a->f2_wait > 0 && a->f2_wait % dt == 0 && a->fl_cool == 0 && replan_around(e, i, 10.0f, 1))
        a->fl_cool = 75;
    if (vdes < 0.05f)
        brake_now(a, c);
    else
        dwb_travel(e, i, vdes, c);
}

// Route travel of robot i (maximum speed vmax): lower / raise the forks to travel_z (2.5d), slow down
// toward the goal, then drive by its controller: CTRL_FLEET (DWB under zone locks), CTRL_FLEET2
// (DWB under reservations), CTRL_DWB, or pure pursuit (CTRL_SAFETY).
static inline void travel(Env *e, int i, float vmax, float travel_z, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (a->type == FORK && e->mode == 1 && fabsf(a->fork_z - travel_z) > 0.05f)
        c->mast = a->fork_z > travel_z ? -1.0f : 1.0f;
    float vdes = vmax * BP(a, BP_VSCALE);
    vdes = fminf(vdes, sqrtf(2.0f * BP(a, BP_APPR_DEC) * fmaxf(a->route_left - 1.5f, 0.0f)) +
                           0.5f);  // approach the goal gently
    if (a->ctrl == CTRL_FLEET) {
        // fleet-managed robots navigate locally (route-following local planner) under the
        // manager's traffic control: zone locks along the route + deadlock resolution
        float allow = fleet_allow(e, i);
        float br = a->type == AMR ? 1.2f : 2.0f;
        float vcap = sqrtf(2.0f * br * fmaxf(0.0f, allow - 0.2f));
        vdes = fminf(vdes, vcap);
        if (vdes < 0.05f)
            brake_now(a, c);
        else
            dwb_travel(e, i, vdes, c);
    } else if (a->ctrl == CTRL_FLEET2)
        fleet2_travel(e, i, vdes, c);
    else if (a->ctrl == CTRL_DWB)
        dwb_travel(e, i, vdes, c);
    else {
        float tx, ty;
        route_target(e, a, &tx, &ty, 1);
        pursue(a, tx, ty, vdes, 0, c);
    }
}

// Recovery of robot i after a blockage: back off (random duration breaks symmetric head-on
// stand-offs); when another robot blocks the way, also re-plan the global route around it.
static inline void stuck_recovery(Env *e, int i) {
    Agent *a = &e->ag[i];
    int lim = (int)BP(a, BP_STUCK_LIM);
    if (lim < 4) lim = 4;
    if (a->stuck_t >= lim && a->stuck_t % lim == 0) {
        int near = 0;
        for (int j = 0; j < e->nrob; j++)
            if (j != i) {
                float dx = e->ag[j].x - a->x, dy = e->ag[j].y - a->y;
                if (dx * dx + dy * dy < 16.0f && dx * cosf(a->h) + dy * sinf(a->h) > -0.5f) near = 1;
            }
        int rp = a->ctrl == CTRL_SAFETY ? a->stuck_t >= 2 * lim : 1;
        if (near && rp && a->fl_cool == 0 && replan_around(e, i, 8.0f, a->ctrl != CTRL_SAFETY && a->stuck_t < 3 * lim))
            a->fl_cool = 75;
        if ((a->ctrl != CTRL_FLEET && a->ctrl != CTRL_FLEET2) || a->fl_block < 0)
            a->bl_rev = (int)BP(a, BP_REV_BASE) + rnd_i(&e->rng, (int)((near ? 9 : 6) * BP(a, BP_REV_RAND) + 0.5f));
    }
}

// Command of scripted robot i (any CTRL_* but the policy), written to c. In order: fleet-2 evasion
// and the CTRL_FLEET fallback timer, detour timer, back-off recovery (escape_ctrl), back-out after a
// handling (bl_state 4), the docking state machine near the goal (AMR: drive onto the station;
// forklift: 1 drive the axle to the pre-dock point B whose pivot sweeps free, 2 pivot onto the
// station axis, 3 set the fork height and creep in, then interact), else travel along the route
// (pure pursuit, DWB, or DWB under fleet-manager speed caps), and the stuck recovery (back off,
// re-plan around robots in front).
static void baseline_ctrl(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    Station *s = &e->st[a->target];
    c->acc = 0;
    c->steer = 0;
    c->mast = 0;
    c->interact = 0;
    float vmax = speed_limit(e, a);
    float travel_z = a->loaded ? 0.2f : 0.1f;
    if (a->ctrl == CTRL_FLEET2 && fleet2_evasion(e, i, vmax, c)) return;
    if (a->fl_cool > 0) {  // detour timer: restore the normal route afterwards
        if (--a->fl_cool == 0) agent_replan(e, a);
    }
    // back-off recovery: move away from whatever blocks us (reverse preferred), never into anyone
    if (a->bl_rev > 0) {
        a->bl_rev--;
        escape_ctrl(e, i, c);
        return;
    }
    if (a->bl_state == 4 && back_out(e, i, travel_z, c)) return;
    float dock_d = sqrtf(sqr(a->x - (a->type == FORK ? s->ax : s->x)) + sqr(a->y - (a->type == FORK ? s->ay : s->y)));
    if (a->bl_state == 0 && a->route_left < 4.0f && dock_d < 4.5f && !(a->f2_evade_t > 0 && a->f2_pocket)) {
        a->bl_state = 1;
        a->bl_t = 0;
    }
    if (a->bl_state >= 1 && a->bl_state <= 3) {
        dock(e, i, s, dock_d, travel_z, c);
        return;
    }
    travel(e, i, vmax, travel_z, c);
    stuck_recovery(e, i);
}
