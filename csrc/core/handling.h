// core/handling.h: pick / drop at a station: when the interact action is valid
// (can_interact), and the load-handling (docking) assist that turns in, inserts, lifts or sets
// down and backs out as a scripted, staged motion (start_handling / handling_step).
#pragma once

// Pick / drop is a discrete action that is valid inside a zone at the station (build plan), at
// |v| <= 0.3 m/s. AMRs: centre within 0.5 m of the station. Forklifts: body within 2 m of the
// approach point (strict docking, dock_r > 0: within dock_r and facing the slot within dock_h; with
// dock_pre: on the station axis from the pre-dock pose to the approach point). In 2.5d without
// the lift assist the forks must already be at the slot level (pick: z - 0.10 .. z + 0.20, drop:
// z - 0.05 .. z + 0.35). The final alignment (turn in, insert, lift, back out) is then executed by
// the load-handling assist.
static int can_interact(Env *e, Agent *a) {
    Station *s = &e->st[a->target];
    if (fabsf(a->v) > 0.3f) return 0;
    if (a->type == AMR) {
        float dx = a->x - s->x, dy = a->y - s->y;
        return dx * dx + dy * dy < 0.5f * 0.5f;
    }
    float dx = a->x - s->ax, dy = a->y - s->ay;
    if (e->dock_r > 0 && e->dock_pre) {
        // pre-dock mode: on the station axis (lateral < dock_r), facing it (< dock_h), anywhere from
        // the pre-dock pose (2 m out) to the approach point; the assist then inserts straight
        float fc = cosf(s->face), fs = sinf(s->face);
        float along = dx * fc + dy * fs, lat = -dx * fs + dy * fc;
        if (fabsf(lat) > e->dock_r || along < -2.0f || along > e->dock_r) return 0;
        if (fabsf(wrap(s->face - a->h)) > e->dock_h) return 0;
    } else if (e->dock_r > 0) {
        if (dx * dx + dy * dy > e->dock_r * e->dock_r) return 0;
        if (fabsf(wrap(s->face - a->h)) > e->dock_h) return 0;
    } else if (dx * dx + dy * dy > 2.0f * 2.0f)
        return 0;  // forks stay outside the rack; the assist lines up from up to 2 m out
    if (e->mode == 1 && !(e->S_assist_lift)) {
        if (a->phase == 0 && (a->fork_z < s->z - 0.10f || a->fork_z > s->z + 0.20f)) return 0;
        if (a->phase == 1 && (a->fork_z < s->z - 0.05f || a->fork_z > s->z + 0.35f)) return 0;
    }
    return 1;
}

// fork height at which handling kind hk (1 pick, 2 drop) of station s starts: slightly above the
// level (pick + 0.05 m, drop + 0.15 m); in 2.5d without the lift assist, the current fork height
static float handling_level(Env *e, Agent *a, Station *s, int hk) {
    float level = hk == 1 ? s->z + 0.05f : s->z + 0.15f;
    if (e->mode == 1 && !e->S_assist_lift) level = a->fork_z;
    return level;
}

// Pre-dock distance for serving station s with handling kind hk: the largest distance from
// PREDOCK_D down to 1 m (else the smallest from PREDOCK_D + 0.1 up to PREDOCK_D + 1.5 m) behind the
// approach point at which the truck, facing the slot, is static-collision free empty and loaded at
// travel height and in the state the handling ends in (forks at zend, loaded after a pick).
// Returns -1 if none fits. a supplies the remaining agent state (target, last_st, ...).
static float find_pd(Env *e, Agent *a, Station *s, int hk, float zend) {
    float fc = cosf(s->face), fs = sinf(s->face);
    for (int pass = 0; pass < 2; pass++)
        for (float d = pass == 0 ? PREDOCK_D : PREDOCK_D + 0.1f; pass == 0 ? d >= 1.0f : d <= PREDOCK_D + 1.5f;
             d += pass == 0 ? -0.1f : 0.1f) {
            Agent t = *a;
            t.x = s->ax - fc * d;
            t.y = s->ay - fs * d;
            t.h = s->face;
            t.fork_z = 0.1f;
            t.mast_top = mast_top_of(0.1f);
            t.loaded = 0;
            if (static_collision(e, &t)) continue;
            t.loaded = 1;
            t.fork_z = 0.2f;
            t.mast_top = mast_top_of(0.2f);
            if (static_collision(e, &t)) continue;
            t.loaded = hk == 1;
            t.fork_z = zend;
            t.mast_top = mast_top_of(zend);
            if (static_collision(e, &t)) continue;
            return d;
        }
    return -1.0f;
}

// Try to start the load-handling assist for robot i at its target station. Refused (returns 0)
// while the slot still holds a pallet (drop), during the cooldown after yielding, while another
// robot stands on a floor drop spot, or (forklift) if no pre-dock pose fits. Plans the stages
// (AMR: 10 steps; forklift: see the comment below) and records EV_HSTART. Returns 1 if started.
static int start_handling(Env *e, int i) {
    Agent *a = &e->ag[i];
    Station *s = &e->st[a->target];
    float level = 0, zend = 0, pd = 1.0f;
    if (a->phase == 1 && s->pal) return 0;  // slot / stack / spot still holds a pallet: wait for a free one
    if (e->t < a->h_cool) return 0;         // just yielded to another forklift's handling: let it pass first
    if (a->phase == 1 && s->rack < 0) {
        // no setting down a pallet onto a floor spot another robot is standing on / reaching into
        for (int j = 0; j < e->nrob; j++) {
            if (j == i) continue;
            float bx, by, bl, bw;
            agent_box(e, &e->ag[j], &bx, &by, &bl, &bw);
            if (obb_overlap(bx, by, e->ag[j].h, bl, bw, s->x, s->y, s->face, LOAD_LEN, LOAD_WID)) return 0;
        }
    }
    if (a->type == FORK) {
        int hk = a->phase == 0 ? 1 : 2;
        level = handling_level(e, a, s, hk);
        zend = level + (hk == 1 ? 0.12f : -0.12f);
        pd = find_pd(e, a, s, hk, zend);
        // lane in front of the slot blocked (a pallet set down there): wait, do not start
        if (pd < 0) {
            return 0;
        }
    }
    a->last_st = -1;
    a->handling = 1;
    a->h_t = 0;
    a->h_wait = 0;
    a->h_rev = 0;
    a->h_kind = a->phase == 0 ? 1 : 2;
    a->v = 0;
    a->w = 0;
    a->h_z0 = a->fork_z;
    if (a->type == AMR) {
        a->h_len = 10;
        a->h_in = 0;
        a->h_lift = 10;
    } else {
        // load-handling assist, staged so forks and load never pass through solid material:
        // 1 turn onto the station axis at the pre-dock pose P (forks outside the rack) while the
        //   mast goes to the handling level, 2 insert straight to A, 3 lift off / set down,
        // 4 back out straight to P, 5 return to the start pose (2D: forks back to travel height)
        a->hx0 = a->x;
        a->hy0 = a->y;
        a->hh0 = a->h;
        float fc = cosf(s->face), fs = sinf(s->face);
        a->hpx = s->ax - fc * pd;
        a->hpy = s->ay - fs * pd;
        float herr = fabsf(wrap(s->face - a->h)), d = sqrtf(sqr(a->x - a->hpx) + sqr(a->y - a->hpy));
        int mv = (int)ceilf((herr / 0.8f + d / 0.5f + 0.2f) / DT);
        float rate = e->mode == 0 ? 0.5f : (a->loaded ? MAST_RATE_LOADED : MAST_RATE);
        int pre = (int)ceilf(fabsf(level - a->fork_z) / rate / DT);
        if (e->dock_r > 0 && e->dock_pre) {
            a->h_pre = pre;
            a->h_turn = pre + mv;
        }  // lift in place, then turn in
        else {
            a->h_pre = 0;
            a->h_turn = pre > mv ? pre : mv;
        }
        a->h_ret = 0;  // ends at P facing the slot; the truck then backs away under its own control
        int mvt = mv;
        a->h_ins = (int)ceilf((pd / 0.4f + 0.2f) / DT);
        a->h_in = a->h_turn + a->h_ins;
        a->h_mv = mvt;
        a->h_zl = level;
        a->h_lift = e->mode == 0 ? (int)ceilf(1.4f / DT) : 5;
        a->h_z1 = level + (a->h_kind == 1 ? 0.12f : -0.12f);
        a->h_len = a->h_in + a->h_lift + a->h_ins + a->h_ret;
    }
    emit(e, EV_HSTART, i, 0, s->x, s->y, s->z, a->target, 0);
    return 1;
}

// Yielding forklift a (h_rev): run the turn-in backwards (two steps back per step), then give the
// handling up at the start pose. Returns 1 once it gave up.
static inline int handling_yield_back(Env *e, Agent *a) {
    a->h_t -= 2;
    if (a->h_t <= 0) {
        a->x = a->hx0;
        a->y = a->hy0;
        a->h = a->hh0;
        a->fork_z = a->h_z0;
        a->mast_top = mast_top_of(a->fork_z);
        a->handling = 0;
        a->h_rev = 0;
        a->h_wait = 0;
        a->v = 0;
        a->w = 0;
        a->h_cool = e->t + 40;
        return 1;
    }
    return 0;
}

// Pose of forklift a at step t of its staged handling path at station s: 1 turn onto the axis with
// the mast to the handling level, 2 straight in, 3 lift off / set down (the load changes hands
// halfway), 4 straight out, 5 back to the start pose (2d: forks to travel height).
static inline void handling_path_pose(Env *e, Agent *a, Station *s, int t) {
    float dh = wrap(s->face - a->hh0);
    float fz_travel = a->loaded ? 0.15f : 0.1f;
    int t1 = a->h_turn, t2 = a->h_in, t3 = t2 + a->h_lift, t4 = t3 + a->h_ins;
    if (t <= t1) {  // 1: turn onto the axis, mast to handling level
        float u = (float)t / t1, uz = u;
        if (a->h_pre > 0) {
            uz = clampf((float)t / a->h_pre, 0, 1);
            u = clampf((float)(t - a->h_pre) / fmaxf(t1 - a->h_pre, 1), 0, 1);
        } else {
            float um = clampf((float)t / fmaxf(a->h_mv, 1), 0, 1);
            u = um;
        }
        a->x = a->hx0 + (a->hpx - a->hx0) * u;
        a->y = a->hy0 + (a->hpy - a->hy0) * u;
        a->h = wrap(a->hh0 + dh * u);
        a->fork_z = a->h_z0 + (a->h_zl - a->h_z0) * uz;
    } else if (t <= t2) {  // 2: straight in
        float u = (float)(t - t1) / a->h_ins;
        a->x = a->hpx + (s->ax - a->hpx) * u;
        a->y = a->hpy + (s->ay - a->hpy) * u;
        a->h = s->face;
        a->fork_z = a->h_zl;
    } else if (t <= t3) {  // 3: lift off / set down
        int tl = t - t2;
        a->x = s->ax;
        a->y = s->ay;
        a->h = s->face;
        a->fork_z = a->h_zl + (a->h_z1 - a->h_zl) * (float)tl / a->h_lift;
        if (tl * 2 >= a->h_lift) a->loaded = a->h_kind == 1;
    } else if (t <= t4) {  // 4: straight out
        float u = (float)(t - t3) / a->h_ins;
        a->x = s->ax + (a->hpx - s->ax) * u;
        a->y = s->ay + (a->hpy - s->ay) * u;
        a->h = s->face;
        a->fork_z = a->h_z1;
    } else {  // 5: back to the start pose
        float u = clampf((float)(t - t4) / fmaxf(a->h_ret, 1), 0, 1);
        a->x = a->hpx + (a->hx0 - a->hpx) * u;
        a->y = a->hpy + (a->hy0 - a->hpy) * u;
        a->h = wrap(s->face - dh * u);
        if (e->mode == 0) a->fork_z = a->h_z1 + (fz_travel - a->h_z1) * u;
    }
}

// Handling forklift i (path step t) is blocked by agent j: go back to the pose sx, sy, sh from the
// start of the step and hold (a yielding one keeps its place in the reversal). A policy forklift
// still turning in yields after a long wait; one backing out whose forks are clear ends the
// handling here; a standing policy robot in the way is asked to make way.
static inline void handling_blocked(Env *e, int i, int j, int t, float sx, float sy, float sh) {
    Agent *a = &e->ag[i], *b = &e->ag[j];
    int t1 = a->h_turn, t3 = a->h_in + a->h_lift;
    a->x = sx;
    a->y = sy;
    a->h = sh;
    if (a->h_rev) {
        a->h_t += 2;
        return;
    }  // cannot back off either: hold
    a->h_t--;
    // two handlings waiting for each other never resolve: the one still turning in yields
    // (if both are turning in, the higher index yields); any other blocker gets 60 s
    a->h_wait++;
    int bturn = b->handling && b->type == FORK && b->h_t <= b->h_turn && !b->h_rev;
    if (e->standoff && a->ctrl == CTRL_POLICY && t <= t1 && a->h_t > 0 &&
        ((b->handling && a->h_wait > 15 && (!bturn || i > j)) || a->h_wait > 50))
        a->h_rev = 1;
    // backing out (phases 4-5) and blocked for 3 s: if the forks are already clear of all static
    // geometry here, the handling ends at this pose (the rest of the back-out is ordinary driving)
    else if (t > t3 && a->h_wait > 15 && !static_collision(e, a)) {
        a->h_t = a->h_len;
        return;
    }
    // a standing robot in the way of a handling forklift is asked to make way
    else if (e->standoff && !b->handling && b->type != PED && b->ctrl == CTRL_POLICY && a->h_wait > 10 &&
             b->mk_t <= 0) {
        b->mk_t = 20;
        b->mk_x = a->x;
        b->mk_y = a->y;
        if (b->h_cool < e->t + 60) b->h_cool = e->t + 60;
    }
}

// The assist of handling forklift i (path step t, pose sx, sy, sh before this step's move) waits while
// another agent is in the way of its motion: 20 cm clearance to moving agents and people, 5 cm to a
// standing vehicle; a gap that was already this small and opens is not in the way.
static inline void handling_wait(Env *e, int i, int t, float sx, float sy, float sh) {
    Agent *a = &e->ag[i];
    float ax, ay, al, aw;
    agent_box(e, a, &ax, &ay, &al, &aw);
    for (int j = 0; j < e->nag; j++) {
        if (&e->ag[j] == a) continue;
        Agent *b = &e->ag[j];
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        if (sqr(ax - bx) + sqr(ay - by) > sqr((al + bl) * 0.5f + 1.0f)) continue;
        // 20 cm clearance around moving agents and people, 5 cm around a standing vehicle
        float mg = (b->type != PED && fabsf(b->v) < 0.05f) ? 0.1f : 0.4f;
        // guard_twist: a vehicle turning on the spot is not standing (its corners sweep)
        if (e->guard_twist && b->type != PED && fabsf(b->w) > 0.05f) mg = 0.4f;
        if (obb_overlap(ax, ay, a->h, al + mg, aw + mg, bx, by, b->h, bl, bw)) {
            // already this close before the step and the step opens the gap: let it go on
            Agent t0 = *a;
            t0.x = sx;
            t0.y = sy;
            t0.h = sh;
            float tx, ty, tl, tw;
            agent_box(e, &t0, &tx, &ty, &tl, &tw);
            if (obb_overlap(tx, ty, sh, tl + mg, tw + mg, bx, by, b->h, bl, bw) &&
                !obb_overlap(ax, ay, a->h, al, aw, bx, by, b->h, bl, bw) &&
                sqr(ax - bx) + sqr(ay - by) > sqr(tx - bx) + sqr(ty - by) + 1e-4f)
                continue;
            handling_blocked(e, i, j, t, sx, sy, sh);
            break;
        }
    }
}

// End of the handling of robot i at station s: the pallet changes hands. Pick: drive loaded to the
// drop; drop: next order. Either way the robot backs out first (bl_state 4). Returns the pick / drop
// reward.
static inline float handling_finish(Sim *S, Env *e, int i, Station *s) {
    Agent *a = &e->ag[i];
    float r = 0;
    a->handling = 0;
    if (a->h_kind == 1) {
        s->pal = 0;
        a->loaded = 1;
        a->phase = 1;
        a->target = a->st_drop;
        retarget_drop(e, i);
        e->s_picks++;
        r += S->w_pick * (a->type == FORK ? 2.0f : 1.0f);
        emit(e, EV_PICK, i, 0, s->x, s->y, s->z, a->st_pick, 0);
        a->bl_state = 4;
        a->bl_t = 0;
        agent_replan(e, a);
    } else {
        a->loaded = 0;
        s->pal = 1;
        a->last_st = a->target;  // it may still stand on / at the pallet it just set down
        e->s_orders++;
        r += S->w_drop * (a->type == FORK ? 2.0f : 1.0f);
        if (a->type == FORK) e->s_fork_orders++;
        emit(e, EV_DROP, i, 0, s->x, s->y, s->z, a->st_drop, 0);
        new_order(e, i);
        a->bl_state = 4;
        a->bl_t = 0;
    }
    if (a->type == AMR) a->fork_z = a->loaded ? 0.35f : 0.0f;
    return r;
}

// One step of the running handling of robot i; returns the reward earned (pick / drop bonus).
// A forklift moves along the staged path, waiting while another agent is in the way (20 cm margin to
// moving agents and people, 5 cm to standing vehicles); a policy forklift still turning in yields
// after a long wait (runs the turn-in backwards, then gives up), and a blocked standing policy robot
// is asked to make way. At the end the pallet changes hands: pick -> drive loaded to the drop,
// drop -> next order.
static float handling_step(Sim *S, Env *e, int i) {
    Agent *a = &e->ag[i];
    Station *s = &e->st[a->target];
    float r = 0;
    a->h_t++;
    if (a->type == FORK && a->h_rev && handling_yield_back(e, a)) return r;
    if (a->type == FORK) {
        int t = a->h_t;
        float sx = a->x, sy = a->y, sh = a->h;
        handling_path_pose(e, a, s, t);
        // the assist waits while another agent is in the way of its motion
        if (a->x != sx || a->y != sy || a->h != sh) handling_wait(e, i, t, sx, sy, sh);
        a->mast_top = mast_top_of(a->fork_z);
    }
    if (a->h_t >= a->h_len) r += handling_finish(S, e, i, s);
    return r;
}
