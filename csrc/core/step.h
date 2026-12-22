// core/step.h: one simulation step of one environment (env_step): decode actions or run the
// baseline controllers, apply the shield, move every agent, detect and resolve collisions,
// compute rewards and statistics, and reset the environment at the end of an episode.
#pragma once

// policy action tables: accel head (5 choices, m/s^2) and steer head (7 choices)
static const float ACC_AMR[5] = {-1.5f, -0.6f, 0.0f, 0.5f, 1.0f};
static const float ACC_FK[5] = {-2.5f, -1.0f, 0.0f, 0.8f, 1.5f};
static const float STEER_AMR[7] = {-1.2f, -0.6f, -0.25f, 0.0f, 0.25f, 0.6f, 1.2f};  // yaw rate (rad/s)
static const float STEER_FK[7] = {-1.0f, -0.5f, -0.2f, 0.0f, 0.2f, 0.5f, 1.0f};  // yaw-rate command (fraction of max)

// action index v of a head with n choices, clamped into 0..n-1 (Python validates actions; this only
// keeps an invalid one from reading outside the tables above, and never changes a valid index)
static inline int act_index(int32_t v, int n) {
    return v < 0 ? 0 : (v >= n ? n - 1 : v);
}

// pose of every agent at the start of the step (collision handling reverts to it)
typedef struct {
    float x[MAX_AG], y[MAX_AG], h[MAX_AG];  // position (m) and heading (rad)
    float fz[MAX_AG];                       // fork height (m)
    float steer[MAX_AG];                    // forklift rear-wheel angle (rad)
} PrevPose;

// Standoff breaker (traffic control): two robots that have both stood still for 6 s within 4 m of each
// other, outside load handling, are in a standoff; the higher-numbered one is asked to make way (drive
// 4 s straight away from the other, under the safety layer). The fleet manager does the same.
static void standoff_breaker(Env *e) {
    int nr = e->nrob;
    for (int i = 0; i < nr; i++) {
        Agent *a = &e->ag[i];
        a->st_t = (fabsf(a->v) < 0.02f && !a->handling) ? a->st_t + 1 : 0;
    }
    // a policy robot that has stood still alone for 12 s (e.g. pointing the wrong way in a cross aisle
    // where the guard stops every turn) gets a short free manoeuvre from the same planner
    for (int i = 0; i < nr; i++) {
        Agent *a = &e->ag[i];
        if (a->ctrl == CTRL_POLICY && a->st_t >= 60 && a->mk_t <= 0) {
            a->mk_t = 15;
            a->mk_x = a->x;
            a->mk_y = a->y;
            a->st_t = 0;
        }
    }
    for (int i = 0; i < nr; i++) {
        Agent *a = &e->ag[i];
        if (a->ctrl != CTRL_POLICY || a->st_t < 30 || a->mk_t > 0) continue;
        for (int j = i + 1; j < nr; j++) {
            Agent *b = &e->ag[j];
            if (b->ctrl != CTRL_POLICY || b->st_t < 30 || b->mk_t > 0) continue;
            if (sqr(a->x - b->x) + sqr(a->y - b->y) > 16.0f) continue;
            // the one that can actually drive straight (1 m either way clear of static geometry) makes way,
            // the higher-numbered one if both can
            Agent *y = mk_can(e, b, a) ? b : (mk_can(e, a, b) ? a : NULL), *o = y == b ? a : b;
            if (!y) continue;
            y->mk_t = 30;
            y->mk_x = o->x;
            y->mk_y = o->y;
            b->st_t = 0;
            a->st_t = 0;
            break;
        }
    }
}

// Forklift: the policy commands (drive-axle speed, yaw rate) like a cmd_vel; a tricycle steering
// controller turns c->acc / c->steer (decoded from the action tables) into rear-wheel angle and
// wheel acceleration in place.
static inline void fork_cmd_vel(const Agent *a, Ctrl *c) {
    float vax = a->v * cosf(a->steer);
    float wcur = a->v * sinf(a->steer) / FK_WB;
    float wmax = a->loaded ? 0.8f : 1.0f;
    float wt = clampf(c->steer * wmax, -wmax, wmax);
    float wn = wcur + clampf(wt - wcur, -1.5f * DT, 1.5f * DT);
    float vn = vax + c->acc * DT;
    float delta, vw;
    if (fabsf(vn) < 0.05f) {
        if (fabsf(wn) < 0.02f) {
            delta = a->steer;
            vw = 0.0f;
        } else {
            delta = 1.4f;
            vw = wn * FK_WB / sinf(1.4f);
        }  // pivot about the drive axle
    } else {
        delta = atanf(wn * FK_WB / vn);
        if (delta > 1.4f) delta = 1.4f;
        if (delta < -1.4f) delta = -1.4f;
        vw = vn / cosf(delta);
    }
    c->steer = delta;
    c->acc = (vw - a->v) / DT;
    c->acc = clampf(c->acc, -6.0f, 6.0f);
}

// 2.5d forklift mast set-point command (mast action m), as on automated forklift trucks: 0 = lower to
// travel height, 1 = hold, 2 = go to the handling level of the current station. The mast still moves
// at its physical rate; the policy decides when to lift and lower. Sets c->mast, with interlocks.
static inline void mast_setpoint(Env *e, Agent *a, int32_t m, Ctrl *c) {
    Station *ts = &e->st[a->target];
    float rate = a->loaded ? MAST_RATE_LOADED : MAST_RATE, goal = a->fork_z;
    if (m == 0)
        goal = a->loaded ? 0.2f : 0.1f;
    else if (m == 2)
        goal = a->phase == 0 ? ts->z + 0.05f : ts->z + 0.15f;
    c->mast = clampf((goal - a->fork_z) / (rate * DT), -1.0f, 1.0f);
    // mast interlock (overhead clearance sensor, no lifting into a rack or stack)
    if (c->mast > 0 && mast_top_of(fminf(goal, a->fork_z + 0.15f)) + 0.15f > overhead_clear(e, a)) c->mast = 0;
    if (c->mast != 0) {
        Agent t = *a;
        t.fork_z = clampf(a->fork_z + (c->mast > 0 ? 0.12f : -0.12f), 0.0f, 5.8f);
        t.mast_top = mast_top_of(t.fork_z);
        if (static_collision(e, &t)) c->mast = 0;
    }
}

// Make way: a forklift whose load handling is blocked by this standing robot asked it to clear the
// aisle (traffic-control request, as a fleet manager would send). Drive, arc or turn away from it at
// walking pace instead of the policy's command; the safety layer and shield still apply afterwards.
static inline void make_way_override(Env *e, Agent *a, Ctrl *c) {
    a->mk_t--;
    Ctrl m;
    if (mk_plan(e, a, a->mk_x, a->mk_y, &m)) {
        c->acc = m.acc;
        c->steer = m.steer;
    } else {
        c->acc = clampf(-a->v / DT, -1.5f, 1.5f);
        c->steer = a->type == FORK ? a->steer : 0.0f;
    }
    c->interact = 0;
}

// No-progress recovery (started by no_progress_watchdog): while Agent.rc_t runs, policy robot i follows
// its route with the DWB local planner at up to 1 m/s instead of the policy's accel / steer command
// (mast and interact stay the policy's), as Nav2's recovery behaviours would. A make-way manoeuvre
// takes precedence; the counter also runs down while the robot is handling a load or making way. The
// safety layer and shield still apply afterwards.
static inline void recovery_override(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (a->rc_t > 0 && !a->handling && a->mk_t <= 0) {
        a->rc_t--;
        dwb_travel(e, i, fminf(speed_limit(e, a), 1.0f), c);
    } else if (a->rc_t > 0)
        a->rc_t--;
}

// Decode the policy action act[4] of robot i into c: accel / steer heads through the action tables
// (forklift: tricycle steering controller), mast (2.5d: set-point with interlocks), interact; then
// the no-progress recovery and the make-way override.
static inline void decode_policy_action(Env *e, int i, const int32_t *act, Ctrl *c) {
    Agent *a = &e->ag[i];
    int ia = act_index(act[0], 5), is = act_index(act[1], 7);
    c->acc = a->type == AMR ? ACC_AMR[ia] : ACC_FK[ia];
    c->steer = a->type == AMR ? STEER_AMR[is] : STEER_FK[is];
    if (a->type == FORK) fork_cmd_vel(a, c);
    c->mast = (float)(act[2] - 1);
    if (a->type == FORK && e->mode == 1) mast_setpoint(e, a, act[2], c);
    c->interact = act[3];
    recovery_override(e, i, c);
    if (a->mk_t > 0 && !a->handling) make_way_override(e, a, c);
}

// Distillation label of policy robot i (computed for every policy robot, also those driving
// unshielded): the strongest accel command whose forward speed the shield would have allowed.
// Writes it to S->fix only when the shield would have slowed command c down.
static inline void distill_label(Sim *S, Env *e, int ei, int i, const Ctrl *c) {
    Agent *a = &e->ag[i];
    Ctrl t = *c;
    safety_layer(e, i, &t);
    exact_guard(e, i, &t);
    int fk = a->type == FORK;
    float v0 = fk ? a->v * cosf(a->steer) : a->v;
    float vwant = fk ? (a->v + c->acc * DT) * cosf(c->steer) : a->v + c->acc * DT;
    float vok = fk ? (a->v + t.acc * DT) * cosf(t.steer) : a->v + t.acc * DT;
    if (vwant > 0.05f && vok < vwant - 0.05f) {
        int k = 0;
        for (int q = 0; q < 5; q++)
            if (v0 + (fk ? ACC_FK[q] : ACC_AMR[q]) * DT <= vok + 0.02f) k = q;
        S->fix[ei * S->nrob + i] = k;
    }
}

// People stream: people speed governor (person-detection speed zones, no vehicle fields, no e-stop)
// for an unshielded robot: never command more than the predicted people speed cap.
static inline void people_governor(Sim *S, Env *e, Agent *a, Ctrl *c) {
    float vcap = ped_vcap_of(fminf(nearest_ped(e, a), ped_dist_pred(e, a)));
    if (S->ped_gov >= 2 && ped_stop_zone(e, a, a->v + c->acc * DT)) vcap = 0.0f;  // stop zone in the travel direction
    float vn = a->v + c->acc * DT, brake = a->type == AMR ? 1.5f : 2.5f;
    if (fabsf(vn) > vcap) c->acc = clampf(((vn > 0 ? 1 : -1) * vcap - a->v) / DT, -brake, brake);
}

// Robot i drives without the shield this episode: it still pays (into *rew) the cost the shield's
// intervention would have cost (dense "the scanner would have braked" signal), weighted by dockw.
// keep_static keeps the static guard and its exact one-step check (static_exact_guard) on its command
// c; scripted make-way and no-progress recovery moves keep the full exact guard (they are not the
// policy's moves); ped_gov keeps the people governor.
static inline void unshielded_cost(Sim *S, Env *e, int i, Ctrl *c, float dockw, float *rew) {
    Agent *a = &e->ag[i];
    Ctrl t = *c;
    a->no_warn = S->virt_prot;  // charge only for commands the protective field / people cap / guards would stop
    safety_layer(e, i, &t);
    a->no_warn = 0;
    exact_guard(e, i, &t);
    float d = fabsf(t.acc - c->acc) * DT + 0.3f * fabsf(t.steer - c->steer);
    if (d > 0.05f) *rew -= S->w_shield * dockw * fminf(d, 1.0f);
    // keep_static: the rack/obstacle guard stays on (part of the docking controller);
    // only the people/vehicle fields and the e-stop are dropped
    if (S->keep_static) {
        static_guard(e, i, c);
        static_exact_guard(e, i, c);
    }
    // about to touch: the exact guard would have stopped this command. A fixed cost, because the
    // intervention size d is tiny for a slow creep into a standing truck, the most common contact
    if (S->w_touch > 0 && a->mk_t <= 0 && a->rc_t <= 0) {
        t = *c;
        exact_guard(e, i, &t);
        if (fabsf(t.acc - c->acc) * DT > 0.02f || fabsf(t.steer - c->steer) > 0.02f)
            *rew -= S->w_touch * (0.5f + a->caution);
    }
    // scripted make-way and recovery moves are not the policy's: they keep the exact e-stop
    if (a->mk_t > 0 || a->rc_t > 0) exact_guard(e, i, c);
    if (S->ped_gov && !a->no_gov) people_governor(S, e, a, c);
}

// Scanner-style safety shield on robot i's command c: protective field brakes, warning field and
// people cap speed, static guard stops motion into obstacles. An intervention costs reward (into
// *rew, weighted by dockw) so the policy learns to drive so that the shield rarely acts.
static inline void apply_shield(Sim *S, Env *e, int i, Ctrl *c, float dockw, float *rew) {
    float acc0 = c->acc, st0 = c->steer;
    safety_layer(e, i, c);
    exact_guard(e, i, c);
    float d = fabsf(c->acc - acc0) * DT + 0.3f * fabsf(c->steer - st0);
    if (d > 0.05f) {
        *rew -= S->w_shield * dockw * fminf(d, 1.0f);
        e->s_shield++;
    }
}

// Command c of policy robot i (environment index ei): decoded action, distillation label, then the
// shield or the shield cost of an unshielded robot (costs go into *rew).
static inline void policy_controls(Sim *S, Env *e, int ei, int i, Ctrl *c, float *rew) {
    Agent *a = &e->ag[i];
    decode_policy_action(e, i, S->act + (ei * S->nrob + i) * 4, c);
    if (S->fix) S->fix[ei * S->nrob + i] = -1;
    if (S->fix && S->shield && !a->handling) distill_label(S, e, ei, i, c);
    // forklifts approaching their slot work close to racks by design: the obstacle guard
    // fires there as part of normal docking, so it costs less (S->dock_disc, 1 = no discount)
    float dockw = (a->type == FORK && a->prev_dist < S->dock_disc_r) ? S->dock_disc : 1.0f;
    if (S->shield && !a->handling && a->unshielded) unshielded_cost(S, e, i, c, dockw, rew);
    if (S->shield && !a->handling && !a->unshielded) apply_shield(S, e, i, c, dockw, rew);
}

// Command c of baseline robot i: the scripted controller, the forklift's interact request at its
// slot, then the static footprint filter, the safety layer and (with the shield) the exact guard.
static inline void baseline_controls(Sim *S, Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    baseline_ctrl(e, i, c);
    if (a->type == FORK && a->bl_state >= 1 && a->bl_state <= 3 && can_interact(e, a)) {
        c->interact = 1;
        c->acc = clampf(-a->v / DT, -2.5f, 2.5f);
    }
    if (!a->handling) {
        if (!(a->type == FORK && a->bl_state == 3)) safe_filter(e, i, c);
        safety_layer(e, i, c);
        if (S->shield) exact_guard(e, i, c);
    }
}

// Controls of every agent: remember its pose in p, the shaping potential and target at the start of
// the step (robots), let it drive off a pallet it already overlaps, re-target a blocked drop, and
// compute its command ctl[i] from the policy or its baseline (policy costs go into rew).
static void compute_controls(Sim *S, Env *e, int ei, Ctrl *ctl, PrevPose *p, float *pot0, int *tgt0, float *rew) {
    for (int i = 0; i < e->nag; i++) {
        Agent *a = &e->ag[i];
        p->x[i] = a->x;
        p->y[i] = a->y;
        p->h[i] = a->h;
        p->fz[i] = a->fork_z;
        p->steer[i] = a->steer;
        if (a->type == PED) continue;
        pot0[i] = shaping_potential(e, a);
        tgt0[i] = a->target;
        // a robot that already overlaps a standing pallet (it appeared next to it, or a neighbour set it
        // down there) may drive off it; it stays solid for everybody else and again once the robot is clear
        if (!a->handling) {
            a->ghost_st = -1;
            if (static_collision(e, a) && g_hit_pallet >= 0) a->ghost_st = g_hit_pallet;
        }
        if (!a->handling && a->phase == 1 && a->loaded && e->st[a->target].pal) retarget_drop(e, i);
        Ctrl *c = &ctl[i];
        if (a->ctrl == CTRL_POLICY)
            policy_controls(S, e, ei, i, c, &rew[i]);
        else
            baseline_controls(S, e, i, c);
        if (e->guard_twist && !a->handling) guard_commit_motion(e, i, c);
    }
}

// Move every agent: pedestrians walk, handling robots run the assist (its reward into rew), the
// others integrate their command and may start load handling.
static void move_agents(Sim *S, Env *e, Ctrl *ctl, float *rew) {
    for (int i = 0; i < e->nag; i++) {
        Agent *a = &e->ag[i];
        if (a->type == PED) {
            ped_step(e, a);
            continue;
        }
        if (a->handling) {
            rew[i] += handling_step(S, e, i);
            continue;
        }
        integrate(e, a, &ctl[i]);
        if (ctl[i].interact && can_interact(e, a)) start_handling(e, i);
    }
}

// Static collisions of every robot after the move: coll[i] = 1 + collision kind (0 = none).
static void static_collisions(Env *e, const PrevPose *p, int *coll) {
    for (int i = 0; i < e->nrob; i++) {
        Agent *a = &e->ag[i];
        int r = a->handling ? 0 : static_collision(e, a);  // the docking assist is collision-free by construction
        if (r && g_hit_pallet >= 0) {
            // a pallet set down this step next to a robot that was already standing there is not a
            // collision of that robot: it may drive away from it (same rule as ghost_st)
            int k = g_hit_pallet;
            Agent t = *a;
            t.x = p->x[i];
            t.y = p->y[i];
            t.h = p->h[i];
            t.fork_z = p->fz[i];
            t.ghost_st = -1;
            if (static_collision(e, &t) && g_hit_pallet == k) {
                a->ghost_st = k;
                r = static_collision(e, a);
            }
        }
        if (r) coll[i] = r;  // 1 + kind
    }
}

// Robot i (box ax, ay, al, aw) overlaps pedestrian j: count it against the robot if the robot was
// moving toward the person, and send the person back to its previous pose unless it already touched
// the robot before this step and does not get closer (otherwise person and vehicle lock each other).
static inline void robot_ped_contact(Env *e, const PrevPose *p, int i, int j, float ax, float ay, int *coll) {
    Agent *a = &e->ag[i], *b = &e->ag[j];
    // only count it against the vehicle if the vehicle was moving
    float mv = a->v * ((b->x - a->x) * cosf(a->h) + (b->y - a->y) * sinf(a->h));
    if (fabsf(a->v) > 0.1f && mv > 0) coll[i] = 1 + CW_PED;
    // a person who already touched the vehicle before this step may walk away from it: a step
    // that does not bring the person closer is kept (otherwise person and vehicle lock each other)
    Agent ta = *a;
    ta.x = p->x[i];
    ta.y = p->y[i];
    ta.h = p->h[i];
    ta.fork_z = p->fz[i];
    float tax, tay, tal, taw;
    agent_box(e, &ta, &tax, &tay, &tal, &taw);
    int was = obb_overlap(tax, tay, ta.h, tal, taw, p->x[j], p->y[j], p->h[j], 2 * PED_R, 2 * PED_R);
    if (was && sqr(ax - b->x) + sqr(ay - b->y) >= sqr(tax - p->x[j]) + sqr(tay - p->y[j]) - 1e-6f) return;
    b->x = p->x[j];
    b->y = p->y[j];
    b->h = p->h[j];
}

// Robots i and j (boxes centred at ax, ay and bx, by) overlap: a collision of both, unless they
// already touched before this step and do not get closer (otherwise they lock). Also marks in fault[]
// which of them drove into the other (Sim.fault_split): the one with a closing speed toward the other
// robot's previous pose, both if neither moved toward the other.
static inline void robot_robot_contact(Env *e, const PrevPose *p, int i, int j, float ax, float ay, float bx, float by,
                                       int *coll, int *fault) {
    Agent *a = &e->ag[i], *b = &e->ag[j];
    // two robots that already touched before this step may move apart: a step that does
    // not bring them closer is neither reverted nor counted again (otherwise they lock)
    Agent ta = *a, tb = *b;
    ta.x = p->x[i];
    ta.y = p->y[i];
    ta.h = p->h[i];
    ta.fork_z = p->fz[i];
    tb.x = p->x[j];
    tb.y = p->y[j];
    tb.h = p->h[j];
    tb.fork_z = p->fz[j];
    float tax, tay, tal, taw, tbx, tby, tbl, tbw;
    agent_box(e, &ta, &tax, &tay, &tal, &taw);
    agent_box(e, &tb, &tbx, &tby, &tbl, &tbw);
    if (obb_overlap(tax, tay, ta.h, tal, taw, tbx, tby, tb.h, tbl, tbw) &&
        sqr(ax - bx) + sqr(ay - by) >= sqr(tax - tbx) + sqr(tay - tby) - 1e-6f)
        return;
    if (!coll[i]) coll[i] = 1 + CW_AGENT;
    if (!coll[j]) coll[j] = 1 + CW_AGENT;
    {  // who drove into whom: closing speed of each robot toward the other (prev poses)
        float dx = tbx - tax, dy = tby - tay;
        float ma = (ax - tax) * dx + (ay - tay) * dy, mb = -((bx - tbx) * dx + (by - tby) * dy);
        int fa = ma > 1e-4f, fb = mb > 1e-4f;
        if (!fa && !fb) fa = fb = 1;
        fault[i] |= fa;
        fault[j] |= fb;
    }
}

// Agent-agent collisions: every robot against every later agent (robots, then pedestrians). fault[i] = 1
// marks a robot that drove into another robot (see robot_robot_contact).
static void agent_collisions(Env *e, const PrevPose *p, int *coll, int *fault) {
    for (int i = 0; i < e->nrob; i++) {
        Agent *a = &e->ag[i];
        float ax, ay, al, aw;
        agent_box(e, a, &ax, &ay, &al, &aw);
        for (int j = i + 1; j < e->nag; j++) {
            Agent *b = &e->ag[j];
            float bx, by, bl, bw;
            agent_box(e, b, &bx, &by, &bl, &bw);
            if (sqr(ax - bx) + sqr(ay - by) > sqr((al + bl) * 0.5f + 0.5f)) continue;
            if (!obb_overlap(ax, ay, a->h, al, aw, bx, by, b->h, bl, bw)) continue;
            if (b->type == PED)
                robot_ped_contact(e, p, i, j, ax, ay, coll);
            else
                robot_robot_contact(e, p, i, j, ax, ay, bx, by, coll, fault);
        }
    }
}

// Resolve collisions: revert colliding robots to their previous pose and stop them; a reverted robot
// that now overlaps another one makes that one colliding too (up to 3 passes).
static void resolve_collisions(Env *e, const PrevPose *p, int *coll) {
    int nr = e->nrob;
    for (int pass = 0; pass < 3; pass++) {
        int changed = 0;
        for (int i = 0; i < nr; i++) {
            Agent *a = &e->ag[i];
            if (!coll[i] || (a->x == p->x[i] && a->y == p->y[i] && a->h == p->h[i] && a->fork_z == p->fz[i])) continue;
            a->x = p->x[i];
            a->y = p->y[i];
            a->h = p->h[i];
            a->v = 0;
            a->w = 0;
            a->steer = p->steer[i];
            a->fork_z = p->fz[i];
            if (a->type == FORK) a->mast_top = mast_top_of(a->fork_z);
            changed = 1;
        }
        if (!changed) break;
        // re-check reverted robots against others (rare)
        for (int i = 0; i < nr; i++) {
            if (!coll[i]) continue;
            Agent *a = &e->ag[i];
            float ax, ay, al, aw;
            agent_box(e, a, &ax, &ay, &al, &aw);
            for (int j = 0; j < nr; j++) {
                if (j == i || coll[j]) continue;
                Agent *b = &e->ag[j];
                float bx, by, bl, bw;
                agent_box(e, b, &bx, &by, &bl, &bw);
                if (obb_overlap(ax, ay, a->h, al, aw, bx, by, b->h, bl, bw)) coll[j] = 1 + CW_AGENT;
            }
        }
    }
}

// Collision of robot i this step (collision code coll = 1 + kind, 0 = none): cost into *rew (with
// Sim.fault_split, a robot-robot contact the robot did not drive into (fault = 0) costs 10%);
// statistics and an event when a new contact starts; sets Agent.coll_flag.
static inline void collision_cost(Sim *S, Env *e, int i, int coll, int fault, float *rew) {
    Agent *a = &e->ag[i];
    float cw = S->w_coll * (0.5f + a->caution);
    if (S->coll_disc > 0 && a->coll_flag) cw *= 1.0f - S->coll_disc;  // the same contact goes on
    if (coll) {
        int kind = coll - 1;
        *rew -= (kind == CW_AGENT && S->fault_split && !fault) ? 0.1f * cw : cw;
        if (!a->coll_flag) {
            e->s_coll++;
            if (kind == CW_STATIC)
                e->s_coll_static++;
            else if (kind == CW_AGENT)
                e->s_coll_agent++;
            else if (kind == CW_PED)
                e->s_coll_ped++;
            else if (kind == CW_OVERHEAD)
                e->s_coll_ovh++;
            else
                e->s_coll_rack++;
            emit(e, EV_COLL, i, kind, a->x, a->y, a->fork_z, 0, 0);
        }
        a->coll_flag = 1;
    } else
        a->coll_flag = 0;
}

// People costs of robot a, nearest person at dp (m): fast within 2.5 m of a person (cost and
// statistic); people stream: dense cost for policy robots driving above the (predicted) people
// speed cap; the distance statistic.
static inline void people_cost(Sim *S, Env *e, Agent *a, float dp, float *rew) {
    if (dp < 2.5f && fabsf(a->v) > 0.8f) {
        *rew -= S->w_ped * (0.5f + a->caution);
        e->s_pedviol++;
    }
    if (S->w_pv > 0 && a->ctrl == CTRL_POLICY && !a->handling && dp < 10.0f) {
        // people stream: dense cost for speed above the (predicted) people speed cap
        float ex = fabsf(a->v) - ped_vcap_of(fminf(dp, ped_dist_pred(e, a)));
        if (S->pv_stop && fabsf(a->v) > 0.05f && ped_stop_zone(e, a, a->v))
            ex = fmaxf(ex, S->pv_stop * fmaxf(fabsf(a->v),
                                              0.3f));  // moving (even creeping) toward a person in the stop zone
        if (ex > 0) *rew -= S->w_pv * (0.5f + a->caution) * fminf(ex, 2.0f);
    }
    if (dp < 1e8f) {
        e->s_mindped_sum += dp < 5 ? dp : 5;
        e->s_mindped_n++;
    }
}

// Idle cost of robot i (training aid, default 0; nearest person at dp): standing still on the way
// with nobody close and nothing in the way (robots learned to park forklifts to dodge collision costs).
static inline void idle_cost(Sim *S, Env *e, int i, float dp, float *rew) {
    Agent *a = &e->ag[i];
    if (S->w_idle > 0 && !a->handling && fabsf(a->v) < 0.05f && a->prev_dist > 1.5f && dp > 3.0f) {
        int near = 0;
        for (int j = 0; j < e->nrob && !near; j++)
            if (j != i && sqr(e->ag[j].x - a->x) + sqr(e->ag[j].y - a->y) < 9.0f) near = 1;
        if (!near) *rew -= S->w_idle;
    }
}

// No-progress watchdog (policy robots, Env.standoff): 30 s (150 steps) without getting 0.5 m closer to
// the target along the route starts 8 s (40 steps) of recovery on the local planner (recovery_override),
// as Nav2's recovery behaviours would. Handling, a new target or being within 1.5 m of it restarts the
// measurement.
static inline void no_progress_watchdog(Env *e, Agent *a) {
    if (e->standoff && a->ctrl == CTRL_POLICY) {
        if (a->handling || a->target != a->np_tgt || a->prev_dist < a->np_best - 0.5f || a->prev_dist < 1.5f) {
            a->np_tgt = a->target;
            a->np_best = a->prev_dist;
            a->np_t = 0;
        } else if (++a->np_t >= 150 && a->rc_t <= 0) {
            a->rc_t = 40;
            a->np_t = 0;
            a->np_best = a->prev_dist;
        }
    }
}

// Reward and bookkeeping of robot i after the move (environment index ei): route progress (shaping
// potential pot0 and target tgt0 from the start of the step), next waypoint, collision (fault: see
// collision_cost), people, raised-load, time and idle costs, stuck counter, no-progress watchdog and
// statistics; writes S->rew and S->term = 0.
static inline void robot_reward(Sim *S, Env *e, int ei, int i, int coll, int fault, float pot0, int tgt0, float *rew) {
    Agent *a = &e->ag[i];
    // route progress
    float d = nav_dist_at(e, a->dist, a->x, a->y, agent_layer(a));
    if (d > 1e8f) d = a->prev_dist;
    a->route_left = d;
    a->prev_dist = d;
    float pot1 = shaping_potential(e, a);
    if (!a->handling && a->target == tgt0) *rew += S->w_prog * clampf(pot1 - pot0, -1.0f, 1.0f);
    nav_follow(e, a->dist, a->x, a->y, a->type == FORK ? 5 : 4, &a->wpx, &a->wpy);
    collision_cost(S, e, i, coll, fault, rew);
    float dp = nearest_ped(e, a);
    people_cost(S, e, a, dp, rew);
    if (e->mode == 1 && a->type == FORK && a->loaded && a->fork_z > 0.6f && fabsf(a->v) > 0.3f && !a->handling) {
        *rew -= S->w_high;
        e->s_highload++;
    }
    *rew -= S->w_time;
    idle_cost(S, e, i, dp, rew);
    if (fabsf(a->v) < 0.05f && !a->handling)
        a->stuck_t++;
    else
        a->stuck_t = 0;
    no_progress_watchdog(e, a);
    if (a->stuck_t > 50) e->s_stuck++;
    e->s_robsteps++;
    if (a->type == FORK) e->s_fork_steps++;
    if (a->ctrl == CTRL_POLICY) e->s_reward += *rew;
    S->rew[ei * S->nrob + i] = *rew;
    S->term[ei * S->nrob + i] = 0;
}

// One step of environment e (index ei) of Sim S. Order of work:
//  1. dispatcher re-assignment, fleet-2 reservations, standoff breaker (make-way requests)
//  2. controls: policy actions (decoded; forklift via a tricycle steering controller; 2.5d mast
//     set-point with interlocks; no-progress recovery and make-way overrides; shield or shield-cost;
//     distillation label) or
//     the baseline controller with its filters and safety layer
//  3. move: pedestrians walk, handling robots run the assist, others integrate and may start handling
//  4. collisions: static, then agent-agent (a contact that existed before the step and does not
//     get closer is not counted again; fault marks who drove into whom); colliding robots are reverted
//     to their previous pose
//  5. rewards (progress, collisions, people, raised load, time, idle), no-progress watchdog,
//     statistics, S->rew / S->term
//  6. episode end after EP_STEPS: term = 1 and env_reset (unless recording)
static void env_step(Sim *S, Env *e, int ei) {
    int nr = e->nrob;
    float rew[MAX_AG] = {0};
    Ctrl ctl[MAX_AG];
    PrevPose prev;
    float pot0[MAX_AG];
    int tgt0[MAX_AG];
    if (e->dispatch == 1 && e->t > 0 && e->t % DISP_EVERY == 0) dispatch_reassign(e);  // dispatch 2 = greedy only
    fleet2_plan(e);  // no-op unless a robot uses CTRL_FLEET2
    if (e->standoff) standoff_breaker(e);
    if (e->guard_twist || S->obs_motion) guard_track_motion(e);
    compute_controls(S, e, ei, ctl, &prev, pot0, tgt0, rew);
    move_agents(S, e, ctl, rew);
    int coll[MAX_AG] = {0};
    int fault[MAX_AG] = {0};  // robot-robot contact: 1 = this robot drove into the other one (fault_split)
    static_collisions(e, &prev, coll);
    agent_collisions(e, &prev, coll, fault);
    resolve_collisions(e, &prev, coll);
    for (int i = 0; i < nr; i++) robot_reward(S, e, ei, i, coll[i], fault[i], pot0[i], tgt0[i], &rew[i]);
    e->t++;
    if (e->t >= EP_STEPS) {
        for (int i = 0; i < nr; i++) S->term[ei * S->nrob + i] = 1;
        e->s_episodes++;
        if (!e->record) env_reset(S, e, ei);
    }
}

// write the observations of all robots of environment e (index ei) into S->obs
static void env_obs(Sim *S, Env *e, int ei) {
    int dim = OBS_DIM + (S->obs_motion ? NPART * OBS_MOTION : 0);
    for (int i = 0; i < e->nrob; i++) {
        float *o = S->obs + (size_t)(ei * S->nrob + i) * dim;
        compute_obs(e, i, o, S->obs_motion ? o + OBS_DIM : NULL);
    }
}
