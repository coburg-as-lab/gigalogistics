// baselines/safety_layer.h: the safety layer used by every baseline and by the policy's shield,
// modelled on certified vehicles: protective field (full braking must stay clear), warning
// field (slow down), people speed zones, and the static guard (the command must leave a
// static-collision-free braking path).
#pragma once

// Static guard: the final command must still leave a static-collision-free braking path (the
// speed changes made by the fields alter the swept path of a turning vehicle). Otherwise try other
// steering at the commanded speed, then braking, that is also clear of agents; else brake. Off
// while a forklift creeps into its slot (bl_state 3).
static void static_guard(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    if (a->type == FORK && a->bl_state == 3) return;
    if (!rollout(e, i, c, 1, 1, a->type == AMR ? 1.5f : 2.5f, 1, 0, NULL)) return;
    float smax = a->type == AMR ? 1.2f : 1.4f;
    float st0 = c->steer;
    for (int vi = 0; vi < 2; vi++)
        for (int k = 0; k < 9; k++) {
            Ctrl t = *c;
            t.steer = k == 0 ? (a->type == AMR ? 0 : a->steer)
                             : clampf(st0 + ((k + 1) / 2) * (k % 2 ? 1 : -1) * smax / 4, -smax, smax);
            if (vi == 1) t.acc = clampf(-a->v / DT, -2.5f, 2.5f);
            if (!rollout(e, i, &t, 1, 1, a->type == AMR ? 1.5f : 2.5f, 1, 0, NULL) &&
                !rollout(e, i, &t, 1, 1, 2.5f, 2, 0.0f, NULL)) {
                *c = t;
                return;
            }
        }
    c->acc = clampf(-a->v / DT, -2.5f, 2.5f);
    if (a->type == AMR) c->steer = 0;
}

// Protective + warning field and people zone, as on certified vehicles. The fields follow the
// commanded curvature (field switching by steering angle / speed): protective field = one step of
// the command then braking at 90 % must stay clear of agents (BP_PROT_PAD) -> brake; warning field =
// the same at 45 % braking with BP_WARN_PAD -> speed cap; people within BP_PED_D1 / D2 -> speed caps;
// a raised load (forks above 0.6 m) -> 0.3 m/s. At standstill only an AMR turn into someone is stopped.
static void safety_fields(Env *e, int i, Ctrl *c) {
    Agent *a = &e->ag[i];
    float vmax = speed_limit(e, a);
    float brake = a->type == AMR ? 1.5f : 2.5f;
    float vn = a->v + c->acc * DT;
    int who = -1;
    if (fabsf(vn) < 0.02f && fabsf(a->v) < 0.02f) {
        // turning on the spot: do not swing into someone
        if (a->type == AMR && fabsf(c->steer) > 0.05f) {
            Ctrl t = *c;
            t.acc = 0;
            if (rollout(e, i, &t, 2, 0, brake, 2, 0.05f, NULL)) c->steer = 0;
        }
        return;
    }
    // protective field: one step with the command, then full braking must stay clear
    if (rollout(e, i, c, 1, 1, brake * 0.9f, 2, BP(a, BP_PROT_PAD), &who)) {
        c->acc = clampf(-a->v / DT, -brake, brake);
        return;
    }
    // warning field: comfortable braking (half decel) with a larger margin -> slow down
    float vcap = vmax;
    if (!a->no_warn && rollout(e, i, c, 1, 1, brake * 0.45f, 2, BP(a, BP_WARN_PAD), &who))
        vcap = (a->type == AMR ? 0.5f : 0.8f) * BP(a, BP_WARN_VCAP);
    float dp = nearest_ped(e, a);
    if (dp < BP(a, BP_PED_D1))
        vcap = fminf(vcap, BP(a, BP_PED_V1));
    else if (dp < BP(a, BP_PED_D2))
        vcap = fminf(vcap, BP(a, BP_PED_V2));
    if (a->type == FORK && a->loaded && a->fork_z > 0.6f) vcap = fminf(vcap, 0.3f);
    if (fabsf(vn) > vcap) c->acc = clampf(((vn > 0 ? 1 : -1) * vcap - a->v) / DT, -brake, brake);
}

// the full safety layer: fields, then the static guard
static void safety_layer(Env *e, int i, Ctrl *c) {
    safety_fields(e, i, c);
    static_guard(e, i, c);
}
