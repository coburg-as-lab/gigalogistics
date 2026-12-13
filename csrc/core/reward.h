// core/reward.h: potential-based reward shaping (route progress, fork height, docking pose).
#pragma once

// Shaping potential of robot a (higher = closer to done); the step reward includes
// w_prog * clamp(potential after - potential before, -1, 1). Potential-based shaping, kept continuous
// (jumps act as barriers in practice): route distance to the goal; in 2.5d, forklift fork height
// toward a target that blends from travel height (far away) to the slot level (last 6 m before the
// station); with strict docking, alignment with the station face and the docking-pose terms below.
static float shaping_potential(Env *e, Agent *a) {
    Station *s = &e->st[a->target];
    float p = -a->prev_dist;
    if (a->type == FORK && e->mode == 1) {
        float travel = a->loaded ? 0.2f : 0.1f;
        float level = a->phase == 0 ? s->z + 0.05f : s->z + 0.18f;
        float u = clampf((6.0f - a->prev_dist) / 4.0f, 0.0f, 1.0f);
        float want = travel + (level - travel) * u;
        p -= 0.8f * fabsf(a->fork_z - want);
    }
    if (a->type == FORK && e->dock_r > 0) {
        // strict docking: line up with the station face over the last 4 m
        float u = clampf((4.0f - a->prev_dist) / 3.0f, 0.0f, 1.0f);
        p -= 0.6f * u * fabsf(wrap(s->face - a->h));
        if (e->dock_shape > 0 && e->dock_pre) {
            // pre-dock mode: near the station the route-distance pull (toward forks-in-slot) is
            // faded out and replaced by a pose cost around the pre-dock pose on the station axis
            // (body 1.1 m behind the approach point, facing the station), so backing up to swing
            // the truck round is not penalised by the progress term
            float fc = cosf(s->face), fs = sinf(s->face), rx = a->x - s->ax, ry = a->y - s->ay;
            float along = rx * fc + ry * fs, lat = fabsf(-rx * fs + ry * fc);
            float g = clampf((4.0f - a->prev_dist) / 2.0f, 0.0f, 1.0f);
            p += 0.8f * g * a->prev_dist;
            p -= e->dock_shape * g * (lat + 0.5f * fabsf(along + 1.1f) + fabsf(wrap(s->face - a->h)));
        } else if (e->dock_shape > 0) {
            // lateral offset of the body from the station axis and along-axis distance to the
            // approach point, over the last 3 m (euclidean, finer than the 0.5 m route grid)
            float fc = cosf(s->face), fs = sinf(s->face), rx = a->x - s->ax, ry = a->y - s->ay;
            float d = sqrtf(rx * rx + ry * ry), lat = fabsf(-rx * fs + ry * fc);
            float w = clampf((3.0f - d) / 2.0f, 0.0f, 1.0f);
            p -= e->dock_shape * w * (lat + 0.5f * d);
        }
    }
    return p;
}
