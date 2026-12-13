// baselines/fleet.h: CTRL_FLEET traffic control: station slot management (queue before a busy
// dock) and resolution of head-on stand-offs between managed robots.
#pragma once

// 1 if robot i has priority over j: docking before travelling, loaded before empty, then lower index
static int fleet_prio_better(Env *e, int i, int j) {
    Agent *a = &e->ag[i], *b = &e->ag[j];
    int pa = (a->bl_state >= 1) * 2 + a->loaded, pb = (b->bl_state >= 1) * 2 + b->loaded;
    if (pa != pb) return pa > pb;
    return i < j;
}

// CTRL_FLEET traffic control for robot self; returns the allowed travel distance along the route (m,
// 99 = unlimited). Station slot management: within BP_FL_NEAR of the goal, hold BP_FL_QUEUE before it
// while another managed robot docks at / next to the same station (Agent.fl_block = that robot).
// Head-on stand-off: if the nearest managed robot is within 4 m in front, both have stood for more
// than 5 steps and it has priority, this robot re-plans around it and backs off.
static float fleet_allow(Env *e, int self) {
    Agent *a = &e->ag[self];
    float allow = 99.0f;
    int blocker = -1;
    Station *s = &e->st[a->target];
    float gx = a->type == FORK ? s->ax : s->x, gy = a->type == FORK ? s->ay : s->y;
    // station slot management: while another managed robot is docking at / next to our
    // station, hold at the queue point (4 m before it) instead of crowding the dock
    if (a->route_left < BP(a, BP_FL_NEAR)) {
        for (int j = 0; j < e->nrob; j++) {
            if (j == self) continue;
            Agent *b = &e->ag[j];
            if ((b->ctrl != CTRL_FLEET && b->ctrl != CTRL_FLEET2) || !(b->bl_state >= 1 || b->handling)) continue;
            Station *t = &e->st[b->target];
            float d = sqrtf(sqr(t->x - s->x) + sqr(t->y - s->y));
            float bd = sqrtf(sqr(b->x - gx) + sqr(b->y - gy));
            if (d < 1.5f || bd < 2.5f) {
                float al = fmaxf(0.0f, a->route_left - BP(a, BP_FL_QUEUE));
                if (al < allow) {
                    allow = al;
                    blocker = j;
                }
            }
        }
    }
    // head-on stand-off between managed robots: the manager decides who backs off at once
    int nb = -1;
    float nd = 1e9f;
    for (int j = 0; j < e->nrob; j++) {
        if (j == self || (e->ag[j].ctrl != CTRL_FLEET && e->ag[j].ctrl != CTRL_FLEET2)) continue;
        float d = sqr(e->ag[j].x - a->x) + sqr(e->ag[j].y - a->y);
        if (d < nd) {
            nd = d;
            nb = j;
        }
    }
    if (nb >= 0 && nd < 16.0f && a->stuck_t > 5 && e->ag[nb].stuck_t > 5 && a->bl_state == 0 &&
        e->ag[nb].bl_state == 0 && a->bl_rev == 0 && !fleet_prio_better(e, self, nb)) {
        Agent *b = &e->ag[nb];
        float dx = b->x - a->x, dy = b->y - a->y;
        if (dx * cosf(a->h) + dy * sinf(a->h) > 0 && a->fl_cool == 0) {  // it is in front of us
            if (replan_around(e, self, 8.0f, 1)) a->fl_cool = 60;
            a->bl_rev = 4 + rnd_i(&e->rng, 4);
        }
    }
    a->fl_block = blocker;
    return allow;
}
