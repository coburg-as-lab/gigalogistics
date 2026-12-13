// core/episode.h: episode start: collision-free spawning of agents and env_reset (new map,
// fresh agents, first orders).
#pragma once

// 1 if agent a (index self) is static-collision free at its pose and its footprint, inflated by
// 0.6 m, overlaps no other placed agent
static int pose_free(Env *e, Agent *a, int self) {
    if (a->type != PED && static_collision(e, a)) return 0;
    float cx, cy, L, Wd;
    agent_box(e, a, &cx, &cy, &L, &Wd);
    for (int j = 0; j < e->nag; j++) {
        if (j == self || !e->ag[j].alive) continue;
        Agent *b = &e->ag[j];
        float bx, by, bl, bw;
        agent_box(e, b, &bx, &by, &bl, &bw);
        if (obb_overlap(cx, cy, a->h, L + 0.6f, Wd + 0.6f, bx, by, b->h, bl, bw)) return 0;
    }
    return 1;
}

// place agent i on a random free nav cell of its layer (forklifts aligned with the grid axes) with
// a free pose; after 400 failed draws it stays at the last drawn pose
static void spawn(Env *e, int i) {
    Agent *a = &e->ag[i];
    int layer = agent_layer(a);
    for (int tries = 0; tries < 400; tries++) {
        int nx = rnd_i(&e->rng, e->nw), ny = rnd_i(&e->rng, e->nh);
        if (e->nav[layer][nidx(nx, ny)]) continue;
        a->x = (nx + 0.5f) * NRES;
        a->y = (ny + 0.5f) * NRES;
        a->h = rnd_r(&e->rng, -PI_F, PI_F);
        if (a->type == FORK) {  // align with the grid so forklifts fit in aisles
            a->h = (rnd_i(&e->rng, 4)) * PI_F / 2;
        }
        if (pose_free(e, a, i)) {
            a->alive = 1;
            return;
        }
    }
    a->alive = 1;  // give up: place anyway
}

// heading of a spawn draw: forklifts aligned with the grid axes, others any direction
static float lay_heading(Env *e, Agent *a) {
    return a->type == FORK ? rnd_i(&e->rng, 4) * PI_F / 2 : rnd_r(&e->rng, -PI_F, PI_F);
}

// Custom layout spawn of agent i (core/layout.h): first the fixed spawn points of its type, tried from a
// random one on (a point taken by an earlier agent is not free); then a random free cell of the spawn
// zones of its type (people without own zones: the walkway zones). Falls back to spawn (anywhere) when
// the layout has neither for the type or 400 zone draws find no free pose.
static void lay_spawn(Env *e, int i) {
    Agent *a = &e->ag[i];
    int bit = 1 << a->type, layer = agent_layer(a);
    const float *pt = lay_sec(e, 5);
    int npt = lay_n(e, 9), nmine = 0;
    for (int k = 0; k < npt; k++) nmine += ((int)pt[k * LAY_SPP + 3] & bit) != 0;
    if (nmine > 0) {
        int start = rnd_i(&e->rng, nmine);
        for (int j = 0; j < nmine; j++) {
            int want = (start + j) % nmine, k = 0;
            for (int seen = -1; k < npt; k++)
                if (((int)pt[k * LAY_SPP + 3] & bit) && ++seen == want) break;
            const float *q = pt + k * LAY_SPP;
            a->x = q[0];
            a->y = q[1];
            a->h = q[2] > LAY_ANY_H ? lay_heading(e, a) : q[2];
            if (pose_free(e, a, i)) {
                a->alive = 1;
                return;
            }
        }
    }
    // spawn zones of this type, gathered as rectangles (x0 y0 x1 y1)
    float rz[MAX_ZONES > LAY_MAX_SP ? MAX_ZONES * 4 : LAY_MAX_SP * 4];
    int nz = 0;
    const float *sz = lay_sec(e, 4);
    for (int k = 0; k < lay_n(e, 8); k++)
        if ((int)sz[k * LAY_SPZ + 4] & bit) {
            for (int c = 0; c < 4; c++) rz[nz * 4 + c] = sz[k * LAY_SPZ + c];
            nz++;
        }
    if (nz == 0 && a->type == PED)
        for (int k = 0; k < e->nzones; k++)
            if (e->zones[k].kind == Z_WALK) {
                rz[nz * 4 + 0] = e->zones[k].x0;
                rz[nz * 4 + 1] = e->zones[k].y0;
                rz[nz * 4 + 2] = e->zones[k].x1;
                rz[nz * 4 + 3] = e->zones[k].y1;
                nz++;
            }
    if (nz > 0)
        for (int tries = 0; tries < 400; tries++) {
            float x, y;
            if (!lay_draw_cell(e, rz, nz, 4, &x, &y)) break;
            int nx = (int)(x / NRES), ny = (int)(y / NRES);
            if (e->nav[layer][nidx(nx, ny)]) continue;
            a->x = x;
            a->y = y;
            a->h = lay_heading(e, a);
            if (pose_free(e, a, i)) {
                a->alive = 1;
                return;
            }
        }
    spawn(e, i);
}

// training aid (dock_spawn): start a forklift close to its first station so episodes contain
// more docking manoeuvres
static void near_spawn(Env *e, int i) {
    Agent *a = &e->ag[i];
    Station *s = &e->st[a->target];
    float x0 = a->x, y0 = a->y, h0 = a->h;
    for (int tries = 0; tries < 200; tries++) {
        float r = rnd_r(&e->rng, 1.5f, 7.0f), ang = rnd_r(&e->rng, -PI_F, PI_F);
        float x = s->ax + r * cosf(ang), y = s->ay + r * sinf(ang);
        int nx = (int)(x / NRES), ny = (int)(y / NRES);
        if (nx < 0 || ny < 0 || nx >= e->nw || ny >= e->nh || e->nav[FORK][nidx(nx, ny)]) continue;
        a->x = x;
        a->y = y;
        a->h = rnd_f(&e->rng) < 0.5f ? rnd_i(&e->rng, 4) * PI_F / 2 : rnd_r(&e->rng, -PI_F, PI_F);
        if (pose_free(e, a, i)) {
            agent_replan(e, a);
            return;
        }
    }
    a->x = x0;
    a->y = y0;
    a->h = h0;
}

// Start a new episode in environment e (index ei): draw the map family among those enabled in
// Sim.fam_mask and generate the map (or build it from the env's layout, core/layout.h), clear all agents, then
// create them in index order (AMRs, forklifts, pedestrians) with controller and caution from Sim,
// per-episode shield / governor draws, a spawn pose and a first order (pedestrians: a goal).
static void env_reset(Sim *S, Env *e, int ei) {
    if (e->lay) {  // custom layout, or a procedural map of a fixed family (core/layout.h)
        e->family = lay_n(e, 1);
        e->mode = S->mode;
        if (lay_n(e, 0) == LAY_PROC)
            gen_map(e);
        else
            lay_map(e);
    } else {
        // pick a family from the mask
        int fams[3], nf = 0;
        for (int f = 0; f < 3; f++)
            if (S->fam_mask & (1 << f)) fams[nf++] = f;
        if (e->family < 0 || nf > 1 || !(S->fam_mask & (1 << e->family))) e->family = fams[rnd_i(&e->rng, nf)];
        e->mode = S->mode;
        gen_map(e);
    }
    e->t = 0;
    e->nev = 0;
    for (int i = 0; i < e->nag; i++) e->ag[i].alive = 0;
    e->pool_n[0] = e->pool_n[1] = 0;
    // clear every agent first, so agents spawned early in the loop do not see the previous
    // episode's agents (a reused env must behave like a fresh one with the same seed)
    for (int i = 0; i < e->nag; i++) {
        Agent *a = &e->ag[i];
        uint16_t *dist = a->dist;
        memset(a, 0, sizeof(Agent));
        a->dist = dist;
        a->x = a->y = -1e4f;
        a->st_pick = a->st_drop = a->target = -1;
        a->last_st = a->ghost_st = -1;
    }
    for (int i = 0; i < e->nag; i++) {
        Agent *a = &e->ag[i];
        uint16_t *dist = a->dist;
        memset(a, 0, sizeof(Agent));
        a->dist = dist;
        a->type = i < S->n_amr ? AMR : (i < S->n_amr + S->n_fork ? FORK : PED);
        a->ctrl = i < e->nrob ? S->ctrl[ei * S->nrob + i] : 0;
        a->caution = i < e->nrob ? S->caution[ei * S->nrob + i] : 0;
        if (S->shield_p > 0.0f && S->shield_p < 1.0f && i < e->nrob) a->unshielded = rnd_f(&e->rng) >= S->shield_p;
        a->no_gov = 0;
        if (S->ped_gov_p > 0.0f && S->ped_gov_p < 1.0f && i < e->nrob) a->no_gov = rnd_f(&e->rng) >= S->ped_gov_p;
        a->fork_z = a->type == FORK ? 0.1f : 0.0f;
        a->last_st = -1;
        a->ghost_st = -1;
        a->mast_top = a->type == FORK ? mast_top_of(a->fork_z) : 0.0f;
        if (e->lay && lay_n(e, 0) == LAY_VERSION)
            lay_spawn(e, i);
        else
            spawn(e, i);
        if (a->type == PED) {
            a->pgx = a->x;
            a->pgy = a->y;
            ped_new_goal(e, a);
            a->ped_wait = rnd_f(&e->rng) < 0.3f;
        } else {
            new_order(e, i);
            if (a->type == FORK && e->dock_spawn > 0 && rnd_f(&e->rng) < e->dock_spawn) near_spawn(e, i);
        }
    }
}
