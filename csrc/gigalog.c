// GigaLogistics C core: a batched, GigaFlow / PufferDrive-style self-play simulator
// for mixed intralogistics traffic (AMRs, forklifts, pedestrians) on procedurally
// generated halls (indoor), yards (outdoor) and sites (hall + yard combined), or on custom layouts
// (YAML, parsed in Python and passed in with sim_set_layout).
//
// Two simulation modes share one engine:
//   mode 0 "2d":   footprints on a plane; fork handling at a station is a scripted, timed
//                  sequence (lift to the level, hold, lower).
//   mode 1 "2.5d": every obstacle cell carries a vertical span. Forklifts control the mast
//                  (fork height) themselves; forks/load may only enter a rack, trailer or
//                  block stack at a slot height; raised masts and loads hit overhead ducts,
//                  door lintels and mezzanines; pick/drop requires the forks at the level.
//
// Unity build: this file is the only translation unit. It includes the modules below in
// dependency order (see csrc/README.md for the module map) and defines the exported sim_*
// C API that Python binds through ctypes (gigalog/env.py). Build:
//   gcc -O3 -march=native -fopenmp -shared -fPIC -o csrc/libgigalog.so csrc/gigalog.c -lm
#include "core/types.h"
#include "core/util.h"
#include "core/collide.h"
#include "core/map.h"
#include "core/layout.h"
#include "core/nav.h"
#include "core/speed.h"
#include "core/obs.h"
#include "core/orders.h"
#include "core/dynamics.h"
#include "core/peds.h"
#include "core/handling.h"
#include "core/episode.h"
#include "baselines/params.h"
#include "baselines/motion.h"
#include "baselines/dwb.h"
#include "baselines/fleet.h"
#include "baselines/recovery.h"
#include "baselines/docking.h"
#include "baselines/fleet2.h"
#include "baselines/controller.h"
#include "baselines/safety_layer.h"
#include "core/shield.h"
#include "core/reward.h"
#include "core/step.h"

// ================================================================ exported C API
// Python binds these through ctypes (gigalog/env.py, lib()). Buffers passed in are numpy arrays
// owned by Python; they must stay alive and unmoved for the lifetime of the Sim. Setters that
// touch Env fields apply to every environment; most take effect at the next reset or step.

void sim_free(Sim *S);

// 1 if i is a valid environment index of S (the per-environment exports ignore other indices)
static int env_index_ok(const Sim *S, int i) {
    return i >= 0 && i < S->n_envs;
}

// Create a simulator with n_envs environments, each with n_amr AMRs, n_fork forklifts and n_ped
// pedestrians (at most MAX_AG in all), in mode 0 (2d) or 1 (2.5d), drawing map families from
// fam_mask (bit 0 hall, 1 yard, 2 site). obs / act / rew / term / ctrl / caution are the shared
// per-robot buffers described in Sim. Environment i seeds its RNG from seed and i. Reads the
// GIGALOG_STANDOFF environment variable (default 1). Returns NULL, having allocated nothing, if a
// count is negative or there are more than MAX_AG agents per environment (or allocation fails).
// Call sim_reset before the first sim_step.
Sim *sim_create(int n_envs, int mode, int fam_mask, int n_amr, int n_fork, int n_ped, unsigned seed, float *obs,
                int32_t *act, float *rew, uint8_t *term, int8_t *ctrl, float *caution) {
    if (n_envs < 0 || n_amr < 0 || n_fork < 0 || n_ped < 0) {
        fprintf(stderr, "gigalog: negative count (n_envs %d, n_amr %d, n_fork %d, n_ped %d)\n", n_envs, n_amr, n_fork,
                n_ped);
        return NULL;
    }
    if (n_amr + n_fork + n_ped > MAX_AG) {
        fprintf(stderr, "gigalog: %d agents > MAX_AG %d\n", n_amr + n_fork + n_ped, MAX_AG);
        return NULL;
    }
    Sim *S = (Sim *)calloc(1, sizeof(Sim));
    if (!S) return NULL;
    S->n_envs = n_envs;
    S->mode = mode;
    S->fam_mask = fam_mask;
    S->n_amr = n_amr;
    S->n_fork = n_fork;
    S->n_ped = n_ped;
    S->nrob = n_amr + n_fork;
    S->nag = S->nrob + n_ped;
    S->obs = obs;
    S->act = act;
    S->rew = rew;
    S->term = term;
    S->ctrl = ctrl;
    S->caution = caution;
    S->w_coll = 1.0f;
    S->w_ped = 0.02f;
    S->w_prog = 0.05f;
    S->w_pick = 1.0f;
    S->w_drop = 2.0f;
    S->w_time = 0.002f;
    S->w_high = 0.03f;
    blp_init();
    S->dock_disc = 1.0f;
    S->dock_disc_r = 2.5f;
    S->envs = (Env *)calloc(n_envs, sizeof(Env));
    if (!S->envs) {
        free(S);
        return NULL;
    }
    for (int i = 0; i < n_envs; i++) {
        Env *e = &S->envs[i];
        e->rng = seed * 2654435761u + i * 97u + 1u;
        for (int k = 0; k < 8; k++) rnd_u(&e->rng);
        e->family = -1;
        e->nag = S->nag;
        e->nrob = S->nrob;
        {
            const char *so = getenv("GIGALOG_STANDOFF");
            e->standoff = so ? atoi(so) : 1;
        }
        {
            const char *o2 = getenv("GIGALOG_OBS2");
            e->obs_v2 = o2 ? atoi(o2) : 0;
        }
        for (int a = 0; a < e->nag; a++) {
            e->ag[a].dist = (uint16_t *)malloc(sizeof(uint16_t) * NW * NH);
            if (!e->ag[a].dist) {
                sim_free(S);  // frees the route fields allocated so far (free(NULL) is a no-op)
                return NULL;
            }
        }
    }
    return S;
}

// set the first n (<= NBLP) tuned baseline parameters of controller ctrl (1..4; row 0 stays at the
// defaults). Process-global: affects every Sim.
void sim_set_blparams(Sim *S, int ctrl, float *v, int n) {
    (void)S;
    blp_init();
    if (ctrl <= 0 || ctrl >= NCTRL) return;
    for (int k = 0; k < n && k < NBLP; k++) g_blp[ctrl][k] = v[k];
}

// restore the default baseline parameters for all controllers
void sim_reset_blparams(void) {
    g_blp_init = 0;
    blp_init();
}

// number of baseline parameters per controller (NBLP)
int sim_n_blparams(void) {
    return NBLP;
}

// free the simulator (not the Python-owned buffers)
void sim_free(Sim *S) {
    for (int i = 0; i < S->n_envs; i++) {
        for (int a = 0; a < S->nag; a++) free(S->envs[i].ag[a].dist);
        free(S->envs[i].lay);
    }
    free(S->envs);
    free(S);
}

// safety shield under the policy on / off, and the cost w of an intervention
void sim_set_shield(Sim *S, int on, float w) {
    S->shield = on;
    S->w_shield = w;
}

// unshielded policy robots keep the static guard
void sim_set_keep_static(Sim *S, int on) {
    S->keep_static = on;
}

// robot-robot contacts: the robot that did not drive into the other pays 10% of the collision cost
void sim_set_fault_split(Sim *S, int on) {
    S->fault_split = on;
}

// people governor for unshielded policy robots (on: 1 = speed cap, 2 = also the stop zone) and the
// fraction p of robots that keep it during training
void sim_set_ped_gov(Sim *S, int on, float p) {
    S->ped_gov = on;
    S->ped_gov_p = p;
}

// people stream: speed-cost factor for moving toward a person in the stop zone (0 = off)
void sim_set_pv_stop(Sim *S, float k) {
    S->pv_stop = k;
}

// people stream: cost per m/s above the people speed cap, and the people-cap observation slot
void sim_set_people(Sim *S, float w_pv, int ped_obs) {
    S->w_pv = w_pv;
    for (int i = 0; i < S->n_envs; i++) S->envs[i].ped_obs = ped_obs;
}

// idle cost per step (training aid, 0 = off)
void sim_set_widle(Sim *S, float w) {
    S->w_idle = w;
}

// shield-cost factor w for forklifts within route distance r (m) of their slot
void sim_set_dock_disc(Sim *S, float w, float r) {
    S->dock_disc = w;
    S->dock_disc_r = r;
}

// training: probability that a policy robot is shielded in an episode (0 or 1 = all)
void sim_set_shield_p(Sim *S, float p) {
    S->shield_p = p;
}

// buffer [n_envs*nrob] for the shield's accel-head labels (distillation); NULL = off
void sim_set_fixbuf(Sim *S, int32_t *buf) {
    S->fix = buf;
}

// strict docking zone: within r (m) of the approach point and h (rad) of the face; r = 0: lenient
void sim_set_dock(Sim *S, float r, float h) {
    for (int i = 0; i < S->n_envs; i++) {
        S->envs[i].dock_r = r;
        S->envs[i].dock_h = h;
    }
}

// strict docking: weight of the docking-pose shaping terms (0 = off)
void sim_set_dock_shape(Sim *S, float w) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].dock_shape = w;
}

// strict docking target is the pre-dock pose (policy turns in, the assist inserts straight)
void sim_set_dock_pre(Sim *S, int on) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].dock_pre = on;
}

// training: probability that a forklift starts an episode close to its pick station
void sim_set_dock_spawn(Sim *S, float p) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].dock_spawn = p;
}

// order dispatcher: 0 off, 1 pool + Hungarian re-assignment, 2 pool with greedy assignment only
void sim_set_dispatch(Sim *S, int on) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].dispatch = on;
}

// make-way requests for policy robots on / off (overrides GIGALOG_STANDOFF)
void sim_set_standoff(Sim *S, int on) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].standoff = on;
}  // overrides the GIGALOG_STANDOFF default read in sim_create

// partner motion block on (default off): observations grow to sim_obs_dim() + sim_obs_motion_dim() floats, written
// to the new buffer obs from now on
void sim_set_obs_motion(Sim *S, float *obs) {
    S->obs = obs;
    S->obs_motion = 1;
    for (int i = 0; i < S->n_envs; i++) env_obs(S, &S->envs[i], i);
}

// extra floats per observation with sim_set_obs_motion
int sim_obs_motion_dim(void) {
    return NPART * OBS_MOTION;
}

// a contact that goes on costs only 1 - d of the collision weight per step after its first (training, default 0)
void sim_set_coll_disc(Sim *S, float d) {
    S->coll_disc = d;
}

// cost per step of an unshielded robot whose command the exact guard would have stopped (training, default 0)
void sim_set_w_touch(Sim *S, float w) {
    S->w_touch = w;
}

// virtual shield cost of unshielded robots without the warning field's speed cap (training, default off)
void sim_set_virt_prot(Sim *S, int on) {
    S->virt_prot = on;
}

// exact guard v2 on / off: predict the other agents' turning and handling motion too (default off)
void sim_set_guard_twist(Sim *S, int on) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].guard_twist = on;
}

// partner observation v2 on / off (overrides GIGALOG_OBS2; experimental, default off)
void sim_set_obs_v2(Sim *S, int on) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].obs_v2 = on;
}

// 2.5d: the load-handling assist also moves the forks to the slot level
void sim_set_assist_lift(Sim *S, int on) {
    for (int i = 0; i < S->n_envs; i++) S->envs[i].S_assist_lift = on;
}

// reward weights w[7]: collision, people proximity, progress, pick, drop, time, raised load
void sim_set_weights(Sim *S, float *w) {
    S->w_coll = w[0];
    S->w_ped = w[1];
    S->w_prog = w[2];
    S->w_pick = w[3];
    S->w_drop = w[4];
    S->w_time = w[5];
    S->w_high = w[6];
}

// reset every environment (new maps, agents, orders) and write the observations (OpenMP parallel)
void sim_reset(Sim *S) {
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < S->n_envs; i++) {
        env_reset(S, &S->envs[i], i);
        env_obs(S, &S->envs[i], i);
    }
}

// reset environment i with a given seed and map family (0 hall, 1 yard, 2 site), then write its
// observations. An invalid index or family does nothing.
void sim_reset_env(Sim *S, int i, unsigned seed, int family) {
    if (!env_index_ok(S, i) || family < 0 || family > 2) return;
    Env *e = &S->envs[i];
    e->rng = seed * 2654435761u + 12345u;
    for (int k = 0; k < 8; k++) rnd_u(&e->rng);
    int mask = S->fam_mask;
    S->fam_mask = 1 << family;
    e->family = family;
    env_reset(S, e, i);
    env_obs(S, e, i);
    S->fam_mask = mask;
}

// Step every environment once (OpenMP parallel, dynamic schedule): read S->act and S->ctrl,
// write S->rew, S->term and S->obs. A recording environment stops at the end of its episode: from
// then on its robots get reward 0 and term 0, and their observations stay as they were.
void sim_step(Sim *S) {
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < S->n_envs; i++) {
        Env *e = &S->envs[i];
        if (e->record && e->t >= EP_STEPS) {
            for (int k = 0; k < S->nrob; k++) {
                S->rew[i * S->nrob + k] = 0.0f;
                S->term[i * S->nrob + k] = 0;
            }
            continue;
        }
        env_step(S, e, i);
        env_obs(S, e, i);
    }
}

// re-read the ctrl / caution buffers into the agents (after Python changed them)
void sim_set_ctrl_refresh(Sim *S) {  // re-read ctrl/caution arrays into agents
    for (int ei = 0; ei < S->n_envs; ei++)
        for (int i = 0; i < S->nrob; i++) {
            S->envs[ei].ag[i].ctrl = S->ctrl[ei * S->nrob + i];
            S->envs[ei].ag[i].caution = S->caution[ei * S->nrob + i];
        }
}

#define NSTAT 19  // statistics per environment (Env.s_*; gigalog/env.py STAT_KEYS)

// sum the episode statistics of all environments into out[NSTAT]; clear them if `clear`
void sim_stats(Sim *S, double *out, int clear) {
    memset(out, 0, sizeof(double) * NSTAT);
    for (int i = 0; i < S->n_envs; i++) {
        Env *e = &S->envs[i];
        double v[NSTAT] = {e->s_orders,   e->s_picks,       e->s_coll,       e->s_coll_static, e->s_coll_agent,
                           e->s_coll_ped, e->s_coll_ovh,    e->s_coll_rack,  e->s_pedviol,     e->s_stuck,
                           e->s_robsteps, e->s_highload,    e->s_reward,     e->s_mindped_sum, e->s_mindped_n,
                           e->s_episodes, e->s_fork_orders, e->s_fork_steps, e->s_shield};
        for (int k = 0; k < NSTAT; k++) out[k] += v[k];
        if (clear) {
            e->s_orders = e->s_picks = e->s_coll = e->s_coll_static = e->s_coll_agent = e->s_coll_ped = e->s_coll_ovh =
                e->s_coll_rack = 0;
            e->s_pedviol = e->s_stuck = e->s_robsteps = e->s_highload = e->s_reward = e->s_mindped_sum =
                e->s_mindped_n = e->s_episodes = 0;
            e->s_fork_orders = e->s_fork_steps = e->s_shield = 0;
        }
    }
}

// event recording for environment i on / off (also clears its event buffer); invalid i: no-op
void sim_set_record(Sim *S, int i, int on) {
    if (!env_index_ok(S, i)) return;
    S->envs[i].record = on;
    S->envs[i].nev = 0;
}

// current step of environment i within its episode (0 for an invalid i)
int sim_env_t(Sim *S, int i) {
    if (!env_index_ok(S, i)) return 0;
    return S->envs[i].t;
}

// Number of OpenMP threads for sim_reset / sim_step (omp_set_num_threads); n <= 0 does nothing,
// so the default (OMP_NUM_THREADS, else one per CPU) stays. Process-wide, like OMP_NUM_THREADS.
void sim_set_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
}

// floats per observation (OBS_DIM)
int sim_obs_dim(void) {
    return OBS_DIM;
}

// Replay frame of environment ei: 13 floats per agent into out[nag * 13]: x, y, heading, speed,
// loaded, phase, target x, target y (pedestrian: walking goal), in collision, fork_z, handling,
// target z (pedestrian: 0), mast_top. Returns the number of agents (0 for an invalid ei).
int sim_frame(Sim *S, int ei, float *out) {
    if (!env_index_ok(S, ei)) return 0;
    Env *e = &S->envs[ei];
    for (int i = 0; i < e->nag; i++) {
        Agent *a = &e->ag[i];
        float *o = out + i * 13;
        Station *s = &e->st[a->target];
        o[0] = a->x;
        o[1] = a->y;
        o[2] = a->h;
        o[3] = a->v;
        o[4] = a->loaded;
        o[5] = a->phase;
        o[6] = a->type == PED ? a->pgx : s->x;
        o[7] = a->type == PED ? a->pgy : s->y;
        o[8] = a->coll_flag;
        o[9] = a->fork_z;
        o[10] = a->handling;
        o[11] = a->type == PED ? 0 : s->z;
        o[12] = a->mast_top;
    }
    return e->nag;
}

// Copy up to max recorded events of environment ei (6 ints: t, type, agent, with, a, b into oi;
// 3 floats: x, y, z into of) and clear the buffer. Returns the number copied (0 for an invalid ei).
int sim_events(Sim *S, int ei, int *oi, float *of, int max) {
    if (!env_index_ok(S, ei)) return 0;
    Env *e = &S->envs[ei];
    int n = e->nev < max ? e->nev : max;
    for (int k = 0; k < n; k++) {
        Event *v = &e->ev[k];
        oi[k * 6 + 0] = v->t;
        oi[k * 6 + 1] = v->type;
        oi[k * 6 + 2] = v->agent;
        oi[k * 6 + 3] = v->with;
        oi[k * 6 + 4] = v->a;
        oi[k * 6 + 5] = v->b;
        of[k * 3 + 0] = v->x;
        of[k * 3 + 1] = v->y;
        of[k * 3 + 2] = v->z;
    }
    e->nev = 0;
    return n;
}

// Map export of environment ei into out (at most cap floats; Python assembles the JSON): family, W,
// H, nzones, nrects, nracks, nst, then per zone x0 y0 x1 y1 kind, per rect x0 y0 x1 y1 kind zb zt,
// per rack x0 y0 x1 y1 kind nlev lev[6], per station x y kind z face. Returns the number of floats
// needed (may exceed cap; 0 for an invalid ei).
int sim_map(Sim *S, int ei, float *out, int cap) {
    if (!env_index_ok(S, ei)) return 0;
    Env *e = &S->envs[ei];
    int k = 0;
#define PUT(v)                                                                                                         \
    do {                                                                                                               \
        if (k < cap) out[k] = (float)(v);                                                                              \
        k++;                                                                                                           \
    } while (0)
    PUT(e->family);
    PUT(e->W);
    PUT(e->H);
    PUT(e->nzones);
    PUT(e->nrects);
    PUT(e->nracks);
    PUT(e->nst);
    for (int i = 0; i < e->nzones; i++) {
        Zone *z = &e->zones[i];
        PUT(z->x0);
        PUT(z->y0);
        PUT(z->x1);
        PUT(z->y1);
        PUT(z->kind);
    }
    for (int i = 0; i < e->nrects; i++) {
        Rect *r = &e->rects[i];
        PUT(r->x0);
        PUT(r->y0);
        PUT(r->x1);
        PUT(r->y1);
        PUT(r->kind);
        PUT(r->zb);
        PUT(r->zt);
    }
    for (int i = 0; i < e->nracks; i++) {
        Rack *r = &e->racks[i];
        PUT(r->x0);
        PUT(r->y0);
        PUT(r->x1);
        PUT(r->y1);
        PUT(r->kind);
        PUT(r->nlev);
        for (int j = 0; j < 6; j++) PUT(j < r->nlev ? r->lev[j] : 0);
    }
    for (int i = 0; i < e->nst; i++) {
        Station *s = &e->st[i];
        PUT(s->x);
        PUT(s->y);
        PUT(s->kind);
        PUT(s->z);
        PUT(s->face);
    }
    return k;
}

// Set the custom layout of environment i (i = -1: every environment) from a layout buffer of n floats
// (format in core/layout.h; gigalog/layout.py writes it). The map is built from it at the next reset of
// that environment, with no random draws for the map; spawns, orders and people still use the env's RNG.
// buf = NULL or n = 0 removes the layout (procedural maps again). Returns 0 on success, a negative code
// from lay_check for an invalid buffer, -8 for an invalid index or -9 if allocation fails; on error
// nothing changes.
int sim_set_layout(Sim *S, int i, const float *buf, int n) {
    if (i != -1 && !env_index_ok(S, i)) return -8;
    int rc = (buf && n > 0) ? lay_check(buf, n) : 0;
    if (rc) return rc;
    int lo = i < 0 ? 0 : i, hi = i < 0 ? S->n_envs : i + 1;
    for (int k = lo; k < hi; k++) {
        Env *e = &S->envs[k];
        float *copy = NULL;
        if (buf && n > 0) {
            copy = (float *)malloc(sizeof(float) * n);
            if (!copy) return -9;
            memcpy(copy, buf, sizeof(float) * n);
        }
        free(e->lay);
        e->lay = copy;
        e->lay_len = copy ? n : 0;
    }
    return 0;
}

// Current map of environment ei as a layout buffer (core/layout.h format, without spawn zones, spawn
// points or people goals) into out (at most cap floats). Returns the number of floats needed (may exceed
// cap; 0 for an invalid ei). Feeding it back with sim_set_layout rebuilds the same zones, rects, racks
// and stations, in the same order.
int sim_map_layout(Sim *S, int ei, float *out, int cap) {
    if (!env_index_ok(S, ei)) return 0;
    Env *e = &S->envs[ei];
    int k = 0;
#define PUTL(v)                                                                                                        \
    do {                                                                                                               \
        if (k < cap) out[k] = (float)(v);                                                                              \
        k++;                                                                                                           \
    } while (0)
    float hdr[LAY_HDR] = {LAY_VERSION,      (float)e->family, e->W,         e->H, (float)e->nzones,
                          (float)e->nrects, (float)e->nracks, (float)e->nst};
    for (int j = 0; j < LAY_HDR; j++) PUTL(hdr[j]);
    for (int i = 0; i < e->nzones; i++) {
        Zone *z = &e->zones[i];
        PUTL(z->x0);
        PUTL(z->y0);
        PUTL(z->x1);
        PUTL(z->y1);
        PUTL(z->kind);
    }
    for (int i = 0; i < e->nrects; i++) {
        Rect *r = &e->rects[i];
        PUTL(r->x0);
        PUTL(r->y0);
        PUTL(r->x1);
        PUTL(r->y1);
        PUTL(r->kind);
        PUTL(r->zb);
        PUTL(r->zt);
    }
    for (int i = 0; i < e->nracks; i++) {
        Rack *r = &e->racks[i];
        PUTL(r->x0);
        PUTL(r->y0);
        PUTL(r->x1);
        PUTL(r->y1);
        PUTL(r->kind);
        PUTL(r->nlev);
        for (int j = 0; j < 6; j++) PUTL(j < r->nlev ? r->lev[j] : 0);
    }
    for (int i = 0; i < e->nst; i++) {
        Station *s = &e->st[i];
        PUTL(s->x);
        PUTL(s->y);
        PUTL(s->kind);
        PUTL(s->z);
        PUTL(s->face);
        PUTL(s->rack);
    }
#undef PUTL
    return k;
}

// Stations each robot type can serve in environment ei after the reachability checks (map_finish):
// writes the station indices for AMRs into amr[MAX_ST] and for forklifts into fork[MAX_ST], the two
// counts into n[2]. Returns the total number of stations (0 for an invalid ei).
int sim_station_lists(Sim *S, int ei, int *amr, int *fork, int *n) {
    if (!env_index_ok(S, ei)) return 0;
    Env *e = &S->envs[ei];
    for (int k = 0; k < e->n_st_amr; k++) amr[k] = e->st_amr[k];
    for (int k = 0; k < e->n_st_fork; k++) fork[k] = e->st_fork[k];
    n[0] = e->n_st_amr;
    n[1] = e->n_st_fork;
    return e->nst;
}
