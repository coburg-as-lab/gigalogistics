// core/util.h: small inline helpers: xorshift RNG, scalar math, grid indexing and the agent
// footprint / height dimensions shared by every other module.
#pragma once

// ---------------------------------------------------------------- random numbers
// Every environment owns one xorshift32 stream (Env.rng), so results do not depend on thread
// scheduling. rnd_u: next 32-bit value (the state never becomes 0).
static inline uint32_t rnd_u(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x ? x : 0x9E3779B9u;
    return *s;
}

// uniform float in [0, 1) with 24 random bits
static inline float rnd_f(uint32_t *s) {
    return (rnd_u(s) >> 8) * (1.0f / 16777216.0f);
}

// uniform float in [a, b)
static inline float rnd_r(uint32_t *s, float a, float b) {
    return a + (b - a) * rnd_f(s);
}

// uniform int in [0, n); 0 for n <= 0
static inline int rnd_i(uint32_t *s, int n) {
    return n <= 0 ? 0 : (int)(rnd_u(s) % (uint32_t)n);
}

// ---------------------------------------------------------------- scalar math
static inline float clampf(float x, float a, float b) {
    return x < a ? a : (x > b ? b : x);
}

// angle wrapped to [-pi, pi]
static inline float wrap(float a) {
    while (a > PI_F) a -= 2 * PI_F;
    while (a < -PI_F) a += 2 * PI_F;
    return a;
}

static inline float sqr(float x) {
    return x * x;
}

// ---------------------------------------------------------------- grid indexing
// collision-grid cell of a world coordinate (x or y, m)
static inline int gx_of(float x) {
    return (int)floorf(x / RES);
}

// cell inside the used part of the collision grid
static inline int in_grid(Env *e, int gx, int gy) {
    return gx >= 0 && gy >= 0 && gx < e->gw && gy < e->gh;
}

// flat index into the collision grid arrays (Env.occ / ovh / rk / zn)
static inline int gidx(int gx, int gy) {
    return gy * GW + gx;
}

// flat index into the nav grid arrays (Env.nav, route fields)
static inline int nidx(int nx, int ny) {
    return ny * NW + nx;
}

// ---------------------------------------------------------------- agent dimensions
// body length along the heading (m), without forks or load (see agent_box for the full footprint)
static float agent_len(Agent *a) {
    return a->type == FORK ? FK_LEN : (a->type == AMR ? AMR_LEN : 2 * PED_R);
}

// body width (m)
static float agent_wid(Agent *a) {
    return a->type == FORK ? FK_WID : (a->type == AMR ? AMR_WID : 2 * PED_R);
}

// height of the agent's top (m): person 1.8 m; AMR deck 0.35 m plus the load and 0.15 m clearance;
// forklift: overhead guard or mast top, whichever is higher
static float agent_top(Env *e, Agent *a) {
    (void)e;
    if (a->type == PED) return 1.8f;
    if (a->type == AMR) return a->loaded ? 0.35f + LOAD_H + 0.15f : 0.35f;
    float t = FK_GUARD;
    if (a->mast_top > t) t = a->mast_top;
    return t;
}

// height of the mast top for a fork height (m): 2.1 m lowered, rising with the forks above 0.15 m
static float mast_top_of(float fork_z) {
    return 2.1f + fmaxf(0.0f, fork_z - 0.15f);
}
