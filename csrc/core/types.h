// core/types.h: constants, enums and the simulation state (Agent, Env, Sim, Ctrl).
//
// Part of the GigaLogistics C core unity build: gigalog.c includes every module once, in
// dependency order, so all functions stay `static` inside one translation unit. Modules are
// not standalone headers; each relies on the ones included before it.
//
// Units, unless a comment says otherwise: metres, radians, seconds, m/s, m/s^2. Time advances
// in steps of DT = 0.2 s; counters named *_t count steps. Headings are measured from +x toward
// +y (the viewer draws +y downward). Heights (z) are metres above the floor.
// Grids: collision grid with RES = 0.25 m cells (GW x GH), navigation grid with NRES = 0.5 m
// cells (NW x NH). Grid heights are stored in decimetres (uint8).
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------- simulation constants
#define DT       0.2f   // step length (s)
#define EP_STEPS 1200   // steps per episode (240 s)
#define RES      0.25f  // collision grid resolution (m)
#define NRES     0.5f   // navigation grid resolution (m)
#define MAXW     96.0f  // largest map width (m)
#define MAXH     64.0f  // largest map height (m)
#define GW       384    // collision grid columns (MAXW / RES)
#define GH       256    // collision grid rows (MAXH / RES)
#define NW       192    // nav grid columns (MAXW / NRES)
#define NH       128    // nav grid rows (MAXH / NRES)

// capacities
#define MAX_RECTS 160   // map rectangles per environment
#define MAX_RACKS 64    // rack-like storage objects (racks, trailers, block stacks)
#define MAX_ST    160   // stations (pallet locations)
#define MAX_ZONES 32    // zones (indoor, outdoor, walkway, apron)
#define MAX_AG    64    // agents (robots + pedestrians) per environment
#define MAX_EV    4096  // recorded events per environment between two sim_events calls

// observation layout (see core/obs.h)
#define NRAY       24  // rays around the robot
#define NSLICE     3   // height slices per ray
#define NPART      8   // nearest visible agents in the observation
#define NCLR       8   // overhead-clearance samples along the route ahead
#define OBS_EGO    16  // ego-state block
#define OBS_TASK   12  // task block
#define OBS_PART   14  // floats per partner agent
#define OBS_MOTION 8   // extra floats per partner agent with Sim.obs_motion (written after OBS_DIM)
#define OBS_DIM    (OBS_EGO + OBS_TASK + NRAY * NSLICE + NCLR + NPART * OBS_PART)
#define RAY_RANGE  12.0f  // ray length (m)
#define PART_RANGE 15.0f  // partner search radius (m)

#define NO_OVH 255  // Env.ovh value of a cell without overhead obstacle (dm)
#define PI_F   3.14159265f

// agent types; also the index of the agent's nav layer (Env.nav)
enum { AMR = 0, FORK = 1, PED = 2 };
// map families
enum { FAM_HALL = 0, FAM_YARD = 1, FAM_SITE = 2 };

// rect kinds (match docs/REPLAY_SCHEMA.md)
enum {
    R_RACK = 0,
    R_WALL = 1,
    R_TRAILER = 2,
    R_STACK = 3,
    R_BUILDING = 4,
    R_FENCE = 5,
    R_OVERHEAD = 6,
    R_MEZZ = 7,
    R_COLUMN = 8
};

// zone kinds (Env.zn); Z_INDOOR selects the indoor speed limits
enum { Z_INDOOR = 0, Z_OUTDOOR = 1, Z_WALK = 2, Z_APRON = 3 };
// station / rack kinds: rack slot, floor spot, trailer bed, block-stack position
enum { ST_RACK = 0, ST_FLOOR = 1, ST_TRAILER = 2, ST_BLOCK = 3 };

// controllers (Agent.ctrl): the learned policy and the scripted baselines (baselines/*.h)
enum { CTRL_POLICY = 0, CTRL_SAFETY = 1, CTRL_DWB = 2, CTRL_FLEET = 3, CTRL_FLEET2 = 4 };

// event types (Event.type)
enum { EV_PICK = 0, EV_DROP = 1, EV_COLL = 2, EV_ORDER = 3, EV_HSTART = 4 };

// collision kinds; collision tests return 1 + kind (0 = no collision)
enum { CW_STATIC = 0, CW_AGENT = 1, CW_PED = 2, CW_OVERHEAD = 3, CW_RACK = 4 };

// ---------------------------------------------------------------- geometry of agents (m)
#define FK_LEN      2.2f   // forklift body length (without forks)
#define FK_WID      1.1f   // forklift body width
#define FK_GUARD    2.15f  // forklift overhead-guard height
#define FK_LOAD_OFF 1.75f  // body centre -> load centre (forks in front)
#define FK_FORK_LEN 1.15f  // fork length in front of the body

// pre-dock pose: this far behind the handling pose A, forks and load well clear of the rack face
#define PREDOCK_D 2.0f

#define FK_AXLE_OFF      0.5f   // body centre -> drive axle (the forklift's steering reference point)
#define MAST_RATE        0.4f   // forklift mast speed, empty (m/s)
#define MAST_RATE_LOADED 0.3f   // forklift mast speed, loaded (m/s)
#define BLOCK_LEV_H      1.25f  // height of one pallet layer in a block stack (m)
#define FK_WB            1.4f   // forklift wheelbase: drive axle (0.5 m ahead of the body centre) to steered rear wheel
#define AMR_LEN          1.0f   // AMR length
#define AMR_WID          0.7f   // AMR width
#define LOAD_LEN         1.2f   // pallet + load length
#define LOAD_WID         0.9f   // pallet + load width
#define LOAD_H           1.0f   // load height above the forks / AMR deck
#define PED_R            0.25f  // pedestrian radius

// ---------------------------------------------------------------- map objects
// axis-aligned obstacle box. Floor obstacles have zb = 0 and top zt; boxes with zb > 0.05 m are
// overhead obstacles (ducts, lintels, mezzanines, canopies) spanning zb..zt.
typedef struct {
    float x0, y0, x1, y1;  // bounds (m), x0 <= x1, y0 <= y1
    int kind;              // R_*
    float zb, zt;          // bottom and top height (m)
} Rect;

// rack-like storage object: in 2.5d, forks may enter it only at a level height
typedef struct {
    float x0, y0, x1, y1;  // bounds (m)
    int nlev;              // number of levels in lev
    float lev[6];          // level (beam / stack) heights (m)
    int kind;              // ST_RACK, ST_TRAILER or ST_BLOCK
} Rack;

// station: a pallet location (rack slot, floor spot, trailer bed, block-stack position)
typedef struct {
    float x, y;    // load centre (m)
    int kind;      // ST_*
    float z;       // handling height: the level the forks must be at (m)
    float face;    // heading of a forklift engaging the station (rad)
    int rack;      // index into Env.racks, or -1 for a floor spot
    float ax, ay;  // approach point: forklift body centre with the load at (x, y)
    int pal;       // 1 = a pallet stands here
} Station;

typedef struct {
    float x0, y0, x1, y1;  // bounds (m)
    int kind;              // Z_*
} Zone;

// recorded event (replay export, sim_events)
typedef struct {
    int t;          // step within the episode
    int type;       // EV_*
    int agent;      // agent index
    int with;       // EV_COLL: collision kind (CW_*), else 0
    int a, b;       // EV_ORDER: pick and drop station; EV_PICK / EV_DROP / EV_HSTART: station
    float x, y, z;  // position (m)
} Event;

// ---------------------------------------------------------------- agents
// One robot (AMR or forklift) or pedestrian. Robots occupy indices 0..nrob-1 (AMRs first,
// then forklifts), pedestrians follow.
typedef struct {
    int type;                      // AMR, FORK or PED
    int ctrl;                      // CTRL_*
    int alive;                     // placed on the map
    float x, y, h;                 // pose: body centre (m), heading (rad)
    float v;                       // speed (m/s); forklift: speed of the steered rear wheel; pedestrian: walking speed
    float w;                       // yaw rate (rad/s)
    float steer;                   // forklift rear-wheel angle (rad, |steer| <= 1.4)
    float fork_z;                  // fork height (m); AMR: deck height of the load (0 / 0.35)
    float mast_top;                // top of the forklift mast (m), mast_top_of(fork_z)
    int loaded;                    // carries a pallet
    int phase;                     // 0 = driving to the pick, 1 = driving loaded to the drop
    int st_pick, st_drop, target;  // order stations; target = the one currently driven to
    // load-handling assist (core/handling.h): a staged motion, stage ends in steps since its start
    int handling;          // 1 while the assist runs
    int h_t;               // step counter of the running handling
    int h_len;             // total length (steps)
    int h_kind;            // 1 pick, 2 drop
    float h_z0;            // fork height at the start
    float h_z1;            // fork height after lift-off / set-down
    float h_zl;            // handling level
    float hx0, hy0, hh0;   // start pose (pedestrians reuse hx0/hy0 as their last progress-check point)
    int h_in;              // end of the insert stage (h_turn + h_ins)
    int h_lift;            // length of the lift-off / set-down stage
    int h_pre;             // dock_pre: steps of mast motion in place before the turn-in (else 0)
    int h_turn;            // end of the turn-in stage (mast to the handling level, turn onto the station axis)
    int h_ins;             // length of the straight insert stage (and of the back-out stage)
    int h_ret;             // length of the return-to-start stage (0: the truck backs away under its own control)
    int h_mv;              // steps of the turn-in motion itself
    int last_st;           // station where this robot just set a pallet down (not solid for it until it leaves)
    int ghost_st;          // standing pallet this robot already overlapped at the start of the step (not solid for it)
    int h_wait;            // steps the assist has been blocked (pedestrians: steps since the progress check)
    int h_rev;             // 1 = yielding: the turn-in runs backwards and the handling is given up
    int h_cool;            // no new handling before this step (after yielding / being asked to make way)
    int mk_t;              // make-way manoeuvre: steps left
    int st_t;              // standoff breaker: steps standing still outside handling
    float mk_x, mk_y;      // make-way: the point to move away from
    int np_t;              // no-progress watchdog (policy robots): steps without 0.5 m of route progress
    int np_tgt;            // no-progress watchdog: the target the progress is measured toward
    int rc_t;              // no-progress recovery: steps left of driving on the local planner (dwb_travel)
    float np_best;         // no-progress watchdog: best route distance to np_tgt so far (m)
    int ped_dt;            // pedestrian: steps left to keep the detour direction (ped_dx, ped_dy)
    float ped_dx, ped_dy;  // pedestrian: committed detour direction (unit vector)
    float hpx, hpy;        // load-handling assist: pre-dock pose P on the station axis
    float caution;         // per-robot caution, scales collision and people costs by (0.5 + caution)
    int no_warn;           // safety layer without the warning field's speed cap (set only while Sim.virt_prot charges)
    int no_gov;            // people stream training: this robot drives without the people governor this episode
    int unshielded;        // training: this robot drives without the safety shield this episode
    float prev_dist;       // route distance to target last step (m)
    int stuck_t;           // steps standing still (|v| < 0.05 m/s) outside handling
    int coll_flag;         // in contact this step (a contact is counted once, when it starts)
    // pedestrian
    int ped_goal;    // count of steps walking backward / not moving; past a limit a new goal is chosen
    float pgx, pgy;  // walking goal (m)
    int ped_wait;    // 1 = stops 0.8 m in front of a moving vehicle instead of 1.6 m
    // baseline controller state (baselines/*.h)
    int bl_state;      // 0 travel, 1 go to pre-dock point B, 2 pivot onto the axis, 3 creep in, 4 back out
    int bl_t;          // steps in the current bl_state
    int bl_rev;        // back-off recovery: steps left
    int fl_block;      // fleet manager: index of the blocking robot (-1 none, 99 unknown)
    int fl_cool;       // detour: steps until the detour route is replaced by the normal route
    float f2_allow;    // fleet manager 2: allowed travel distance along the route (m)
    int f2_blk;        // fleet manager 2: robot whose reservation limits f2_allow (-1 none)
    int f2_inf;        // the limiting reservation is a hard one (standing robot / dock area)
    int f2_evade_t;    // evasion: steps left
    int f2_wait;       // steps waited in front of a reservation
    int f2_evade_req;  // robot that asked this one to evade (-1 none)
    int f2_pocket;     // evading to a side pocket (else a detour to the own goal)
    int f2_free;       // steps left of the CTRL_FLEET fallback after a long reservation wait
    int order_t;       // step at which the current order was created (dispatcher, fleet-2 priority)
    uint16_t *dist;    // route field to the current goal, NW * NH cells (decimetres, see core/nav.h)
    float wpx, wpy;    // current waypoint (world, m)
    float route_left;  // route distance to the goal (m)
} Agent;

// ---------------------------------------------------------------- environment
// One map with its agents. Sim holds n_envs of them and steps them in parallel (OpenMP).
typedef struct {
    int family;               // FAM_*
    int mode;                 // 0 = 2d, 1 = 2.5d
    float W, H;               // map size (m)
    int gw, gh, nw, nh;       // used part of the collision / nav grids (cells)
    uint8_t occ[GH * GW];     // floor obstacle top (dm), 0 free
    uint8_t ovh[GH * GW];     // overhead obstacle bottom (dm), NO_OVH none
    int8_t rk[GH * GW];       // rack-like index or -1
    uint8_t zn[GH * GW];      // zone kind
    uint8_t nav[3][NH * NW];  // 1 = blocked, per layer (AMR, FORK, PED)
    Rect rects[MAX_RECTS];
    int nrects;
    Rack racks[MAX_RACKS];
    int nracks;
    Station st[MAX_ST];
    int nst;
    Zone zones[MAX_ZONES];
    int nzones;
    int st_amr[MAX_ST], n_st_amr, st_fork[MAX_ST], n_st_fork;  // stations each robot type can serve
    Agent ag[MAX_AG];
    int nag, nrob;         // agents in total, robots (the first nrob agents)
    int S_assist_lift;     // 2.5d: the load-handling assist also moves the forks to the slot level
    float dock_shape;      // strict docking: extra lateral-alignment shaping weight (0 = off)
    float dock_spawn;      // training: probability that a forklift starts 1.5-7 m from its pick station (0 = off)
    int dock_pre;          // strict docking target is the pre-dock pose on the station axis (policy turns in,
                           // assist inserts straight)
    int ped_obs;           // people stream: ego obs slot 15 = predicted people speed cap / 4 (1.0 = no person
                           // near; 0 = off, slot stays 1.0)
    float dock_r, dock_h;  // strict docking: forklift must be within dock_r (m) of the approach point and dock_h
                           // (rad) of the face (0 = lenient zone)
    int t;                 // step within the episode
    uint32_t rng;          // xorshift32 state (core/util.h)
    int guard_twist;       // exact guard v2: other agents are extrapolated with their full last motion (turning and
                           // load handling included) and a wider margin (0 = straight at constant speed)
    float lx[MAX_AG], ly[MAX_AG], lh[MAX_AG];  // guard_twist: pose of every agent one step ago
    float mx[MAX_AG], my[MAX_AG], mh[MAX_AG];  // guard_twist: last motion of every agent (m, m, rad per step)
    int obs_v2;    // partner observation v2: neighbours at their footprint centre, slot 13 = edge gap
                   // (default from env GIGALOG_OBS2, 0 if unset; sim_set_obs_v2 overrides)
    int standoff;  // policy robots: make-way requests (standoff breaker, blocked handling) and the
                   // no-progress watchdog; default from env GIGALOG_STANDOFF (1 if unset),
                   // sim_set_standoff overrides
    int dispatch;  // central order pool: 1 = with periodic optimal (Hungarian) re-assignment, 2 = greedy
                   // assignment only, 0 = off (each robot draws its own random orders; default)
    // dispatcher order pool per robot type (AMR, FORK): count, pick / drop station, creation step
    int pool_n[2], pool_p[2][16], pool_d[2][16], pool_t[2][16];
    Event ev[MAX_EV];
    int nev;
    int record;  // 1 = record events; a recording env is not reset at the end of the episode
    // episode stats (cumulative, read and optionally cleared by sim_stats; same order as its output)
    double s_orders, s_picks, s_coll, s_coll_static, s_coll_agent, s_coll_ped, s_coll_ovh, s_coll_rack, s_pedviol,
        s_stuck, s_robsteps, s_highload, s_reward, s_mindped_sum, s_mindped_n, s_episodes, s_fork_orders, s_fork_steps,
        s_shield;
    float *lay;   // custom layout buffer (core/layout.h, sim_set_layout; owned by the Env), NULL = procedural map
    int lay_len;  // floats in lay
} Env;

// ---------------------------------------------------------------- simulator
// The batch of environments plus the buffers shared with Python (numpy arrays owned by Python).
typedef struct {
    int n_envs, nrob, nag, mode, fam_mask;  // fam_mask: bit f enables map family f
    int n_amr, n_fork, n_ped;               // agents per environment
    Env *envs;
    float *obs;      // [n_envs*nrob, OBS_DIM], with obs_motion [.., OBS_DIM + NPART * OBS_MOTION]
    int obs_motion;  // partner motion block after the base observation
    int32_t *act;    // [n_envs*nrob, 4]  accel(5) steer(7) mast(3) interact(2)
    float *rew;      // [n_envs*nrob]
    uint8_t *term;   // [n_envs*nrob]
    int8_t *ctrl;    // [n_envs*nrob]   controller per robot slot
    float *caution;  // [n_envs*nrob]
    // reward weights (curriculum, set from Python): collision, people proximity, route progress, pick, drop,
    // time, raised load while driving (2.5d), idle
    float w_coll, w_ped, w_prog, w_pick, w_drop, w_time, w_high, w_idle;
    int shield;         // safety shield under the policy (same protective/warning fields as the baselines)
    float coll_disc;    // steps of a contact after the first cost (1 - coll_disc) of the collision weight (training)
    float w_touch;      // unshielded robots: cost of a command the exact guard would have stopped (training)
    int virt_prot;      // virtual shield cost of unshielded robots ignores the warning field (training)
    int keep_static;    // unshielded robots keep the static guard (static_guard + static_exact_guard)
    int fault_split;    // robot-robot contact: the robot that did not drive into the other pays 10% of the cost
    float w_shield;     // cost of a shield intervention
    float shield_p;     // training: probability that a robot is shielded this episode (0 or 1 = all)
    float dock_disc;    // shield-cost factor for forklifts close to their slot (1 = no discount)
    float dock_disc_r;  // route distance to the slot below which dock_disc applies (m)
    int ped_gov;        // people stream: unshielded policy robots keep a people speed governor (0 = off)
    float ped_gov_p;    // people stream training: fraction of robots that keep the governor (0 or 1 = all)
    float pv_stop;      // people stream: speed-cost factor for moving toward a person inside the governor's stop
                        // zone (0 = off)
    float w_pv;         // people stream: cost per m/s above the predicted people speed cap (0 = off)
    int32_t *fix;       // [n_envs*nrob] accel-head label from the shield (-1 = none), for distillation
} Sim;

// one control command (applied by integrate in core/dynamics.h)
typedef struct {
    float acc;     // longitudinal acceleration (m/s^2)
    float steer;   // AMR: yaw-rate target (rad/s); forklift: rear-wheel angle target (rad)
    float mast;    // 2.5d mast command in [-1, 1] (fraction of the mast speed), + = up
    int interact;  // 1 = request pick / drop at the target station
} Ctrl;
