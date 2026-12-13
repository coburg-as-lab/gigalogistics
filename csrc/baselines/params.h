// baselines/params.h: tunable baseline parameters (BP_*), one row per controller.
//
// Row 0 (CTRL_POLICY) holds the parameters of the policy's safety shield and always keeps the
// defaults. The defaults are the hand-set constants of v1-v3, so results are unchanged unless
// sim_set_blparams is called. The table is process-global (not per Sim).
//
// Scripted baseline controllers (baselines/*.h):
//  CTRL_SAFETY  certified AMR/AGV default: pure pursuit on the global route (keep-right lane
//               offset), protective / warning fields, slow near people, no coordination,
//               back-off + re-route recovery after a long blockage.
//  CTRL_DWB     Nav2-style: DWB velocity sampling over the global route with the costmap
//               (static map + other agents at their current pose), global re-plan around
//               stationary obstacles when blocked. Same safety layer. No coordination.
//  CTRL_FLEET   central fleet manager: station slot management, head-on stand-off resolution
//               and re-planning around blockers, on top of the DWB local planner.
//  CTRL_FLEET2  reservation-based fleet manager (prioritised space-time reservations,
//               PIBT-style evasion), see baselines/fleet2.h.
// Shared: docking state machine (bl_state 1..4, baselines/controller.h), static footprint
// filter (safe_filter) and the safety layer (safety_layer), applied in env_step.
#pragma once

// parameter indices (gigalog/blparams.py mirrors the names, defaults and order)
enum {
    BP_VSCALE,       // travel speed as a fraction of the speed limit
    BP_APPR_DEC,     // deceleration of the gentle goal approach (m/s^2)
    BP_LANE,         // keep-right lane offset scale (max offset 1.2 m AMR / 1.0 m forklift times this; < 0.2 = off)
    BP_LOOK_BASE,    // pure-pursuit lookahead: nav cells at standstill
    BP_LOOK_GAIN,    // ... plus nav cells per m/s (lookahead clamped to 2..8 cells)
    BP_WARN_PAD,     // warning field: footprint padding (m)
    BP_WARN_VCAP,    // warning field: speed cap scale (0.5 m/s AMR, 0.8 m/s forklift, times this)
    BP_PED_D1,       // people field, inner radius (m) ...
    BP_PED_V1,       // ... and speed cap inside it (m/s)
    BP_PED_D2,       // people field, outer radius (m) ...
    BP_PED_V2,       // ... and speed cap inside it (m/s)
    BP_PROT_PAD,     // protective field: footprint padding (m)
    BP_DWB_PROG,     // DWB critic weight: route progress (per m)
    BP_DWB_HEAD,     // DWB critic weight: heading error to the route (per rad)
    BP_DWB_CLR,      // DWB critic weight: clearance to other agents (weight / (clearance + 0.2 m))
    BP_DWB_PP,       // DWB bonus for the pure-pursuit sample (0.5 forklift / 0.15 AMR, times this)
    BP_DWB_STOP,     // DWB cost of a standstill sample
    BP_STUCK_LIM,    // steps standing still before back-off recovery (and re-planning) starts
    BP_REV_BASE,     // back-off duration: base steps ...
    BP_REV_RAND,     // ... plus a random number of steps up to (6 or 9) times this
    BP_FL_QUEUE,     // fleet managers: hold this far (m) before a busy station
    BP_FL_NEAR,      // fleet managers: station slot management starts this route distance (m) before the goal
    BP_DOCK_V,       // forklift docking: speed cap on the way to the pre-dock point (m/s)
    BP_DOCK_CREEP,   // forklift docking: creep-in speed cap (m/s)
    BP_DOCK_PIVOT,   // forklift docking: pivot speed (m/s)
    BP_DETOUR_MAX,   // longest accepted detour of a re-plan, beyond the normal route (m)
    BP_F2_HORIZON,   // fleet 2: reservation horizon along the route (m, plus 2 s of travel)
    BP_F2_MARGIN,    // fleet 2: time margin between two reservations of a tile (s)
    BP_F2_PAD,       // fleet 2: footprint padding of the swept reservation (m)
    BP_F2_EVADE,     // fleet 2: evasion duration (steps)
    BP_F2_DETOUR_T,  // fleet 2: re-route around a hard blocker every this many waiting steps (>= 5); after 3x, fall
                     // back to CTRL_FLEET for 40 steps
    BP_F2_VNOM,      // fleet 2: nominal speed for reservation times, fraction of the speed limit (>= 0.3 m/s)
    BP_AMR_TOL,      // AMR docking: stop within this distance of the station (m)
    BP_AMR_DOCK_V,   // AMR docking: speed cap (m/s)
    BP_AMR_ROUTE_D,  // AMR docking: follow the route field until this close (m), then drive straight (0 = always
                     // straight)
    BP_ROT_SHIM,  // rotation shim (DWB): rotate toward the route first if the heading error exceeds this (rad; 0 = off)
    NBLP          // number of parameters
};

// defaults, in enum order (CTRL_SAFETY overrides BP_STUCK_LIM = 25, see blp_init)
static const float BLP_DEF[NBLP] = {1.0f,  0.8f,  1.0f,  4.0f, 1.2f,  0.45f, 1.0f,  3.0f, 0.6f,  6.0f, 1.2f, 0.18f,
                                    1.2f,  0.4f,  0.5f,  1.0f, 0.4f,  12.0f, 3.0f,  1.0f, 4.5f,  9.0f, 1.0f, 0.4f,
                                    0.45f, 40.0f, 10.0f, 1.0f, 0.15f, 30.0f, 20.0f, 0.8f, 0.25f, 0.8f, 0.0f, 0.0f};

#define NCTRL 5                   // rows: one per CTRL_* value
static float g_blp[NCTRL][NBLP];  // current parameters (process-global)
static int g_blp_init = 0;        // 1 once g_blp has been filled

// fill g_blp with the defaults once (sim_reset_blparams forces a refill)
static void blp_init(void) {
    if (g_blp_init) return;
    for (int c = 0; c < NCTRL; c++)
        for (int k = 0; k < NBLP; k++) g_blp[c][k] = BLP_DEF[k];
    g_blp[CTRL_SAFETY][BP_STUCK_LIM] = 25.0f;
    g_blp_init = 1;
}

// parameter k of agent a's controller (an out-of-range controller code, negative included, reads row 0)
#define BP(a, k) (g_blp[(unsigned)(a)->ctrl < NCTRL ? (a)->ctrl : 0][k])
