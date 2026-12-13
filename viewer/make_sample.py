#!/usr/bin/env python3
"""Generate viewer/sample_replay.json: a small synthetic replay (schema v2) for testing the viewer
without the simulator.

Map: a 40 x 30 m hall (3 rack rows, levels 0/1.5/3.0, a mezzanine, columns, walkway, dock apron,
walls with a gate gap + door lintel, an overhead duct across an aisle) plus a 15 m outdoor strip
with two trailers, a pallet block stack and a fence.

Agents (scripted, kinematic): 2 forklifts, 2 AMRs, 2 pedestrians, 60 s at dt = 0.2.
Forklift 0 lifts its forks 0 -> 3.0 m at a rack slot, picks, lowers and drives to a trailer.
Two replays are written (a "ppo" and a "baseline" variant with slightly different timing) so
the replay switch and side-by-side mode can be tested.

Usage: python3 viewer/make_sample.py [-o viewer/sample_replay.json]
"""

import argparse
import contextlib
import json
import math
import os

DT = 0.2
T_END = 60.0
N = int(round(T_END / DT))
LOAD_OFF = 1.75  # forklift centre -> load centre on the forks (body half 1.1 + 0.65)
APPROACH = 0.8  # forklift stops this much short of the slot before lifting

# ----------------------------------------------------------------------------- map
W, H = 40.0, 45.0
LEVELS = [0.0, 1.5, 3.0]
zones = [
    [0, 30, 40, 45, 1],  # outdoor asphalt strip
    [0, 0, 40, 30, 0],  # hall floor
    [34, 5, 36, 29.7, 2],  # pedestrian walkway
    [12, 24, 28, 29.7, 3],  # dock apron near the gate
    [2, 30.3, 13, 33, 3],  # outdoor marked area in front of the trailers
]
rects = [
    # walls (0.3 m thick, 6 m high), gate gap x 18..22 in the south wall
    [0, 0, 40, 0.3, 1, 0, 6],
    [0, 0, 0.3, 30, 1, 0, 6],
    [39.7, 0, 40, 30, 1, 0, 6],
    [0, 29.7, 18, 30, 1, 0, 6],
    [22, 29.7, 40, 30, 1, 0, 6],
    [18, 29.7, 22, 30, 6, 4.2, 6.0],  # door lintel above the gate
    [19.6, 11.2, 20.1, 16, 6, 2.6, 3.0],  # overhead duct crossing the aisle between rows 2 and 3
    [30, 0.3, 39.7, 4.0, 7, 3.0, 3.3],  # mezzanine deck
    [32, 21, 32.4, 21.4, 8, 0, 6],
    [8, 21, 8.4, 21.4, 8, 0, 6],  # columns
    # outdoor: two trailers (bed at 1.2 m, rear end towards the hall), block stack, container, fence
    [4, 34, 6.5, 44, 2, 0, 4.0],
    [8.5, 34, 11, 44, 2, 0, 4.0],
    [28, 35, 32, 38.2, 3, 0, 2.3],
    [34, 38, 36.4, 44, 4, 0, 2.6],
    [0, 44.85, 40, 44.95, 5, 0, 2.0],
]
racks = [
    [4, 4, 30, 5.2, LEVELS],
    [4, 10, 30, 11.2, LEVELS],
    [4, 16, 30, 17.2, LEVELS],
]
BAY = 26.0 / round(26.0 / 2.7)  # bay pitch used by the viewer too (~2.6)


def slot_x(bay, k):
    """x centre of pallet k (0/1) in bay `bay` of a rack starting at x=4."""
    return 4 + bay * BAY + BAY * (0.25 + 0.5 * k)


S_RACK = [round(slot_x(3, 1), 3), 4.6, 0, 3.0, -math.pi / 2]  # forklift 0 picks here (level 3.0)
S_RACK2 = [round(slot_x(6, 0), 3), 16.6, 0, 1.5, -math.pi / 2]  # forklift 1 drops here (level 1.5)
S_TRAILER = [5.25, 35.0, 2, 1.2, math.pi / 2]
S_TRAILER2 = [9.75, 35.0, 2, 1.2, math.pi / 2]
S_BLOCK = [29.0, 38.8, 3, 0.0, -math.pi / 2]
S_FLOOR = [[14 + 3 * i, 27.5, 1, 0.0, math.pi / 2] for i in range(5)]
S_FLOOR2 = [[37.5, 8 + 4 * i, 1, 0.0, 0.0] for i in range(3)]
stations = [S_RACK, S_RACK2, S_TRAILER, S_TRAILER2, S_BLOCK] + S_FLOOR + S_FLOOR2

# ----------------------------------------------------------------------------- scripted agents


class Agent:
    def __init__(self, idx, typ, x, y, h):
        self.idx, self.type = idx, typ
        self.x, self.y, self.h = x, y, h
        self.v = 0.0
        self.loaded = 0
        self.phase = 0
        self.tx, self.ty, self.tz = x, y, 0.0
        self.fz = 0.0
        self.handling = 0
        self.coll = 0
        self.mast = 2.1 if typ == "forklift" else 0.0

    def frame(self):
        def r(v):
            return round(v, 3)

        return [
            r(self.x),
            r(self.y),
            r(self.h),
            r(self.v),
            self.loaded,
            self.phase,
            r(self.tx),
            r(self.ty),
            self.coll,
            r(self.fz),
            self.handling,
            r(self.tz),
            r(self.mast),
        ]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def script_goto(ag, pts, vmax, reverse=False, turn_rate=1.6):
    """Generator: drive through waypoints; turn on the spot when the heading error is large."""
    for px, py in pts:
        while True:
            dx, dy = px - ag.x, py - ag.y
            d = math.hypot(dx, dy)
            if d < 0.05:
                ag.x, ag.y = px, py
                break
            want = math.atan2(dy, dx) + (math.pi if reverse else 0.0)
            err = wrap(want - ag.h)
            step_h = max(-turn_rate * DT, min(turn_rate * DT, err))
            ag.h = wrap(ag.h + step_h)
            if abs(err) > 0.35:
                ag.v = 0.0
            else:
                v = min(vmax, d / DT, math.sqrt(2 * 0.8 * d) + 0.1)
                ag.v = -v if reverse else v
                ag.x += math.cos(math.atan2(dy, dx)) * v * DT
                ag.y += math.sin(math.atan2(dy, dx)) * v * DT
            yield
    ag.v = 0.0


def script_turn(ag, h, rate=2.0):
    while abs(wrap(h - ag.h)) > 0.02:
        e = wrap(h - ag.h)
        ag.h = wrap(ag.h + max(-rate * DT, min(rate * DT, e)))
        ag.v = 0.0
        yield
    ag.h = h


def script_lift(ag, z, rate=0.7):
    while abs(z - ag.fz) > 1e-3:
        ag.fz += max(-rate * DT, min(rate * DT, z - ag.fz))
        if ag.type == "forklift":
            ag.mast = max(2.1, ag.fz + 1.25)  # mast extends once the carriage passes ~0.85 m
        ag.v = 0.0
        yield


def script_wait(ag, s):
    for _ in range(int(round(s / DT))):
        ag.v = 0.0
        yield


def forklift_cycle(ag, events, step, src, dst, route_to_src, route_to_dst, order_t=None):
    """Full pick (src station) -> drop (dst station) cycle for a forklift."""
    events.append(
        {
            "t": order_t if order_t is not None else step[0],
            "type": "order",
            "agent": ag.idx,
            "pick": src[:2] + [src[3]],
            "drop": dst[:2] + [dst[3]],
        }
    )
    for station, route, is_pick in ((src, route_to_src, True), (dst, route_to_dst, False)):
        sx, sy, _k, sz, face = station
        ag.tx, ag.ty, ag.tz = sx, sy, sz
        ux, uy = math.cos(face), math.sin(face)
        stand = (sx - ux * (LOAD_OFF + APPROACH), sy - uy * (LOAD_OFF + APPROACH))
        yield from script_goto(ag, route + [stand], 3.0)
        yield from script_turn(ag, face)
        ag.handling = 1
        events.append(
            {"t": step[0], "type": "handling_start", "agent": ag.idx, "x": round(ag.x, 3), "y": round(ag.y, 3), "z": sz}
        )
        lift_z = sz + (0.05 if is_pick else 0.12)
        yield from script_lift(ag, lift_z)
        yield from script_goto(ag, [(sx - ux * LOAD_OFF, sy - uy * LOAD_OFF)], 0.4)
        yield from script_lift(ag, sz + (0.15 if is_pick else 0.0), 0.3)
        ag.loaded = 1 if is_pick else 0
        events.append({"t": step[0], "type": "pick" if is_pick else "drop", "agent": ag.idx, "x": sx, "y": sy, "z": sz})
        ag.phase = 1 if is_pick else 0
        yield from script_goto(ag, [stand], 0.5, reverse=True)
        yield from script_lift(ag, 0.15, 0.6)
        ag.handling = 0
    ag.tx, ag.ty, ag.tz = ag.x, ag.y, 0.0


def amr_cycle(ag, events, step, src, dst, route_to_src, route_to_dst):
    events.append(
        {"t": step[0], "type": "order", "agent": ag.idx, "pick": src[:2] + [src[3]], "drop": dst[:2] + [dst[3]]}
    )
    for station, route, is_pick in ((src, route_to_src, True), (dst, route_to_dst, False)):
        ag.tx, ag.ty, ag.tz = station[0], station[1], station[3]
        yield from script_goto(ag, route + [(station[0], station[1])], 1.4)
        ag.handling = 1
        yield from script_wait(ag, 1.0)
        ag.loaded = 1 if is_pick else 0
        ag.phase = 1 if is_pick else 0
        events.append(
            {
                "t": step[0],
                "type": "pick" if is_pick else "drop",
                "agent": ag.idx,
                "x": station[0],
                "y": station[1],
                "z": station[3],
            }
        )
        yield from script_wait(ag, 0.6)
        ag.handling = 0


def ped_walk(ag, pts, v=1.3, loops=10):
    for _ in range(loops):
        for p in pts:
            ag.tx, ag.ty = p
            yield from script_goto(ag, [p], v, turn_rate=4.0)
            yield from script_wait(ag, 0.4)


def chain(*gens):
    for g in gens:
        yield from g


def make_replay(policy, delay):
    agents = [
        Agent(0, "forklift", 25, 7.6, math.pi),
        Agent(1, "forklift", 26, 26.5, math.pi),
        Agent(2, "amr", 14, 22, 0.0),
        Agent(3, "amr", 37.5, 26, -math.pi / 2),
        Agent(4, "ped", 35, 26, -math.pi / 2),
        Agent(5, "ped", 20, 21, math.pi),
    ]
    events = []
    step = [0]
    gens = [
        chain(
            script_wait(agents[0], 0.6 + delay),
            forklift_cycle(
                agents[0],
                events,
                step,
                S_RACK,
                S_TRAILER,
                [(S_RACK[0], 7.6)],
                [(31.5, 7.6), (32, 22), (20, 25), (20, 31.5), (6, 31.5)],
                0,
            ),
        ),
        chain(forklift_cycle(agents[1], events, step, S_FLOOR[2], S_RACK2, [(20, 25)], [(31.5, 23), (31.5, 19.15)], 0)),
        chain(
            amr_cycle(
                agents[2], events, step, S_FLOOR[0], S_FLOOR2[2], [], [(14, 23.5), (33, 23.5), (33, 16), (37.5, 16)]
            ),
            amr_cycle(agents[2], events, step, S_FLOOR2[0], S_FLOOR[4], [(37.5, 8)], [(33, 8), (33, 23.5), (26, 23.5)]),
        ),
        chain(
            script_wait(agents[3], 2 + delay),
            amr_cycle(
                agents[3], events, step, S_FLOOR2[1], S_FLOOR[1], [(37.5, 12)], [(33, 12), (33, 22.5), (17, 22.5)]
            ),
        ),
        ped_walk(agents[4], [(35, 6), (35, 28)], 1.3),
        ped_walk(agents[5], [(20, 21), (8, 21.8), (8, 8), (20, 8.6)], 1.2),
    ]
    frames = []
    collisions = 0
    in_contact = set()
    for t in range(N):
        step[0] = t
        for a in agents:
            a.coll = 0
        for g in gens:
            with contextlib.suppress(StopIteration):
                next(g)
        # crude collision check (centre distance) so the viewer's red rings get exercised
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                ai, aj = agents[i], agents[j]
                if math.hypot(ai.x - aj.x, ai.y - aj.y) >= 1.1:
                    in_contact.discard((i, j))
                    continue
                ai.coll = aj.coll = 1
                if (i, j) not in in_contact:  # one event per contact episode
                    in_contact.add((i, j))
                    collisions += 1
                    events.append(
                        {
                            "t": t,
                            "type": "collision",
                            "agent": i,
                            "x": round(ai.x, 2),
                            "y": round(ai.y, 2),
                            "z": 0.0,
                            "with": "ped" if aj.type == "ped" else "agent",
                        }
                    )
        frames.append([a.frame() for a in agents])
    events.sort(key=lambda e: e["t"])
    drops = sum(1 for e in events if e["type"] == "drop")
    title = "PPO self-play" if policy == "ppo" else "Baseline (scripted A*)"
    return {
        "meta": {
            "title": title,
            "policy": policy,
            "seed": 0,
            "dt": DT,
            "family": "site",
            "mode": "2.5d",
            "stats": {"orders": drops, "collisions": collisions},
        },
        "map": {
            "width": W,
            "height": H,
            "zones": zones,
            "rects": rects,
            "racks": racks,
            "stations": [[round(v, 4) for v in s] for s in stations],
        },
        "agents": [{"id": a.idx, "type": a.type} for a in agents],
        "frames": frames,
        "events": events,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-o", "--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_replay.json")
    )
    args = ap.parse_args()
    reps = [make_replay("ppo", 0.0), make_replay("baseline", 3.0)]
    with open(args.out, "w") as f:
        json.dump(reps, f, separators=(",", ":"))
    print(f"wrote {args.out}: {len(reps)} replays, {N} frames, {sum(len(r['events']) for r in reps)} events")


if __name__ == "__main__":
    main()
