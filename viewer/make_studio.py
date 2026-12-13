#!/usr/bin/env python3
"""Synthetic "studio" replay for looking at the agent models and animations up close.

    python3 viewer/make_studio.py -o studio.json
    python3 viewer/build.py studio.json -o studio.html

A small hall floor with one rack row (levels 0 / 1.6 / 3.2 / 4.6 m): a forklift drives up, turns in,
lifts to the top level, puts a pallet away, backs out and lowers; an AMR does a lap; people walk
(slow / normal / fast) and one stands and looks around. Schema v2 (docs/REPLAY_SCHEMA.md), dt 0.2 s.
"""

import argparse
import json
import math

DT = 0.2


def lerp(a, b, u):
    return a + (b - a) * u


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


class Track:
    """Piecewise pose track: list of per-step [x, y, h, v, loaded, phase, tx, ty, coll, fz, handling, tz, mast]."""

    def __init__(self, x, y, h):
        self.rows = []
        self.s = dict(x=x, y=y, h=h, v=0.0, loaded=0, phase=0, fz=0.0, handling=0, tx=x, ty=y, tz=0.0)

    def emit(self):
        s = self.s
        mast = max(2.1, s["fz"] + 0.6)
        self.rows.append(
            [
                round(s["x"], 3),
                round(s["y"], 3),
                round(s["h"], 4),
                round(s["v"], 3),
                s["loaded"],
                s["phase"],
                s["tx"],
                s["ty"],
                0,
                round(s["fz"], 3),
                s["handling"],
                s["tz"],
                round(mast, 3),
            ]
        )

    def wait(self, sec):
        self.s["v"] = 0.0
        for _ in range(int(round(sec / DT))):
            self.emit()

    def drive(self, pts, speed, reverse=False):
        """Drive through waypoints at `speed` (heading follows the path; reverse keeps the nose pointing back)."""
        for px, py in pts:
            x0, y0 = self.s["x"], self.s["y"]
            d = math.hypot(px - x0, py - y0)
            if d < 1e-6:
                continue
            hd = math.atan2(py - y0, px - x0)
            if reverse:
                hd += math.pi
            n = max(1, int(round(d / (speed * DT))))
            h0 = self.s["h"]
            dh = (hd - h0 + math.pi) % (2 * math.pi) - math.pi
            for k in range(1, n + 1):
                u = k / n
                self.s["x"], self.s["y"] = lerp(x0, px, u), lerp(y0, py, u)
                self.s["h"] = h0 + dh * min(1.0, u * 3)
                self.s["v"] = -speed if reverse else speed
                self.emit()
        self.s["v"] = 0.0

    def turn(self, h1, sec):
        h0 = self.s["h"]
        dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
        n = max(1, int(round(sec / DT)))
        for k in range(1, n + 1):
            self.s["h"] = h0 + dh * smooth(k / n)
            self.s["v"] = 0.0
            self.emit()

    def forks(self, z1, speed=0.35, handling=1):
        z0 = self.s["fz"]
        n = max(1, int(round(abs(z1 - z0) / (speed * DT))))
        self.s["handling"] = handling
        for k in range(1, n + 1):
            self.s["fz"] = lerp(z0, z1, k / n)
            self.emit()
        self.s["handling"] = 0


def build(n_steps=600):
    W, H = 30.0, 20.0
    rack_y0, rack_y1 = 2.0, 3.2
    levels = [0.0, 1.6, 3.2, 4.6]
    slot_x = 15.0
    face = -math.pi / 2  # forks pointing to -y (into the rack)
    stations = [[slot_x, (rack_y0 + rack_y1) / 2, 0, lv, face] for lv in levels]
    stations.append([25.0, 16.5, 1, 0.0, 0.0])
    m = {
        "width": W,
        "height": H,
        "zones": [[0, 0, W, H, 0], [0, 12.5, W, 14.0, 2], [22.5, 15.0, 28.0, 18.0, 3]],
        "rects": [
            [0, 0, W, 0.3, 1, 0, 6],
            [0, 0, 0.3, H, 1, 0, 6],
            [W - 0.3, 0, W, H, 1, 0, 6],
            [6.0, 8.0, 6.4, 8.4, 8, 0, 8.0],
            [22.0, 8.0, 22.4, 8.4, 8, 0, 8.0],
        ],
        "racks": [[3.0, rack_y0, 27.0, rack_y1, levels]],
        "stations": stations,
    }

    # forklift: drive in from the right, turn to face the rack, lift to 4.6, creep in, lower onto beam, back out
    fl = Track(26.0, 9.0, math.pi)
    fl.s.update(loaded=1, phase=1, tx=slot_x, ty=2.6, tz=4.6)
    fl.wait(1.0)
    fl.drive([(20.0, 9.0), (16.5, 8.2), (15.2, 7.4)], 2.2)
    fl.turn(face, 2.0)
    fl.drive([(slot_x, 6.6)], 0.8)
    fl.forks(4.6 + 0.2, 0.4)
    fl.drive([(slot_x, 4.45)], 0.4)
    fl.forks(4.6 - 0.02, 0.15)
    fl.s["loaded"] = 0
    t_drop = len(fl.rows)
    fl.s.update(phase=0, tz=0.0)
    fl.drive([(slot_x, 6.6)], 0.4, reverse=True)
    fl.forks(0.08, 0.45, handling=0)
    fl.drive([(slot_x, 8.5)], 1.0, reverse=True)
    fl.turn(0.0, 1.8)
    fl.drive([(21.0, 9.5), (24.0, 13.0), (25.0, 15.0)], 2.5)
    fl.wait(1.0)

    amr = Track(4.0, 10.5, 0.0)
    amr.s.update(loaded=1, phase=1)
    for _ in range(3):
        amr.drive([(12.0, 10.5)], 1.5)
        amr.turn(math.pi / 2, 1.2)
        amr.drive([(12.0, 11.5)], 1.0)
        amr.turn(math.pi, 1.2)
        amr.drive([(4.0, 11.5)], 1.5)
        amr.turn(-math.pi / 2, 1.2)
        amr.drive([(4.0, 10.5)], 1.0)
        amr.turn(0.0, 1.2)

    peds = []
    for k, (spd, y) in enumerate([(0.8, 13.0), (1.35, 13.4), (1.9, 12.8)]):
        p = Track(1.0 + k * 3, y, 0.0)
        while len(p.rows) < n_steps:
            p.drive([(29.0, y)], spd)
            p.turn(math.pi, 1.0)
            p.drive([(1.0, y)], spd)
            p.turn(0.0, 1.0)
        peds.append(p)
    idle = Track(18.0, 11.2, 2.4)
    idle.wait(n_steps * DT)
    peds.append(idle)

    tracks = [fl, amr] + peds
    types = ["forklift", "amr"] + ["ped"] * len(peds)
    n = min(n_steps, max(len(t.rows) for t in tracks))
    frames = []
    for t in range(n):
        frames.append([tr.rows[min(t, len(tr.rows) - 1)] for tr in tracks])
    events = [{"t": t_drop, "type": "drop", "agent": 0, "x": slot_x, "y": 2.6, "z": 4.6}]
    return {
        "meta": {
            "title": "Studio · model check",
            "policy": "baseline",
            "seed": 0,
            "dt": DT,
            "family": "hall",
            "mode": "2.5d",
        },
        "map": m,
        "agents": [{"id": i, "type": ty} for i, ty in enumerate(types)],
        "frames": frames,
        "events": events,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default="studio.json")
    a = ap.parse_args()
    with open(a.out, "w") as f:
        json.dump([build()], f)
    print("wrote", a.out)
