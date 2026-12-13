# GigaLogistics replay schema v2

Written by `gigalog.record_replay` / `gigalog replay` (`gigalog/replay.py`); played by `viewer/build.py`.
A replay file is JSON: a list of replays (usually two: PPO policy and baseline on the
same map and seed). The viewer HTML embeds them as `window.REPLAYS = [...]`.
Units: metres, radians, seconds. World frame: x right, y down the map (2D canvas
convention), z up. Heading 0 = +x, heading increases toward +y.

```
{
 "meta": {"title": str, "policy": str, "seed": int, "dt": 0.2,   // policy: the label (e.g. "ppo")
                                                                   // or the controller name
          "family": "hall"|"yard"|"site", "mode": "2d"|"2.5d",
          "layout": str,                                   // only for a custom layout (docs/LAYOUTS.md): its name
          "stats": {"orders", "picks", "coll", "coll_static", "coll_agent", "coll_ped",
                    "coll_ovh", "coll_rack", "pedviol"},   // optional summary (gigalog/replay.py writes these)
          "rect_kinds": [...], "station_kinds": [...]      // optional: names for the kind codes below
 },
 "map": {
   "width": float, "height": float,
   "zones":  [[x0,y0,x1,y1,kind], ...],   // floor areas, drawn in order
             // kind 0 indoor floor (light concrete), 1 outdoor asphalt (grey),
             //      2 pedestrian walkway (green/yellow striped lane), 3 dock apron / marked area
   "rects":  [[x0,y0,x1,y1,kind,zb,zt], ...],  // axis-aligned solid boxes from z=zb to z=zt
             // (pallet racks, kind 0, are exported under "racks", not here)
             // kind 1 wall, 2 trailer (box truck trailer, bed at 1.2 m), 3 pallet block stack,
             //      4 building / container, 5 fence (thin), 6 overhead obstacle (duct, beam,
             //      door lintel, conveyor bridge, zb > 0: draw yellow/black hazard stripes on it),
             //      7 mezzanine deck slab (zb > 0), 8 column / light pole
   "racks":  [[x0,y0,x1,y1,[l0,l1,...]], ...],  // pallet rack rows. Long side = row direction.
             // levels = heights (m) of the load beams, l0 = 0 means floor level slot.
             // Rack top = last level + 1.4. Bays every ~2.7 m along the long side.
             // Draw uprights at bay boundaries (dark grey), orange/grey beams at each level>0,
             // and decorative pallets with cardboard boxes in most slots (deterministic pseudo-random).
   "stations": [[x,y,kind,z,face], ...],   // places where loads are picked or dropped
             // kind 0 rack slot, 1 floor dock / conveyor end, 2 trailer bed, 3 block stack
             // z = level height of the load (m); face = heading (rad) a forklift has when its forks
             // point into the station.
 },
 "agents": [{"id": int, "type": "amr"|"forklift"|"ped"}, ...],
 "frames": [ frame_0, frame_1, ... ],   // one per dt
    // frame = list over agents of 13 numbers:
    // [x, y, heading, speed, loaded, phase, tx, ty, collision, fork_z, handling, tz, mast_top]
    //  loaded 0/1 (carrying a pallet), phase 0 = going to pick, 1 = going to drop,
    //  tx,ty,tz = current target station position & level, collision 1 on a step with a collision,
    //  fork_z = fork height (m), handling 1 while the robot is in a pick/drop handling sequence,
    //  mast_top = top of the mast (m) for forklifts (2.1 when forks are low), 0 for others.
    //  Older 11-number frames (no tz, mast_top) must still play: default tz=fork_z, mast_top=2.1.
 "events": [ {"t": step, "type": "pick"|"drop"|"collision"|"order"|"handling_start",
              "agent": idx, "x":..,"y":..,"z":.., "with": "static"|"agent"|"ped"|"overhead"|"rack",
              "station": idx  (pick / drop / handling_start),
              "pick_station": idx, "drop_station": idx, "pick": [x,y,z], "drop": [x,y,z]  (order events only) }, ... ]
}
```

Agent geometry (for drawing; x along heading). The simulator's own dimensions are in
[SIM_RULES.md](SIM_RULES.md#agents); the viewer rounds a few of them:
- AMR: 1.0 x 0.7 m low box (0.35 m tall), blue, with a lift top plate; when loaded a pallet + box (1.2 x 0.8 x 1.0) on top.
- Forklift: body 2.2 x 1.1 m (counterweight at rear), orange, black overhead guard to about 2.1 m (sim: 2.15 m), mast at the front
  (two dark rails, height = mast_top), forks (about 1.1 m long; sim: 1.15 m) protruding in front of the mast at height fork_z.
  When loaded, a pallet + box sits on the forks at fork_z. Forklift drives forks-first or reverses.
- Pedestrian: 0.5 m circle, 1.75 m tall person (sim: 1.8 m), dark clothes with hi-vis yellow-green vest.
