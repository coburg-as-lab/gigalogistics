# Custom map layouts (YAML)

By default every map is **procedural**: the C core draws a hall, yard or site from the map's seed
(`gen_hall`, `gen_yard` and `gen_map` in [csrc/core/map.h](../csrc/core/map.h); the rules are in
[SIM_RULES.md](SIM_RULES.md#map-families-procedural-from-the-envs-seed)). A **layout file** replaces the
generator with a fixed map you describe in YAML, in the spirit of PufferDrive's map configs. Everything
downstream stays the same: rasterisation into the collision grid, the three routing layers, the station checks,
the pre-dock poses, orders, people, rewards and observations.

Each reset still draws spawns, orders and people from the map's own random stream. A fixed layout therefore
gives a new episode every time, which is what self-play training needs.

Examples ship in [`layouts/`](../layouts):

| File | What |
|---|---|
| `minimal.yaml` | 30 x 20 m hall: one back-to-back rack row, four dock spots, a walkway, one spawn zone |
| `demo_hall.yaml` | 46 x 38 m hall: single-deep and back-to-back racks, a cross aisle with ducts, a mezzanine with conveyor ends, a pipe bridge, a dock strip, spawn zones and points, people goals |
| `demo_yard.yaml` | 52 x 42 m yard: fence with a gate, 6 trailers under a canopy, block stacks 1-3 high, a pipe bridge, marshalling spots |
| `demo_site.yaml` | 90 x 50 m site: a hall and a yard as two `areas`, joined by two gates with lintels |

## Quick start

```bash
gigalog layout check layouts/demo_hall.yaml                  # validate, summary, usable stations in 2D/2.5D
gigalog layout render layouts/demo_hall.yaml -o hall.png     # top-down picture
gigalog eval --layout layouts/demo_hall.yaml --ctrls fleet,dwb --maps 4 --out /tmp/hall.json
gigalog replay --layout layouts/demo_hall.yaml --ctrl fleet --out /tmp/hall_replay.json
gigalog train --run runs/my_hall --layout layouts/demo_hall.yaml --layout procedural:hall --minutes 30
gigalog layout export --family hall --seed 900000 -o my_hall.yaml   # a procedural map as a starting point
```

```python
import gigalog

cfg = gigalog.SimConfig(layout="layouts/minimal.yaml", n_envs=2, threads=1, controller="fleet")
env = gigalog.make_env(cfg)  # fleet sizes come from the layout's `fleet` section
obs, info = env.reset(seed=0)
for _ in range(100):
    env.step()
print(cfg.n_amr, cfg.n_fork, cfg.n_ped, env.stats()["picks"])
env.close()
```

The easiest way to make your own layout is to start from `minimal.yaml`, or from an exported procedural map,
and edit it while you run `gigalog layout check` and `gigalog layout render`.

## Coordinates and units

- Metres, with x to the right and y **down** the map, which is how the viewer and `render` draw it. The map is
  `[0, width] x [0, height]`, at most 96 x 64 m (the C grid size).
- Heights (`height`, `bottom`, `top`, `levels`, `bed`) are metres above the floor.
- A rectangle is `rect: [x0, y0, x1, y1]`, or `at: [x0, y0]` with `size: [w, h]`. Every rectangle must lie
  inside the map.
- Sides of a box: `top` is the side with the smaller y, `bottom` the larger y, then `left` and `right`.
- Headings are named `right` (+x), `down` (+y), `left` and `up`, or given as a number in degrees (0 = right,
  90 = down).
- Every element may carry a `name:`, which is ignored. Unknown keys are errors, with a suggestion when one is
  close (`unknown key 'leves' (did you mean 'levels'?)`).

## Top level

| Key | Required | Meaning |
|---|---|---|
| `family` | yes | `hall`, `yard` or `site` (see [Family](#family)) |
| `size` | yes | `[width, height]` in m (4-96 x 4-64) |
| `name` | no | Name used in results (`<name>/<controller>`), replays and titles. Default: the file name without `.yaml`. |
| `description` | no | Free text |
| `fleet` | no | `{amr: 8, forklift: 5, person: 4}`. Keys left out take these defaults. Without `fleet`, the counts come from the config or the flags. |
| element sections | no | `zones`, `walls`, `obstacles`, `overhead`, `racks`, `trailers`, `block_stacks`, `stations`, `spawn_zones`, `spawn_points`, `person_goals` (below) |
| `areas` | no | A list of mappings with the same element sections, plus an optional `name`. Use them to split a site into its hall and yard parts, or whenever a section is needed twice. |

**Order.** The sections are built in the order they are written: first the top-level sections, then each area,
each in its own written order. The order of storage objects and stations becomes the order of the C arrays,
which the random order generator indexes. The order changes which orders are drawn, but not what the map looks
like. Zones are drawn in order too: a later zone overwrites an earlier one where they overlap.

## Element sections

### zones

Floor areas. They decide the speed limits and where people like to walk.

| Key | Meaning |
|---|---|
| `type` | `indoor` (indoor speed limits), `outdoor`, `walkway` (alias `walk`; people prefer walkways for goals and spawn on them), `apron` (alias `dock`; drawn as a dock apron, outdoor speed) |
| `rect` | Area |

Floor outside every zone counts as outdoor. AMRs drive at 1.5 m/s indoors and 2.0 m/s outdoors, forklifts at
2.8 and 4.2 m/s ([SIM_RULES.md](SIM_RULES.md#agents)).

### walls

Axis-aligned walls and fences with optional gates, as the generator's `wall_h` / `wall_v`.

| Key | Default | Meaning |
|---|---|---|
| `from`, `to` | required | One edge of the wall. The two points share either y (the wall runs along x) or x (it runs along y). The wall extends by `thickness` toward +y (or +x), so a wall on the bottom or right border starts at `size - thickness`. |
| `kind` | `wall` | `wall` or `fence` |
| `thickness` | 0.3 (fence 0.15) | m |
| `height` | 8 (fence 2) | m |
| `gates` | none | `[{at: c, width: w, lintel: z}]`: a gap centred at coordinate `c` along the wall. With `lintel`, an overhead obstacle spans the gap from height `z` up to the wall height. That is a door lintel, which a raised mast hits in 2.5D. Without `lintel` the gate is open to the sky. |

### obstacles

Solid floor boxes from the floor up to `height`.

| Key | Default | Meaning |
|---|---|---|
| `rect` | required | Box |
| `height` | required | Top in m |
| `kind` | `building` | `building`, `container`, `conveyor` (drawn as buildings), `column`, `pole`, `wall`, `fence`, and `rack`, `trailer`, `stack` (drawn as those, but without slots: use the storage sections for real storage) |

### overhead

Boxes that hang from `bottom` to `top`: ducts, pipe bridges, lintels, canopies, mezzanine decks. They only
matter in 2.5D. There they block a routing layer when they are lower than its travel height (AMR 1.6 m,
forklift 2.3 m, person 1.9 m), and the forklift mast, forks and loads hit them.

| Key | Default | Meaning |
|---|---|---|
| `rect` | required | Box |
| `bottom` | required | Lower edge in m (at least 0.1; a box starting at the floor belongs in `obstacles`) |
| `top` | `bottom + 0.4` | Upper edge |
| `kind` | `overhead` | `duct`, `pipe_bridge`, `lintel`, `canopy`, `overhead` (all the same obstacle) or `mezzanine` (drawn as a deck) |

### racks

Pallet racks. Each rack is a storage object with level heights, a solid box from the floor to the highest
level + 1.4 m, and stations (slots) on its aisle faces. In 2.5D, forks may only enter a rack at a level height.

| Key | Default | Meaning |
|---|---|---|
| `rect` | required | Footprint. A depth (across the faces) under 2 m is a single-deep rack. |
| `levels` | required | 1-6 increasing beam heights in m, e.g. `[0, 1.6, 3.2, 4.8]` |
| `faces` | `[top, bottom]` | Faces that get one slot per bay. `top` / `bottom`: the rack runs along x. `left` / `right`: it runs along y. A single-deep rack has one pallet position per bay, so list one face. |
| `bay` | 2.7 | Smallest bay width in m. The length is split into `floor(length / bay)` equal bays, as in the generator. |
| `level` | `cycle` | Level of the generated slots: `cycle` (bay k uses level k mod n), `top`, `bottom`, or an index |
| `slots` | – | Explicit slots instead of `faces` / `bay` / `level`: `[{face: top, level: 2, at: [x, y]}, ...]`. `at` is optional (default: centred on that face, 0.6 m inside the rack). `slots: []` gives a rack without slots. |
| `height` | highest level + 1.4 | Top of the rack structure |

A slot's load centre sits 0.6 m inside the face. The forklift faces into the rack, and its approach point is
1.75 m behind the load centre, so leave aisles wide enough. The generator uses 5.6-6.2 m aisles: narrower ones
made opposing docking forklifts block each other.

### trailers

Trailers at a dock. Each trailer is a storage object with one level (the bed) and a 4 m solid box, and its slot
sits at the door.

| Key | Default | Meaning |
|---|---|---|
| `door` | – | `[x, y]`: centre of the door edge. Use it with `face`, `length` (12) and `width` (2.5). |
| `rect` | – | Footprint, instead of `door` |
| `face` | `bottom` | Side with the doors, where the forklift works from |
| `bed` | 1.2 | Bed height in m (the handling level) |
| `height` | 4.0 | Top of the box |
| `slots` | one at the door | Explicit slots as for racks (0.65 m inside the door edge) |

### block_stacks

Floor block storage: pallets stacked 1-6 high, 1.25 m per layer. The slot is the top pallet, on one face.

| Key | Default | Meaning |
|---|---|---|
| `rect` | required | Footprint (the generator uses 2.6 x 2.4 m) |
| `layers` | 2 | Pallets high (the box is `layers x 1.25` m tall) |
| `face` | `bottom` | Side the forklift picks from |
| `height`, `slots` | – | As for racks; a slot's `level` defaults to the top layer |

### stations

Floor pallet spots: dock spots, conveyor ends, marshalling and buffer lanes. AMRs serve only floor stations;
forklifts serve every kind.

| Key | Default | Meaning |
|---|---|---|
| `at` | required | Load centre |
| `heading` | required | Direction the forklift drives when it engages the spot (`down` for a spot against the bottom wall) |
| `z` | 0 | Handling height (for example a raised conveyor) |

### spawn_zones, spawn_points, person_goals

See [Spawning and self-play](#spawning-and-self-play).

| Section | Keys |
|---|---|
| `spawn_zones` | `rect`, `types` (default `[amr, forklift]`; also `person`) |
| `spawn_points` | `at`, `heading` (default `any` = random; forklifts then face along an axis), `types` (default `[amr, forklift]`) |
| `person_goals` | `rect` |

## Validation and limits

`load_layout` (also `SimConfig(layout=...)`, `--layout` and `gigalog layout check`) rejects a layout with a
message that names the file, the element and the problem, for example
`layouts/x.yaml: racks[2].faces: a single-deep rack (depth 1.2 m < 2 m) has one pallet position per bay`.
It checks:

- unknown or missing keys, unknown names, numbers out of range;
- rectangles outside the map, empty rectangles, overlapping storage objects (each grid cell belongs to one), and floor stations inside a storage object;
- wall gates that do not fit on the wall or overlap, lintels above the wall, overhead boxes with `top <= bottom`;
- the fixed C limits: at most 32 zones, 160 boxes (walls, obstacles, overhead and storage boxes), 64 storage objects, 160 stations, 6 levels, 64 spawn zones, 64 spawn points, 64 goal zones, and 64 agents;
- at least 2 floor stations when there are AMRs, and a station at all.

The C core then builds the map and silently drops stations that a robot cannot serve, exactly as on
procedural maps: an unreachable approach point, no mast clearance under an overhead obstacle at the handling
height, no room for a pre-dock pose, or a floor spot in the approach lane of a rack slot or trailer
([SIM_RULES.md](SIM_RULES.md#map-families-procedural-from-the-envs-seed)). `gigalog layout check` builds the
layout in 2D and 2.5D and lists the dropped stations, so you can fix them. Every shipped example uses all of its
stations. Robots of a type with fewer than 2 usable stations get no orders.

## Spawning and self-play

**Fleet.** One batch has one fleet size per map: `fleet: {amr, forklift, person}`. `SimConfig(layout=...)` and
`gigalog train --layout` take the counts from the layout. A count you set yourself (`n_amr=`, `--n-amr`,
`--amr`) must match it, otherwise it is an error. All layouts in one list must agree on the fleet.

**Where agents start.** At every reset (the first one, `reset(seed=...)`, and the automatic reset after 1200
steps), agents are placed in index order: AMRs, then forklifts, then people. Each one goes through these steps:

1. **Spawn points** of its type, if any, are tried, starting from a randomly chosen one. A point already taken
   by an earlier agent is not free, so with as many points as agents of a type, each agent gets one point and
   the assignment varies.
2. Otherwise, a random free routing cell in the **spawn zones** of its type, weighted by area. People without
   their own spawn zones use the `walkway` zones.
3. Otherwise, or after 400 failed draws, anywhere on the map, as on procedural maps.

The pose must be free of obstacles and must not overlap an agent placed earlier (its footprint is grown by
0.6 m for this test, as on procedural maps). Forklifts face along an axis.
All draws come from the map's random stream, so the same seed gives the same episode and different seeds or
consecutive episodes give different ones.

**People** pick walking goals inside `person_goals` when the layout has any, preferring goals at least 10 m
away. Otherwise they walk anywhere and prefer walkways, as on procedural maps.

**Orders** come from the layout's stations, through the same generator as on procedural maps. AMRs move
pallets between floor stations. Forklift orders move goods between storage (rack slots, block stacks) and docks
(floor spots, trailers), relaxed after 40 tries. The central dispatcher (`--dispatch`) works the same way.

**Self-play on a layout.** Training does not change. One shared policy drives every AMR and forklift of every
map ([TRAINING.md](TRAINING.md#what-one-update-does)). A fraction `--mixed` (15 %) of the robots is driven by the
scripted safety-field or DWB baselines, as other vendors' robots, and masked out of the loss. Every robot gets a
random caution, and both are re-drawn at every episode end. With `--layout`, the maps of the batch are the
layout entries, assigned round-robin. Mixing your layout with procedural maps keeps the policy general and
stops it from memorising one floor plan:

```bash
gigalog train --run runs/my_site --mode 1 --layout layouts/demo_site.yaml --layout procedural:site \
  --init runs/v5_25d_final.pt --lr 1e-4 --shield 1 --assist_lift 1 --minutes 60
```

The released checkpoints were trained on procedural maps only. They drive on the shipped examples: in a short
check (2.5D, shield and assist on, 2 maps, 1 episode, `--seed 0`), `v5_25d_final.pt` delivered 43.5 / 56.2 /
38.7 orders/rh on `demo_hall` / `demo_yard` / `demo_site`, against 21.0 / 39.8 / 23.7 for the fleet
manager, with no collisions. A layout that looks very different (much narrower aisles, new kinds of obstacles)
may need a fine-tune like the one above.

## Layout lists and procedural entries

`SimConfig.layout` (or `--layout`, repeatable or comma-separated) takes one entry or a list. An entry is a YAML
path or `procedural:hall|yard|site`. Map `i` of the batch gets entry `i mod len(list)`, and a procedural entry
keeps generating maps of that family from its seed. `procedural:<family>` on its own is the same as
`families=(<family>,)`, and the runs are bit-identical. Relative paths that do not exist in the working folder
are looked up from the repository root.

`gigalog eval` / `gigalog.evaluate` with a layout list runs each distinct entry on its own, with all `--maps`
maps. The results are keyed `"<layout name>/<controller>"`, or `"<family>/<controller>"` for a procedural entry.
Map `i` of episode `ep` is reset with seed `seed + 1000 * ep + i`, as for procedural maps. That seed drives the
spawns and orders.

## Family

`family` labels the map in results and replays. One rule reads it: a `walkway` zone counts as indoor (indoor
speed limits) on hall and site maps when x < width / 2 (the hall half of a procedural site). On yard maps it
counts as outdoor. Everything else (speeds, routing, collisions) follows the zones and boxes you draw.

## Exporting procedural maps; how exact the round trip is

`gigalog layout export --family F --seed S -o out.yaml` (Python: `gigalog.layout.export_procedural`) writes the
procedural map that `gigalog eval` uses for map seed S as a layout. Racks, trailers and block stacks are written
with explicit `slots` at their exact positions. The other boxes are written as `obstacles` and `overhead`, and
`areas` are added where the station order needs them. The floats are written with the fewest digits that read
back to the same 32-bit values.

**The map is identical.** Loading the export back gives the same zones, storage objects and stations, in the
same order and bit for bit. The boxes are the same, though some may come in a different order. Boxes are
rasterised with max / min, so their order changes nothing. The routing grids, station lists and pre-dock poses
are therefore identical too. `tests/test_layouts.py` checks this for a hall, a yard and a site, including
`map_dict()` (with its boxes sorted).

**The episodes are not identical.** A procedural map spends random numbers on generating the map before it
spawns the agents. A layout map draws none, so with the same seed the spawns, orders and people that follow come
from a different point of the random stream. Baseline statistics on an exported map therefore match the
procedural map statistically, not bit for bit. To keep the published numbers reproducible, procedural maps
draw exactly as before. A layout cannot replay the generator's draws without becoming a copy of the generator.

## How it works

- `gigalog/layout.py` parses and validates the YAML into a flat float32 buffer. Its format is documented at the
  top of [csrc/core/layout.h](../csrc/core/layout.h).
- `GigaLogEnv.set_layout(layout, index=-1)` / `set_layouts(entries)` hand the buffer to the C core
  (`sim_set_layout`), which keeps a copy per map. `SimConfig.apply` calls them.
- At the next reset, `env_reset` builds the map with `lay_map`. It uses the generator's own helpers (`add_zone`,
  `add_rect`, `add_rack`, `add_station`) and then `map_finish`, the same rasterisation and station checks as
  `gen_map`. Then `lay_spawn` places the agents.
- `GigaLogEnv.map_layout(i)` (`sim_map_layout`) exports any current map in the same buffer format, which is how
  `export` works. `GigaLogEnv.station_lists(i)` (`sim_station_lists`) gives the stations each robot type can
  serve.
- A map without a layout takes the unchanged procedural path. The golden regression suite stays bit-identical.

## Limitations

- Boxes are axis-aligned rectangles, and racks run along x or y: no rotated or round obstacles.
- The size is at most 96 x 64 m, with the limits listed above.
- One fleet size per batch. `--layout` cannot be combined with `--fleet_mix`.
- Zones decide speed limits only through `indoor` / `walkway`. There are no custom speed limits per zone.
