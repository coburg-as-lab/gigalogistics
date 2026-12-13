# Replay viewer

Self-contained three.js / 2D player for GigaLogistics replays (schema: [docs/REPLAY_SCHEMA.md](../docs/REPLAY_SCHEMA.md)).
Sources are in `src/`; `build.py` bundles them with esbuild and inlines the bundle, CSS and replay JSON
into one HTML file that works offline.

## Build a player

Needs Node.js (npm). `node_modules/`, `dist/` and `out/` are not in git: the first build runs
`npm install` and writes `dist/bundle.js` (rebuilt when any file in `src/` is newer, or with `--rebuild`).

```bash
python3 viewer/build.py hall.json [more.json ...] -o hall.html --title "Hall"
cd viewer && npm run sample          # synthetic replay (make_sample.py) -> out/sample.html
python3 viewer/make_studio.py -o studio.json && python3 viewer/build.py studio.json -o studio.html
```

Replays from the simulator:

- one map: `gigalog replay --mode 2.5d --ckpt runs/v5_25d_final.pt --shield --assist --out media/hall.json`, or `gigalog.record_replay(...)` from Python ([docs/API.md](../docs/API.md#record_replay));
- PPO vs a baseline on every family, with players: `python -m gigalog.media --ckpt runs/v5_25d_final.pt --mode 1 --out media/p3` (`--baseline fleet`, `--families`, `--steps 900`; `--videos` also renders clips).

## Render stills and videos

Needs Playwright (`npm i playwright` or a global install), a Chrome/Chromium (`--chrome PATH`, default
`/usr/bin/google-chrome` if present) and `ffmpeg`.

```bash
node viewer/render_video.mjs --html hall.html --out hall.mp4 --t0 0 --t1 60 --fps 30 --speed 4 --cam follow --agent 0
node viewer/render_video.mjs --html hall.html --still hall.jpg --t0 12 --cam overview
node viewer/showreel.mjs --auto --html hall.html,yard.html,site.html --out reel.mp4   # multi-shot reel
node viewer/audit_forks.mjs hall.html --bodies 1        # tines/loads/bodies inside solid geometry; exit 1 on "through"
python3 scripts/lift_shots.py hall 0 20 6 lift.jpg      # follow-cam still of the highest forklift lift
```

`explainer/make_explainer.py` fills `explainer/slides.html` with numbers from a results directory and
writes the shot list for the explainer video. Option details are in the header comment of each script.
