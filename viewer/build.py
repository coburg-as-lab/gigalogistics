#!/usr/bin/env python3
"""Build a single self-contained replay viewer HTML file.

    python3 viewer/build.py replay1.json [replay2.json ...] -o out.html --title "..."

Each input file may hold one replay object or a list of replays. The JS bundle (three.js + viewer)
is built once with esbuild into viewer/dist/bundle.js and re-used while it is newer than every
file in viewer/src/ (use --rebuild to force). The output HTML inlines CSS, the bundle and
`window.REPLAYS = [...]` (compact JSON): no external requests, no CDN, no web fonts.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
DIST = os.path.join(HERE, "dist", "bundle.js")


def newest_src_mtime():
    m = 0.0
    for root, _dirs, files in os.walk(SRC):
        for f in files:
            m = max(m, os.path.getmtime(os.path.join(root, f)))
    return m


def build_bundle(force=False):
    if not force and os.path.exists(DIST) and os.path.getmtime(DIST) >= newest_src_mtime():
        return
    esbuild = os.path.join(HERE, "node_modules", ".bin", "esbuild")
    if not os.path.exists(esbuild):
        subprocess.check_call(["npm", "install", "--no-audit", "--no-fund"], cwd=HERE)
    os.makedirs(os.path.dirname(DIST), exist_ok=True)
    cmd = [
        esbuild,
        os.path.join(SRC, "main.js"),
        "--bundle",
        "--minify",
        "--format=iife",
        "--target=es2020",
        "--legal-comments=none",
        f"--outfile={DIST}",
    ]
    subprocess.check_call(cmd, cwd=HERE)


def compact(o):
    """Round floats to 3 decimals to keep big replays small."""
    if isinstance(o, float):
        r = round(o, 3)
        return int(r) if r == int(r) else r
    if isinstance(o, list):
        return [compact(v) for v in o]
    if isinstance(o, dict):
        return {k: compact(v) for k, v in o.items()}
    return o


def load_replays(paths):
    reps = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        reps.extend(d if isinstance(d, list) else [d])
    return reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replays", nargs="+", help="replay JSON file(s)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--rebuild", action="store_true", help="force esbuild rebuild")
    ap.add_argument("--no-compact", action="store_true", help="do not round floats")
    args = ap.parse_args()

    build_bundle(args.rebuild)
    reps = load_replays(args.replays)
    if not args.no_compact:
        reps = compact(reps)
    title = args.title or (reps[0].get("meta", {}).get("title") if reps else None) or "GigaLogistics replay"

    with open(DIST) as f:
        bundle = f.read()
    with open(os.path.join(SRC, "style.css")) as f:
        css = f.read()
    # "</" must not appear inside an inline <script>
    data = json.dumps(reps, separators=(",", ":")).replace("</", "<\\/")
    bundle = bundle.replace("</script", "<\\/script")
    title_js = json.dumps(title).replace("</", "<\\/")

    def esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    html = (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{esc(title)}</title><style>{css}</style></head>\n<body><div id="app"></div>\n'
        f"<script>window.VIEWER_TITLE={title_js};\n"
        f"window.REPLAYS={data};</script>\n<script>{bundle}</script>\n</body></html>\n"
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out} ({len(html) / 1e6:.2f} MB, {len(reps)} replays)", file=sys.stderr)


if __name__ == "__main__":
    main()
