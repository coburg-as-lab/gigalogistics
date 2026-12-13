"""`gigalog` command line: one entry point for the package's tools.

    gigalog build [--force] [--march]  compile the C core (csrc/libgigalog.so)
    gigalog train  [train flags]       PPO self-play training      (= python -m gigalog.train)
    gigalog eval   [eval flags]        held-out evaluation         (= python -m gigalog.eval)
    gigalog replay [replay flags]      record a replay JSON        (= python -m gigalog.replay)
    gigalog page   [page flags]        build the results page      (= python -m gigalog.page)
    gigalog tune   [tune flags]        auto-tune a baseline        (= python -m gigalog.tune)
    gigalog layout export|check|render custom YAML map layouts     (= python -m gigalog.layout)

Run `gigalog <command> --help` for each command's flags. Also available as `python -m gigalog`.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

# command -> (module whose main(argv, prog) runs it, one-line help). "build" is handled here.
COMMANDS: dict[str, tuple[str | None, str]] = {
    "build": (None, "compile the C core (gcc + OpenMP) into csrc/libgigalog.so"),
    "train": ("gigalog.train", "PPO self-play training (all flags of python -m gigalog.train)"),
    "eval": ("gigalog.eval", "evaluate a checkpoint and/or the scripted baselines on held-out maps"),
    "replay": ("gigalog.replay", "record one map as a replay JSON for the three.js viewer"),
    "page": ("gigalog.page", "build the results page (index.html) from eval JSONs and media"),
    "tune": ("gigalog.tune", "auto-tune a scripted baseline's parameters (cross-entropy method)"),
    "layout": ("gigalog.layout", "custom YAML map layouts: export a procedural map, check, render"),
}


def _build(argv: Sequence[str], prog: str) -> None:
    """``gigalog build [--force] [--march CPU]``: compile the C core and print the library path."""
    p = argparse.ArgumentParser(
        prog=prog,
        description=COMMANDS["build"][1] + ". Skipped when the library is newer than the sources, unless --force.",
    )
    p.add_argument("--force", action="store_true", help="rebuild even if the library is up to date")
    p.add_argument(
        "--march",
        default=None,
        help="target CPU instead of -march=native, e.g. x86-64-v3 for a library that runs on other machines "
        "(numbers then differ in the last bits; $GIGALOG_CFLAGS replaces all optimisation flags)",
    )
    a = p.parse_args(argv)
    from .env import LIB, build

    build(force=a.force, march=a.march)
    print(LIB)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch ``gigalog <command> [args]`` to the command's own ``main(argv, prog)``.

    Args:
        argv: Arguments without the program name (default: ``sys.argv[1:]``).

    Returns:
        Exit status: 0 on success, 2 when no command was given or a layout file is invalid.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(
        prog="gigalog",
        description="GigaLogistics: multi-agent intralogistics simulator (C core) with PPO self-play.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="commands:\n"
        + "\n".join(f"  {k:8s} {v[1]}" for k, v in COMMANDS.items())
        + "\n\nRun 'gigalog <command> --help' for the flags of a command.",
    )
    p.add_argument("command", choices=list(COMMANDS), metavar="command", help="one of: " + ", ".join(COMMANDS))
    p.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed to the command")
    if not argv or argv[0] in ("-h", "--help"):
        p.print_help()
        return 0 if argv else 2
    a = p.parse_args(argv[:1])
    rest = argv[1:]
    prog = f"gigalog {a.command}"
    from .layout import LayoutError

    try:
        if a.command == "build":
            _build(rest, prog)
        else:
            module = COMMANDS[a.command][0]
            assert module is not None
            importlib.import_module(module).main(rest, prog=prog)
    except LayoutError as e:  # an invalid --layout file: the message names the file and the element
        print(f"{prog}: error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
