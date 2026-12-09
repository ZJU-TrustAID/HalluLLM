"""Unified command-line interface for detection and mitigation."""

from __future__ import annotations

import argparse
import sys

from hallullm._version import __version__
from hallullm.detection.cli import add_commands as add_detection_commands
from hallullm.mitigation.cli import add_commands as add_mitigation_commands


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hallullm", description="Hallucination detection and mitigation toolkit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_detection_commands(subparsers)
    add_mitigation_commands(subparsers)
    return parser
