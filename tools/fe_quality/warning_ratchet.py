#!/usr/bin/env python3
"""Compiler-warning ratchet for the FE, Physics and Application sources.

These targets build without the global -w (it once hid an ill-formed narrowing
that disabled an error check). The warnings that -w used to hide are counted,
not treated as errors: the count may only fall.

Usage (BUILD_LOG is the output of a full, clean build; an incremental build
shows only the warnings of the sources it recompiles):
  warning_ratchet.py BUILD_LOG            compare with the recorded count
  warning_ratchet.py BUILD_LOG --record   record the current count

A warning is counted once per (file, line, column, option), however many
translation units include its header.
"""
import argparse
import json
import re
import sys
from pathlib import Path

BASELINE = Path(__file__).with_name("warning_baseline.json")
SCOPES = ("/solver/FE/", "/solver/Physics/", "/solver/Application/")
WARNING = re.compile(r"^(?P<file>[^:\s]+):(?P<line>\d+):(?P<col>\d+): warning: .*?(?:\[(?P<option>-W[^\]]+)\])?$")


def count(log: Path) -> dict:
    seen = set()
    for line in log.read_text(errors="replace").splitlines():
        m = WARNING.match(line)
        if not m or not any(scope in m.group("file") for scope in SCOPES):
            continue
        seen.add((m.group("file").split("/solver/", 1)[1], m.group("line"), m.group("col"), m.group("option") or ""))
    by_scope = {scope.strip("/").split("/")[-1]: 0 for scope in SCOPES}
    for file, *_ in seen:
        by_scope[file.split("/", 1)[0]] += 1
    return {"total": len(seen), "by_scope": by_scope}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    current = count(args.log)
    if args.record:
        BASELINE.write_text(json.dumps(current, indent=2) + "\n")
        print(f"recorded {current['total']} warnings: {current['by_scope']}")
        return 0
    recorded = json.loads(BASELINE.read_text())
    print(f"warnings: {current['total']} (recorded {recorded['total']}): {current['by_scope']}")
    if current["total"] > recorded["total"]:
        print("the warning count rose; fix the new warnings", file=sys.stderr)
        return 1
    if current["total"] < recorded["total"]:
        print("the warning count fell; record the new count with --record")
    return 0


if __name__ == "__main__":
    sys.exit(main())
