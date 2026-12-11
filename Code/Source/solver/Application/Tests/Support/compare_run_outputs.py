#!/usr/bin/env python3
"""Byte comparison of two runs of the same decks at the same rank counts (a base and a new solver).

usage: compare_run_outputs.py <base runs> <new runs> [--cases NAME ...] [--map MAP] [--ignore GLOB ...]
                              [--mask REGEX ...]

A case is a directory that holds one run: rank_output/ (each rank's stdout and stderr in its own file, as
``mpiexec --output-filename`` writes them), or a merged stdout.log or solver_run.log.  Cases are found
recursively under both roots and paired by their relative path; --cases keeps the cases whose path is one of
the names or lies below one.  Within a case every file is compared byte for byte:

* logs, stream by stream (each rank's stdout and stderr; a merged log is split by its ``[R<n>]`` prefixes),
  line by line in order, after removing the logger's time stamp and masking what differs between two runs
  of the same binary:
  - host measurements: the values of ``*seconds*``, ``*_ms``, ``*_us`` and ``*_kb`` keys, a test's
    ``(N ms)``, a decimal number of seconds or a list of them (``<d> s``, ``<d> / <d> / <d> s``), and inside
    a TIMING or METRICS block the shares of those durations (``<d>%``), with the padding of such lines.
    Every other number stays compared, inside a block too (its counts, any other decimal);
  - the location of the runs: the two roots, and the run directory in ``XML path:``;
  - the run-specific names that --mask matches (a test fixture's clock-based directory name, for example);
  - the kernel compiler's remarks (``warning: <unknown>:0:0: ...``), printed when a kernel compiles and not
    when it loads from the JIT object cache;
  - the line number of a source coordinate in a failure text (``Location: <path>/<file>.cpp:<n> in <f>()``
    of an exception, ``<path>/<file>.cpp:<n>: Failure`` of a test): it moves when code moves, so only the
    path, the file, the function and the message stay compared.
  A difference is reported for the record families of the log-record map (each entry of
  tests/cases/fluid/free_surface_log_record_map.json with its child lines, read by
  free_surface_log_records.py next to it), the ``Transient solve:`` lines, the setup manifests
  (``manifest`` lines, FE_LOG_LEVEL=DEBUG) and the other lines;
* VTK files (*.vtu, *.vtp, *.pvtu): on a difference every data array is compared bitwise and the first
  differing array and value are named;
* effective_configuration.json and every other file (the deck inputs included), except the reports of the
  repository's runners, which hold measured times (IGNORED), and the files and directories --ignore names
  (a harness's own bookkeeping).

Only the files inside a case directory are compared: files above the cases (a runner's summary, a harness's
own bookkeeping) are run-specific and are not.  A case, or a file of a case, present on one side only is a
difference.  Exit 0 when every case is identical, 1 when one differs, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import importlib.util
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from free_surface_rank_consistency import VTK_TYPES, vtk_arrays  # noqa: E402

DEFAULT_MAP = HERE.parents[5] / "tests" / "cases" / "fluid" / "free_surface_log_record_map.json"
# The WP-10 runners' per-case and summary reports (wall time, memory, the source revision) and the runners'
# scratch directories.
IGNORED = ("result.json", "record.md", "summary.json", "tmp")
VTK_SUFFIXES = (".vtu", ".vtp", ".pvtu")
# Merged logs (a runner's capture of all ranks); read only when there is no rank_output/.
MERGED_LOGS = ("stdout.log", "stderr.log", "solver_run.log")
TIME_STAMP = re.compile(r"^\[\d\d:\d\d:\d\d\.\d+\] ")
RANK = re.compile(r"^\[R(\d+)\] ")
MEASURED = re.compile(r"\b(\w*seconds\w*|\w*_ms|\w*_us|\w*_kb)=[^\s]+")
TEST_MS = re.compile(r" \(\d+ ms( total)?\)$")
# A measurement block opens with a framed header that names TIMING or METRICS ("=== ... ===", "--- ... ---",
# "+++ ... +++", "*** ... ***") and closes with a line of one repeated frame character; inside it the measured
# durations and their shares vary from run to run, and the padding of a line varies with them.
BLOCK_OPEN = re.compile(r"^\s*(===|---|\+\+\+|\*\*\*) .*\b(TIMING|METRICS)\b")
BLOCK_CLOSE = re.compile(r"^\s*(=+|-+|\++|\*+)\s*$")
DECIMAL = r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?"
# A decimal number of seconds, or a list of them ("<min> / <mean> / <max> s"), is a measured duration
# wherever it is printed (the solver statistics that follow a METRICS block, for example).
DURATION = re.compile(rf"{DECIMAL}(?:\s*/\s*{DECIMAL})* s\b")
# A measured duration with the whitespace before it: a right-aligned duration that fills its field abuts its
# label ("label:102.6 s" where a shorter one is padded, "label: 99.6 s"), so that whitespace is padding too.
PADDED_DURATION = re.compile(rf"\s*{DURATION.pattern}")
# The share of a measured duration, inside a measurement block.
SHARE = re.compile(rf"{DECIMAL}%")
XML_PATH = re.compile(r"(XML path: ).*")
COMPILER_REMARK = re.compile(r"^(warning|remark): <unknown>:\d+:\d+: ")
# A source coordinate: a C or C++ source file name followed by its line number.
SOURCE_LINE = re.compile(r"(\S\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)):\d+\b")
TRANSIENT_SOLVE = re.compile(r"(\[svMultiPhysics::Application\] )?Transient solve:")
MANIFEST = "[svMultiPhysics::Application] manifest "


def read_text(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as f:
        return f.read()


def plain(path: Path) -> Path:
    return path.with_suffix("") if path.suffix == ".gz" else path


def normalized(lines, masks=()):
    """The lines without the logger's time stamps, with host measurements, the run location, the line numbers
    of source coordinates and the names that @p masks (compiled patterns, or (pattern, replacement) pairs)
    match masked."""
    out, in_block = [], False
    for raw in lines:
        text = TIME_STAMP.sub("", raw.rstrip("\n"))
        if COMPILER_REMARK.match(text):
            continue
        if BLOCK_OPEN.match(text):
            in_block = True
        elif in_block and BLOCK_CLOSE.match(text):
            in_block = False
        elif in_block:
            text = " ".join(SHARE.sub("<measured>%", PADDED_DURATION.sub(" <measured> s", text)).split())
            text = text.replace("( ", "(")
        elif DURATION.search(text):
            text = " ".join(PADDED_DURATION.sub(" <measured> s", text).split()).replace("( ", "(")
        text = MEASURED.sub(lambda m: m.group(1) + "=<measured>", text)
        text = XML_PATH.sub(r"\1<run directory>", text)
        text = SOURCE_LINE.sub(r"\1:<line>", text)
        for mask in masks:
            pattern, replacement = mask if isinstance(mask, tuple) else (mask, "<masked>")
            text = pattern.sub(replacement, text)
        out.append(TEST_MS.sub(" (<measured> ms)", text))
    return out


def streams(case: Path, masks=()) -> dict:
    """{stream name: normalized lines} of one case."""
    ranks = case / "rank_output"
    out = {}
    if ranks.is_dir():
        for path in sorted(ranks.rglob("*")):
            if path.is_file() and plain(path).name in ("stdout", "stderr"):
                rel = plain(path).relative_to(ranks)
                out["/".join(rel.parts[-2:])] = normalized(read_text(path).splitlines(), masks)
        return out
    for name in MERGED_LOGS:
        for path in (case / name, case / (name + ".gz")):
            if path.is_file():
                for line in normalized(read_text(path).splitlines(), masks):
                    m = RANK.match(line)
                    out.setdefault(f"{name}:R{m.group(1)}" if m else f"{name}:console", []).append(line)
    return out


def find_cases(root: Path) -> list:
    found = []
    for path in sorted(root.rglob("*")):
        if path.is_dir() and not any(part in IGNORED for part in path.relative_to(root).parts) and (
                (path / "rank_output").is_dir() or any(
                    (path / n).is_file() or (path / (n + ".gz")).is_file() for n in MERGED_LOGS)):
            found.append(path.relative_to(root).as_posix())
    return found


class Families:
    """Names the record family of a log line: the map entry, ``transient_solve``, ``manifest`` or ``other``."""

    def __init__(self, map_path: Path):
        spec = importlib.util.spec_from_file_location("free_surface_log_records",
                                                      map_path.with_name("free_surface_log_records.py"))
        self.reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.reader)
        self.logmap = self.reader.load_map(str(map_path))

    def __call__(self, text: str) -> str:
        body = RANK.sub("", text)
        if TRANSIENT_SOLVE.match(body):
            return "transient_solve"
        if body.startswith(MANIFEST):
            return "manifest"
        if "=" in text or "WARNING: '" in text or any(m in text for m in self.logmap.fieldless):
            entry, _ = self.logmap.match(self.reader.Line(text))
            if entry is not None:
                return entry["id"]
        return "other"


def first_difference(a: list, b: list):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    if len(a) != len(b):
        i = min(len(a), len(b))
        return i, a[i] if i < len(a) else "<end>", b[i] if i < len(b) else "<end>"
    return None


def compare_streams(base: dict, new: dict, families: Families, counts: dict) -> list:
    report = []
    for name in sorted(set(base) | set(new)):
        a, b = base.get(name), new.get(name)
        if a is None or b is None:
            report.append(f"stream {name}: only in {'new' if a is None else 'base'}")
            continue
        for line in a:
            family = families(line)
            if family != "other":
                counts[family] = counts.get(family, 0) + 1
        if a == b:
            continue
        before = len(report)
        by_family = {}
        for side, lines in ((0, a), (1, b)):
            for line in lines:
                by_family.setdefault(families(line), ([], []))[side].append(line)
        for family in sorted(by_family):
            diff = first_difference(*by_family[family])
            if diff is not None:
                i, x, y = diff
                # Long record lines: show them from shortly before the first differing character.
                j = next((k for k, (cx, cy) in enumerate(zip(x, y)) if cx != cy), min(len(x), len(y)))
                lo = max(0, j - 100)
                cut = (lambda t: ("..." if lo else "") + t[lo:lo + 300])
                report.append(f"{name} {family} line {i + 1} of {len(by_family[family][0])}/"
                              f"{len(by_family[family][1])}, column {j + 1}:\n    base: {cut(x)}\n"
                              f"    new:  {cut(y)}")
        if len(report) == before:
            report.append(f"{name}: the same lines per family in a different order")
    return report


def compare_vtk(a: Path, b: Path) -> str:
    try:
        xa, xb = vtk_arrays(a), vtk_arrays(b)
    except (ValueError, KeyError, struct.error, AttributeError) as error:
        return f"differs (arrays not read: {error})"
    if [x[:5] for x in xa] != [x[:5] for x in xb]:
        return "differs in its array list: " + " ".join(f"{s}/{n}" for s, n, *_ in xa) + " vs " + \
            " ".join(f"{s}/{n}" for s, n, *_ in xb)
    for (section, name, kind, ncomp, fmt, pa), (*_, pb) in zip(xa, xb):
        if pa == pb:
            continue
        if fmt == "appended" and kind in VTK_TYPES and len(pa) == len(pb):
            code, size = VTK_TYPES[kind]
            # Each value's raw bytes are compared: a value unpacked and packed again can change its bits (a
            # signalling NaN of a Float32 array can come back quiet), which would hide the difference.
            ra = [pa[i:i + size] for i in range(0, len(pa) - size + 1, size)]
            rb = [pb[i:i + size] for i in range(0, len(pb) - size + 1, size)]
            differs = [x != y for x, y in zip(ra, rb)]
            if any(differs):
                k = differs.index(True)
                va, vb = struct.unpack("<" + code, ra[k])[0], struct.unpack("<" + code, rb[k])[0]
                shown = f"base {va!r} new {vb!r}"
                if repr(va) == repr(vb):
                    shown = f"base {va!r} (bits {ra[k][::-1].hex()}) new {vb!r} (bits {rb[k][::-1].hex()})"
                return (f"{section}/{name} differs in {sum(differs)} of {len(ra)} values; first at tuple "
                        f"{k // ncomp} component {k % ncomp}: {shown}")
        return f"{section}/{name} differs"
    return "differs outside its data arrays"


def files(case: Path, ignore) -> dict:
    out = {}
    for path in sorted(case.rglob("*")):
        rel = path.relative_to(case)
        if not path.is_file() or rel.parts[0] == "rank_output" or plain(path).name in MERGED_LOGS:
            continue
        if any(fnmatch.fnmatch(part, pattern) for part in rel.parts for pattern in ignore):
            continue
        out[rel.as_posix()] = path
    return out


def compare_case(base: Path, new: Path, families: Families, ignore, counts: dict, masks=((), ())) -> list:
    report = compare_streams(streams(base, masks[0]), streams(new, masks[1]), families, counts)
    fa, fb = files(base, ignore), files(new, ignore)
    for rel in sorted(set(fa) | set(fb)):
        if rel not in fa or rel not in fb:
            report.append(f"{rel}: only in {'new' if rel not in fa else 'base'}")
            continue
        a, b = fa[rel], fb[rel]
        if a.read_bytes() == b.read_bytes():
            if rel.endswith(VTK_SUFFIXES):
                counts["vtk_files"] = counts.get("vtk_files", 0) + 1
            continue
        if rel.endswith(VTK_SUFFIXES):
            report.append(f"{rel}: {compare_vtk(a, b)}")
        else:
            report.append(f"{rel}: bytes differ")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--cases", nargs="+", default=None)
    p.add_argument("--map", type=Path, default=DEFAULT_MAP)
    p.add_argument("--ignore", nargs="+", default=[])
    p.add_argument("--mask", nargs="+", default=[])
    args = p.parse_args(argv)
    if not args.base.is_dir() or not args.new.is_dir() or not args.map.is_file():
        print(f"usage: base {args.base}, new {args.new} and map {args.map} must exist", file=sys.stderr)
        return 2
    ignore = IGNORED + tuple(args.ignore)
    extra = tuple(re.compile(m) for m in args.mask)
    # Each side's root, as printed in its paths (absolute and resolved), stands for the run location.
    masks = tuple(tuple((re.compile(re.escape(r)), "<runs>")
                        for r in sorted({str(root.absolute()), str(root.resolve())}, key=len, reverse=True))
                  + extra for root in (args.base, args.new))
    families = Families(args.map)
    base_cases, new_cases = set(find_cases(args.base)), set(find_cases(args.new))
    cases = sorted(base_cases | new_cases)
    if args.cases is not None:
        wanted = [c.strip("/") for c in args.cases]
        cases = [c for c in cases if any(c == w or c.startswith(w + "/") for w in wanted)]
        missing = [w for w in wanted if not any(c == w or c.startswith(w + "/") for c in cases)]
        if missing:
            print("no such case on either side: " + " ".join(missing))
            return 1
    identical = 0
    counts: dict = {}
    for case in cases:
        if case not in base_cases or case not in new_cases:
            print(f"{case}: only in {'new' if case not in base_cases else 'base'}")
            continue
        report = compare_case(args.base / case, args.new / case, families, ignore, counts, masks)
        if report:
            print(f"{case}: DIFFERS")
            for line in report[:12]:
                print("  " + line)
            if len(report) > 12:
                print(f"  ... {len(report) - 12} more")
        else:
            identical += 1
            print(f"{case}: identical")
    families_seen = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"record lines and files compared: {families_seen}")
    print(f"runs {args.new} vs {args.base}: identical={identical}/{len(cases)}")
    return 0 if identical == len(cases) and cases else 1


if __name__ == "__main__":
    sys.exit(main())
