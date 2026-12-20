#!/usr/bin/env python3
"""Byte comparison of two runs of the same decks at the same rank counts (a base and a new solver).

usage: compare_run_outputs.py <base runs> <new runs> [--cases NAME ...] [--map MAP] [--ignore GLOB ...]
                              [--mask REGEX ...] [--launcher-log NAME ...]

A case is a directory that holds one run: rank_output/ (each rank's stdout and stderr in its own file, as
``mpiexec --output-filename`` writes them), or a merged stdout.log or solver_run.log.  Cases are found
recursively under both roots and paired by their relative path; --cases keeps the cases whose path is one of
the names or lies below one.  Within a case every file is compared byte for byte:

* logs, stream by stream (each rank's stdout and stderr; a merged log is split by its ``[R<n>]`` prefixes, which
  cannot separate two ranks' lines written into one another, so capture a multi-rank run one stream per rank),
  line by line in order, after removing the logger's time stamp and masking what differs between two runs
  of the same binary:
  - host measurements: the values of ``*seconds*``, ``*_ms``, ``*_us`` and ``*_kb`` keys, a test's
    ``(N ms)``, a decimal number of seconds or a list of them (``<d> s``, ``<d> / <d> / <d> s``), and inside
    a TIMING or METRICS block the shares of those durations (``<d>%``), with the padding of such lines.
    Every other number stays compared, inside a block too (its counts, any other decimal);
  - the location of the runs: the two roots, and the run directory in ``XML path:``;
  - the host's core counts at the end of the solver's ``Threading:`` line (``(physical cores=<n> logical
    cores=<n>)``): they describe the host, not the run.  Only those two counts and only on that line: its rank
    and thread counts, and the same text on any other line, stay compared;
  - the run-specific names that --mask matches (a test fixture's clock-based directory name, for example);
  - the kernel compiler's remarks (``warning: <unknown>:0:0: ...``), printed when a kernel compiles and not
    when it loads from the JIT object cache;
  - the line number of a source coordinate in a failure text (``Location: <path>/<file>.cpp:<n> in <f>()``
    of an exception, ``<path>/<file>.cpp:<n>: Failure`` of a test): it moves when code moves, so only the
    path, the file, the function and the message stay compared.
  A difference is reported for the record families of the log-record map (each entry of
  tests/cases/fluid/free_surface_log_record_map.json with its child lines, read by
  free_surface_log_records.py next to it), the ``Transient solve:`` lines, the setup manifests
  (``manifest`` lines, FE_LOG_LEVEL=DEBUG) and the other lines.
  When a rank calls MPI_Abort, the launcher kills the other ranks wherever they are, and its notice says so
  ("You may or may not see output from other processes, depending on exactly when Open MPI kills them"); which
  rank calls it first can change from run to run.  So when the launcher logs of both runs of a case hold that
  notice with the same communicator and error code, a stream of a rank the abort killed in one run (a rank
  that run's notice does not name) may end early there: it must equal the other run's stream cut short (every
  line equal, its last line the beginning of the other run's line), and some rank's streams must be the same
  in both runs, so that the end of the run is compared at least once.  Each such stream is named under its
  case and counted as abort_cut_streams.  The streams of the rank that called MPI_Abort are compared whole.
  The launcher logs are the merged logs (a runner's capture of its launcher's stdout and stderr) and the files
  --launcher-log names; they are read for the notice only, so a file --ignore names can be one;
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
# The solver's threading line: its last two counts are the host's cores (16 and 18 on the same VM before and
# after a restart), the counts before them the run's ranks and threads.
HOST_CORES = re.compile(r"^(\[svMultiPhysics::Application\] Threading: MPI ranks=\d+ OMP threads/rank=\d+ "
                        r"\(physical cores=)\d+( logical cores=)\d+\)$")
COMPILER_REMARK = re.compile(r"^(warning|remark): <unknown>:\d+:\d+: ")
# A source coordinate: a C or C++ source file name followed by its line number.
SOURCE_LINE = re.compile(r"(\S\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)):\d+\b")
TRANSIENT_SOLVE = re.compile(r"(\[svMultiPhysics::Application\] )?Transient solve:")
MANIFEST = "[svMultiPhysics::Application] manifest "
# The rank of a stream: rank_output/<job>/rank.<n>/... or a merged log's [R<n>] part.
STREAM_RANK = re.compile(r"(?:^|/)rank\.(\d+)/|:R(\d+)$")
# Open MPI's notice when a rank calls MPI_Abort (rank, communicator, error code).
ABORT_NOTICE = re.compile(r"MPI_ABORT was invoked on rank (\d+) in communicator (\S+)\s+with errorcode (-?\d+)")


def read_text(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as f:
        return f.read()


def plain(path: Path) -> Path:
    return path.with_suffix("") if path.suffix == ".gz" else path


def normalized(lines, masks=()):
    """The lines without the logger's time stamps, with host measurements, the run location, the host's core
    counts, the line numbers of source coordinates and the names that @p masks (compiled patterns, or
    (pattern, replacement) pairs) match masked."""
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
        text = HOST_CORES.sub(r"\1<host>\2<host>)", text)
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


def abort_notices(case: Path, launcher_logs) -> set:
    """{(rank, communicator, error code)} of the MPI_Abort notices in the launcher logs of @p case."""
    found = set()
    for name in dict.fromkeys(launcher_logs):
        for path in (case / name, case / (name + ".gz")):
            if path.is_file():
                found.update((int(r), c, int(e)) for r, c, e in ABORT_NOTICE.findall(read_text(path)))
    return found


def stream_rank(name: str):
    """The rank of stream @p name, or None (the lines of a merged log without a rank)."""
    m = STREAM_RANK.search(name)
    return None if m is None else int(m.group(1) or m.group(2))


def cut_short(short: list, long: list) -> bool:
    """True when @p short is @p long cut short: every line equal and its last line the beginning of @p long's
    line there (a stream can stop inside a line)."""
    n = len(short)
    if short == long or n > len(long):
        return False
    return n == 0 or (short[:-1] == long[:n - 1] and long[n - 1].startswith(short[-1]))


def abort_cut(name: str, a: list, b: list, aborters):
    """The run ("base" or "new") in which an abort cut stream @p name short, or None: @p aborters holds, when
    both runs ended by an MPI_Abort, the ranks that called it in each run, and a stream of any other rank may end
    where the launcher killed it."""
    rank = stream_rank(name)
    if aborters is None or rank is None:
        return None
    for side, short, long, called in (("base", a, b, aborters[0]), ("new", b, a, aborters[1])):
        if rank not in called and cut_short(short, long):
            return side
    return None


def compare_streams(base: dict, new: dict, families: Families, counts: dict, aborters=None,
                    notes=None) -> list:
    report = []
    names = sorted(set(base) | set(new))
    if aborters is not None:
        # A cut stream is accepted only beside a rank whose streams are all the same in both runs.
        same = {}
        for name in names:
            rank = stream_rank(name)
            if rank is not None:
                same[rank] = same.get(rank, True) and base.get(name) == new.get(name)
        if not any(same.values()):
            aborters = None
    for name in names:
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
        cut = abort_cut(name, a, b, aborters)
        if cut is not None:
            counts["abort_cut_streams"] = counts.get("abort_cut_streams", 0) + 1
            if notes is not None:
                notes.append(f"{name}: compared up to where the abort cut it in the {cut} run ({len(a)} lines "
                             f"in the base, {len(b)} in the new run)")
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


def compare_case(base: Path, new: Path, families: Families, ignore, counts: dict, masks=((), ()),
                 launcher_logs=MERGED_LOGS, notes=None) -> list:
    aborts = abort_notices(base, launcher_logs), abort_notices(new, launcher_logs)
    # Both runs ended by an MPI_Abort of the same kind; which rank called it first can differ from run to run.
    aborters = None
    if all(aborts) and {n[1:] for n in aborts[0]} == {n[1:] for n in aborts[1]}:
        aborters = tuple({n[0] for n in side} for side in aborts)
    report = compare_streams(streams(base, masks[0]), streams(new, masks[1]), families, counts, aborters, notes)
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
    p.add_argument("--launcher-log", nargs="+", default=[])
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
        notes: list = []
        report = compare_case(args.base / case, args.new / case, families, ignore, counts, masks,
                              MERGED_LOGS + tuple(args.launcher_log), notes)
        if report:
            print(f"{case}: DIFFERS")
            for line in report[:12]:
                print("  " + line)
            if len(report) > 12:
                print(f"  ... {len(report) - 12} more")
        else:
            identical += 1
            print(f"{case}: identical")
        for line in notes:
            print("  " + line)
    families_seen = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"record lines and files compared: {families_seen}")
    print(f"runs {args.new} vs {args.base}: identical={identical}/{len(cases)}")
    return 0 if identical == len(cases) and cases else 1


if __name__ == "__main__":
    sys.exit(main())
