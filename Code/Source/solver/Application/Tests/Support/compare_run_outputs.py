#!/usr/bin/env python3
"""Comparison of two runs of the same decks at the same rank counts (a base and a new solver): their numbers within
a tolerance (the default) or every byte (--exact).

usage: compare_run_outputs.py <base runs> <new runs> [--cases NAME ...] [--map MAP] [--ignore GLOB ...]
                              [--mask REGEX ...] [--launcher-log NAME ...] [--rtol R] [--atol A] [--exact]

A case is a directory that holds one run: rank_output/ (each rank's stdout and stderr in its own file, as
``mpiexec --output-filename`` writes them), or a merged stdout.log or solver_run.log.  Cases are found
recursively under both roots and paired by their relative path; --cases keeps the cases whose path is one of
the names or lies below one.  Within a case every file is compared:

* logs, stream by stream (each rank's stdout and stderr; a merged log is split by its ``[R<n>]`` prefixes, which
  cannot separate two ranks' lines written into one another, so capture a multi-rank run one stream per rank),
  line by line in order, after removing the logger's time stamp and masking what differs between two runs
  of the same binary:
  - host measurements: the values of ``*seconds*``, ``*_s``, ``*_ms``, ``*_us`` and ``*_kb`` keys (a
    duration in seconds, milliseconds or microseconds, a size in kB: ``setup_s=``, ``wall_us=``), a test's
    ``(N ms)``, a decimal number of seconds or a list of them (``<d> s``, ``<d> / <d> / <d> s``), and inside
    a TIMING or METRICS block the shares of those durations (``<d>%``), with the padding of such lines.
    Every other number stays compared, inside a block too (its counts, any other decimal), and so does every
    other value on a line that holds a measurement (the counts beside ``setup_s=``);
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
  that run's notice does not name) may end early there: it must agree with the other run's stream cut short
  (every line agrees, and its last line agrees with the beginning of the other run's line), and some rank's
  streams must agree in both runs, so that the end of the run is compared at least once ("agree" is the mode's:
  equal bytes with --exact, the tolerance below by default).  Each such stream is named under its
  case and counted as abort_cut_streams.  The streams of the rank that called MPI_Abort are compared whole.
  The launcher logs are the merged logs (a runner's capture of its launcher's stdout and stderr) and the files
  --launcher-log names; they are read for the notice only, so a file --ignore names can be one;
* VTK files (*.vtu, *.vtp, *.pvtu): on a difference every data array is compared value by value and the first
  differing array and value are named;
* effective_configuration.json and every other file (the deck inputs included), except the reports of the
  repository's runners, which hold measured times (IGNORED), and the files and directories --ignore names
  (a harness's own bookkeeping).

Tolerance mode (the default).  Two numbers a and b agree when |a - b| <= max(rtol max(|a|, |b|), atol); rtol is
1e-10 and atol 1e-14 unless --rtol and --atol say otherwise.
  - Log lines (after the masks above) and the lines of every other text file: a number is a decimal token that is
    not part of a word, a dotted name or a longer number (R2.6, result_001, Float64, x86_64, 0x1f and 1.2.3 are
    text, and so are nan and inf).  The text around the numbers (keys, words, separators, whitespace) and the
    count of numbers in a line stay exact.
  - Two integers agree only when they are equal: a count that moves by one is a difference.
  - An integer of more than ten digits is an identifier, not a count: the logs print digests, revisions and
    canonical words in decimal (``snapshot_revision=6810151593096978994``), and a hashed value that moves by
    round-off changes them wholesale.  Two runs agree on identifiers when the new run renames the base run's
    consistently throughout a case: each base identifier is one new identifier wherever it is printed (kept or
    renamed alike), and no two base identifiers become one.  An identifier printed as an integer of ten digits or
    fewer in the other run is a difference of two integers.
  - A stream an abort cut short (above): its lines agree within the tolerance, and its last line agrees up to the
    piece the cut stopped in (a number, a word): every piece before that one agrees within the tolerance with the
    other run's, and from it on the cut line is the beginning of the other run's line.
  - VTK files: each value of a floating-point data array (appended or ascii) is compared within the tolerance;
    integer arrays (ids, connectivity, offsets, cell types), the array list and sizes and everything else in the
    file stay exact, but for the whitespace between the values of an ascii array, which is not compared (a file
    whose only change is that whitespace is reported identical).  Equal values with other bits (0.0 and -0.0, two
    NaNs) agree.
  - Any other file that is not UTF-8 text is compared byte for byte.
  A case agrees when each of its files is identical or agrees.  The report names each case identical, within the
  tolerance or DIFFERS, and lists the failures under the case; it then lists, separately, every file that differs
  inside the tolerance: how many values, the largest relative difference with its place and values, the values
  that only atol admits (a difference below atol, beyond rtol) with the largest absolute difference, and how many
  identifiers were renamed.
--exact compares every byte instead (after the same masks): each number as printed, each VTK value by its bits.

Only the files inside a case directory are compared: files above the cases (a runner's summary, a harness's
own bookkeeping) are run-specific and are not.  A case, or a file of a case, present on one side only is a
difference.  Exit 0 when every case is identical or agrees within the tolerance (identical, with --exact), 1 when
one differs, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import importlib.util
import math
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
# A key that names its unit: seconds (``*seconds*``, ``*_s``), milliseconds, microseconds or kB.
MEASURED = re.compile(r"\b(\w*seconds\w*|\w*_s|\w*_ms|\w*_us|\w*_kb)=[^\s]+")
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
# The tolerance mode's defaults: relative, and absolute near zero.
RTOL, ATOL = 1.0e-10, 1.0e-14
# A number in a line of text: a sign, digits with a fraction (or a fraction alone) and an exponent, each optional
# but the digits, and not part of a word, a dotted name or a longer number.
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])")
INTEGER = re.compile(r"[-+]?\d+")
# An integer of more digits is an identifier (a digest, a revision, a canonical word), not a count.
IDENTIFIER_DIGITS = 10
FLOAT_TYPES = ("Float64", "Float32")
# The text of an ascii VTK data array, between its tags.
ASCII_ARRAY = re.compile(rb'(<DataArray\b[^>]*\bformat="ascii"[^>]*>).*?(</DataArray>)', re.S)
DATA_ARRAY_TAG = re.compile(rb"<DataArray\b[^>]*>")


def first_column(x: str, y: str) -> int:
    """The index of the first character in which @p x and @p y differ (the shorter one's length if one begins
    the other)."""
    return next((k for k, (cx, cy) in enumerate(zip(x, y)) if cx != cy), min(len(x), len(y)))


def identifier(token: str) -> bool:
    return len(token.lstrip("+-")) > IDENTIFIER_DIGITS and INTEGER.fullmatch(token) is not None


def pieces(line: str) -> list:
    """The pieces of @p line in order, each (column, text): a text, then a number and a text as often as the line
    holds numbers (the texts can be empty)."""
    out, pos = [], 0
    for m in NUMBER.finditer(line):
        out += [(pos, line[pos:m.start()]), (m.start(), m.group())]
        pos = m.end()
    return out + [(pos, line[pos:])]


class Exact:
    """The byte comparison of two lines (--exact)."""

    def lines(self, x: str, y: str):
        """(None, []) when @p x and @p y are equal, else ((column of the first differing character, ''), [])."""
        return (None, []) if x == y else ((first_column(x, y), ""), [])

    def prefix(self, x: str, y: str):
        """[] when line @p x, which the end of its stream cut short, is the beginning of line @p y, else None."""
        return [] if y.startswith(x) else None


class Tolerance:
    """The tolerance mode: numbers agree when |a - b| <= max(rtol max(|a|, |b|), atol); text stays exact."""

    def __init__(self, rtol=RTOL, atol=ATOL):
        self.rtol, self.atol = rtol, atol

    def __str__(self):
        return f"rtol={self.rtol:g} atol={self.atol:g}"

    def values(self, a: float, b: float):
        """How two values agree: ("relative", |a - b| / max(|a|, |b|)) when rtol admits them, ("absolute", |a - b|)
        when only atol does, or None when they differ beyond the tolerance.  Equal values (0.0 and -0.0, two NaNs)
        agree with a relative difference of 0."""
        if a == b or (math.isnan(a) and math.isnan(b)):
            return "relative", 0.0
        if not (math.isfinite(a) and math.isfinite(b)):
            return None
        difference, scale = abs(a - b), max(abs(a), abs(b))
        if difference <= self.rtol * scale:
            return "relative", difference / scale
        if difference <= self.atol:
            return "absolute", difference
        return None

    def tokens(self, s: str, t: str):
        """How two different number tokens agree: as values(); ("identifier", 0) for two identifiers (their
        renaming is checked over the whole case); None for two different integers (an identifier and a shorter
        integer among them)."""
        if INTEGER.fullmatch(s) and INTEGER.fullmatch(t):
            if identifier(s) and identifier(t):
                return "identifier", 0.0
            return ("relative", 0.0) if int(s) == int(t) else None
        return self.values(float(s), float(t))

    def lines(self, x: str, y: str):
        """(failure, agreed): failure is None, or (column, detail) of the first text or number of @p x that differs
        from @p y beyond the tolerance; agreed lists each number that differs inside it, (kind, size, base, new)
        with kind as tokens() gives it, and each identifier printed unchanged, ("kept", 0, base, new)."""
        if x == y:
            return None, []
        px, py = pieces(x), pieces(y)
        failure, agreed = self.judge(px, py)
        if failure is None and len(px) != len(py):
            failure = (first_column(x, y), " (another count of numbers)")
        return failure, agreed

    def prefix(self, x: str, y: str):
        """What differs inside the tolerance (agreed, as lines() lists it) when line @p x, which the end of its
        stream cut short, agrees with the beginning of line @p y, else None: for some k, the first k pieces of
        @p x agree with those of @p y (as lines() judges them), and from its piece k on @p x is the beginning of
        @p y from its piece k on.  So the piece the cut stopped in (a number, a word) need only begin the other
        line's text, and every piece before it is judged by the tolerance; k = 0 is a byte prefix.  The largest
        such k is taken, so that every complete piece is judged and listed."""
        px, py = pieces(x), pieces(y)
        for k in range(min(len(px), len(py)) - 1, -1, -1):
            if y.startswith(x[px[k][0]:], py[k][0]):
                failure, agreed = self.judge(px[:k], py[:k])
                if failure is None:
                    return agreed
        return None

    def judge(self, px: list, py: list):
        """(failure, agreed) of the pieces @p px of a line against the pieces @p py of another, pair by pair, as
        many pairs as the shorter list holds (lines() and prefix() check what lies beyond)."""
        agreed = []
        for k, ((cx, s), (_, t)) in enumerate(zip(px, py)):
            if k % 2 == 0:
                if s != t:
                    return (cx + first_column(s, t), ""), agreed
            elif s == t:
                if identifier(s):
                    agreed.append(("kept", 0.0, s, t))
            else:
                how = self.tokens(s, t)
                if how is None:
                    a, b = float(s), float(t)
                    detail = (f" (integers differ: base {s} new {t})" if INTEGER.fullmatch(s) and INTEGER.fullmatch(t)
                              else f" (beyond the tolerance: base {s} new {t}, relative difference "
                                   f"{abs(a - b) / max(abs(a), abs(b)):.1e})")
                    return (cx, detail), agreed
                agreed.append(how + (s, t))
        return None, agreed


class Spread:
    """The differences inside the tolerance of one file."""

    def __init__(self):
        self.values = self.absolute = self.identifiers = 0
        self.largest = self.largest_absolute = None

    def add(self, kind, size, place, base, new):
        if kind == "identifier":
            self.identifiers += 1
        elif kind == "absolute":
            self.absolute += 1
            if self.largest_absolute is None or size > self.largest_absolute[0]:
                self.largest_absolute = (size, place, base, new)
        else:
            self.values += 1
            if self.largest is None or size > self.largest[0]:
                self.largest = (size, place, base, new)

    def __str__(self):
        out = []
        for count, largest, what in ((self.values, self.largest, "inside the tolerance, largest relative"),
                                     (self.absolute, self.largest_absolute, "within atol only, largest absolute")):
            if count:
                size, place, base, new = largest
                out.append(f"{count} value{'s' if count != 1 else ''} {what} difference {size:.2e} at {place}: "
                           f"base {base} new {new}")
        if self.identifiers:
            out.append(f"{self.identifiers} identifier{'s' if self.identifiers != 1 else ''} renamed")
        return "; ".join(out)


class Agreement:
    """The differences inside the tolerance of one case: a Spread per file, and the place where each pair (base
    identifier, new identifier) was first printed, for the check that the new run renames the base run's
    identifiers consistently."""

    def __init__(self):
        self.files = {}
        self.identifiers = {}

    def add(self, file: str, place: str, agreed):
        for kind, size, base, new in agreed:
            if kind in ("identifier", "kept"):
                self.identifiers.setdefault((int(base), int(new)), f"{file} {place}")
            if kind != "kept":
                self.files.setdefault(file, Spread()).add(kind, size, place, base, new)

    def renamed(self) -> set:
        """The identifiers that a renaming touches, on either side."""
        return {v for pair in self.identifiers for v in pair if pair[0] != pair[1]}

    def keep(self, file: str, lines, renamed: set):
        """Records the identifiers of @p renamed that @p lines ((index, line) pairs equal in both runs) print."""
        for i, line in lines:
            for m in NUMBER.finditer(line):
                if identifier(m.group()) and int(m.group()) in renamed:
                    self.identifiers.setdefault((int(m.group()),) * 2, f"{file} line {i + 1}")

    def conflicts(self) -> list:
        """The identifiers that the new run does not rename consistently: a base identifier printed as two new
        ones, or two base identifiers printed as one."""
        out, forward, backward = [], {}, {}
        for (base, new), place in self.identifiers.items():
            if forward.setdefault(base, (new, place))[0] != new:
                out.append(f"identifier {base} is {forward[base][0]} at {forward[base][1]} and {new} at {place}")
            if backward.setdefault(new, (base, place))[0] != base:
                out.append(f"identifier {new} renames {backward[new][0]} at {backward[new][1]} and {base} at {place}")
        return out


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


def first_failure(a: list, b: list, mode, record=None):
    """The first pair of lines of @p a and @p b that @p mode does not accept, (index, base line, new line,
    (column, detail)), or None; a line on one side only is "<end>" on the other.  @p record(index in @p a, agreed)
    receives the numbers that differ inside the tolerance on each accepted pair before it."""
    for i, (x, y) in enumerate(zip(a, b)):
        failure, agreed = mode.lines(x, y)
        if failure is not None:
            return i, x, y, failure
        if agreed and record is not None:
            record(i, agreed)
    if len(a) != len(b):
        i = min(len(a), len(b))
        x, y = a[i] if i < len(a) else "<end>", b[i] if i < len(b) else "<end>"
        return i, x, y, (first_column(x, y), "")
    return None


def excerpt(x: str, y: str, j: int) -> str:
    """Two long lines from shortly before column @p j, as a report shows them."""
    lo = max(0, j - 100)
    cut = (lambda t: ("..." if lo else "") + t[lo:lo + 300])
    return f"\n    base: {cut(x)}\n    new:  {cut(y)}"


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


def cut_short(short: list, long: list, mode=Exact()) -> bool:
    """True when @p short is @p long cut short: every line agrees by @p mode (Exact or Tolerance) and its last line
    agrees with the beginning of @p long's line there (mode.prefix: a stream can stop inside a line)."""
    def agree(x: str, y: str) -> bool:
        return mode.lines(x, y)[0] is None

    n = len(short)
    if n > len(long) or (n == len(long) and all(map(agree, short, long))):
        return False
    return n == 0 or (all(map(agree, short[:-1], long[:n - 1])) and mode.prefix(short[-1], long[n - 1]) is not None)


def abort_cut(name: str, a: list, b: list, aborters, mode=Exact()):
    """The run ("base" or "new") in which an abort cut stream @p name short, or None: @p aborters holds, when
    both runs ended by an MPI_Abort, the ranks that called it in each run, and a stream of any other rank may end
    where the launcher killed it."""
    rank = stream_rank(name)
    if aborters is None or rank is None:
        return None
    for side, short, long, called in (("base", a, b, aborters[0]), ("new", b, a, aborters[1])):
        if rank not in called and cut_short(short, long, mode):
            return side
    return None


def compare_streams(base: dict, new: dict, families: Families, counts: dict, aborters=None,
                    notes=None, mode=Exact(), agreement=None) -> list:
    report = []
    names = sorted(set(base) | set(new))
    if aborters is not None:
        # A cut stream is accepted only beside a rank whose streams all agree in both runs (by the mode).
        same = {}
        for name in names:
            rank = stream_rank(name)
            if rank is not None:
                sa, sb = base.get(name), new.get(name)
                same[rank] = same.get(rank, True) and sa is not None and sb is not None and (
                    sa == sb or first_failure(sa, sb, mode) is None)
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
        cut = abort_cut(name, a, b, aborters, mode)
        if cut is not None:
            counts["abort_cut_streams"] = counts.get("abort_cut_streams", 0) + 1
            if notes is not None:
                notes.append(f"{name}: compared up to where the abort cut it in the {cut} run ({len(a)} lines "
                             f"in the base, {len(b)} in the new run)")
            if agreement is not None:
                n = min(len(a), len(b))
                for i, (x, y) in enumerate(zip(a[:n - 1], b[:n - 1])):
                    agreement.add(name, f"line {i + 1}", mode.lines(x, y)[1])
                if n:
                    # The cut line, by prefix() of the cut run's line, its numbers as (base, new).
                    agreed = (mode.prefix(a[n - 1], b[n - 1]) if cut == "base" else
                              [(kind, size, u, v) for kind, size, v, u in mode.prefix(b[n - 1], a[n - 1])])
                    agreement.add(name, f"line {n} (cut)", agreed)
            continue
        before = len(report)
        by_family, order = {}, ([], [])
        for side, lines in ((0, a), (1, b)):
            for i, line in enumerate(lines):
                family = families(line)
                order[side].append(family)
                by_family.setdefault(family, ([], [], []))[side].append(line)
                if side == 0:
                    by_family[family][2].append(i)
        for family in sorted(by_family):
            la, lb, index = by_family[family]
            record = None if agreement is None else (
                lambda k, agreed, index=index, family=family:
                agreement.add(name, f"line {index[k] + 1} ({family})", agreed))
            diff = first_failure(la, lb, mode, record)
            if diff is not None:
                i, x, y, (j, detail) = diff
                # Long record lines: show them from shortly before the first differing character.
                report.append(f"{name} {family} line {i + 1} of {len(la)}/{len(lb)}, column {j + 1}{detail}:"
                              + excerpt(x, y, j))
        if len(report) == before and order[0] != order[1]:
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


def vtk_layout(path: Path) -> list:
    """The bytes of a VTK file outside its arrays' values: the XML before the appended data without the text of
    its ascii arrays, then the appended data's opening, each block's size word with what lies between the blocks,
    and what follows the last block."""
    data = path.read_bytes()
    marker = data.find(b"<AppendedData")
    head = data if marker < 0 else data[:marker]
    layout = [ASCII_ARRAY.sub(rb"\1\2", head)]
    if marker >= 0:
        start = data.index(b"_", marker) + 1
        layout.append(data[marker:start])
        hfmt, hsize = ("<Q", 8) if re.search(rb'header_type="UInt64"', head) else ("<I", 4)
        offsets = sorted({int(m.group(1)) for tag in DATA_ARRAY_TAG.findall(head) if b'format="appended"' in tag
                          for m in [re.search(rb'\boffset="(\d+)"', tag)] if m})
        end = start
        for offset in offsets:
            layout.append(data[end:start + offset + hsize])
            end = start + offset + hsize + struct.unpack_from(hfmt, data, start + offset)[0]
        layout.append(data[end:])
    return layout


def vtk_values(kind: str, fmt: str, payload: bytes):
    """The values of one VTK data array and the raw text or bytes of each, or None for a type it does not read."""
    if kind not in VTK_TYPES:
        return None
    code, size = VTK_TYPES[kind]
    if fmt == "ascii":
        raw = payload.split()
        try:
            return [(float if kind in FLOAT_TYPES else int)(v) for v in raw], raw
        except ValueError:
            return None
    raw = [payload[i:i + size] for i in range(0, len(payload) - size + 1, size)]
    return list(struct.unpack(f"<{len(raw)}{code}", b"".join(raw))), raw


def compare_vtk_values(a: Path, b: Path, mode: Tolerance, agreement: Agreement, rel: str):
    """None when VTK files @p a and @p b agree within the tolerance (what differs inside it goes to
    @p agreement), else what differs."""
    try:
        xa, xb = vtk_arrays(a), vtk_arrays(b)
    except (ValueError, KeyError, struct.error, AttributeError) as error:
        return f"differs (arrays not read: {error})"
    if [x[:5] for x in xa] != [x[:5] for x in xb]:
        return "differs in its array list: " + " ".join(f"{s}/{n}" for s, n, *_ in xa) + " vs " + \
            " ".join(f"{s}/{n}" for s, n, *_ in xb)
    found = []
    for (section, name, kind, ncomp, fmt, pa), (*_, pb) in zip(xa, xb):
        if pa == pb:
            continue
        va, vb = vtk_values(kind, fmt, pa), vtk_values(kind, fmt, pb)
        if va is None or vb is None or len(va[0]) != len(vb[0]):
            return f"{section}/{name} differs" + ("" if va is None or vb is None else
                                                  f" in its size ({len(va[0])} and {len(vb[0])} values)")
        beyond, agreed = [], []
        for k, (u, v, ru, rv) in enumerate(zip(va[0], vb[0], va[1], vb[1])):
            if ru == rv:
                continue
            how = mode.values(u, v) if kind in FLOAT_TYPES else None
            if how is None:
                beyond.append((k, u, v))
            else:
                agreed.append((k, how, u, v))
        if beyond:
            k, u, v = beyond[0]
            size = "" if kind not in FLOAT_TYPES or not (math.isfinite(u) and math.isfinite(v)) else \
                f" (relative difference {abs(u - v) / max(abs(u), abs(v)):.1e})"
            return (f"{section}/{name} differs {'beyond the tolerance ' if kind in FLOAT_TYPES else ''}in "
                    f"{len(beyond)} of {len(va[0])} values; first at tuple {k // ncomp} component {k % ncomp}: "
                    f"base {u!r} new {v!r}{size}")
        found += [(f"{section}/{name} tuple {k // ncomp} component {k % ncomp}", how, u, v)
                  for k, how, u, v in agreed]
    if vtk_layout(a) != vtk_layout(b):
        return "differs outside its data arrays"
    for place, how, u, v in found:
        agreement.add(rel, place, [how + (repr(u), repr(v))])
    return None


def text_lines(path: Path):
    """The lines of a UTF-8 text file (each line break kept as a line end), or None for any other file."""
    data = path.read_bytes()
    try:
        return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("utf-8").split("\n")
    except (UnicodeDecodeError, OSError, EOFError):
        return None


def compare_text(a: Path, b: Path, mode: Tolerance, agreement: Agreement, rel: str):
    """None when text files @p a and @p b agree within the tolerance (what differs inside it goes to
    @p agreement), else what differs; "bytes differ" when either is not text."""
    la, lb = text_lines(a), text_lines(b)
    if la is None or lb is None:
        return "bytes differ"
    diff = first_failure(la, lb, mode, lambda i, agreed: agreement.add(rel, f"line {i + 1}", agreed))
    if diff is not None:
        i, x, y, (j, detail) = diff
        return f"line {i + 1} of {len(la)}/{len(lb)}, column {j + 1}{detail}:" + excerpt(x, y, j)
    renamed = agreement.renamed()
    if renamed:
        agreement.keep(rel, [(i, x) for i, (x, y) in enumerate(zip(la, lb)) if x == y], renamed)
    return None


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
                 launcher_logs=MERGED_LOGS, notes=None, mode=Exact(), agreement=None) -> list:
    """What differs between the runs @p base and @p new of a case, compared by @p mode (Exact or Tolerance); in
    the tolerance mode @p agreement (an Agreement) receives what differs inside the tolerance."""
    aborts = abort_notices(base, launcher_logs), abort_notices(new, launcher_logs)
    # Both runs ended by an MPI_Abort of the same kind; which rank called it first can differ from run to run.
    aborters = None
    if all(aborts) and {n[1:] for n in aborts[0]} == {n[1:] for n in aborts[1]}:
        aborters = tuple({n[0] for n in side} for side in aborts)
    sa, sb = streams(base, masks[0]), streams(new, masks[1])
    report = compare_streams(sa, sb, families, counts, aborters, notes, mode, agreement)
    renamed = agreement.renamed() if agreement is not None else None
    if renamed:
        # An identifier printed unchanged on a line that is the same in both runs is kept there.
        for name in sorted(set(sa) & set(sb)):
            agreement.keep(name, [(i, x) for i, (x, y) in enumerate(zip(sa[name], sb[name])) if x == y], renamed)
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
        if agreement is None:
            report.append(f"{rel}: {compare_vtk(a, b)}" if rel.endswith(VTK_SUFFIXES) else f"{rel}: bytes differ")
            continue
        vtk = rel.endswith(VTK_SUFFIXES)
        failure = (compare_vtk_values if vtk else compare_text)(a, b, mode, agreement, rel)
        if failure is not None:
            report.append(f"{rel}: {failure}")
        elif vtk:
            counts["vtk_files"] = counts.get("vtk_files", 0) + 1
    if agreement is not None:
        report += agreement.conflicts()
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
    p.add_argument("--rtol", type=float, default=RTOL)
    p.add_argument("--atol", type=float, default=ATOL)
    p.add_argument("--exact", action="store_true")
    args = p.parse_args(argv)
    if not args.base.is_dir() or not args.new.is_dir() or not args.map.is_file():
        print(f"usage: base {args.base}, new {args.new} and map {args.map} must exist", file=sys.stderr)
        return 2
    if not (0 <= args.rtol < 1 and 0 <= args.atol < math.inf):
        print(f"usage: --rtol {args.rtol} must lie in [0, 1) and --atol {args.atol} must be finite and nonnegative",
              file=sys.stderr)
        return 2
    mode = Exact() if args.exact else Tolerance(args.rtol, args.atol)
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
    identical = within = 0
    counts: dict = {}
    inside = []
    for case in cases:
        if case not in base_cases or case not in new_cases:
            print(f"{case}: only in {'new' if case not in base_cases else 'base'}")
            continue
        notes: list = []
        agreement = None if args.exact else Agreement()
        report = compare_case(args.base / case, args.new / case, families, ignore, counts, masks,
                              MERGED_LOGS + tuple(args.launcher_log), notes, mode, agreement)
        if report:
            print(f"{case}: DIFFERS")
            for line in report[:12]:
                print("  " + line)
            if len(report) > 12:
                print(f"  ... {len(report) - 12} more")
        elif agreement is not None and agreement.files:
            within += 1
            print(f"{case}: within the tolerance")
        else:
            identical += 1
            print(f"{case}: identical")
        for line in notes:
            print("  " + line)
        if agreement is not None:
            inside += [f"{case} {file}: {spread}" for file, spread in agreement.files.items()]
    if not args.exact:
        print(f"differences inside the tolerance ({mode}), by file: {len(inside)}")
        for line in inside:
            print("  " + line)
    families_seen = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"record lines and files compared: {families_seen}")
    if args.exact:
        print(f"runs {args.new} vs {args.base}: identical={identical}/{len(cases)}")
    else:
        print(f"runs {args.new} vs {args.base}: identical={identical}/{len(cases)} within_tolerance={within}/"
              f"{len(cases)} agree={identical + within}/{len(cases)} ({mode})")
    return 0 if identical + within == len(cases) and cases else 1


if __name__ == "__main__":
    sys.exit(main())
