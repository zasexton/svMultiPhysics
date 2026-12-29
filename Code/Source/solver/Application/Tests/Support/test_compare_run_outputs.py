#!/usr/bin/env python3
"""Tests of compare_run_outputs.py on synthetic run directories: identical runs pass whatever their host
measurements, and each compared output (a record family, a Transient solve: line, a manifest line, a number
in a timing block other than a duration or its share, a VTK array value, the effective configuration, a file or
a case on one side only) fails on a change beyond the tolerance and is named in the report.  The tolerance mode:
numbers inside the tolerance (relative, and absolute near zero) agree and are listed by file apart from the
failures, beyond it they fail; texts, keys, integers and other tokens stay exact; identifiers agree only when
renamed consistently, to identifiers; VTK floating-point values agree within the tolerance and integer arrays stay
exact.  --exact compares bytes: a one-ulp change and a VTK value's bits fail there.  A moved source line in a
failure text passes while its file, function or message still fail; the host's core counts in the threading line
pass while every other value of that line, and the same counts on any other line, still fail; a stream an
MPI_Abort cut short passes only where both launchers report the same abort, the stream is not the aborting rank's
and another rank's streams agree in both runs: in the tolerance mode those streams, the cut stream's lines and its
cut last line (up to the piece the cut stopped in) agree within the tolerance, and --exact asks for equal bytes.
Also tests free_surface_rank_consistency.vtk_arrays, the VTK reader it uses."""
from __future__ import annotations

import contextlib
import gzip
import io
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_run_outputs  # noqa: E402
from free_surface_rank_consistency import read_vtu, vtk_arrays  # noqa: E402

STDOUT_R0 = """\
[01:02:03.456] [R0] [INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_discrete_functional_history accepted_step=1 time=0.5 value=0.25
[01:02:03.457] [R0] [INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics diagnostic=two_fluid_interface_history accepted_step=1 interface_area=1.5
[svMultiPhysics::Application] Transient solve: step=1 time=0.5 newton_iterations=3 assembly_seconds=0.0123 rss_kb=1024
[svMultiPhysics::Application] manifest kernel 0 cell residual form=velocity
[01:02:03.460] [R0] [INFO] SystemAssembly: process memory diagnostic=process_memory resident_kb=123456 wall_us=17
[       OK ] Suite.Name (12 ms)
"""
STDOUT_R1 = """\
[01:02:03.456] [R1] [INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_discrete_functional_history accepted_step=1 time=0.5 value=0.25
"""
STDERR_R0 = """\
*** ASSEMBLY TIMING step=1 ***
  residual 0.0123 s
  cell terms  0.0100 s  ( 45.0%)  rank min/mean/max   0.0090 /   0.0100 /   0.0110 s
  relative residual 1.5e-10 after 3 iterations
***
*** TOP-LEVEL TIMING SUMMARY (rank 0) ***
  Solve (Newton+linear):102.616521 s  ( 99.9%)
*******************************************
[01:02:03.470] [R0] [WARN] LevelSetGeometryService: cut-context refresh miss diagnostic=cut_context_refresh_miss step=1
"""
# A rank's failure text as the solver prints it before it calls MPI_Abort (an exception's source coordinate in
# it), and a failed test's source coordinate.
FAILURE_R1 = """\
[svMultiPhysics] ERROR: New OOP solver failed: [FE Exception] Convergence error (Rank 1)
  Location: /src/Code/Source/solver/FE/TimeStepping/TimeLoop.cpp:5026 in run()
  Message: TimeLoop: nonlinear solve did not converge in step 0 (t=0, dt=0.0001) after 25 Newton iterations

"""
TEST_FAILURE = "/src/Code/Source/solver/Application/Tests/Unit/test_OpenVesselExamples.cpp:412: Failure\n"
# The failure text cut short where the launcher killed the rank after another rank's MPI_Abort.
CUT_FAILURE_R1 = "[svMultiPhysics] ERROR: New OOP solver failed: "
# The solver's threading line on a host with {cores} cores (ApplicationDriver.cpp).
THREADING = ("[svMultiPhysics::Application] Threading: MPI ranks=2 OMP threads/rank=1 (physical cores={cores} "
             "logical cores={cores})\n")


def abort_notice(rank=0, errorcode=1):
    """Open MPI's notice on the launcher's stderr when rank @p rank calls MPI_Abort."""
    return ("-" * 74 + f"\nMPI_ABORT was invoked on rank {rank} in communicator MPI_COMM_WORLD\nwith errorcode "
            f"{errorcode}.\n\nNOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.\nYou may or may not "
            "see output from other processes, depending on\nexactly when Open MPI kills them.\n" + "-" * 74 + "\n")


def vtu(values, ghost=0, extra=(), ids=(7, 9), time="0.5"):
    """A one-piece appended-raw VTU (UInt64 headers) with two FieldData ascii arrays (an Int32 and a Float64 of
    text @p time), two point arrays (Float64 @p values and Int64 @p ids) and points; @p extra adds point arrays,
    each (name, VTK type, components, raw little-endian payload)."""
    arrays = [("PointData", "Velocity", "Float64", 2, struct.pack("<4d", *values)),
              ("PointData", "GlobalNodeID", "Int64", 1, struct.pack("<2q", *ids)),
              *(("PointData",) + tuple(array) for array in extra),
              ("Points", "Points", "Float64", 3, struct.pack("<6d", 0, 0, 0, 1, 0, 0))]
    blocks, offset, tags = b"", 0, {"PointData": [], "Points": []}
    for section, name, kind, ncomp, payload in arrays:
        tags[section].append(f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{ncomp}" '
                             f'format="appended" offset="{offset}"/>')
        block = struct.pack("<Q", len(payload)) + payload
        blocks += block
        offset += len(block)
    head = ('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" '
            'header_type="UInt64"><UnstructuredGrid><FieldData><DataArray type="Int32" Name="Ghost" '
            f'NumberOfComponents="1" NumberOfTuples="1" format="ascii">\n {ghost}\n </DataArray><DataArray '
            f'type="Float64" Name="Time" NumberOfComponents="1" NumberOfTuples="1" format="ascii">\n {time}\n '
            '</DataArray></FieldData>'
            '<Piece NumberOfPoints="2" NumberOfCells="0"><PointData>' + "".join(tags["PointData"]) +
            '</PointData><Points>' + "".join(tags["Points"]) + '</Points></Piece></UnstructuredGrid>'
            '<AppendedData encoding="raw">\n_')
    return head.encode() + blocks + b"\n</AppendedData></VTKFile>\n"


class CompareRunOutputsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        for case in ("decks/a", "decks/b"):
            d = self.base / case
            self.write(d / "rank_output/1/rank.0/stdout", STDOUT_R0)
            self.write(d / "rank_output/1/rank.0/stderr", STDERR_R0)
            self.write(d / "rank_output/1/rank.1/stdout", STDOUT_R1)
            self.write(d / "effective_configuration.json", '{"a": 1}\n')
            (d / "result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.0]))
            self.write(d / "result.json", '{"wall_time_seconds": 12.5}\n')
            self.write(d / "harness/command.txt", "/base/bin/svmultiphysics solver.xml\n")
        self.new = self.root / "new"
        shutil.copytree(self.base, self.new)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def write(path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def edit(self, rel: str, old: str, new: str):
        path = self.new / rel
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def compare(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = compare_run_outputs.main([str(self.base), str(self.new), "--ignore", "harness", *extra])
        return rc, out.getvalue()

    def test_a_harness_file_is_compared_unless_ignored(self):
        self.edit("decks/a/harness/command.txt", "/base/", "/new/")
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = compare_run_outputs.main([str(self.base), str(self.new)])
        self.assertEqual(rc, 1)
        # A text file is compared line by line; the first difference is named by its line and column.
        self.assertIn("harness/command.txt: line 1 of 2/2, column 2:\n    base: /base/bin/svmultiphysics solver.xml\n"
                      "    new:  /new/bin/svmultiphysics solver.xml", out.getvalue())

    def test_the_run_location_and_masked_names_are_not_compared(self):
        for side in (self.base, self.new):
            self.edit_side(side, "decks/a/rank_output/1/rank.0/stdout", "[svMultiPhysics::Application] Transient",
                           f"[svMultiPhysics::Application] ApplicationDriver::run(xml_file='{side}/decks/a/tmp/"
                           f"fixture_{id(side)}/solver.xml')\n[svMultiPhysics::Application] Transient")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("fixture_", out)
        rc, out = self.compare("--mask", "fixture_[0-9]+")
        self.assertEqual(rc, 0, out)

    def edit_side(self, side: Path, rel: str, old: str, new: str):
        path = side / rel
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def test_identical_runs_pass_whatever_their_measured_times(self):
        self.edit("decks/a/rank_output/1/rank.0/stdout", "[01:02:03.456]", "[23:59:59.999]")
        self.edit("decks/a/rank_output/1/rank.0/stdout", "assembly_seconds=0.0123", "assembly_seconds=9.5")
        self.edit("decks/a/rank_output/1/rank.0/stdout", "resident_kb=123456 wall_us=17", "resident_kb=9 wall_us=170")
        self.edit("decks/a/rank_output/1/rank.0/stdout", "(12 ms)", "(1200 ms)")
        self.edit("decks/a/rank_output/1/rank.0/stderr", "residual 0.0123 s", "residual 7.25 s")
        self.edit("decks/a/rank_output/1/rank.0/stderr", "0.0100 s  ( 45.0%)  rank min/mean/max   0.0090 /   0.0100 "
                  "/   0.0110 s", "0.0105 s  (100.0%)  rank min/mean/max  10.0080 /  10.0105 /  10.0120 s")
        # A duration that filled its field abuts its label; a shorter one is padded.
        self.edit("decks/a/rank_output/1/rank.0/stderr", "linear):102.616521 s", "linear): 99.567423 s")
        self.edit("decks/a/result.json", "12.5", "99.0")
        self.edit("decks/a/harness/command.txt", "/base/", "/new/")
        # A kernel compiled in one run and loaded from the JIT object cache in the other.
        self.edit("decks/a/rank_output/1/rank.0/stderr", "*** ASSEMBLY", "warning: <unknown>:0:0: loop not "
                  "vectorized: the optimizer was unable to perform the requested transformation\n*** ASSEMBLY")
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("identical=2/2", out)
        self.assertIn("R2.6=4", out)
        self.assertIn("transient_solve=2", out)
        self.assertIn("manifest=2", out)
        self.assertIn("vtk_files=2", out)

    def test_a_key_in_seconds_is_a_measurement_and_its_line_stays_compared(self):
        # A diagnostic line's durations in seconds (``*_s``) differ between two runs of the same binary, in both
        # modes; the counts and the other values on the same line stay compared.
        line = ("[01:02:03.461] [R0] [INFO] FsilsKrylovPreconditioner: diagnostic=fsils_right_preconditioner "
                "kind=amg iterations=3 converged=1 residual_reduction=7.78736e-09 setup_s={t} regularized_pivots=0 "
                "solves=1 amg levels=2 nodes=624/58 setup_s={t} aggregation_s={t} galerkin_s={t} "
                "coarse_factor_s={t} mis_rounds=8\n")
        for side, t in ((self.base, "0.0035297"), (self.new, "0.00376623")):
            self.edit_side(side, "decks/a/rank_output/1/rank.0/stdout", "[       OK ]",
                           line.format(t=t) + "[       OK ]")
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("identical=2/2", out)
        rc, out = self.compare("--exact")
        self.assertEqual(rc, 0, out)
        for old, new in (("iterations=3 converged", "iterations=4 converged"),
                         ("residual_reduction=7.78736e-09", "residual_reduction=7.8e-09"),
                         ("mis_rounds=8", "mis_rounds=9")):
            with self.subTest(old=old):
                self.edit("decks/a/rank_output/1/rank.0/stdout", old, new)
                rc, out = self.compare()
                self.assertEqual(rc, 1, out)
                self.assertIn("decks/a: DIFFERS\n  rank.0/stdout other line", out)
                self.edit("decks/a/rank_output/1/rank.0/stdout", new, old)

    def test_a_record_value_names_its_family(self):
        self.edit("decks/a/rank_output/1/rank.1/stdout", "value=0.25", "value=0.26")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("decks/a: DIFFERS\n  rank.1/stdout R2.6 line 1 of 1/1, column 149 (beyond the tolerance: base "
                      "0.25 new 0.26, relative difference 3.8e-02):", out)
        self.assertIn("decks/b: identical", out)
        self.assertIn("identical=1/2 within_tolerance=0/2 agree=1/2 (rtol=1e-10 atol=1e-14)", out)

    def test_a_number_inside_the_tolerance_agrees_and_is_listed_by_file(self):
        self.edit("decks/a/rank_output/1/rank.1/stdout", "value=0.25", "value=0.25000000000000006")
        self.edit("decks/a/rank_output/1/rank.0/stdout", "interface_area=1.5", "interface_area=1.50000000003")
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/a: within the tolerance\ndecks/b: identical\n", out)
        self.assertIn("differences inside the tolerance (rtol=1e-10 atol=1e-14), by file: 2\n"
                      "  decks/a rank.0/stdout: 1 value inside the tolerance, largest relative difference 2.00e-11 at "
                      "line 2 (R1.9): base 1.5 new 1.50000000003\n"
                      "  decks/a rank.1/stdout: 1 value inside the tolerance, largest relative difference 2.22e-16 at "
                      "line 1 (R2.6): base 0.25 new 0.25000000000000006\n", out)
        self.assertIn("identical=1/2 within_tolerance=1/2 agree=2/2 (rtol=1e-10 atol=1e-14)", out)
        # The byte comparison still tells them apart, and reports as before.
        rc, out = self.compare("--exact")
        self.assertEqual(rc, 1)
        self.assertIn("decks/a: DIFFERS\n  rank.0/stdout R1.9 line 1 of 1/1, column 149:", out)
        self.assertIn("  rank.1/stdout R2.6 line 1 of 1/1, column 153:", out)
        self.assertNotIn("tolerance", out)
        self.assertTrue(out.endswith(f"runs {self.new} vs {self.base}: identical=1/2\n"), out)

    def record_value(self, base: str, new: str, *extra):
        """The comparison of decks/b when its interface area is @p base in the base run and @p new in the new."""
        for side, value in ((self.base, base), (self.new, new)):
            self.edit_side(side, "decks/b/rank_output/1/rank.0/stdout", "interface_area=1.5", f"interface_area={value}")
        rc, out = self.compare(*extra)
        for side, value in ((self.base, base), (self.new, new)):
            self.edit_side(side, "decks/b/rank_output/1/rank.0/stdout", f"interface_area={value}", "interface_area=1.5")
        return rc, out

    def test_the_tolerance_is_relative_with_an_absolute_floor_near_zero(self):
        # (base, new, agrees, listed as)
        for base, new, agrees, listed in (
                ("1.0", "1.00000000005", True, "largest relative difference 5.00e-11"),
                ("1.0", "1.0000000002", False, "relative difference 2.0e-10"),
                ("-2.5e+20", "-2.500000000001e+20", True, "largest relative difference 4.00e-13"),
                ("3.0e-300", "3.0000000001e-300", True, "largest relative difference 3.33e-11"),
                ("0", "1e-15", True, "within atol only, largest absolute difference 1.00e-15"),
                ("-4e-15", "5e-15", True, "within atol only, largest absolute difference 9.00e-15"),
                ("0", "1e-13", False, "relative difference 1.0e+00"),
                ("1.5", "1.50", True, "largest relative difference 0.00e+00"),
                ("-0.0", "0", True, "largest relative difference 0.00e+00"),
                ("1e-3", "0.001", True, "largest relative difference 0.00e+00"),
                ("1.5", "1e400", False, "relative difference nan")):
            with self.subTest(base=base, new=new):
                rc, out = self.record_value(base, new)
                self.assertEqual(rc, 0 if agrees else 1, out)
                self.assertIn(listed, out)
                self.assertIn("decks/b: within the tolerance" if agrees else "decks/b: DIFFERS\n  rank.0/stdout R1.9 "
                              "line 1 of 1/1, column 146 (beyond the tolerance", out)
        # --rtol and --atol set the tolerance.
        self.assertEqual(self.record_value("1.0", "1.00000000005", "--rtol", "1e-11")[0], 1)
        self.assertEqual(self.record_value("0", "1e-15", "--atol", "0")[0], 1)
        self.assertEqual(self.record_value("1.0", "1.0001", "--rtol", "1e-3")[0], 0)
        rc, out = self.record_value("1.0", "1.0", "--rtol", "-1")
        self.assertEqual(rc, 2)

    def test_texts_keys_integers_and_other_tokens_stay_exact(self):
        line = ("[01:02:03.459] [R0] [INFO] Owner: message diagnostic=probe flag=true name=x86_64 id=abc1.5 "
                "count=4096 value=0.25 point=(1,2) version=1.2.3 state=nan\n")
        for side in (self.base, self.new):
            self.write(side / "decks/b/rank_output/1/rank.0/stderr", line)
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        # (old, new, the column of the first difference in the line without its time stamp)
        for old, new, column in (("message", "massage", 21), ("flag=", "flags=", 49), ("true", "false", 50),
                                 ("x86_64", "x86_65", 65), ("abc1.5", "abc1.5000000000001", 76),
                                 ("count=4096", "count=4097", 83), ("value=0.25", "value=0.25 0", 99),
                                 ("value=0.25", "value= 0.25", 94), ("0.25", "nan", 94), ("(1,2)", "(1;2)", 107),
                                 ("1.2.3", "1.2.4", 123), ("=nan", "=-nan", 131), ("\n", " \n", 134)):
            with self.subTest(changed=new):
                self.write(self.new / "decks/b/rank_output/1/rank.0/stderr", line.replace(old, new, 1))
                rc, out = self.compare()
                self.assertEqual(rc, 1, out)
                self.assertIn(f"decks/b: DIFFERS\n  rank.0/stderr other line 1 of 1/1, column {column}", out)
        self.assertIn("(integers differ: base 4096 new 4097)", self.compare_with(
            "decks/b/rank_output/1/rank.0/stderr", line.replace("count=4096", "count=4097"))[1])

    def compare_with(self, rel: str, text: str):
        """The comparison when the new run's file @p rel holds @p text."""
        self.write(self.new / rel, text)
        return self.compare()

    def identifiers(self, base_text: str, new_text: str, base_more: str = "", new_more: str = ""):
        """The comparison when decks/b's rank 1 stdout prints @p base_text and @p new_text and its rank 0 stderr
        @p base_more and @p new_more (each a few lines with identifiers)."""
        for side, text, more in ((self.base, base_text, base_more), (self.new, new_text, new_more)):
            self.write(side / "decks/b/rank_output/1/rank.1/stdout", text)
            self.write(side / "decks/b/rank_output/1/rank.1/stderr", more)
        return self.compare()

    def test_identifiers_agree_when_the_new_run_renames_them_consistently(self):
        a, b, c, d = "6810151593096978994", "17606058410150985909", "12345678901", "16060246948861973758"
        records = "revision={} step=1 value=0.5\nrevision={} step=2 value=0.5\nrevision={} key={}\n"
        # Each base identifier is one new identifier wherever it is printed, on another stream too.
        rc, out = self.identifiers(records.format(a, a, c, a), records.format(b, b, d, b), f"seen={a}\n",
                                   f"seen={b}\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/b: within the tolerance", out)
        self.assertIn("decks/b rank.1/stderr: 1 identifier renamed\n  decks/b rank.1/stdout: 4 identifiers renamed\n",
                      out)
        # Integers of ten digits or fewer are counts: a change is a difference.
        rc, out = self.identifiers("count=1234567890\n", "count=1234567891\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("(integers differ: base 1234567890 new 1234567891)", out)
        # An identifier is renamed only to an identifier: one printed as a shorter integer, or a count printed as
        # an identifier, is a difference of two integers.
        for base, new in ((a, "1234567890"), ("1234567890", c)):
            rc, out = self.identifiers(f"revision={base}\n", f"revision={new}\n")
            self.assertEqual(rc, 1, out)
            self.assertIn(f"(integers differ: base {base} new {new})", out)
        for name, base, new, base_more, new_more, message in (
                ("one base identifier as two new ones", records.format(a, a, c, a), records.format(b, d, c, b), "", "",
                 f"identifier {a} is {b} at rank.1/stdout line 1 (other) and {d} at rank.1/stdout line 2 (other)"),
                ("two base identifiers as one new one", records.format(a, a, c, a), records.format(b, b, b, b), "", "",
                 f"identifier {b} renames {a} at rank.1/stdout line 1 (other) and {c} at rank.1/stdout line 3"),
                ("renamed on one stream, kept on a line equal in both runs", records.format(a, a, c, a),
                 records.format(b, b, c, b), f"seen={a}\n", f"seen={a}\n",
                 f"identifier {a} is {b} at rank.1/stdout line 1 (other) and {a} at rank.1/stderr line 1"),
                ("renamed on one line, kept beside it", records.format(a, a, c, a), records.format(b, a, c, a), "", "",
                 f"identifier {a} is {b} at rank.1/stdout line 1 (other) and {a} at rank.1/stdout line 2")):
            with self.subTest(name):
                rc, out = self.identifiers(base, new, base_more, new_more)
                self.assertEqual(rc, 1, out)
                self.assertIn("decks/b: DIFFERS\n  " + message, out)

    def test_each_log_family_is_compared(self):
        for old, new, family in (("interface_area=1.5", "interface_area=1.25", "R1.9"),
                                 ("newton_iterations=3", "newton_iterations=4", "transient_solve"),
                                 ("form=velocity", "form=pressure", "manifest"),
                                 ("(12 ms)", "(12 ms) extra", "other")):
            with self.subTest(family=family):
                self.setUp()
                self.edit("decks/b/rank_output/1/rank.0/stdout", old, new)
                rc, out = self.compare()
                self.assertEqual(rc, 1)
                self.assertIn(f"rank.0/stdout {family} line", out)
                self.tearDown()

    def test_a_stderr_record_outside_the_timing_block_is_compared(self):
        self.edit("decks/a/rank_output/1/rank.0/stderr", "step=1\n", "step=2\n")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("rank.0/stderr S8.cut_context_refresh_miss line 1", out)

    def test_a_timing_block_masks_only_its_durations_and_shares(self):
        for old, new in (("1.5e-10 after", "1.6e-10 after"), ("after 3 iterations", "after 4 iterations")):
            with self.subTest(changed=new):
                self.setUp()
                self.edit("decks/a/rank_output/1/rank.0/stderr", old, new)
                rc, out = self.compare()
                self.assertEqual(rc, 1)
                self.assertIn("rank.0/stderr other line", out)
                self.assertIn(new, out)
                self.tearDown()

    def test_the_line_number_of_a_source_coordinate_is_not_compared(self):
        # Code moved: the exception and the failed test print other line numbers.
        self.write(self.base / "decks/b/rank_output/1/rank.1/stderr", FAILURE_R1 + TEST_FAILURE)
        self.write(self.new / "decks/b/rank_output/1/rank.1/stderr",
                   FAILURE_R1.replace("TimeLoop.cpp:5026", "TimeLoop.cpp:5031") +
                   TEST_FAILURE.replace(".cpp:412:", ".cpp:418:"))
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        # The path, the file, the function and the message stay compared.
        for old, new in (("TimeStepping/TimeLoop.cpp:5031", "Systems/TimeLoop.cpp:5031"),
                         ("TimeLoop.cpp:5031", "StepController.cpp:5031"),
                         ("in run()", "in step()"),
                         ("did not converge", "diverged"),
                         ("test_OpenVesselExamples.cpp:418", "test_ApplicationDriver.cpp:418")):
            with self.subTest(changed=new):
                self.edit("decks/b/rank_output/1/rank.1/stderr", old, new)
                rc, out = self.compare()
                self.assertEqual(rc, 1)
                self.assertIn("rank.1/stderr other line", out)
                self.assertIn(new.split(":")[0], out)
                self.edit("decks/b/rank_output/1/rank.1/stderr", new, old)

    def test_the_host_core_counts_of_the_threading_line_are_not_compared(self):
        # The base ran on a host with 16 cores, the new run on one with 18: a rank's stream and a merged log.
        for side, cores in ((self.base, 16), (self.new, 18)):
            self.write(side / "decks/b/rank_output/1/rank.1/stderr", THREADING.format(cores=cores))
            self.write(side / "merged/stdout.log", THREADING.format(cores=cores) + STDOUT_R1)
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("identical=3/3", out)
        # The mask reaches those two counts and nothing else of the line.
        line = THREADING.format(cores=18).rstrip("\n")
        self.assertEqual(compare_run_outputs.normalized([line]), [line.replace("=18", "=<host>")])
        # Another value of the run is still reported beside the masked counts.
        self.edit("decks/b/rank_output/1/rank.0/stdout", "newton_iterations=3", "newton_iterations=4")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("decks/b: DIFFERS\n  rank.0/stdout transient_solve line 1 of 1/1", out)
        self.assertNotIn("rank.1/stderr", out)
        self.edit("decks/b/rank_output/1/rank.0/stdout", "newton_iterations=4", "newton_iterations=3")
        # Every other value of that line, and the same counts on any other line, stay compared.
        for name, base_line, new_line in (
                ("rank count", THREADING, THREADING.replace("ranks=2", "ranks=4")),
                ("thread count", THREADING, THREADING.replace("threads/rank=1", "threads/rank=2")),
                ("another label", *[THREADING.replace("Threading:", "Hardware:")] * 2),
                ("a rank prefix", *["[R1] " + THREADING] * 2),
                ("text after the counts", *[THREADING.replace(")\n", ") per node\n")] * 2)):
            with self.subTest(name):
                self.write(self.base / "decks/b/rank_output/1/rank.1/stderr", base_line.format(cores=16))
                self.write(self.new / "decks/b/rank_output/1/rank.1/stderr", new_line.format(cores=18))
                rc, out = self.compare()
                self.assertEqual(rc, 1, out)
                self.assertIn("decks/b: DIFFERS\n  rank.1/stderr other line 1 of 1/1", out)
                self.assertIn("identical=2/3", out)

    def aborted(self, side: Path, rank, rank1_stderr: str, errorcode=1):
        """decks/a of @p side as a 2-rank run that ended when rank @p rank called MPI_Abort (no notice when None),
        with rank 1's stderr @p rank1_stderr; the launcher's stderr is the harness's file launch.err."""
        self.write(side / "decks/a/rank_output/1/rank.1/stderr", rank1_stderr)
        self.write(side / "decks/a/harness/launch.err", "" if rank is None else abort_notice(rank, errorcode))

    def test_a_stream_an_abort_cut_short_is_compared_up_to_the_cut(self):
        launcher = ("--launcher-log", "harness/launch.err")
        self.aborted(self.base, 0, FAILURE_R1)
        self.aborted(self.new, 0, CUT_FAILURE_R1)
        # The notice is read only from the launcher logs: without them the cut is a difference.
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("rank.1/stderr other line 1 of 4/1", out)
        rc, out = self.compare(*launcher)
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/a: identical\n  rank.1/stderr: compared up to where the abort cut it in the new run "
                      "(4 lines in the base, 1 in the new run)\n", out)
        self.assertIn("abort_cut_streams=1", out)
        # A merged stderr.log (a runner's capture of its launcher) is a launcher log without --launcher-log.
        for side in (self.base, self.new):
            (side / "decks/a/harness/launch.err").rename(side / "decks/a/stderr.log")
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("abort_cut_streams=1", out)
        # (base aborter, new aborter, base rank 1 stderr, new rank 1 stderr, base and new error code, rc, report)
        cases = (
            # Which rank calls MPI_Abort first changes from run to run (gate job 1607 against the F0.7 baseline).
            ("rank 1 aborted in the base, rank 0 in the new run", 1, 0, FAILURE_R1, CUT_FAILURE_R1, 1, 1, 0,
             "rank.1/stderr: compared up to where the abort cut it in the new run"),
            ("the base run cut", 0, 0, FAILURE_R1[:150], FAILURE_R1, 1, 1, 0,
             "rank.1/stderr: compared up to where the abort cut it in the base run (2 lines in the base, 4"),
            ("killed before it wrote", 0, 0, FAILURE_R1, "", 1, 1, 0, "(4 lines in the base, 0 in the new run)"),
            ("no notice in the new run", 0, None, FAILURE_R1, CUT_FAILURE_R1, 1, 1, 1, "rank.1/stderr other line 1"),
            ("the aborting rank's own stream", 1, 1, FAILURE_R1, CUT_FAILURE_R1, 1, 1, 1,
             "rank.1/stderr other line 1"),
            ("another error code", 0, 0, FAILURE_R1, CUT_FAILURE_R1, 1, 2, 1, "rank.1/stderr other line 1"),
            ("a changed line before the cut", 0, 0, FAILURE_R1, FAILURE_R1.replace("in run()", "in step()")[:200],
             1, 1, 1, "rank.1/stderr other line 2"),
            ("not the beginning of the line", 0, 0, FAILURE_R1, "[svMultiPhysics] ERROR: New OOP solver diverged",
             1, 1, 1, "rank.1/stderr other line 1"),
        )
        for name, base_rank, new_rank, base_text, new_text, base_code, new_code, expected, report in cases:
            with self.subTest(name):
                self.tearDown()
                self.setUp()
                self.aborted(self.base, base_rank, base_text, base_code)
                self.aborted(self.new, new_rank, new_text, new_code)
                rc, out = self.compare(*launcher)
                self.assertEqual(rc, expected, out)
                self.assertIn(report, out)
                self.assertEqual("abort_cut_streams=1" in out, expected == 0, out)
        # Rank 0 cut in the new run, where rank 1 aborted: compared up to the cut while rank 1 is the same in both
        # runs, a difference when rank 1 is cut in the base run too (the end of the run is compared nowhere).
        for name, base_rank1, expected in (("rank 1 the same in both runs", FAILURE_R1, 0),
                                           ("rank 1 cut in the base run", CUT_FAILURE_R1, 1)):
            with self.subTest(name):
                self.tearDown()
                self.setUp()
                self.aborted(self.base, 0, base_rank1)
                self.aborted(self.new, 1, FAILURE_R1)
                self.write(self.new / "decks/a/rank_output/1/rank.0/stderr",
                           "".join(STDERR_R0.splitlines(True)[:2]))
                rc, out = self.compare(*launcher)
                self.assertEqual(rc, expected, out)
                if expected == 0:
                    self.assertIn("rank.0/stderr: compared up to where the abort cut it in the new run (9 lines in "
                                  "the base, 2 in the new run)", out)
                else:
                    self.assertIn("rank.0/stderr other line", out)
                    self.assertIn("rank.1/stderr other line", out)

    def test_an_abort_cut_is_judged_within_the_tolerance(self):
        launcher = ("--launcher-log", "harness/launch.err")
        # Round-off on every rank, rank 1's stderr cut in the new run where rank 0 aborted: rank 0's streams agree
        # within the tolerance, so they compare the end of the run, and the cut stream is compared up to the cut.
        self.aborted(self.base, 0, FAILURE_R1)
        self.aborted(self.new, 0, CUT_FAILURE_R1)
        for rank in (0, 1):
            self.edit(f"decks/a/rank_output/1/rank.{rank}/stdout", "value=0.25", "value=0.25000000000000006")
        rc, out = self.compare(*launcher)
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/a: within the tolerance\n  rank.1/stderr: compared up to where the abort cut it in the "
                      "new run (4 lines in the base, 1 in the new run)\n", out)
        self.assertIn("decks/a rank.0/stdout: 1 value inside the tolerance, largest relative difference 2.22e-16 at "
                      "line 1 (R2.6): base 0.25 new 0.25000000000000006\n", out)
        self.assertIn("decks/a rank.1/stdout: 1 value inside the tolerance", out)
        self.assertIn("abort_cut_streams=1", out)
        # --exact: no rank's streams are the same in both runs, so the cut stream is compared whole.
        rc, out = self.compare(*launcher, "--exact")
        self.assertEqual(rc, 1, out)
        self.assertIn("rank.1/stderr other line 1 of 4/1", out)
        self.assertNotIn("abort_cut_streams", out)
        # Beyond the tolerance on rank 0, the end of the run is compared nowhere: the cut stream is compared whole.
        self.edit("decks/a/rank_output/1/rank.0/stdout", "value=0.25000000000000006", "value=0.26")
        rc, out = self.compare(*launcher)
        self.assertEqual(rc, 1, out)
        self.assertIn("rank.0/stdout R2.6 line 1 of 1/1", out)
        self.assertIn("rank.1/stderr other line 1 of 4/1", out)
        self.assertNotIn("abort_cut_streams", out)
        # The cut line: its complete pieces agree within the tolerance, the piece the cut stopped in (a word, a
        # number) begins the base run's text there.  (new rank 1 stderr, rc, report, listing)
        base_text = "[svMultiPhysics] residual A=1.5 B=3.5\n[svMultiPhysics] next line\n"
        cut = ("rank.1/stderr: compared up to where the abort cut it in the new run (2 lines in the base, 1 in the "
               "new run)")
        listed = ("decks/a rank.1/stderr: 1 value inside the tolerance, largest relative difference 6.66e-15 at line 1 "
                  "(cut): base 1.5 new 1.50000000000001\n")
        for name, new_text, expected, report, listing in (
                ("cut in a word", "[svMultiPhysics] residual A=1.50000000000001 B", 0, cut, listed),
                ("cut in a number", "[svMultiPhysics] residual A=1.50000000000001 B=3.", 0, cut, listed),
                ("cut after a number", "[svMultiPhysics] residual A=1.50000000000001", 0, cut, listed),
                ("cut in a word, no number before it", "[svMultiPhysics] resid", 0, cut, None),
                ("a number beyond the tolerance before the cut", "[svMultiPhysics] residual A=1.6 B", 1,
                 "rank.1/stderr other line 1 of 2/1, column 29 (beyond the tolerance: base 1.5 new 1.6", None),
                ("a word changed before the cut", "[svMultiPhysics] residual A=1.50000000000001 C", 1,
                 "rank.1/stderr other line 1 of 2/1", None),
                ("a number that does not begin the base run's", "[svMultiPhysics] residual A=1.5 B=3.4", 1,
                 "rank.1/stderr other line 1 of 2/1, column 35 (beyond the tolerance: base 3.5 new 3.4", None)):
            with self.subTest(name):
                self.tearDown()
                self.setUp()
                self.aborted(self.base, 0, base_text)
                self.aborted(self.new, 0, new_text)
                rc, out = self.compare(*launcher)
                self.assertEqual(rc, expected, out)
                self.assertIn(report, out)
                self.assertEqual("abort_cut_streams=1" in out, expected == 0, out)
                if listing is not None:
                    self.assertIn(listing, out)
                # --exact asks for a byte prefix: only a cut line that is one agrees.
                rc, out = self.compare(*launcher, "--exact")
                self.assertEqual(rc, 0 if base_text.startswith(new_text) else 1, out)

    def test_a_vtk_value_is_compared_by_its_bits_not_its_repacked_value(self):
        # A signalling and a quiet NaN with the same payload in a Float32 array: unpacked into a Python float
        # and packed again, the signalling one can come back quiet, so only the raw bits tell them apart.
        def flags(bits):
            return [("Flag", "Float32", 1, struct.pack("<2I", 0x3F800000, bits))]
        (self.base / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.0], extra=flags(0x7F800001)))
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.0], extra=flags(0x7FC00001)))
        rc, out = self.compare("--exact")
        self.assertEqual(rc, 1)
        self.assertIn("result_001.vtu: PointData/Flag differs in 1 of 2 values; first at tuple 1 component 0: "
                      "base nan (bits 7f800001) new nan (bits 7fc00001)", out)
        # Two NaNs agree within the tolerance; the difference of their bits is listed.
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/a result_001.vtu: 1 value inside the tolerance, largest relative difference 0.00e+00 at "
                      "PointData/Flag tuple 1 component 0: base nan new nan", out)

    def test_a_vtk_value_is_compared_bitwise(self):
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, -0.0 + 3.0, 4.000000000000001]))
        rc, out = self.compare("--exact")
        self.assertEqual(rc, 1)
        self.assertIn("result_001.vtu: PointData/Velocity differs in 1 of 4 values; first at tuple 1 component 1", out)

    def test_a_signed_zero_in_a_vtk_array_is_a_difference(self):
        (self.base / "decks/a/result_001.vtu").write_bytes(vtu([0.0, 2.0, 3.0, 4.0]))
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([-0.0, 2.0, 3.0, 4.0]))
        rc, out = self.compare("--exact")
        self.assertEqual(rc, 1)
        self.assertIn("first at tuple 0 component 0: base 0.0 new -0.0", out)
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("largest relative difference 0.00e+00 at PointData/Velocity tuple 0 component 0: base 0.0 new "
                      "-0.0", out)

    def test_a_vtk_array_is_compared_within_the_tolerance(self):
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.000000000004], time="0.50000000001"))
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/a: within the tolerance", out)
        self.assertIn("decks/a result_001.vtu: 2 values inside the tolerance, largest relative difference 2.00e-11 at "
                      "FieldData/Time tuple 0 component 0: base 0.5 new 0.50000000001", out)
        self.assertIn("vtk_files=2", out)
        for name, data, message in (
                ("a value beyond the tolerance", vtu([1.0, 2.0, 3.1, 4.000000000004]),
                 "PointData/Velocity differs beyond the tolerance in 1 of 4 values; first at tuple 1 component 0: "
                 "base 3.0 new 3.1 (relative difference 3.2e-02)"),
                ("an ascii value beyond the tolerance", vtu([1.0, 2.0, 3.0, 4.0], time="0.6"),
                 "FieldData/Time differs beyond the tolerance in 1 of 1 values; first at tuple 0 component 0: base "
                 "0.5 new 0.6"),
                ("an integer array", vtu([1.0, 2.0, 3.0, 4.0], ids=(7, 10)),
                 "PointData/GlobalNodeID differs in 1 of 2 values; first at tuple 1 component 0: base 9 new 10"),
                ("an ascii integer array", vtu([1.0, 2.0, 3.0, 4.0], ghost=1),
                 "FieldData/Ghost differs in 1 of 1 values; first at tuple 0 component 0: base 0 new 1"),
                ("the array list", vtu([1.0, 2.0, 3.0, 4.0], extra=[("Flag", "Float64", 1, struct.pack("<2d", 0, 0))]),
                 "differs in its array list"),
                ("outside the arrays", vtu([1.0, 2.0, 3.0, 4.000000000004]).replace(b'version="0.1"',
                                                                                    b'version="0.2"'),
                 "differs outside its data arrays")):
            with self.subTest(name):
                (self.new / "decks/a/result_001.vtu").write_bytes(data)
                rc, out = self.compare()
                self.assertEqual(rc, 1, out)
                self.assertIn("decks/a: DIFFERS\n  result_001.vtu: " + message, out)

    def test_a_text_file_is_compared_line_by_line_within_the_tolerance(self):
        for side, value in ((self.base, "3.513196529949991"), (self.new, "3.5131965299499917")):
            self.write(side / "decks/a/pressure_gauge.csv", f"node_id,pressure\n25,{value}\n")
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("decks/a pressure_gauge.csv: 1 value inside the tolerance, largest relative difference 1.26e-16 "
                      "at line 2: base 3.513196529949991 new 3.5131965299499917", out)
        text = (self.new / "decks/a/pressure_gauge.csv").read_bytes()
        for old, new, message in ((b"node_id", b"node", "line 1 of 3/3, column 5:"),
                                  (b"3.5131965299499917", b"3.6", "line 2 of 3/3, column 4 (beyond the tolerance"),
                                  (b"3.5131965299499917\n", b"3.5131965299499917", "line 3 of 3/2, column 1:"),
                                  (b"\n25,", b"\r\n25,", "line 1 of 3/3, column 17:")):
            with self.subTest(changed=new):
                (self.new / "decks/a/pressure_gauge.csv").write_bytes(text.replace(old, new))
                rc, out = self.compare()
                self.assertEqual(rc, 1, out)
                self.assertIn("decks/a: DIFFERS\n  pressure_gauge.csv: " + message, out)
        (self.new / "decks/a/pressure_gauge.csv").write_bytes(text)
        # A file that is not UTF-8 text is compared byte for byte.
        for side, data in ((self.base, b"\xff\x00\x01"), (self.new, b"\xff\x00\x02")):
            (side / "decks/a/state.bin").write_bytes(data)
        rc, out = self.compare()
        self.assertEqual(rc, 1, out)
        self.assertIn("decks/a: DIFFERS\n  state.bin: bytes differ", out)

    def test_a_vtk_field_data_change_is_named(self):
        (self.new / "decks/b/result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.0], ghost=1))
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("result_001.vtu: FieldData/Ghost differs", out)

    def test_effective_configuration_and_files_on_one_side(self):
        self.edit("decks/a/effective_configuration.json", '"a": 1', '"a": 2')
        self.write(self.new / "decks/b/extra.csv", "1,2\n")
        (self.base / "decks/b/result_001.vtu").rename(self.base / "decks/b/result_002.vtu")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("effective_configuration.json: line 1 of 2/2, column 7 (integers differ: base 1 new 2):", out)
        self.assertIn("extra.csv: only in new", out)
        self.assertIn("result_002.vtu: only in base", out)
        self.assertIn("result_001.vtu: only in new", out)

    def test_cases_on_one_side_and_the_case_filter(self):
        shutil.rmtree(self.new / "decks/b")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("decks/b: only in base", out)
        rc, out = self.compare("--cases", "decks/a")
        self.assertEqual(rc, 0, out)
        self.assertIn("identical=1/1", out)
        rc, out = self.compare("--cases", "decks/c")
        self.assertEqual(rc, 1)
        self.assertIn("no such case", out)

    def test_compressed_logs_and_merged_logs(self):
        path = self.new / "decks/a/rank_output/1/rank.0/stdout"
        with gzip.open(str(path) + ".gz", "wt") as f:
            f.write(path.read_text())
        path.unlink()
        # A merged log (no rank_output/): ranks interleave differently from run to run.
        for side, order in ((self.base, (STDOUT_R0, STDOUT_R1)), (self.new, (STDOUT_R1, STDOUT_R0))):
            d = side / "merged"
            lines = [line for text in order for line in text.splitlines(True)]
            self.write(d / "stdout.log", "".join(sorted(lines, key=lambda x: "[R1]" not in x) if side is self.new
                                                  else lines))
        rc, out = self.compare()
        self.assertEqual(rc, 0, out)
        self.assertIn("identical=3/3", out)
        self.edit("merged/stdout.log", "value=0.25", "value=0.5")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("stdout.log:R", out)

    def test_vtk_arrays_reads_every_section_in_file_order(self):
        path = self.base / "decks/a/result_001.vtu"
        arrays = vtk_arrays(path)
        self.assertEqual([(s, n, t, c, f) for s, n, t, c, f, _ in arrays],
                         [("FieldData", "Ghost", "Int32", 1, "ascii"),
                          ("FieldData", "Time", "Float64", 1, "ascii"),
                          ("PointData", "Velocity", "Float64", 2, "appended"),
                          ("PointData", "GlobalNodeID", "Int64", 1, "appended"),
                          ("Points", "Points", "Float64", 3, "appended")])
        self.assertEqual((arrays[0][5], arrays[1][5]), (b"0", b"0.5"))
        self.assertEqual(struct.unpack("<4d", arrays[2][5]), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(read_vtu(path, ("Velocity",)),
                         {"Velocity": [(1.0, 2.0), (3.0, 4.0)], "GlobalNodeID": [(7,), (9,)]})


if __name__ == "__main__":
    unittest.main()
