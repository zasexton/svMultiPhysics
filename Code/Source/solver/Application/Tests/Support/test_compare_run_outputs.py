#!/usr/bin/env python3
"""Tests of compare_run_outputs.py on synthetic run directories: identical runs pass whatever their host
measurements, and each compared output (a record family, a Transient solve: line, a manifest line, a number
in a timing block other than a duration or its share, a VTK array value by its bits, the effective
configuration, a file or a case on one side only) fails on a one-value change and is named in the report.
A moved source line in a failure text passes while its file, function or message still fail; the host's core
counts in the threading line pass while every other value of that line, and the same counts on any other line,
still fail; a stream an MPI_Abort cut short passes only where both launchers report the same abort, the stream
is not the aborting rank's and another rank's streams are the same in both runs.  Also tests
free_surface_rank_consistency.vtk_arrays, the VTK reader it uses."""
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


def vtu(values, ghost=0, extra=()):
    """A one-piece appended-raw VTU (UInt64 headers) with a FieldData ascii array, two point arrays and points;
    @p extra adds point arrays, each (name, VTK type, components, raw little-endian payload)."""
    arrays = [("PointData", "Velocity", "Float64", 2, struct.pack("<4d", *values)),
              ("PointData", "GlobalNodeID", "Int64", 1, struct.pack("<2q", 7, 9)),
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
            f'NumberOfComponents="1" NumberOfTuples="1" format="ascii">\n {ghost}\n </DataArray></FieldData>'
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
        self.assertIn("harness/command.txt: bytes differ", out.getvalue())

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

    def test_a_record_value_names_its_family(self):
        self.edit("decks/a/rank_output/1/rank.1/stdout", "value=0.25", "value=0.25000000000000006")
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("decks/a: DIFFERS", out)
        self.assertIn("rank.1/stdout R2.6 line 1", out)
        self.assertIn("decks/b: identical", out)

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

    def test_a_vtk_value_is_compared_by_its_bits_not_its_repacked_value(self):
        # A signalling and a quiet NaN with the same payload in a Float32 array: unpacked into a Python float
        # and packed again, the signalling one can come back quiet, so only the raw bits tell them apart.
        def flags(bits):
            return [("Flag", "Float32", 1, struct.pack("<2I", 0x3F800000, bits))]
        (self.base / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.0], extra=flags(0x7F800001)))
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, 3.0, 4.0], extra=flags(0x7FC00001)))
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("result_001.vtu: PointData/Flag differs in 1 of 2 values; first at tuple 1 component 0: "
                      "base nan (bits 7f800001) new nan (bits 7fc00001)", out)

    def test_a_vtk_value_is_compared_bitwise(self):
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([1.0, 2.0, -0.0 + 3.0, 4.000000000000001]))
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("result_001.vtu: PointData/Velocity differs in 1 of 4 values; first at tuple 1 component 1", out)

    def test_a_signed_zero_in_a_vtk_array_is_a_difference(self):
        (self.base / "decks/a/result_001.vtu").write_bytes(vtu([0.0, 2.0, 3.0, 4.0]))
        (self.new / "decks/a/result_001.vtu").write_bytes(vtu([-0.0, 2.0, 3.0, 4.0]))
        rc, out = self.compare()
        self.assertEqual(rc, 1)
        self.assertIn("first at tuple 0 component 0: base 0.0 new -0.0", out)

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
        self.assertIn("effective_configuration.json: bytes differ", out)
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
                          ("PointData", "Velocity", "Float64", 2, "appended"),
                          ("PointData", "GlobalNodeID", "Int64", 1, "appended"),
                          ("Points", "Points", "Float64", 3, "appended")])
        self.assertEqual(arrays[0][5], b"0")
        self.assertEqual(struct.unpack("<4d", arrays[1][5]), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(read_vtu(path, ("Velocity",)),
                         {"Velocity": [(1.0, 2.0), (3.0, 4.0)], "GlobalNodeID": [(7,), (9,)]})


if __name__ == "__main__":
    unittest.main()
