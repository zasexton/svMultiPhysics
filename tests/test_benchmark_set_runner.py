#!/usr/bin/env python3
"""Self-test of the benchmark-set mode of the open-vessel probe runner.

tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/run_validation_matrix.py
renders, runs, verifies and reports the cases of a set file such as
tests/cases/fluid/free_surface_benchmarks/benchmark_sets.json.  These checks use
stub generators, a stub launcher and canned results (standard library only, no
solver), so they run under CTest and under pytest alike.  One check covers the
probe mode's step-history summary.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import stat
import sys
import tempfile
import textwrap
import unittest
import unittest.mock
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
RUNNER = REPOSITORY / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/run_validation_matrix.py"
SET_FILE = REPOSITORY / "tests/cases/fluid/free_surface_benchmarks/benchmark_sets.json"
TRAINING_FILE = REPOSITORY / "tools/ltopgo_training_set.json"

_spec = importlib.util.spec_from_file_location("run_validation_matrix_under_test", RUNNER)
rvm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rvm
_spec.loader.exec_module(rvm)

GA_LINE = "<Spectral_radius_of_infinite_time_step>0.50</Spectral_radius_of_infinite_time_step>"
STUB_GENERATOR = textwrap.dedent("""\
    import argparse, json, pathlib
    p = argparse.ArgumentParser()
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--output-dir", type=pathlib.Path, required=True)
    p.add_argument("--max-steps", type=int)
    a = p.parse_args()
    steps = min(50, a.max_steps or 50)
    (a.output_dir / "solver.xml").write_text(
        "<s>\\n  <Number_of_time_steps>%d</Number_of_time_steps>\\n"
        "  <Spectral_radius_of_infinite_time_step>0.50</Spectral_radius_of_infinite_time_step>\\n</s>\\n" % steps)
    (a.output_dir / "case.json").write_text(json.dumps({"level": a.level}))
    print("rendered level", a.level)
    """)
STUB_COPY_GENERATOR = textwrap.dedent("""\
    import sys, pathlib
    n = sys.argv[sys.argv.index("--nx") + 1]
    pathlib.Path("solver.xml").write_text(
        "<s><Number_of_time_steps>240</Number_of_time_steps><nx>%s</nx></s>" % n)
    """)
STUB_FS16_MATRIX = textwrap.dedent("""\
    def matrix_specs(meshes, quick):
        specs = []
        for n in meshes:
            specs.append({"name": "sessile_theta90_n%d" % n, "kind": "static_sessile",
                          "args": ["--case", "sessile2d", "--synthetic-nx", n]})
        return specs
    """)
STUB_VERIFIER = textwrap.dedent("""\
    import json, pathlib, sys
    args = sys.argv[1:]
    out = pathlib.Path(args[args.index("--json") + 1])
    runs = [a for a in args[:args.index("--json")] if not a.startswith("--")]
    values = {"lowres": 0.004, "highres": 0.001}
    document = {"groups": [{"runs": [{"run": r, "error": values[pathlib.Path(r).name]} for r in runs],
                            "criteria": [{"id": "error", "passed": False}]}], "passed": False}
    out.write_text(json.dumps(document))
    print("stub verifier")
    sys.exit(1)
    """)


def write_executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class BenchmarkSetFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = self.root / "source"
        bench = self.source / "tests/cases/fluid/free_surface_benchmarks/stub"
        bench.mkdir(parents=True)
        (bench / "generate_case.py").write_text(STUB_GENERATOR)
        copied = self.source / "tests/cases/fluid/stub_copy"
        copied.mkdir(parents=True)
        (copied / "generate_case.py").write_text(STUB_COPY_GENERATOR)
        (copied / "readme.txt").write_text("not copied with copy_only")
        (copied / "keep.txt").write_text("copied")
        fs16_dir = self.source / "tests/cases/fluid/open_vessel_free_surface"
        fs16_dir.mkdir(parents=True)
        (fs16_dir / "run_fs16_physical_matrix.py").write_text(STUB_FS16_MATRIX)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        write_executable(self.bin / "svmultiphysics", "#!/bin/sh\necho solver ran with \"$@\"\n")
        # A launcher that drops "-n <ranks>" and runs the rest, as mpiexec would on one rank.
        self.launcher = write_executable(self.root / "launch.sh", textwrap.dedent("""\
            #!/bin/sh
            while [ "$1" != "-n" ]; do shift; done
            shift 2
            exec "$@"
            """))
        self.out = self.root / "out"
        # A module-level cache keyed by name would hand one test's stub to the next.
        sys.modules.pop("fs16_physical_matrix", None)

    def tearDown(self) -> None:
        sys.modules.pop("fs16_physical_matrix", None)
        self._tmp.cleanup()

    def write_stub_deck(self) -> str:
        """A copied case whose deck has a GeneralSimulationParameters block."""
        deck = ("<svMultiPhysicsFile>\n  <GeneralSimulationParameters>\n"
                "    <Use_new_OOP_solver>true</Use_new_OOP_solver>\n"
                "    <Number_of_time_steps>40</Number_of_time_steps>\n"
                "  </GeneralSimulationParameters>\n</svMultiPhysicsFile>\n")
        case = self.source / "tests/cases/fluid/stub_deck"
        case.mkdir(parents=True, exist_ok=True)
        (case / "solver.xml").write_text(deck)
        return deck

    def context(self, data: dict) -> "rvm.SetContext":
        data = {"format": rvm.BENCHMARK_SET_FORMAT, "edits": {}, "studies": {}, "sets": {}, **data}
        path = self.root / "sets.json"
        path.write_text(json.dumps(data))
        return rvm.SetContext(data=rvm.load_benchmark_sets(path), source_root=self.source,
                              own_root=rvm.ROOT, python=sys.executable, launcher=str(self.launcher),
                              launcher_preflags=())


class RenderTests(BenchmarkSetFixture):
    def test_generator_case_applies_named_and_inline_edits_and_the_step_cap(self) -> None:
        ctx = self.context({
            "edits": {"backward_euler": [[GA_LINE.replace(".", r"\."), "<Scheme>BackwardEuler</Scheme>"]]},
            "cases": {"lowres": {"kind": "solver", "generator": "stub", "args": ["--level", "8"],
                                 "edits": ["backward_euler", ["<s>", "<s mark=\"1\">"]], "steps": 20}}})
        case = rvm.render_set_case(ctx, self.out, "lowres")
        deck = (self.out / "lowres/solver.xml").read_text()
        self.assertIn("<Scheme>BackwardEuler</Scheme>", deck)
        self.assertIn('<s mark="1">', deck)
        self.assertEqual(case["steps"], 20)
        self.assertEqual(json.loads((self.out / "lowres/run.json").read_text())["steps"], 20)
        self.assertIn("--max-steps 20", (self.out / "lowres/generator.txt").read_text())

    def test_an_edit_that_does_not_match_exactly_once_is_refused(self) -> None:
        ctx = self.context({"cases": {"lowres": {"kind": "solver", "generator": "stub", "args": ["--level", "8"],
                                                 "edits": [["Absent_key", "x"]]}}})
        with self.assertRaisesRegex(RuntimeError, "matched 0 times"):
            rvm.render_set_case(ctx, self.out, "lowres")

    def test_copied_case_runs_its_own_generator_in_place_and_takes_the_step_cap(self) -> None:
        ctx = self.context({"cases": {"copied": {"kind": "solver", "copy": "stub_copy",
                                                 "copy_only": ["generate_case.py", "keep.txt"],
                                                 "generate": ["--nx", "32"], "steps": 10}}})
        case = rvm.render_set_case(ctx, self.out, "copied")
        deck = (self.out / "copied/solver.xml").read_text()
        self.assertIn("<nx>32</nx>", deck)
        self.assertEqual(case["steps"], 10)
        self.assertTrue((self.out / "copied/keep.txt").is_file())
        self.assertFalse((self.out / "copied/readme.txt").exists())

    def test_fs16_case_takes_the_spec_of_its_own_mesh_and_its_extra_arguments(self) -> None:
        ctx = self.context({"cases": {"positive": {
            "kind": "fs16", "spec": "sessile_theta90_n32", "mesh": 32,
            "extra_args": ["--level-set-active-domain", "LevelSetPositive"]}}})
        case = rvm.render_set_case(ctx, self.out, "positive")
        self.assertEqual(case["args"], ["--case", "sessile2d", "--synthetic-nx", "32",
                                        "--level-set-active-domain", "LevelSetPositive"])
        self.assertEqual(case["matrix_kind"], "static_sessile")

    def test_set_file_references_are_checked(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown cases"):
            self.context({"cases": {}, "studies": {"s": {"kind": "returncode", "cases": ["missing"]}}})
        with self.assertRaisesRegex(ValueError, "unknown edit"):
            self.context({"cases": {"c": {"kind": "solver", "generator": "stub", "edits": ["missing"]}}})
        with self.assertRaisesRegex(ValueError, "unknown kind"):
            self.context({"cases": {"c": {"kind": "elsewhere"}}})
        for case in ({"kind": "solver", "copy": "stub_deck", "threads": 0},
                     {"kind": "solver", "copy": "stub_deck", "threads": "2"},
                     {"kind": "fs16", "args": [], "threads": 2}):
            with self.assertRaisesRegex(ValueError, "threads must be a positive integer of a solver case"):
                self.context({"cases": {"c": case}})

    def test_a_threaded_case_states_its_assembly_threads_in_the_deck(self) -> None:
        deck = self.write_stub_deck()
        ctx = self.context({"cases": {"threaded": {"kind": "solver", "copy": "stub_deck", "threads": 3},
                                      "serial": {"kind": "solver", "copy": "stub_deck"}}})
        case = rvm.render_set_case(ctx, self.out, "threaded")
        self.assertEqual(case["threads"], 3)
        self.assertEqual((self.out / "threaded/solver.xml").read_text(), deck.replace(
            "  <GeneralSimulationParameters>\n",
            "  <GeneralSimulationParameters>\n    <Assembly_threads>3</Assembly_threads>\n"))
        self.assertEqual(json.loads((self.out / "threaded/run.json").read_text())["threads"], 3)
        # One thread, the default, leaves the deck as the case renders it.
        rvm.render_set_case(ctx, self.out, "serial")
        self.assertEqual((self.out / "serial/solver.xml").read_text(), deck)
        # The render option replaces each case's count: one thread renders the threaded case
        # unchanged, and a count replaces a value the deck already states.
        self.assertEqual(rvm.render_set_case(ctx, self.out, "threaded", threads=1)["threads"], 1)
        self.assertEqual((self.out / "threaded/solver.xml").read_text(), deck)
        rvm.render_set_case(ctx, self.out, "serial", threads=4)
        self.assertEqual(rvm.set_deck_assembly_threads((self.out / "serial/solver.xml").read_text(), 2),
                         deck.replace("  <GeneralSimulationParameters>\n",
                                      "  <GeneralSimulationParameters>\n    <Assembly_threads>2</Assembly_threads>\n"))

    def test_a_deck_without_general_parameters_cannot_take_threads(self) -> None:
        ctx = self.context({"cases": {"lowres": {"kind": "solver", "generator": "stub", "args": ["--level", "8"],
                                                 "threads": 2}}})
        with self.assertRaisesRegex(RuntimeError, "no single GeneralSimulationParameters"):
            rvm.render_set_case(ctx, self.out, "lowres")


class RunTests(BenchmarkSetFixture):
    def test_solver_and_script_cases_run_packed_and_record_their_outcomes(self) -> None:
        ctx = self.context({"cases": {
            "lowres": {"kind": "solver", "generator": "stub", "args": ["--level", "8"], "ranks": 2},
            "marker": {"kind": "script", "cwd": "case_dir", "command": [
                "{python}", "-c", "import pathlib; pathlib.Path('ranks.txt').write_text('{ranks}')"]}}})
        for case_id in ("lowres", "marker"):
            rvm.render_set_case(ctx, self.out, case_id)
        self.assertEqual(rvm.run_set_cases(ctx, self.out, ["lowres", "marker"], self.bin, 4, 60.0), 0)
        with gzip.open(self.out / "lowres/solver_run.log.gz", "rt") as log:
            self.assertIn("solver ran with solver.xml", log.read())
        self.assertEqual((self.out / "marker/ranks.txt").read_text(), "1")
        runs = {item["id"]: item for item in json.loads((self.out / "runs.json").read_text())}
        self.assertEqual({runs["lowres"]["rc"], runs["marker"]["rc"]}, {0})
        # A later run of one case keeps the other's record.
        self.assertEqual(rvm.run_set_cases(ctx, self.out, ["marker"], self.bin, 4, 60.0), 0)
        self.assertEqual(sorted(item["id"] for item in json.loads((self.out / "runs.json").read_text())),
                         ["lowres", "marker"])

    def test_a_threaded_case_holds_ranks_times_threads_slots_and_one_openmp_thread(self) -> None:
        self.assertEqual(rvm.set_case_slots({"ranks": 2, "threads": 3}, 8), 6)
        self.assertEqual(rvm.set_case_slots({"ranks": 4, "threads": 3}, 8), 8)
        self.assertEqual(rvm.set_case_slots({"ranks": 2}, 8), 2)
        self.assertEqual(rvm.set_case_slots({"ranks": 1, "threads": 4, "slots": 2}, 8), 2)
        self.write_stub_deck()
        write_executable(self.bin / "svmultiphysics", "#!/bin/sh\necho openmp=$OMP_NUM_THREADS\n")
        ctx = self.context({"cases": {"threaded": {"kind": "solver", "copy": "stub_deck", "threads": 2},
                                      "serial": {"kind": "solver", "copy": "stub_deck"}}})
        for case_id in ("threaded", "serial"):
            rvm.render_set_case(ctx, self.out, case_id)
        # A caller's OpenMP count reaches a one-thread case; a threaded case runs with one OpenMP thread.
        with unittest.mock.patch.dict(rvm.os.environ, {"OMP_NUM_THREADS": "4"}):
            self.assertEqual(rvm.run_set_cases(ctx, self.out, ["threaded", "serial"], self.bin, 4, 60.0), 0)
        for case_id, openmp in (("threaded", "1"), ("serial", "4")):
            with gzip.open(self.out / case_id / "solver_run.log.gz", "rt") as log:
                self.assertEqual(log.read(), f"openmp={openmp}\n")
        runs = {item["id"]: item for item in json.loads((self.out / "runs.json").read_text())}
        self.assertEqual((runs["threaded"]["threads"], runs["serial"]["threads"]), (2, 1))

    def test_clean_slurm_env_drops_the_scheduler_variables(self) -> None:
        env = {"SLURM_JOB_ID": "1", "PMI_RANK": "0", "PMIX_NAMESPACE": "x", "PATH": "/bin"}
        self.assertEqual(rvm.without_slurm_environment(env), {"PATH": "/bin"})


class VerifyAndReportTests(BenchmarkSetFixture):
    def study_context(self) -> "rvm.SetContext":
        verifier = self.root / "stub_verifier.py"
        verifier.write_text(STUB_VERIFIER)
        return self.context({
            "cases": {"lowres": {"kind": "script", "command": ["true"]},
                      "highres": {"kind": "script", "command": ["true"]}},
            "studies": {"refinement": {"kind": "commands", "cases": ["lowres", "highres"], "gate": "G0",
                                       "commands": [["{python}", str(verifier), "{cases}", "--json", "{json}"]],
                                       "metrics": {"error": {"limit": 0.003, "relation": "abs_le"}}},
                        "checked": {"kind": "returncode", "cases": ["lowres"], "gate": "G0"}},
            "sets": {"gate": ["refinement", "checked"]}})

    def test_a_study_reads_its_cases_together_and_judges_each_run(self) -> None:
        ctx = self.study_context()
        for case_id in ("lowres", "highres"):
            (self.out / case_id).mkdir(parents=True)
        (self.out / "runs.json").write_text(json.dumps([{"id": "lowres", "rc": 0}, {"id": "highres", "rc": 0}]))
        result = rvm.verify_set_study(ctx, self.out, "refinement")
        self.assertEqual(result["returncodes"], [1])
        self.assertFalse(result["verifier_passed"])
        rows = {row["case"]: row for row in result["rows"]}
        self.assertEqual(rows["lowres"]["value"], 0.004)
        self.assertFalse(rows["lowres"]["passed"])
        self.assertTrue(rows["highres"]["passed"])
        self.assertEqual(result["criteria"][0]["id"], "error")
        self.assertTrue(rvm.verify_set_study(ctx, self.out, "checked")["verifier_passed"])

    def test_report_writes_the_baseline_and_judges_a_later_gate_against_it(self) -> None:
        ctx = self.study_context()
        for case_id in ("lowres", "highres"):
            (self.out / case_id).mkdir(parents=True)
        (self.out / "runs.json").write_text(json.dumps([{"id": "lowres", "rc": 0}, {"id": "highres", "rc": 0}]))
        for study_id in ("refinement", "checked"):
            rvm.verify_set_study(ctx, self.out, study_id)
        rvm.report_set(ctx, self.out, ["refinement", "checked"], None, None, "gate")
        baseline = json.loads((self.out / "gate_baseline.json").read_text())
        entry = baseline["entries"]["refinement/highres/error"]
        self.assertEqual((entry["value"], entry["limit"], entry["gate"]), (0.001, 0.003, "G0"))
        # The same values judged against that baseline: every row within the limit passes,
        # the row outside its limit fails.
        rvm.report_set(ctx, self.out, ["refinement", "checked"], None, self.out / "gate_baseline.json", "gate")
        drift = json.loads((self.out / "report.json").read_text())["drift"]
        self.assertEqual(drift["refinement/highres/error"]["verdict"], "PASS")
        self.assertEqual(drift["refinement/lowres/error"]["verdict"], "FAIL")

    def test_drift_rule(self) -> None:
        baseline = {"value": 1.0e-3, "band_limit": 1.0e-2}
        row = lambda value, passed=True: {"value": value, "passed": passed}  # noqa: E731
        self.assertEqual(rvm.drift_verdict(row(1.05e-3), baseline)["verdict"], "PASS")
        # The band is the larger of 10% of the baseline and 1% of the limit.
        self.assertEqual(rvm.drift_verdict(row(1.09e-3), {"value": 1.0e-3, "band_limit": None})["verdict"], "PASS")
        self.assertEqual(rvm.drift_verdict(row(1.2e-3), {"value": 1.0e-3, "band_limit": None})["verdict"], "DRIFT")
        self.assertEqual(rvm.drift_verdict(row(1.2e-3), {"value": 1.0e-3, "band_limit": 5.0e-2})["verdict"], "PASS")
        self.assertEqual(rvm.drift_verdict(row(2.0e-3), baseline)["verdict"], "DRIFT")
        self.assertEqual(rvm.drift_verdict(row(2.0e-2, passed=False), baseline)["verdict"], "FAIL")
        self.assertEqual(rvm.drift_verdict(row(None), baseline)["verdict"], "FAIL")
        self.assertEqual(rvm.drift_verdict(row(1.0e-3, passed=False), baseline, "FD9")["verdict"], "KNOWN FAIL FD9")
        self.assertEqual(rvm.drift_verdict(row(5.0e-3, passed=False), baseline, "FD9")["verdict"],
                         "DRIFT (KNOWN FAIL FD9)")
        # A known failure whose value is unavailable: still known while the baseline had none,
        # a change when the baseline had one.
        unavailable = {"value": None, "band_limit": 1.0e-2}
        self.assertEqual(rvm.drift_verdict(row(None, passed=None), unavailable, "FD9")["verdict"], "KNOWN FAIL FD9")
        self.assertEqual(rvm.drift_verdict(row(None, passed=None), baseline, "FD9")["verdict"],
                         "DRIFT (KNOWN FAIL FD9)")

    def test_a_known_failure_without_a_value_stays_known_against_its_own_baseline(self) -> None:
        ctx = self.context({"cases": {"flat": {"kind": "script", "command": ["true"]}},
                            "studies": {"refused": {"kind": "returncode", "cases": ["flat"], "gate": "G0"}},
                            "known_failures": {"refused/*": "FV0"}, "sets": {"gate": ["refused"]}})
        (self.out / "verify").mkdir(parents=True)
        (self.out / "verify/refused.json").write_text(json.dumps({
            "study": "refused", "gate": "G0", "verifier_passed": False,
            "rows": [{"case": "flat", "metric": "height_error", "value": None, "limit": 1e-6, "passed": None}]}))
        rvm.report_set(ctx, self.out, ["refused"], None, None, "gate")
        rvm.report_set(ctx, self.out, ["refused"], None, self.out / "gate_baseline.json", "gate")
        drift = json.loads((self.out / "report.json").read_text())["drift"]
        self.assertEqual(drift["refused/flat/height_error"]["verdict"], "KNOWN FAIL FV0")

    def test_pair_check_uses_the_relative_tolerance_and_the_metric_floor(self) -> None:
        ctx = self.context({"cases": {"negative": {"kind": "fs16", "args": []},
                                      "positive": {"kind": "fs16", "args": []}}})
        for case_id, values in (("negative", {"angle": 2.0, "small": 1e-15, "far": 1.0}),
                                ("positive", {"angle": 2.0 + 1e-9, "small": 3e-15, "far": 1.1})):
            (self.out / case_id).mkdir(parents=True)
            (self.out / case_id / "fs16.json").write_text(json.dumps({"probes": [{"passed": True, **values}]}))
        result = rvm.run_study_pair(ctx, self.out, {
            "cases": ["negative", "positive"], "rtol": 1e-8,
            "metrics": [{"name": "angle", "floor": 5e-8}, {"name": "small", "floor": 1e-14}, {"name": "far"}]})
        verdicts = {row["metric"]: row["passed"] for row in result["rows"]}
        self.assertEqual(verdicts, {"angle": True, "small": True, "far": False})

    def test_fs16_rule_is_read_group_by_group_with_the_matrix_functions(self) -> None:
        ctx = self.context({"cases": {}})
        metrics = ("sessile_final_fitted_circle_contact_angle_absolute_error_degrees",
                   "sessile_final_pressure_jump_relative_error",
                   "sessile_final_liquid_area_relative_error", "sessile_final_parasitic_capillary_number")
        cases = []
        runs = []
        for angle, scale in ((60, 0.5), (90, 2.0)):
            for n in (16, 32):
                case_id = f"theta{angle}_n{n}"
                cases.append(case_id)
                case_dir = self.out / case_id
                case_dir.mkdir(parents=True)
                factor = 1.0 if n == 16 else scale
                probe = {"passed": True, **{name: 1e-2 * factor for name in metrics},
                         "benchmark": {"sessile_contact": {"equilibrium_contact_angle_degrees": angle},
                                       "mesh_resolution": {"nx": n}}}
                (case_dir / "fs16.json").write_text(json.dumps({"probes": [probe]}))
                (case_dir / "run.json").write_text(json.dumps({"spec": f"sessile_theta{angle}_n{n}",
                                                               "matrix_kind": "static_sessile"}))
                runs.append({"id": case_id, "rc": 0})
        (self.out / "runs.json").write_text(json.dumps(runs))
        result = rvm.run_study_fs16(ctx, self.out, {
            "cases": cases, "groups": ["static_sessile_theta60", "static_sessile_theta90"],
            "metrics": {metrics[0]: {"limit": 5.0}}, "rate_metrics": list(metrics)})
        self.assertTrue(result["groups"]["static_sessile_theta60"]["passed"])
        self.assertFalse(result["groups"]["static_sessile_theta90"]["passed"])
        self.assertFalse(result["refinement_acceptance"]["passed"])  # the smoke groups are missing
        rows = {row["metric"]: row for row in result["rows"] if row["case"] is None}
        self.assertEqual((rows["group:static_sessile_theta60"]["passed"], rows["group:static_sessile_theta90"]["passed"]),
                         (True, False))
        halving = [row for name, row in rows.items() if name.startswith("rate:static_sessile_theta60/")]
        growing = [row for name, row in rows.items() if name.startswith("rate:static_sessile_theta90/")]
        self.assertEqual((len(halving), len(growing)), (4, 4))
        self.assertTrue(all(abs(row["value"] - 1.0) < 1e-12 and row["passed"] for row in halving))
        self.assertTrue(all(abs(row["value"] + 1.0) < 1e-12 and not row["passed"] for row in growing))

    def test_summary_entries_report_each_matrix_case(self) -> None:
        (self.out / "runner_case/runner").mkdir(parents=True)
        (self.out / "runner_case/runner/summary.json").write_text(json.dumps({
            "outcome": "FAIL", "passed_case_count": 1,
            "results": [{"case_id": "a", "passed": True, "failed_checks": []},
                        {"case_id": "b", "passed": False, "failed_checks": ["initializer"]}]}))
        result = rvm.run_study_summary_json(self.out, {
            "cases": ["runner_case"], "path": "runner/summary.json", "passed_key": "outcome", "passed_value": "PASS",
            "metrics": {"passed_case_count": {}},
            "entries": {"list": "results", "id": "case_id", "passed": "passed", "failed": "failed_checks"}})
        self.assertFalse(result["verifier_passed"])
        rows = {row["case"]: row for row in result["rows"] if row["metric"] == "passed"}
        self.assertTrue(rows["runner_case:a"]["passed"])
        self.assertEqual(rows["runner_case:b"]["failed_checks"], ["initializer"])


class RepositorySetFileTests(unittest.TestCase):
    def test_the_repository_set_file_resolves(self) -> None:
        data = rvm.load_benchmark_sets(SET_FILE)
        self.assertIn("gate", data["sets"])
        self.assertIn("full", data["sets"])
        gates = {data["studies"][study_id].get("gate") for study_id in data["sets"]["gate"]}
        self.assertEqual(gates, {f"G{index}" for index in range(1, 16)})

    def test_fs16_studies_never_hold_two_runs_of_one_spec_and_mesh(self) -> None:
        # refinement_summary groups static runs by angle and sorts them by mesh: a second
        # run at the same mesh (a positive-side run, say) would divide by log(h/h) = 0.
        data = rvm.load_benchmark_sets(SET_FILE)
        for study_id, study in data["studies"].items():
            if study["kind"] != "fs16_refinement" or not study.get("groups"):
                continue
            keys = [(data["cases"][case_id].get("spec"), data["cases"][case_id].get("mesh"))
                    for case_id in study["cases"]]
            self.assertEqual(len(keys), len(set(keys)), study_id)
            self.assertFalse(any(data["cases"][case_id].get("extra_args") for case_id in study["cases"]), study_id)

    def test_the_pgo_training_set_resolves_in_the_repository(self) -> None:
        # tools/build_ltopgo.sh runs every case of the set "training" with the
        # instrumented binaries; each generator, frozen runner and copied case
        # it names must exist in this checkout.
        data = rvm.load_benchmark_sets(TRAINING_FILE)
        cases = rvm.selected_set_cases(data, rvm.selected_set_studies(data, "training", None))
        self.assertEqual(sorted(cases), sorted(data["cases"]))
        fluid = REPOSITORY / "tests/cases/fluid"
        for case_id in cases:
            case = data["cases"][case_id]
            if "generator" in case:
                path = fluid / "free_surface_benchmarks" / case["generator"] / "generate_case.py"
            elif "wp10" in case:
                path = fluid / case["wp10"][0]
            elif "runner" in case:
                path = fluid / case["runner"]
            elif "copy" in case:
                path = fluid / case["copy"] / "solver.xml"
            else:
                self.assertEqual(case["kind"], "gtest", case_id)
                continue
            self.assertTrue(path.is_file(), f"{case_id}: {path}")



class ProbeSummaryTests(unittest.TestCase):
    def test_newton_maxima_are_missing_without_newton_timing_blocks(self) -> None:
        # The Newton timing blocks print only under SVMP_ASSEMBLY_TIMING: a step
        # history without them reports the maxima as not available, never as 0.
        records = [{"step": 1, "dt": 0.1, "time": 0.1}, {"step": 2, "dt": 0.1, "time": 0.2}]
        summary = rvm.summarize_step_history(records)
        self.assertIsNone(summary["max_newton_iterations"])
        self.assertIsNone(summary["max_linear_iterations"])
        records[1]["newton_timing"] = {"newton_iterations": 3, "linear_iterations": 41}
        summary = rvm.summarize_step_history(records)
        self.assertEqual(summary["max_newton_iterations"], 3)
        self.assertEqual(summary["max_linear_iterations"], 41)

if __name__ == "__main__":
    unittest.main(verbosity=2)
