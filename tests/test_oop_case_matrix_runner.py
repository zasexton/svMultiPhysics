#!/usr/bin/env python3
"""tools/run_oop_case_matrix.py reads its Newton totals from the Newton timing
blocks, which the solver prints only under SVMP_ASSEMBLY_TIMING (the runner
sets it).  A log without the blocks has the totals missing, never 0, so the
ratio gates on them fail instead of passing on zeros."""

import importlib.util
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_oop_case_matrix_under_test",
                                               REPOSITORY / "tools" / "run_oop_case_matrix.py")
matrix = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = matrix
_spec.loader.exec_module(matrix)

BLOCK = ("+++ NEWTON SOLVER TIMING (rank 0) +++\n"
         "  Total Newton time:      0.500000 s  (2 Newton iters, 3 assemblies, 40 linear iters)\n")


def parsed(tmp_path, stderr):
    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout_path.write_text("")
    stderr_path.write_text(stderr)
    return matrix.parse_solver_logs(stdout_path, stderr_path)


def test_newton_totals_are_missing_without_newton_timing_blocks(tmp_path):
    totals = parsed(tmp_path, "")
    assert totals["newton_timing_count"] == 0
    for key in ("newton_time_sum_s", "total_newton_iters", "total_assemblies", "total_linear_iters"):
        assert totals[key] is None, key
    failures = []
    matrix.compare_ratio_gate(failures=failures, metric_name="total linear iterations",
                              actual=matrix.numeric_metric(totals, ("total_linear_iters",)),
                              baseline=40.0, max_ratio=1.1)
    assert failures == ["missing current total linear iterations for baseline comparison"]


def test_newton_totals_sum_the_blocks(tmp_path):
    totals = parsed(tmp_path, BLOCK + BLOCK)
    assert totals["newton_timing_count"] == 2
    assert (totals["total_newton_iters"], totals["total_assemblies"], totals["total_linear_iters"]) == (4, 6, 80)
    assert totals["newton_time_sum_s"] == 1.0


def test_the_runner_sets_the_timing_gate_in_the_solver_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("SVMP_ASSEMBLY_TIMING", raising=False)
    out = tmp_path / "env.txt"
    returncode, timed_out, _ = matrix.run_solver(
        cmd=[sys.executable, "-c",
             "import os, sys; open(sys.argv[1], 'w').write(os.environ.get('SVMP_ASSEMBLY_TIMING', ''))",
             str(out)],
        cwd=tmp_path, stdout_path=tmp_path / "stdout.txt", stderr_path=tmp_path / "stderr.txt",
        timeout_seconds=60.0, extra_env={})
    assert (returncode, timed_out) == (0, False)
    assert out.read_text() == "1"
