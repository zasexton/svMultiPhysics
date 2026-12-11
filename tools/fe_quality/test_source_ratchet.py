#!/usr/bin/env python3
"""Tests of source_ratchet.py on a small synthetic tree: each ratchet fails when its count rises,
ignores what it must not count, and --record only lowers the baseline. Also tests vocab_census.py --diff
on a synthetic git repository."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scheme_census  # noqa: E402
import source_ratchet  # noqa: E402
import vocab_census  # noqa: E402

FILES = {
    'FE/Core/Types.h': '#pragma once\nusing Real = double;\n',
    'FE/Systems/Stage.h': '#pragma once\n#include "Core/Types.h"\nstruct Stage { Real time; };\n',
    'FE/TimeStepping/Scheme.h': '#pragma once\n#include "Systems/Stage.h"\nenum class SchemeKind { A };\n'
                                'inline Real alpha_f = 0.5;\n',
    'FE/Tests/Unit/test_Stage.cpp': 'double pressure_alpha_f = 1.0;\n',
    'Physics/Formulations/Model/Model.h': '#pragma once\n',
    'Physics/Formulations/Model/Model.cpp': 'double pressure = 1.0;\n',
    'Physics/Formulations/Model/Part/Part.cpp': 'int SchemeKindCount = 1;\n',
    'Application/Core/Driver.cpp': 'const char* name = "GeneralizedAlpha(1stOrder)"; // generalized-alpha name\n',
}


class SourceRatchetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.solver = Path(self.tmp.name) / 'Code' / 'Source' / 'solver'
        for rel, text in FILES.items():
            self.write(rel, text)
        self.baseline = Path(self.tmp.name) / 'baseline.json'
        self.record_from_scratch()

    def record_from_scratch(self):
        """Record the baseline of the current tree, as a new baseline that lists only the folder target."""
        self.baseline.write_text(json.dumps({'folders': {'Physics/Formulations/Model': {'target_files': 1}}}))
        self.assertEqual(self.run_ratchet('--record'), 0)
        self.recorded = json.loads(self.baseline.read_text())

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        path = self.solver / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def append(self, rel, text):
        self.write(rel, (self.solver / rel).read_text() + text)

    def run_ratchet(self, *args):
        self.out, self.err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.err):
            return source_ratchet.main(['--solver', str(self.solver), '--baseline', str(self.baseline), *args])

    def rose_lines(self):
        return [line for line in self.err.getvalue().splitlines() if line.startswith('ROSE ')]

    def test_recorded_counts(self):
        folder = self.recorded['folders']['Physics/Formulations/Model']
        self.assertEqual((folder['files'], folder['subfolders'], folder['target_files']), (3, ['Part'], 1))
        self.assertEqual(folder['top_level_lines'], {'Model.cpp': 1, 'Model.h': 1})
        # Not counted: FE/TimeStepping, FE/Tests, string literals.
        self.assertEqual(self.recorded['scheme'], {'Application': {'comment': {'generalized_alpha': 1}},
                                                   'Physics': {'identifier': {'SchemeKind': 1}}})
        self.assertEqual(self.recorded['vocabulary']['total'], 0)
        graph = self.recorded['include_graph']
        self.assertEqual((graph['dirs_l1']['members'], graph['files']['members']), (0, 0))
        self.assertEqual(self.run_ratchet(), 0)
        self.assertNotIn('fell', self.out.getvalue())

    def test_folder_file_rise_fails(self):
        self.write('Physics/Formulations/Model/Extra.cpp', '')
        self.assertEqual(self.run_ratchet(), 1)
        self.assertIn('folders/Physics/Formulations/Model/files: 4 (recorded 3)', self.err.getvalue())

    def test_new_subfolder_fails_at_equal_file_count(self):
        (self.solver / 'Physics/Formulations/Model/Model.cpp').unlink()
        self.write('Physics/Formulations/Model/New/Model.cpp', 'double pressure = 1.0;\n')
        self.assertEqual(self.run_ratchet(), 1)
        self.assertIn('new subfolder New', self.err.getvalue())

    def test_new_nested_subfolder_fails_at_equal_file_count(self):
        model = self.solver / 'Physics/Formulations/Model'
        self.write('Physics/Formulations/Model/Part/Deeper/Part.cpp', (model / 'Part/Part.cpp').read_text())
        (model / 'Part/Part.cpp').unlink()
        self.assertEqual(self.run_ratchet(), 1)
        err = self.err.getvalue()
        self.assertIn('folders/Physics/Formulations/Model: new subfolder Part/Deeper', err)
        self.assertNotIn('/files:', err)
        self.assertEqual(self.run_ratchet('--record'), 1)

    def test_new_top_level_file_fails_at_equal_file_count(self):
        model = self.solver / 'Physics/Formulations/Model'
        self.write('Physics/Formulations/Model/Part/Other.cpp', '')
        self.record_from_scratch()
        (model / 'Part/Part.cpp').rename(model / 'Moved.cpp')
        before = self.baseline.read_text()
        self.assertEqual(self.run_ratchet(), 1)
        self.assertEqual(self.rose_lines(), ['ROSE folders/Physics/Formulations/Model: new top-level file Moved.cpp'])
        self.assertNotIn('fell', self.out.getvalue())
        self.assertEqual(self.run_ratchet('--record'), 1)
        self.assertEqual(self.baseline.read_text(), before)

    def test_removed_subfolder_falls_and_cannot_return(self):
        # The subfolder's file is deleted, not moved up: a file moved up is a new top-level name, a rise.
        model = self.solver / 'Physics/Formulations/Model'
        (model / 'Part/Part.cpp').unlink()
        (model / 'Part').rmdir()
        self.assertEqual(self.run_ratchet(), 0)
        out = self.out.getvalue()
        self.assertIn('fell folders/Physics/Formulations/Model: subfolder Part removed', out)
        self.assertIn('fell folders/Physics/Formulations/Model/files: 2 (recorded 3)', out)
        self.assertIn('lower the baseline with --record', out)
        self.assertEqual(self.run_ratchet('--record'), 0)
        self.assertEqual(json.loads(self.baseline.read_text())['folders']['Physics/Formulations/Model']['subfolders'],
                         [])
        (model / 'Part').mkdir()  # an empty directory: the file count is unchanged
        self.assertEqual(self.run_ratchet(), 1)
        self.assertEqual(self.rose_lines(), ['ROSE folders/Physics/Formulations/Model: new subfolder Part'])

    def lift_lines(self, name, lines):
        """The hand edit that lifts the line baseline of a file directly in the folder."""
        recorded = json.loads(self.baseline.read_text())
        recorded['folders']['Physics/Formulations/Model']['top_level_lines'][name] = lines
        self.baseline.write_text(json.dumps(recorded, indent=2, sort_keys=True) + '\n')

    def test_top_level_line_growth_fails_and_record_refuses_it(self):
        self.append('Physics/Formulations/Model/Model.cpp', 'double a = 0.0;\ndouble b = 0.0;\n')
        self.append('Physics/Formulations/Model/Part/Part.cpp', 'int c = 0;\n')  # below a subfolder: not ratcheted
        before = self.baseline.read_text()
        self.assertEqual(self.run_ratchet(), 1)
        self.assertEqual(self.rose_lines(),
                         ['ROSE folders/Physics/Formulations/Model/Model.cpp: 3 lines (recorded 1, +2)'])
        err, out = self.err.getvalue(), self.out.getvalue()
        self.assertIn('a file directly in a listed folder grew; it may grow only by forms or data', err)
        self.assertIn(f"raise the file's top_level_lines entry in {self.baseline} to its new count in the same "
                      'commit as the growth, and itemize every added line as a form or data in the commit body', err)
        self.assertNotIn('Part.cpp', err + out)
        self.assertNotIn('fell', out)
        self.assertIn('files directly in it: 2, 4 lines\n  Model.cpp: 3 lines\n  Model.h: 1 lines\n', out)
        self.assertEqual(self.run_ratchet('--record'), 1)
        self.assertEqual(self.baseline.read_text(), before)

    def test_top_level_line_fall_passes_and_record_lowers_it(self):
        self.write('Physics/Formulations/Model/Model.cpp', '')
        self.assertEqual(self.run_ratchet(), 0)
        self.assertIn('fell folders/Physics/Formulations/Model/Model.cpp: 0 lines (recorded 1, -1)\n'
                      'counts fell; lower the baseline with --record', self.out.getvalue())
        self.assertEqual(self.run_ratchet('--record'), 0)
        folder = json.loads(self.baseline.read_text())['folders']['Physics/Formulations/Model']
        self.assertEqual(folder['top_level_lines'], {'Model.cpp': 0, 'Model.h': 1})
        self.write('Physics/Formulations/Model/Model.cpp', 'double pressure = 1.0;\n')  # the count before the fall
        self.assertEqual(self.run_ratchet(), 1)
        self.assertEqual(self.rose_lines(),
                         ['ROSE folders/Physics/Formulations/Model/Model.cpp: 1 lines (recorded 0, +1)'])

    def test_hand_lifted_line_baseline_passes(self):
        self.append('Physics/Formulations/Model/Model.cpp', 'double a = 0.0;\ndouble b = 0.0;\n')
        self.assertEqual(self.run_ratchet(), 1)
        self.lift_lines('Model.cpp', 3)
        self.assertEqual(self.run_ratchet(), 0)
        self.assertEqual(self.err.getvalue(), '')
        self.assertNotIn('fell', self.out.getvalue())
        # A lift above the count is a fall, which --record lowers to the count.
        self.lift_lines('Model.cpp', 5)
        self.assertEqual(self.run_ratchet(), 0)
        self.assertIn('fell folders/Physics/Formulations/Model/Model.cpp: 3 lines (recorded 5, -2)',
                      self.out.getvalue())
        self.assertEqual(self.run_ratchet('--record'), 0)
        folder = json.loads(self.baseline.read_text())['folders']['Physics/Formulations/Model']
        self.assertEqual(folder['top_level_lines'], {'Model.cpp': 3, 'Model.h': 1})

    def test_help_says_growth_is_lifted_by_hand(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as raised:
            source_ratchet.main(['--help'])
        self.assertEqual(raised.exception.code, 0)
        text = ' '.join(out.getvalue().split())
        self.assertIn('Such growth is lifted by a hand edit of the baseline JSON in the same commit as the growth',
                      text)
        self.assertIn('itemize every added line as a form or data in the commit body', text)
        self.assertIn('No option records growth; --record only lowers', text)
        self.assertIn('growth of a file is lifted by a hand edit of the baseline, never by an option', text)

    def test_scheme_rise_fails_outside_time_stepping_only(self):
        # Not counted: FE/TimeStepping, a string literal (data) and FE/Tests.
        self.append('FE/TimeStepping/Scheme.h', 'inline Real alpha_m = 0.5; // generalized-alpha\n')
        self.append('FE/Systems/Stage.h', 'inline const char* label = "stage_alpha_f SchemeKind::A";\n')
        self.append('FE/Tests/Unit/test_Stage.cpp', 'auto k = SchemeKind::A; // alpha_f\n')
        self.assertEqual(self.run_ratchet(), 0)
        self.append('FE/Systems/Stage.h', '// The stage time is t_n + alpha_f dt for generalized-alpha.\n')
        self.assertEqual(self.run_ratchet(), 1)
        self.assertEqual(self.rose_lines(), ['ROSE scheme/FE/Systems/comment/alpha_f: 1 (recorded 0)',
                                             'ROSE scheme/FE/Systems/comment/generalized_alpha: 1 (recorded 0)'])
        self.append('FE/Systems/Stage.h', 'inline Real stageTime(const Stage& s) { return s.time * alphaF; }\n')
        self.assertEqual(self.run_ratchet(), 1)
        self.assertIn('scheme/FE/Systems/identifier/alpha_f: 1 (recorded 0)', self.err.getvalue())

    def test_scheme_tokens_are_word_sequences(self):
        def tokens(text):
            return scheme_census.matches(scheme_census.scheme_words(text))
        self.assertEqual(tokens('GeneralizedAlphaFirstOrder'), ['generalized_alpha'])
        self.assertEqual(tokens('stage_alpha_f'), ['alpha_f'])
        self.assertEqual(tokens('alpha_factor'), [])
        self.assertEqual(tokens('scheme_kind'), ['SchemeKind'])
        self.assertEqual(tokens('effectiveGamma'), ['effectiveGamma'])
        # Comments are split like code.
        self.assertEqual(tokens('// SchemeKind::GeneralizedAlpha reads alpha_f and alpha_m'),
                         ['SchemeKind', 'alpha_f', 'alpha_m', 'generalized_alpha'])
        self.assertEqual(tokens('/* first-order generalized-alpha, alphaF */'), ['alpha_f', 'generalized_alpha'])

    def test_vocabulary_rise_fails_in_fe_only(self):
        # Rewritten at its line count: the files directly in a listed folder may not grow.
        self.write('Physics/Formulations/Model/Model.cpp', 'double pressure = 1.0, velocity = 0.0;\n')
        self.assertEqual(self.run_ratchet(), 0)
        self.append('FE/Core/Types.h', 'using VelocityField = Real;\n')
        self.assertEqual(self.run_ratchet(), 1)
        self.assertIn('vocabulary/terms/velocity: 1 (recorded 0)', self.err.getvalue())

    def test_include_cycle_fails(self):
        self.append('FE/Core/Types.h', '#include "Systems/Stage.h"\n')
        self.assertEqual(self.run_ratchet(), 1)
        err = self.err.getvalue()
        self.assertIn('include_graph/dirs_l1/members: 2 (recorded 0)', err)
        self.assertIn('include_graph/files/largest: 2 (recorded 0)', err)
        self.assertIn('include_graph/files: joined a cycle: Core/Types.h, Systems/Stage.h', err)

    def test_fe_include_of_physics_fails(self):
        self.append('FE/Tests/Unit/test_Stage.cpp', '#include "Physics/Formulations/Model/Model.h"\n')
        self.assertEqual(self.run_ratchet(), 1)
        self.assertIn('include_graph/fe_includes_of_physics_or_application: 1 (recorded 0)', self.err.getvalue())

    def test_solver_outside_the_source_layout_is_refused(self):
        moved = Path(self.tmp.name) / 'solver'
        self.solver.rename(moved)
        before = self.baseline.read_text()
        with self.assertRaises(SystemExit) as raised:
            source_ratchet.main(['--solver', str(moved), '--baseline', str(self.baseline), '--record'])
        self.assertIn('is not a Code/Source/solver directory', str(raised.exception.code))
        self.assertEqual(self.baseline.read_text(), before)

    def test_record_lowers_and_refuses_a_rise(self):
        (self.solver / 'Physics/Formulations/Model/Model.h').unlink()
        self.assertEqual(self.run_ratchet(), 0)
        self.assertIn('fell folders/Physics/Formulations/Model: top-level file Model.h removed', self.out.getvalue())
        self.assertIn('lower the baseline with --record', self.out.getvalue())
        self.assertEqual(self.run_ratchet('--record'), 0)
        folder = json.loads(self.baseline.read_text())['folders']['Physics/Formulations/Model']
        self.assertEqual((folder['files'], folder['top_level_lines']), (2, {'Model.cpp': 1}))
        self.write('Physics/Formulations/Model/Model.h', '')
        self.write('Physics/Formulations/Model/Other.h', '')
        before = self.baseline.read_text()
        self.assertEqual(self.run_ratchet('--record'), 1)
        self.assertEqual(self.baseline.read_text(), before)

    def test_folder_added_with_its_target_is_recorded(self):
        recorded = dict(self.recorded)
        recorded['folders'] = {**recorded['folders'], 'Application/Core': {'target_files': 0}}
        self.baseline.write_text(json.dumps(recorded))
        self.assertEqual(self.run_ratchet('--record'), 0)
        folder = json.loads(self.baseline.read_text())['folders']['Application/Core']
        self.assertEqual((folder['files'], folder['target_files']), (1, 0))
        self.write('Application/Core/Other.cpp', '')
        self.assertEqual(self.run_ratchet(), 1)


@unittest.skipUnless(shutil.which('git'), 'git not found')
class VocabDiffTest(unittest.TestCase):
    """vocab_census.py --diff: hits on FE lines changed since a revision and in new FE file names."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.solver = self.repo / 'Code' / 'Source' / 'solver'
        for rel, text in {'FE/Core/Types.h': '#pragma once\n// pressure\nusing Real = double;\n',
                          'Physics/Model/Flow.h': 'double velocity = 0.0;\n'}.items():
            (self.solver / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.solver / rel).write_text(text)
        self.git('init', '-q')
        self.git('add', '-A')
        self.git('commit', '-q', '--no-verify', '-m', 'base')

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false',
                        '-C', str(self.repo), *args], check=True, capture_output=True)

    def diff(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = vocab_census.diff_report('HEAD', self.solver)
        return rc, out.getvalue()

    def test_only_changed_lines_count(self):
        self.assertEqual(self.diff(), (0, 'hits on changed FE lines and new FE file names since HEAD: 0\n'))
        types = self.solver / 'FE/Core/Types.h'
        types.write_text(types.read_text() + 'using PressureSlot = int;\n')
        rc, out = self.diff()
        self.assertEqual(rc, 1)
        self.assertIn('FE/Core/Types.h: 2 hits in the file, 1 on changed lines', out)
        self.assertIn('since HEAD: 1', out)

    def test_pure_rename_reports_the_new_file_name(self):
        self.git('mv', 'Code/Source/solver/FE/Core/Types.h', 'Code/Source/solver/FE/Core/PressureTypes.h')
        rc, out = self.diff()
        self.assertEqual(rc, 1)
        self.assertIn('FE/Core/PressureTypes.h: 1 hits in the file, 0 on changed lines, new file name: pressure',
                      out)

    def test_file_moved_into_fe_is_wholly_new(self):
        self.git('mv', 'Code/Source/solver/Physics/Model/Flow.h', 'Code/Source/solver/FE/Core/Flow.h')
        rc, out = self.diff()
        self.assertEqual(rc, 1)
        self.assertIn('FE/Core/Flow.h: 1 hits in the file, 1 on changed lines', out)


if __name__ == '__main__':
    unittest.main()
