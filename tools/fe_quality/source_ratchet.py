#!/usr/bin/env python3
"""Source ratchets for the FE, Physics and Application trees.

Each count may only fall:
  folders        the number of files under each folder listed in the baseline (with the file count it
                 is heading for); no new subfolder may appear anywhere below it, no new file may appear
                 directly in it, and no file directly in it may grow (its line count)
  scheme         scheme tokens outside FE/TimeStepping, by area, channel and token (scheme_census.py)
  vocabulary     physics words in the FE non-test sources, in total, by term and in file names
                 (vocab_census.py)
  include_graph  the strongly connected components of the FE include graph, at directory levels 1 and
                 2 and over files (largest component and nodes in components), and the FE includes of
                 Physics or Application headers (include_graph.py)

Usage:
  source_ratchet.py                 compare this checkout with source_ratchet_baseline.json
  source_ratchet.py --record        lower the baseline to the current counts (refused on any rise)
  source_ratchet.py --solver DIR    scan another tree; --baseline FILE: use another baseline

The names of the files directly in each listed folder are ratcheted with the folder: a name that is
not recorded is a rise even when the file count is unchanged (a file moved up from a subfolder), and a
recorded name that is gone is a fall. Their line counts (newline characters, recorded under
top_level_lines) are ratcheted per file: a file that grew is a rise, a file that shrank is a fall.

Those files may grow only by forms or data. Such growth is lifted by a hand edit of the baseline JSON
in the same commit as the growth: raise the file's top_level_lines entry to its new count, and itemize
every added line as a form or data in the commit body. No option records growth; --record only lowers.

The baseline is plain JSON; any other rise is fixed in the source, not recorded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import include_graph  # noqa: E402
import scheme_census  # noqa: E402
import vocab_census  # noqa: E402

BASELINE = Path(__file__).with_name('source_ratchet_baseline.json')
# Folders recorded when the baseline has none: path relative to Code/Source/solver -> file-count target.
DEFAULT_FOLDERS = {'Physics/Formulations/NavierStokes': 5}


# Recorded values that counts() leaves out: a folder's file-count target, which is not ratcheted, and the
# line counts of the files directly in it, which compare() ratchets per file name with the names (the
# keys of top_level_lines).
NOT_COUNTED = ('target_files', 'top_level_lines')
# Printed with the failure when a file directly in a listed folder grew.
GROWTH_RULE = ('a file directly in a listed folder grew; it may grow only by forms or data. Move any other '
               "added code out of it. Lift growth that is only forms or data by hand: raise the file's "
               'top_level_lines entry in {baseline} to its new count in the same commit as the growth, and '
               'itemize every added line as a form or data in the commit body (--record never records growth)')


def folder_state(solver: Path, rel: str, target: int) -> dict:
    """Files under the folder, every subfolder below it (as a path relative to it), and the line count
    of each file directly in it."""
    root = solver / rel
    files, subfolders = 0, []
    for dirpath, dirnames, filenames in os.walk(root):
        files += len(filenames)
        subfolders += [(Path(dirpath) / d).relative_to(root).as_posix() for d in dirnames]
    lines = {p.name: p.read_bytes().count(b'\n') for p in sorted(root.iterdir()) if p.is_file()} \
        if root.is_dir() else {}
    return {'files': files, 'target_files': target, 'subfolders': sorted(subfolders), 'top_level_lines': lines}


def measure(solver: Path, folders: dict[str, int]) -> dict:
    vocab = vocab_census.census(solver)
    terms: dict[str, int] = {}
    for hit in vocab['hits']:
        terms[hit[3]] = terms.get(hit[3], 0) + 1
    graph = include_graph.IncludeGraph(solver)
    comps = include_graph.cycles(graph)
    cycles = {key: {'largest': max((len(c) for c in comps[key]['sccs']), default=0),
                    'members': sum(len(c) for c in comps[key]['sccs']),
                    'components': comps[key]['sccs']}
              for key in ('dirs_l1', 'dirs_l2', 'files')}
    return {
        'folders': {rel: folder_state(solver, rel, target) for rel, target in sorted(folders.items())},
        'scheme': scheme_census.census(solver)['counts'],
        'vocabulary': {'total': len(vocab['hits']), 'filenames': len(vocab['filename_hits']),
                       'terms': dict(sorted(terms.items()))},
        'include_graph': {**cycles, 'fe_includes_of_physics_or_application': len(graph.cross_layer())},
    }


def counts(state: dict, prefix: str = '') -> dict[str, int]:
    """Every count of a state, keyed by its path; NOT_COUNTED values and lists are not counts."""
    out = {}
    for key, value in state.items():
        path = f'{prefix}/{key}' if prefix else key
        if key in NOT_COUNTED:
            continue
        if isinstance(value, dict):
            out.update(counts(value, path))
        elif isinstance(value, int):
            out[path] = value
    return out


def compare(current: dict, recorded: dict) -> tuple[list[str], list[str]]:
    """(rises, falls) of current against recorded, as printable lines. For a recorded folder, a new
    subfolder at any depth, a new file name directly in it and a file directly in it that grew
    (line_changes) are rises. A folder added to the baseline with its target only is recorded, not
    compared."""
    folders = {rel: s for rel, s in recorded.get('folders', {}).items() if 'files' in s}
    compared = {f'folders/{rel}/files' for rel in folders}
    now = {k: v for k, v in counts(current).items() if not k.startswith('folders/') or k in compared}
    before = counts(recorded)
    rises = [f'{k}: {v} (recorded {before.get(k, 0)})' for k, v in now.items() if v > before.get(k, 0)]
    falls = [f'{k}: {v} (recorded {before[k]})' for k, v in now.items() if k in before and v < before[k]]
    falls += [f'{k}: 0 (recorded {v})' for k, v in before.items() if k not in now and v > 0]
    for rel, state in current['folders'].items():
        if rel in folders:
            now_sub, was_sub = set(state['subfolders']), set(folders[rel].get('subfolders', []))
            rises += [f'folders/{rel}: new subfolder {name}' for name in sorted(now_sub - was_sub)]
            falls += [f'folders/{rel}: subfolder {name} removed' for name in sorted(was_sub - now_sub)]
            now_top, was_top = set(state['top_level_lines']), set(folders[rel].get('top_level_lines', {}))
            rises += [f'folders/{rel}: new top-level file {name}' for name in sorted(now_top - was_top)]
            falls += [f'folders/{rel}: top-level file {name} removed' for name in sorted(was_top - now_top)]
    grown, shrunk = line_changes(current, recorded)
    rises += grown
    falls += shrunk
    for key in ('dirs_l1', 'dirs_l2', 'files'):
        was = {n for c in recorded.get('include_graph', {}).get(key, {}).get('components', []) for n in c}
        joined = sorted({n for c in current['include_graph'][key]['components'] for n in c} - was)
        if joined:
            rises.append(f'include_graph/{key}: joined a cycle: {", ".join(joined)}')
    return rises, falls


def line_changes(current: dict, recorded: dict) -> tuple[list[str], list[str]]:
    """(grown, shrunk): the files directly in a compared folder whose line count rose or fell against the
    recorded count. A name on one side only is a new or removed file, which compare() reports instead."""
    grown, shrunk = [], []
    for rel, state in current['folders'].items():
        folder = recorded.get('folders', {}).get(rel, {})
        if 'files' not in folder:
            continue
        was = folder.get('top_level_lines', {})
        for name, n in state['top_level_lines'].items():
            if name in was and n != was[name]:
                (grown if n > was[name] else shrunk).append(
                    f'folders/{rel}/{name}: {n} lines (recorded {was[name]}, {n - was[name]:+d})')
    return grown, shrunk


def report(current: dict) -> None:
    for rel, s in current['folders'].items():
        print(f'folder {rel}: {s["files"]} files (target {s["target_files"]}), subfolders: '
              f'{", ".join(s["subfolders"]) or "none"}; files directly in it: {len(s["top_level_lines"])}, '
              f'{sum(s["top_level_lines"].values())} lines')
        for name, n in s['top_level_lines'].items():
            print(f'  {name}: {n} lines')
    per_area = {area: sum(sum(c.values()) for c in ch.values()) for area, ch in sorted(current['scheme'].items())}
    print(f'scheme tokens outside FE/TimeStepping: {sum(per_area.values())} '
          f'({", ".join(f"{a} {n}" for a, n in per_area.items())})')
    v = current['vocabulary']
    print(f'FE vocabulary: {v["total"]} hits, {v["filenames"]} file names')
    g = current['include_graph']
    print('FE include-graph cycles (largest/nodes): ' +
          ', '.join(f'{k} {g[k]["largest"]}/{g[k]["members"]}' for k in ('dirs_l1', 'dirs_l2', 'files')) +
          f'; FE includes of Physics or Application: {g["fe_includes_of_physics_or_application"]}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', type=Path, default=vocab_census.SOLVER, help='Code/Source/solver to scan')
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--record', action='store_true',
                        help='lower the baseline to the current counts (refused on any rise; growth of a file is '
                             'lifted by a hand edit of the baseline, never by an option)')
    args = parser.parse_args(argv)
    recorded = json.loads(args.baseline.read_text()) if args.baseline.is_file() else {}
    folders = {rel: s['target_files'] for rel, s in recorded.get('folders', {}).items()} or DEFAULT_FOLDERS
    current = measure(args.solver.resolve(), folders)
    report(current)
    if not counts(recorded) and not args.record:
        print(f'no counts recorded in {args.baseline}; record them with --record', file=sys.stderr)
        return 1
    rises, falls = compare(current, recorded) if counts(recorded) else ([], [])
    for line in rises:
        print(f'ROSE {line}', file=sys.stderr)
    for line in falls:
        print(f'fell {line}')
    if rises:
        print('a ratcheted count rose or a new subfolder or file appeared; remove what the ROSE lines name '
              '(the census scripts list each hit; untracked files count too)', file=sys.stderr)
        if line_changes(current, recorded)[0]:
            print(GROWTH_RULE.format(baseline=args.baseline), file=sys.stderr)
        return 1
    if args.record:
        args.baseline.write_text(json.dumps(current, indent=2, sort_keys=True) + '\n')
        print(f'recorded {args.baseline}')
    elif falls:
        print('counts fell; lower the baseline with --record')
    return 0


if __name__ == '__main__':
    sys.exit(main())
