#!/usr/bin/env python3
"""Include graph of FE (with Physics and Application as include sources), resolved like the preprocessor.

Resolution rule (GCC): for "x", first the directory of the including file, then the -I paths in
command-line order; for <x>, the -I paths, then the -isystem paths (external). Every #include
directive is taken; one nested in a preprocessor conditional other than the include guard is flagged
as conditional.

The -I paths are those of an FE non-test translation unit in --compile-commands; without it, the
source-tree directories of that list (SOURCE_INCLUDE_DIRS, in the same order) are used, which give
the same FE-to-FE edges.

Strongly connected components (Tarjan) are computed over the FE non-test file graph, and over the FE
directory graphs at level 1 (FE/<dir>) and level 2 (FE/<dir>/<subdir>).

Usage:
  include_graph.py [--solver DIR] [--compile-commands FILE] [--out DIR]
With --out: file_edges.csv, unresolved.csv, cross_layer.csv, dir_edges_l{1,2}.csv,
scc_dirs_l{1,2}.txt, scc_files.txt, scc_files_unconditional.txt.

source_ratchet.py keeps the components from growing and FE from including Physics or Application.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOLVER = REPO / 'Code' / 'Source' / 'solver'
EXTS = ('.h', '.hpp', '.cpp', '.cc', '.inl', '.tpp', '.ipp', '.hh', '.cxx')
# Source-tree -I directories of the FE translation units, relative to Code/, in command-line order.
SOURCE_INCLUDE_DIRS = (
    'ThirdParty/tinyxml', 'ThirdParty/tetgen', 'ThirdParty/parmetis_internal', 'ThirdParty/metis_internal',
    'ThirdParty/gklib_internal', 'Source/Include', 'Source/liner_solver', 'Source/solver', 'ThirdParty/eigen/include',
    'ThirdParty/parmetis_internal/simvascular_parmetis_internal/ParMETISLib', 'ThirdParty/tetgen/simvascular_tetgen',
    'ThirdParty/tinyxml/simvascular_tinyxml', 'Source/solver/FE', 'Source',
    'ThirdParty/metis_internal/simvascular_metis_internal/METISLib',
    'ThirdParty/gklib_internal/simvascular_gklib_internal',
)

INC = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
COND_OPEN = re.compile(r'^\s*#\s*(if|ifdef|ifndef)\b')
COND_CLOSE = re.compile(r'^\s*#\s*endif\b')


def include_paths(solver: Path, compile_commands: Path | None) -> tuple[list[str], list[str]]:
    """(-I paths, -isystem paths) of an FE non-test translation unit."""
    if compile_commands is None:
        if (solver.parent.name, solver.name) != ('Source', 'solver'):
            raise SystemExit(f'{solver} is not a Code/Source/solver directory; the -I directories are '
                             'relative to Code/')
        code = solver.parents[1]
        return [os.path.normpath(code / d) for d in SOURCE_INCLUDE_DIRS], []
    found = None
    for entry in json.loads(compile_commands.read_text()):
        if '/solver/FE/' not in entry['file'] or '/Tests/' in entry['file']:
            continue
        toks = entry['command'].split() if 'command' in entry else entry['arguments']
        inc, sysinc = [], []
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.startswith('-I') and len(t) > 2:
                inc.append(os.path.normpath(t[2:]))
            elif t == '-I':
                inc.append(os.path.normpath(toks[i + 1]))
                i += 1
            elif t == '-isystem':
                sysinc.append(os.path.normpath(toks[i + 1]))
                i += 1
            i += 1
        found = (inc, sysinc)
    if found is None:
        raise SystemExit(f'no FE non-test translation unit in {compile_commands}')
    return found


def scan(path: Path) -> list[tuple[int, str, str, bool]]:
    """(line, delimiter, name, conditional) of every #include of a file."""
    out = []
    lines = path.read_text(errors='replace').split('\n')
    depth = 0
    guard_depth = None
    first_cond_seen = False
    in_block_comment = False
    for ln, line in enumerate(lines, 1):
        s = line
        if in_block_comment:
            if '*/' not in s:
                continue
            s = s.split('*/', 1)[1]
            in_block_comment = False
        if s.lstrip().startswith('/*') and '*/' not in s:
            in_block_comment = True
            continue
        m = COND_OPEN.match(s)
        if m:
            depth += 1
            if not first_cond_seen:
                first_cond_seen = True
                # include guard: the first conditional is #ifndef X followed by #define X
                nxt = lines[ln] if ln < len(lines) else ''
                if m.group(1) == 'ifndef' and re.match(r'^\s*#\s*define\s+' + re.escape(s.split()[-1]) + r'\b', nxt):
                    guard_depth = depth
            continue
        if COND_CLOSE.match(s):
            depth -= 1
            continue
        m = INC.match(s)
        if m:
            eff = depth - (1 if guard_depth is not None and depth >= guard_depth else 0)
            out.append((ln, m.group(1), m.group(2).strip(), eff > 0))
    return out


class IncludeGraph:
    def __init__(self, solver: Path = SOLVER, compile_commands: Path | None = None):
        self.solver = solver
        self.src = str(solver.parents[2])
        self.inc, self.sysinc = include_paths(solver, compile_commands)
        files = []
        for root in ('FE', 'Physics', 'Application'):
            for dp, _, fn in os.walk(solver / root):
                files += [os.path.join(dp, x) for x in fn if x.endswith(EXTS)]
        self.files = sorted(files)
        self.edges, self.unresolved = [], []
        for f in self.files:
            for ln, delim, name, cond in scan(Path(f)):
                p = self.resolve(f, delim, name)
                if p is None:
                    if delim == '"' or '/' in name and not name.startswith(('sys/', 'bits/')):
                        self.unresolved.append((self.rel(f), name, ln, int(cond)))
                    continue
                self.edges.append((f, p, delim, int(cond), ln))
        # FE non-test file graph; for a repeated edge the last directive decides 'conditional'
        fe = str(solver / 'FE')
        self.fe_nodes = sorted(os.path.relpath(f, fe) for f in self.files if self.fe_nontest(f))
        self.fe_edges: dict[tuple[str, str], int] = {}
        for f, p, _, cond, _ in self.edges:
            if self.fe_nontest(f) and self.fe_nontest(p):
                a, b = os.path.relpath(f, fe), os.path.relpath(p, fe)
                if a != b:
                    self.fe_edges[(a, b)] = cond

    def rel(self, p: str) -> str:
        return os.path.relpath(p, self.solver)

    def fe_nontest(self, p: str) -> bool:
        return p.startswith(str(self.solver / 'FE') + '/') and '/FE/Tests/' not in p

    def resolve(self, including: str, delim: str, name: str) -> str | None:
        dirs = ([os.path.dirname(including)] if delim == '"' else []) + self.inc + self.sysinc
        for d in dirs:
            p = os.path.normpath(os.path.join(d, name))
            if os.path.isfile(p):
                return p
        return None

    def layer_of(self, p: str) -> str:
        """Layer label of a path: FE/<dir>, FE/Tests, Physics, Application, Mesh, Legacy, Code/..., External."""
        if not p.startswith(self.src):
            return 'External'
        rel = os.path.relpath(p, self.solver)
        if rel.startswith('..'):
            rel2 = os.path.relpath(p, self.solver.parents[1])
            if rel2.startswith('ThirdParty'):
                return 'ThirdParty'
            return 'Code/' + rel2.split('/')[0] + ('/' + rel2.split('/')[1] if '/' in rel2 else '')
        parts = rel.split('/')
        if len(parts) == 1:
            return 'Legacy'
        if parts[0] == 'FE':
            if len(parts) >= 3 and parts[1] == 'Tests':
                return 'FE/Tests'
            return 'FE/' + parts[1] if len(parts) > 2 else 'FE'
        if parts[0] in ('Physics', 'Application', 'Mesh'):
            return parts[0]
        return 'Legacy/' + parts[0]

    def cross_layer(self) -> list[tuple[str, str, str, int, int]]:
        """Every include from an FE file (tests included) into Physics or Application."""
        return [(self.rel(f), self.rel(p), self.layer_of(p), cond, ln) for f, p, _, cond, ln in self.edges
                if self.layer_of(f).startswith('FE') and self.layer_of(p) in ('Physics', 'Application')]

    def dir_graph(self, level: int) -> tuple[list[str], dict[tuple[str, str], int]]:
        """(nodes, edge -> number of file edges) of the FE directory graph; nodes are edge endpoints."""
        def fe_dir(rel: str) -> str:
            parts = rel.split('/')
            return '(FE root)' if len(parts) == 1 else '/'.join(parts[:min(level, len(parts) - 1)])
        nodes, cnt = set(), collections.Counter()
        for a, b in self.fe_edges:
            da, db = fe_dir(a), fe_dir(b)
            nodes |= {da, db}
            if da != db:
                cnt[(da, db)] += 1
        return sorted(nodes), dict(cnt)


def strongly_connected_components(nodes, edges) -> list[list[str]]:
    """Components of size > 1 (Tarjan, iterative), largest first, each sorted."""
    succ = collections.defaultdict(list)
    for a, b in edges:
        succ[a].append(b)
    index, low, on_stack, stack, out = {}, {}, set(), [], []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(succ[root]))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            v, it = work[-1]
            w = next(it, None)
            if w is not None:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(succ[w])))
                elif w in on_stack:
                    low[v] = min(low[v], index[w])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    out.append(sorted(comp))
    return sorted(out, key=lambda c: (-len(c), c))


def scc_text(label: str, n_nodes: int, n_edges: int, sccs: list[list[str]]) -> str:
    lines = [f'# {label}: {n_nodes} nodes, {n_edges} edges, {len(sccs)} SCCs of size > 1, '
             f'sizes {[len(c) for c in sccs]}']
    for i, c in enumerate(sccs):
        lines += ['', f'## SCC {i}: {len(c)} nodes'] + [f'  {n}' for n in c]
    return '\n'.join(lines) + '\n'


def cycles(graph: IncludeGraph) -> dict:
    """The strongly connected components of the directory graphs (levels 1, 2) and of the file graph."""
    out = {}
    for level in (1, 2):
        nodes, cnt = graph.dir_graph(level)
        out[f'dirs_l{level}'] = {'nodes': nodes, 'edges': cnt,
                                 'sccs': strongly_connected_components(nodes, cnt)}
    out['files'] = {'nodes': graph.fe_nodes, 'edges': graph.fe_edges,
                    'sccs': strongly_connected_components(graph.fe_nodes, graph.fe_edges)}
    uncond = [e for e, cond in graph.fe_edges.items() if not cond]
    unodes = sorted({n for e in uncond for n in e})
    out['files_unconditional'] = {'nodes': unodes, 'edges': uncond,
                                  'sccs': strongly_connected_components(unodes, uncond)}
    return out


def write_outputs(graph: IncludeGraph, comps: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'file_edges.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['from', 'to', 'from_layer', 'to_layer', 'delim', 'conditional', 'line'])
        for f, p, delim, cond, ln in graph.edges:
            w.writerow([graph.rel(f), graph.rel(p) if p.startswith(graph.src) else p,
                        graph.layer_of(f), graph.layer_of(p), delim, cond, ln])
    with open(out / 'unresolved.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['from', 'include', 'line', 'conditional'])
        w.writerows(graph.unresolved)
    with open(out / 'cross_layer.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['from', 'to', 'to_layer', 'conditional', 'line'])
        for f, p, cond, ln in ((f, p, cond, ln) for f, p, _, cond, ln in graph.edges
                               if graph.layer_of(f).startswith('FE') and graph.layer_of(f) != 'FE/Tests'
                               and not graph.layer_of(p).startswith('FE') and graph.layer_of(p) != 'External'):
            w.writerow([graph.rel(f), graph.rel(p), graph.layer_of(p), cond, ln])
    for level in (1, 2):
        c = comps[f'dirs_l{level}']
        with open(out / f'dir_edges_l{level}.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['from_dir', 'to_dir', 'file_edges'])
            w.writerows([da, db, v] for (da, db), v in sorted(c['edges'].items()))
        (out / f'scc_dirs_l{level}.txt').write_text(
            scc_text(f'FE directory graph, level {level}', len(c['nodes']), len(c['edges']), c['sccs']))
    for key, name, label in (('files', 'scc_files.txt', 'FE file include graph (non-test)'),
                             ('files_unconditional', 'scc_files_unconditional.txt',
                              'FE file include graph, unconditional edges')):
        c = comps[key]
        (out / name).write_text(scc_text(label, len(c['nodes']), len(c['edges']), c['sccs']))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', type=Path, default=SOLVER, help='Code/Source/solver of the tree to scan')
    parser.add_argument('--compile-commands', type=Path, help='take the -I paths from this compile_commands.json')
    parser.add_argument('--out', type=Path, help='directory for the CSV and SCC outputs')
    args = parser.parse_args(argv)
    graph = IncludeGraph(args.solver.resolve(), args.compile_commands)
    comps = cycles(graph)
    if args.out:
        write_outputs(graph, comps, args.out)
    for key in ('dirs_l1', 'dirs_l2', 'files', 'files_unconditional'):
        c = comps[key]
        print(f'{key}: {len(c["nodes"])} nodes, {len(c["edges"])} edges, SCC sizes {[len(s) for s in c["sccs"]]}')
    print(f'FE includes of Physics or Application: {len(graph.cross_layer())}')
    for row in graph.cross_layer():
        print('  ' + ' -> '.join(row[:2]))
    print(f'unresolved quoted includes: {len(graph.unresolved)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
