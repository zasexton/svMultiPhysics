#!/usr/bin/env python3
"""Physics-vocabulary census of the FE non-test sources.

A small C++ lexer separates comments, string literals (including raw strings and quoted #include
paths) and identifiers; #include <...> directives are skipped. Identifiers are split at camelCase and underscore boundaries into
lower-case words. A hit is a (file, line, channel, term) where a word matches the vocabulary (single
words, or the bigrams 'surface tension', 'contact angle', 'free surface', 'contact line'). File names
are checked too and reported separately.

Usage:
  vocab_census.py                  print the summary of this checkout
  vocab_census.py --out DIR        also write hits.csv, identifiers.csv, filenames.csv, summary.txt
  vocab_census.py --diff REV       hits on the FE lines added or changed since REV (git) and in the
                                   names of new FE files, with the total hits of each changed FE file;
                                   exit 1 if there is one

source_ratchet.py keeps the counts from rising; scheme_census.py reuses the lexer.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOLVER = REPO / "Code" / "Source" / "solver"
SOURCE_SUFFIXES = (".h", ".hpp", ".cpp", ".inl", ".tpp")

# vocabulary: canonical term -> word forms
VOCAB = {
    'liquid': {'liquid', 'liquids'}, 'gas': {'gas', 'gases', 'gaseous'}, 'air': {'air'},
    'water': {'water'}, 'dry': {'dry', 'dried', 'drying'}, 'wet': {'wet', 'wetted', 'wetting', 'dewetting'},
    'wall': {'wall', 'walls'}, 'pressure': {'pressure', 'pressures'}, 'velocity': {'velocity', 'velocities'},
    'fluid': {'fluid', 'fluids'}, 'navier': {'navier'}, 'stokes': {'stokes'},
    'capillary': {'capillary', 'capillarity'}, 'droplet': {'droplet', 'droplets'}, 'bubble': {'bubble', 'bubbles'},
    'slosh': {'slosh', 'sloshing'}, 'dam': {'dam', 'dambreak'}, 'viscosity': {'viscosity', 'viscous', 'inviscid'},
    'density': {'density', 'densities'}, 'reynolds': {'reynolds'}, 'weber': {'weber'}, 'froude': {'froude'},
    'gravity': {'gravity', 'gravitational'}, 'buoyancy': {'buoyancy', 'buoyant'}, 'hydrostatic': {'hydrostatic'},
    'meniscus': {'meniscus'}, 'sessile': {'sessile'}, 'vapor': {'vapor', 'vapour'},
    'incompressible': {'incompressible', 'incompressibility'}, 'momentum': {'momentum'},
    'inflow': {'inflow'}, 'outflow': {'outflow'}, 'flow': {'flow', 'flows'},
    'blood': {'blood'}, 'cardiac': {'cardiac'}, 'wave': {'wave', 'waves'},
}
BIGRAMS = {('surface', 'tension'): 'surface tension', ('contact', 'angle'): 'contact angle',
           ('free', 'surface'): 'free surface', ('contact', 'line'): 'contact line (borderline)'}
FORM2TERM = {f: t for t, fs in VOCAB.items() for f in fs}


def split_ident(s: str) -> list[str]:
    """Lower-case words of an identifier, split at underscores and camelCase boundaries."""
    words = []
    for p in re.split(r'_+', s):
        words += re.findall(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+', p)
    return [w.lower() for w in words if w]


def words_of_text(s: str) -> list[str]:
    return [w.lower() for w in re.findall(r'[A-Za-z]+', s)]


def terms(words: list[str]) -> list[str]:
    out = []
    for i, w in enumerate(words):
        if w in FORM2TERM:
            out.append(FORM2TERM[w])
        if i + 1 < len(words) and (w, words[i + 1]) in BIGRAMS:
            out.append(BIGRAMS[(w, words[i + 1])])
    return out


TOKEN = re.compile(r'''
    (?P<lc>//[^\n]*)
  | (?P<bc>/\*.*?\*/)
  | (?P<raw>R"(?P<d>[^(\s]{0,16})\(.*?\)(?P=d)")
  | (?P<str>"(?:\\.|[^"\\\n])*")
  | (?P<chr>'(?:\\.|[^'\\\n])+')
  | (?P<inc>\#\s*include\s*<[^>\n]*>)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<nl>\n)
  | (?P<other>.)
''', re.S | re.X)

CHANNEL = {'lc': 'comment', 'bc': 'comment', 'str': 'string', 'raw': 'string', 'chr': 'string',
           'inc': 'include', 'id': 'identifier'}


def lex(text: str):
    """Yield (channel, token text, first line) for comments, strings, #include <...> and identifiers.

    A quoted #include path is a string token."""
    line = 1
    for m in TOKEN.finditer(text):
        k = m.lastgroup
        if k == 'd':
            k = 'raw'
        s = m.group(0)
        if k == 'nl':
            line += 1
            continue
        if k == 'other':
            continue
        yield CHANNEL[k], s, line
        line += s.count('\n')


def token_words(channel: str, s: str) -> list[str]:
    """The words a token contributes: text words of a comment, split identifier words otherwise."""
    if channel == 'comment':
        return words_of_text(s)
    if channel == 'string':
        return split_ident(re.sub(r'[^A-Za-z0-9_]+', '_', s))
    return split_ident(s)


def fe_sources(solver: Path) -> list[Path]:
    """FE non-test sources (everything under FE except FE/Tests), sorted."""
    files = []
    for dp, _, fn in os.walk(solver / 'FE'):
        if '/FE/Tests' in dp + '/':
            continue
        files += [Path(dp) / x for x in fn if x.endswith(SOURCE_SUFFIXES)]
    return sorted(files)


def scan_file(path: Path, rel: str) -> tuple[list[tuple], list[int], list[str]]:
    """Hits of one file, (file, line, channel, term, token or text), the last line of each hit's token,
    and the identifiers with a hit."""
    hits, last_lines, idents = [], [], []
    for channel, s, line in lex(path.read_text(errors='replace')):
        if channel == 'include':
            continue
        ts = terms(token_words(channel, s))
        for term in ts:
            hits.append((rel, line, channel, term, s if channel == 'identifier' else s[:120].replace('\n', ' ')))
            last_lines.append(line + s.count('\n'))
        if channel == 'identifier' and ts:
            idents.append(s)
    return hits, last_lines, idents


def filename_terms(path: Path) -> list[str]:
    return sorted(set(terms(split_ident(path.stem))))


def census(solver: Path = SOLVER) -> dict:
    """Hits, file-name hits and identifier statistics of the FE non-test sources under solver."""
    files = fe_sources(solver)
    hits, fname_hits = [], []
    ident_stats = collections.defaultdict(lambda: {'count': 0, 'files': set(), 'terms': None, 'in_header': False})
    for f in files:
        rel = f.relative_to(solver).as_posix()
        t = filename_terms(f)
        if t:
            fname_hits.append((rel, ';'.join(t)))
        file_hits, _, idents = scan_file(f, rel)
        hits += file_hits
        for s in idents:
            st = ident_stats[s]
            st['count'] += 1
            st['files'].add(rel)
            st['terms'] = ';'.join(sorted(set(terms(split_ident(s)))))
            st['in_header'] = st['in_header'] or f.suffix in ('.h', '.hpp')
    return {'files': files, 'hits': hits, 'filename_hits': fname_hits, 'identifiers': ident_stats}


def write_outputs(solver: Path, result: dict, out: Path) -> str:
    """The P6 outputs: hits.csv, identifiers.csv, filenames.csv, summary.txt; returns the summary."""
    out.mkdir(parents=True, exist_ok=True)
    hits, fname_hits, ident_stats = result['hits'], result['filename_hits'], result['identifiers']
    # Is an identifier also used in Physics or Application (part of the FE surface they consume)?
    ext_ids = {}
    for root in ('Physics', 'Application'):
        ids = set()
        for dp, _, fn in os.walk(solver / root):
            for x in fn:
                if x.endswith(('.h', '.cpp', '.hpp')):
                    ids |= set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', (Path(dp) / x).read_text(errors='replace')))
        ext_ids[root] = ids

    with open(out / 'hits.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'line', 'channel', 'term', 'token_or_text'])
        w.writerows(hits)
    with open(out / 'identifiers.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['identifier', 'terms', 'occurrences', 'n_files', 'in_fe_header', 'used_in_physics',
                    'used_in_application', 'files'])
        for ident, st in sorted(ident_stats.items(), key=lambda kv: -kv[1]['count']):
            w.writerow([ident, st['terms'], st['count'], len(st['files']), int(st['in_header']),
                        int(ident in ext_ids['Physics']), int(ident in ext_ids['Application']),
                        ' '.join(sorted(st['files'])[:8]) + (' ...' if len(st['files']) > 8 else '')])
    with open(out / 'filenames.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'terms'])
        w.writerows(fname_hits)

    by_ch = collections.Counter(h[2] for h in hits)
    by_term_ch = collections.Counter((h[3], h[2]) for h in hits)
    by_dir = collections.Counter((h[0].split('/')[1], h[2]) for h in hits)
    lines = [f'FE non-test files scanned: {len(result["files"])}', f'hits by channel: {dict(by_ch)}',
             f'distinct identifiers with a hit: {len(ident_stats)}; of these in FE headers: '
             f'{sum(1 for s in ident_stats.values() if s["in_header"])}; also used in Physics: '
             f'{sum(1 for i in ident_stats if i in ext_ids["Physics"])}; in Application: '
             f'{sum(1 for i in ident_stats if i in ext_ids["Application"])}',
             f'file names with a hit: {len(fname_hits)}', '', 'term, comment, string, identifier']
    for term in sorted({h[3] for h in hits},
                       key=lambda t: (-sum(by_term_ch[(t, c)] for c in ('comment', 'string', 'identifier')), t)):
        lines.append(f'  {term:28s} {by_term_ch[(term, "comment")]:6d} {by_term_ch[(term, "string")]:6d} '
                     f'{by_term_ch[(term, "identifier")]:6d}')
    lines += ['', 'FE subdirectory, comment, string, identifier']
    for d in sorted({h[0].split('/')[1] for h in hits}):
        lines.append(f'  {d:20s} {by_dir[(d, "comment")]:6d} {by_dir[(d, "string")]:6d} {by_dir[(d, "identifier")]:6d}')
    summary = '\n'.join(lines) + '\n'
    (out / 'summary.txt').write_text(summary)
    return summary


def changed_lines(repo: Path, rev: str, prefix: str) -> tuple[dict[str, set[int]], set[str]]:
    """(path -> line numbers added or changed in the working tree since rev, new paths). A renamed file
    keeps its unchanged lines but its path is new; a file moved in from outside prefix and an untracked
    file are new and wholly changed."""
    diff = subprocess.run(['git', '-C', str(repo), 'diff', '--no-color', '--no-ext-diff', '--find-renames', '-U0',
                           rev, '--', prefix], check=True, capture_output=True, text=True).stdout
    out: dict[str, set[int]] = {}
    new: set[str] = set()
    current, created = None, False
    for line in diff.splitlines():
        if line.startswith('rename to '):
            renamed = line[len('rename to '):]
            out.setdefault(renamed, set())
            new.add(renamed)
        elif line.startswith('--- '):
            created = line == '--- /dev/null'
        elif line.startswith('+++ '):
            current = line[6:] if line.startswith('+++ b/') else None
            if current is not None:
                out.setdefault(current, set())
                if created:
                    new.add(current)
        elif line.startswith('@@') and current is not None:
            m = re.match(r'@@ -\S+ \+(\d+)(?:,(\d+))? @@', line)
            start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            out[current].update(range(start, start + count))
    untracked = subprocess.run(['git', '-C', str(repo), 'ls-files', '--others', '--exclude-standard', '--', prefix],
                               check=True, capture_output=True, text=True).stdout.split()
    for path in untracked:
        out[path] = {n + 1 for n in range((repo / path).read_text(errors='replace').count('\n') + 1)}
        new.add(path)
    return out, new


def diff_report(rev: str, solver: Path = SOLVER) -> int:
    repo = Path(subprocess.run(['git', '-C', str(solver), 'rev-parse', '--show-toplevel'], check=True,
                               capture_output=True, text=True).stdout.strip())
    prefix = (solver / 'FE').relative_to(repo).as_posix()
    on_changed = 0
    changed, new = changed_lines(repo, rev, prefix)
    for path, lines in sorted(changed.items()):
        full = repo / path
        if not path.endswith(SOURCE_SUFFIXES) or '/FE/Tests/' in '/' + path or not full.is_file():
            continue
        rel = full.relative_to(solver).as_posix()
        hits, last_lines, _ = scan_file(full, rel)
        mine = [h for h, last in zip(hits, last_lines) if any(n in lines for n in range(h[1], last + 1))]
        name = filename_terms(full) if path in new else []
        print(f'{rel}: {len(hits)} hits in the file, {len(mine)} on changed lines'
              + (f', new file name: {";".join(name)}' if name else ''))
        for h in mine:
            print(f'  {h[0]}:{h[1]}: {h[2]} {h[3]!r}: {h[4]}')
        on_changed += len(mine) + len(name)
    print(f'hits on changed FE lines and new FE file names since {rev}: {on_changed}')
    return 1 if on_changed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', type=Path, default=SOLVER, help='Code/Source/solver of the tree to scan')
    parser.add_argument('--out', type=Path, help='directory for the CSV outputs and summary.txt')
    parser.add_argument('--diff', metavar='REV', help='report hits on FE lines changed since REV')
    args = parser.parse_args(argv)
    if args.diff:
        return diff_report(args.diff, args.solver.resolve())
    result = census(args.solver.resolve())
    if args.out:
        print(write_outputs(args.solver.resolve(), result, args.out), end='')
    else:
        by_term = collections.Counter(h[3] for h in result['hits'])
        print(f'FE non-test files scanned: {len(result["files"])}; hits: {len(result["hits"])}; '
              f'file names with a hit: {len(result["filename_hits"])}')
        for term, n in by_term.most_common():
            print(f'  {term:28s} {n:6d}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
