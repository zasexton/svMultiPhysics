#!/usr/bin/env python3
"""Census of time-integration scheme parameters outside FE/TimeStepping.

Only FE/TimeStepping may know the scheme: everything else takes the stencil and the stage and
endpoint contracts the integrator issues. This counts the scheme tokens that remain elsewhere:
'SchemeKind', 'alpha_f', 'alpha_m', 'generalized_alpha' and 'effectiveGamma', matched as word
sequences of identifiers and comments. Both are split like code, so GeneralizedAlphaFirstOrder,
stage_alpha_f and a comment's "SchemeKind::GeneralizedAlpha" or "generalized-alpha" all count.
String literals are data (log keys, phase names) and are not counted, and neither are #include
paths (a quoted path is a string literal).

Scanned: the non-test sources of FE (without FE/TimeStepping), Physics and Application; a directory
named Tests is skipped at any depth. Each hit has an area: FE/<dir>, Physics or Application.

Usage:
  scheme_census.py [--solver DIR] [--out DIR]
With --out: rows.json ([file, line, channel, token, text] per hit) and summary.txt.

source_ratchet.py keeps the counts from rising.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vocab_census import SOLVER, SOURCE_SUFFIXES, lex, token_words  # noqa: E402

TOKENS = {
    'SchemeKind': ('scheme', 'kind'),
    'alpha_f': ('alpha', 'f'),
    'alpha_m': ('alpha', 'm'),
    'generalized_alpha': ('generalized', 'alpha'),
    'effectiveGamma': ('effective', 'gamma'),
}
ROOTS = ('FE', 'Physics', 'Application')
EXCLUDED = ('FE/TimeStepping',)
CHANNELS = ('identifier', 'comment')


def area_of(rel: str) -> str:
    parts = rel.split('/')
    if parts[0] == 'FE':
        return 'FE/' + parts[1] if len(parts) > 2 else 'FE'
    return parts[0]


def sources(solver: Path) -> list[Path]:
    """Non-test sources of FE (without FE/TimeStepping), Physics and Application, sorted."""
    files = []
    for root in ROOTS:
        for dp, dn, fn in os.walk(solver / root):
            rel = Path(dp).relative_to(solver).as_posix()
            if 'Tests' in rel.split('/') or any(rel == e or rel.startswith(e + '/') for e in EXCLUDED):
                dn[:] = []
                continue
            files += [Path(dp) / x for x in fn if x.endswith(SOURCE_SUFFIXES)]
    return sorted(files)


def scheme_words(text: str) -> list[str]:
    """Words of an identifier or a comment, split like code: other characters separate identifiers,
    which split at underscores and camelCase (vocab_census's rule for string literals)."""
    return token_words('string', text)


def matches(words: list[str]) -> list[str]:
    """Scheme tokens whose word sequence occurs in words, once per occurrence."""
    out = []
    for name, seq in TOKENS.items():
        n = len(seq)
        out += [name for i in range(len(words) - n + 1) if tuple(words[i:i + n]) == seq]
    return out


def file_rows(path: Path, rel: str) -> list[list]:
    rows = []
    for channel, s, line in lex(path.read_text(errors='replace')):
        if channel not in CHANNELS:
            continue
        for token in matches(scheme_words(s)):
            rows.append([rel, line, channel, token, s[:120].replace('\n', ' ')])
    return rows


def census(solver: Path = SOLVER) -> dict:
    """Hit rows and counts: area -> channel -> token -> count."""
    rows = []
    for f in sources(solver):
        rows += file_rows(f, f.relative_to(solver).as_posix())
    counts: dict = {}
    for rel, _, channel, token, _ in rows:
        c = counts.setdefault(area_of(rel), {}).setdefault(channel, {})
        c[token] = c.get(token, 0) + 1
    return {'rows': rows, 'counts': counts}


def summary(result: dict) -> str:
    rows, counts = result['rows'], result['counts']
    files = collections.Counter(r[0] for r in rows)
    lines = [f'scheme tokens outside FE/TimeStepping: {len(rows)} in {len(files)} files', '',
             'area, channel: ' + ', '.join(TOKENS) + ', total']
    for area in sorted(counts):
        for channel in CHANNELS:
            c = counts[area].get(channel, {})
            if c:
                lines.append(f'  {area:22s} {channel:10s} ' + ' '.join(f'{c.get(t, 0):5d}' for t in TOKENS)
                             + f' {sum(c.values()):6d}')
    lines += ['', 'files, by hits:'] + [f'  {n:5d} {f}' for f, n in files.most_common()]
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', type=Path, default=SOLVER, help='Code/Source/solver of the tree to scan')
    parser.add_argument('--out', type=Path, help='directory for rows.json and summary.txt')
    args = parser.parse_args(argv)
    result = census(args.solver.resolve())
    text = summary(result)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'rows.json').write_text(json.dumps(result['rows'], indent=0) + '\n')
        (args.out / 'summary.txt').write_text(text)
    print(text, end='')
    return 0


if __name__ == '__main__':
    sys.exit(main())
