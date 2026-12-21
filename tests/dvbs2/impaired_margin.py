"""Measure the fixed combined-channel zero-loss point while varying only AWGN."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from combined import EXTRA_ESNO_DB, SAMPLE_RATE, impair, replay
from performance import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('fixtures', type=Path, help='Combined run containing cases.csv and original clean IQ')
    parser.add_argument('--modcod', nargs='+', type=int, choices=range(1, 29), default=range(1, 29))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir()
    archive = json.loads((args.fixtures / 'combined.json').read_text())
    groups = {}
    with (args.fixtures / 'cases.csv').open() as manifest:
        for row in csv.reader(manifest):
            if int(row[1]) in args.modcod:
                groups.setdefault((int(row[1]), row[2]), []).append(row)
    rows = []
    for (modcod, size), pair in sorted(groups.items()):
        mode, ideal = MODES[modcod - 1]
        expected = ideal + (0.25 if size == 'short' else 0)
        directory = root / f'{modcod:02}-{size}'
        directory.mkdir()
        clean = np.fromfile(Path(pair[0][-1]).parent / 'tx.cf32', dtype='<c8')
        points = {}
        for margin in (EXTRA_ESNO_DB, -0.5, 0.0, 0.5, 1.0, 1.5):
            point = directory / f'{margin:+.2f}'
            point.mkdir()
            cases = {}
            with (point / 'cases.csv').open('w') as manifest:
                writer = csv.writer(manifest, lineterminator='\n')
                for row in pair:
                    tag = row[0]
                    record = dict(archive['results'][tag])
                    esno = expected + margin
                    iq, measured = impair(clean, record['sign'], esno, np.random.default_rng(record['seed']))
                    digest = hashlib.sha256(iq.view(np.uint8)).hexdigest()
                    if margin == EXTRA_ESNO_DB and digest != record['sha256']:
                        raise RuntimeError(f'Baseline IQ differs for {tag}')
                    record.update(esno_db=esno, measured_esno_db=measured, sha256=digest)
                    iq.tofile(point / f'{tag}.cf32')
                    writer.writerow(row)
                    ids = set(range(record['first_packet'], record['last_packet'] + 1))
                    cases[tag] = (Path(row[-1]).parent, ids, record)
            points[margin] = replay(point, args.native, cases, {**archive['settings'], 'extra_esno_db': margin}) == 0
            for tag in cases:
                (point / f'{tag}.cf32').unlink()
        passing = sorted(margin for margin, passed in points.items() if passed)
        upper = passing[0] if passing else None
        lower = max((m for m in points if not points[m] and (upper is None or m < upper)), default=None)
        nonmonotonic = upper is not None and any(m > upper and not passed for m, passed in points.items())
        attained = 'Not attained' if upper is None else f'{expected + upper:.2f}'
        bracket = '—' if upper is None else (f'≤{attained}' if lower is None else f'({expected + lower:.2f}, {attained}]')
        rows.append(f'| {mode} | {size} | {expected:.2f} | {attained} | {bracket} | '
                    f'{"—" if upper is None else f"{upper:+.2f}"} | {"Nonmonotonic" if nonmonotonic else "—"} |')
        (root / 'IMPAIRED_MARGIN.md').write_text(
            '# DVB-S2 combined-impairment margins\n\n'
            'Es/N₀ in dB. Expected is the ETSI normal-frame AWGN reference; short adds 0.25 dB. '
            'Attained is the lowest tested point where both signed trials delivered the complete declared TS payload '
            'byte-for-byte. Only AWGN amplitude varies. These are finite sampled points, not QEF thresholds. '
            'See each point’s JSON for measured Es/N₀, waveform hash and packet errors.\n\n'
            '| MODCOD | Frame | Expected | Attained | Sampled bracket | Margin | Note |\n'
            '|---|---|---:|---:|---:|---:|---|\n' + '\n'.join(rows) + '\n')
        print(f'Completed combined margin: {mode} {size}', flush=True)


if __name__ == '__main__':
    main()
