import argparse
import csv
from pathlib import Path
import os
import re
import subprocess

from performance import MODES, PACKET_BYTES


def score(path, source):
    if not path.exists():
        return None
    expected = len(source) // PACKET_BYTES
    data = path.read_bytes()
    correct = set()
    previous = None
    corrupt = int(len(data) % PACKET_BYTES != 0)
    gaps = wraps = duplicates = 0
    for i in range(0, len(data) - len(data) % PACKET_BYTES, PACKET_BYTES):
        packet = data[i:i + PACKET_BYTES]
        ident = int.from_bytes(packet[4:12], 'big')
        start = ident * PACKET_BYTES
        if packet != source[start:start + PACKET_BYTES]:
            corrupt += 1
            continue
        duplicates += ident in correct
        if previous is not None and ident != previous + 1:
            if previous == expected - 1 and ident == 0:
                wraps += 1
            else:
                gaps += 1
        correct.add(ident)
        previous = ident
    return len(correct), expected, corrupt, gaps, duplicates, wraps


def display(result):
    if result is None:
        return 'Missing output'
    correct, source, corrupt, gaps, duplicates, wraps = result
    qualifiers = f'{correct}/{source} ({100*correct/source:.1f}%)'
    qualifies = correct * 5 >= source * 4 and not (corrupt or gaps) and (not duplicates or wraps)
    return qualifiers, f'{corrupt} / {gaps} / {duplicates} / {wraps}', qualifies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plugin', type=Path)
    parser.add_argument('truth', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--modcod', type=int, nargs='+', default=range(1, 29))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    old = {}
    for line in (args.plugin / 'docs/VALIDATION.md').read_text().splitlines():
        fields = line.strip('|').split('|')
        if len(fields) == 7 and fields[0].strip().startswith('`'):
            old[fields[0].strip().strip('`')] = fields[5].strip()
    assert len(old) == 52
    archived = args.plugin / 'results'
    inputs = {}
    with (root / 'cases.csv').open('w') as manifest:
        writer = csv.writer(manifest, lineterminator='\n')
        for modcod in args.modcod:
            mode = MODES[modcod - 1][0].lower()
            for size in ('normal', 'short'):
                historical = mode + ('-s' if size == 'short' else '')
                if historical not in old:
                    continue
                snr = old[historical]
                slug = historical.replace('/', '_')
                record = f'{slug}_{snr}'
                baseline = archived / 's2_revalidation_20261029' / record
                plugin_output = archived / 'plugin-full-sweep-05' / record / 'received.ts'
                truth = args.truth / slug / 'ground_truth.ts'
                reference = baseline / 'received.ts'
                for extension in ('qpsk14-extension-01', 'plugin-upper-snr-01'):
                    alternative = archived / extension / record
                    if (alternative / 'tx.iq').is_file():
                        baseline = alternative
                        plugin_output = alternative / 'received.ts'
                        reference = None
                        if extension == 'qpsk14-extension-01':
                            # The extension sent the full normal-mode source for both frame sizes.
                            truth = args.truth / mode.replace('/', '_') / 'ground_truth.ts'
                            plugin_output = alternative / 'rx/received.ts'
                        break
                capture = baseline / 'tx.iq'
                if not capture.is_file():
                    raise FileNotFoundError(capture)
                name = f'{modcod:02}-{size}'
                (root / f'{name}.cf32').symlink_to(capture.resolve())
                writer.writerow([name, modcod, size, 'on', '0.20', 200000, truth.resolve()])
                inputs[name] = historical, snr, capture, truth, plugin_output, reference

    env = {**os.environ, 'JETSTREAM_TEST_DVBS2_GRID': str(root), 'JETSTREAM_TEST_DVBS2_MEASURE': str(root),
           'JETSTREAM_TEST_DVBS2_SYMBOL_RATE': '100000', 'JETSTREAM_TEST_DVBS2_ROLLOFF': '0.20',
           'JETSTREAM_TEST_DVBS2_LDPC_LIMIT': '25'}
    env.pop('JETSTREAM_TEST_DVBS2_ONLY', None)
    with (root / 'native.log').open('wb') as log:
        subprocess.run([args.native.resolve(), '[grid]'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    passes = 0
    with (root / 'HISTORICAL_AWGN.md').open('w') as report, (root / 'paths.csv').open('w') as paths:
        writer = csv.writer(paths, lineterminator='\n')
        writer.writerow(['mode', 'archive_snr', 'iq', 'truth', 'historical_plugin_ts', 'reference_ts'])
        report.write('# DVB-S2 exact historical operating-point replay\n\n'
                     'Each row replays the same archived IQ used by the older plugin at its reported first passing '
                     'point. 100 ksym/s, 200 kS/s, roll-off 0.20, pilots on, cap 25. This is source-file coverage, '
                     'not FER; native passes at ≥80% with no corrupt data or interior sequence breaks, '
                     'allowing archived source wraps. Counts are recomputed from saved bytes against the current '
                     'source, not copied from old reports. A missing reference output is not a decoding result.\n\n'
                     '| Mode | Archived TX Es/N0 | Native source coverage | Old plugin coverage | GNU Radio coverage | '
                     'Native corrupt / interior breaks / repeats / wraps | Native historical criterion |\n'
                     '|---|---:|---|---|---|---|---|\n')
        for key, (mode, snr, iq, truth_path, old_plugin, reference) in inputs.items():
            writer.writerow([mode, snr, iq, truth_path, old_plugin, reference])
            truth = truth_path.read_bytes()
            unique, issues, qualifies = display(score(root / f'{key}.native.ts', truth))
            old = score(old_plugin, truth)
            ref = score(reference, truth) if reference else None
            old_display = display(old)[0] if old else 'Missing output'
            ref_display = display(ref)[0] if ref else 'Not recorded'
            passes += qualifies
            report.write(f'| {mode} | {snr} | {unique} | {old_display} | {ref_display} | {issues} | '
                         f'{"PASS" if qualifies else "FAIL"} |\n')
        report.write(f'\nNative historical criterion: {passes}/{len(inputs)}.\n')


if __name__ == '__main__':
    main()
