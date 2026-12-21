import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from performance import MODES, PACKET_BYTES


def compare(data, truth):
    seen = set()
    corrupt = int(len(data) % PACKET_BYTES != 0)
    duplicates = 0
    breaks = 0
    previous = None
    for i in range(0, len(data) - len(data) % PACKET_BYTES, PACKET_BYTES):
        packet = data[i:i + PACKET_BYTES]
        ident = int.from_bytes(packet[4:12], 'big')
        start = ident * PACKET_BYTES
        if packet != truth[start:start + PACKET_BYTES]:
            corrupt += 1
            continue
        duplicates += ident in seen
        breaks += previous is not None and ident != previous + 1
        previous = ident
        seen.add(ident)
    return len(seen), corrupt, duplicates, breaks


parser = argparse.ArgumentParser()
parser.add_argument('input', type=Path)
parser.add_argument('historical_metrics', type=Path)
parser.add_argument('native', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
root = args.output.resolve()
root.mkdir(exist_ok=False)
old = {row['modcod']: row for row in json.loads(args.historical_metrics.read_text())['cases'] if row['level'] == 'clean'}
inputs = {}
with (root / 'cases.csv').open('w') as manifest:
    writer = csv.writer(manifest, lineterminator='\n')
    for modcod, (mode, _) in enumerate(MODES, 1):
        for size in ('normal', 'short'):
            if size == 'short' and mode.endswith('9/10'):
                continue
            historical = mode.lower() + ('-s' if size == 'short' else '')
            directory = args.input / historical.replace('/', '_')
            capture = directory / 'vector.sigmf-data'
            truth = directory / 'ground_truth.ts'
            metadata = json.loads((directory / 'vector.sigmf-meta').read_text())['global']
            assert metadata['core:sampleRate'] == 200000
            assert metadata['org_dvbs2acm:dvbs2']['symbolRate'] == 100000
            assert metadata['org_dvbs2acm:dvbs2']['pilots']
            name = f'{modcod:02}-{size}'
            (root / f'{name}.cf32').symlink_to(capture.resolve())
            # The dataset README records TX alpha 0.35; metadata's 0.20 is not the TX waveform.
            writer.writerow([name, modcod, size, 'on', '0.35', 200000, truth.resolve()])
            inputs[name] = historical, truth

env = {**os.environ, 'JETSTREAM_TEST_DVBS2_GRID': str(root), 'JETSTREAM_TEST_DVBS2_MEASURE': str(root),
       'JETSTREAM_TEST_DVBS2_SYMBOL_RATE': '100000', 'JETSTREAM_TEST_DVBS2_ROLLOFF': '0.35'}
env.pop('JETSTREAM_TEST_DVBS2_ONLY', None)
with (root / 'native.log').open('wb') as log:
    subprocess.run([args.native.resolve(), '[grid]'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

with (root / 'HISTORICAL_CLEAN.md').open('w') as report:
    report.write('# Retained historical clean IQ comparison\n\n'
                 '100 ksym/s, 200 kS/s, TX alpha 0.35. Counts refer to the supplied TS source, not a '
                 'qualified transmitted interval. A source hash mismatch invalidates direct count comparison.\n\n'
                 '| Mode | Same TS SHA | Source packets | Native correct | Historical correct | '
                 'Difference | Native corrupt / duplicates / sequence breaks | Historical same metrics |\n'
                 '|---|---|---:|---:|---:|---:|---|---|\n')
    for name, (mode, truth_path) in inputs.items():
        truth = truth_path.read_bytes()
        previous = old[mode]
        same = hashlib.sha256(truth).hexdigest() == previous['source_sha256']
        valid, corrupt, duplicate, broken = compare((root / f'{name}.native.ts').read_bytes(), truth)
        historical_count = previous['unique_source_packets']
        difference = f'{valid - historical_count:+d}' if same else '—'
        report.write(f'| {mode} | {"Yes" if same else "No"} | {len(truth)//PACKET_BYTES} | {valid} | {historical_count} | '
                     f'{difference} | {corrupt} / {duplicate} / {broken} | '
                     f'{previous["corrupt_packets"]} / {previous["duplicate_packets"]} / {previous["sequence_breaks"]} |\n')
