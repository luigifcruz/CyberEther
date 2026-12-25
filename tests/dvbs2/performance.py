import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np

# EN 302 307-1 V1.4.1, clause 6, Table 13. Short frames use the midpoint
# of the standard's separately stated 0.2 to 0.3 dB expected degradation.
MODES = (
    ('QPSK1/4', -2.35), ('QPSK1/3', -1.24), ('QPSK2/5', -0.30), ('QPSK1/2', 1.00),
    ('QPSK3/5', 2.23), ('QPSK2/3', 3.10), ('QPSK3/4', 4.03), ('QPSK4/5', 4.68),
    ('QPSK5/6', 5.18), ('QPSK8/9', 6.20), ('QPSK9/10', 6.42),
    ('8PSK3/5', 5.50), ('8PSK2/3', 6.62), ('8PSK3/4', 7.91), ('8PSK5/6', 9.35),
    ('8PSK8/9', 10.69), ('8PSK9/10', 10.98), ('16APSK2/3', 8.97), ('16APSK3/4', 10.21),
    ('16APSK4/5', 11.03), ('16APSK5/6', 11.61), ('16APSK8/9', 12.89), ('16APSK9/10', 13.13),
    ('32APSK3/4', 12.73), ('32APSK4/5', 13.64), ('32APSK5/6', 14.28), ('32APSK8/9', 15.69),
    ('32APSK9/10', 16.05),
)
FRAMES = 136
FIRST = 16
LAST = 112
PACKET_BYTES = 188
LOSS_TARGET = 0.05


def wilson(failures, count):
    p = failures / count
    z = 1.959963984540054
    denominator = 1 + z*z/count
    center = (p + z*z/(2*count)) / denominator
    half = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / denominator
    return max(0, center-half), min(1, center+half)


def expected_frames(source):
    frames = {}
    with (source / 'ledger.csv').open() as stream:
        for packet in csv.DictReader(stream):
            first, last = int(packet['first_bbframe']), int(packet['next_crc_bbframe'])
            if first == last and FIRST <= first < LAST:
                frames.setdefault(first, set()).add(int(packet['id']))
    return frames


def delivery(path, truth, frames, process_code):
    data = path.read_bytes() if path.exists() else b''
    verified = set()
    bad, duplicates, reordered = int(len(data) % PACKET_BYTES != 0), 0, 0
    previous = -1
    for offset in range(0, len(data) - len(data) % PACKET_BYTES, PACKET_BYTES):
        packet = data[offset:offset + PACKET_BYTES]
        ident = int.from_bytes(packet[4:12], 'big')
        start = ident * PACKET_BYTES
        if packet != truth[start:start + PACKET_BYTES]:
            bad += 1
            continue
        duplicates += ident in verified
        reordered += ident < previous
        previous = ident
        verified.add(ident)
    failed = sum(not ids <= verified for ids in frames.values())
    total = len(frames)
    return dict(exit=process_code, failed=failed, total=total, ci=wilson(failed, total),
                packets=len(verified), corrupt=bad, duplicate=duplicates, reordered=reordered,
                qualifies=(process_code == 0 and not (bad or duplicates or reordered) and failed / total <= LOSS_TARGET))


def command(arguments, log, **kwargs):
    with log.open('wb') as output:
        return subprocess.run(arguments, stdout=output, stderr=subprocess.STDOUT, **kwargs).returncode


def test_mode(args, modcod, size):
    name, normal = MODES[modcod - 1]
    expected = normal + (0.25 if size == 'short' else 0)
    source = args.output / f'{modcod:02}-{size}'
    if args.resume and (source / 'complete').exists():
        return
    source.mkdir(exist_ok=False)
    flags = ['--short'] if size == 'short' else []
    generation = [sys.executable, str(Path(__file__).with_name('generate.py').resolve()), str(FRAMES), '--modcod', str(modcod), *flags]
    if command(generation, source / 'generation.log', cwd=source):
        raise RuntimeError(source / 'generation.log')
    clean = np.fromfile(source / 'tx.cf32', dtype='<c8')
    power = np.mean(np.abs(clean)**2, dtype=np.float64)
    seed = args.seed + 2*modcod + (size == 'short')
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((clean.size, 2), dtype=np.float32).view(np.complex64).ravel()
    noise_power = np.mean(np.abs(noise)**2, dtype=np.float64)
    frames = expected_frames(source)
    truth = (source / 'transmitted.ts').read_bytes()
    results = {}

    def trial(offset):
        if offset in results:
            return
        snr = round(expected + offset, 2)
        factor = np.float32(math.sqrt(power / 10**(snr/10)))  # 2 SPS; complex noise variance is 2.
        tag = f'esno-{snr:+.2f}'
        noisy = source / f'{tag}.cf32'
        (clean + factor*noise).astype('<c8', copy=False).tofile(noisy)
        with noisy.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        with (source / 'cases.csv').open('w') as manifest:
            csv.writer(manifest, lineterminator='\n').writerow([tag, modcod, size, 'on', '0.25', 1000000, source / 'transmitted.ts'])
        env = {**os.environ, 'JETSTREAM_TEST_DVBS2_GRID': str(source), 'JETSTREAM_TEST_DVBS2_ONLY': tag,
               'JETSTREAM_TEST_DVBS2_ROLLOFF': '0.25', 'JETSTREAM_TEST_DVBS2_MEASURE': str(source),
               'JETSTREAM_TEST_DVBS2_SYMBOL_RATE': '500000',
               'JETSTREAM_TEST_DVBS2_LDPC_LIMIT': '25'}
        elapsed = {}
        start = monotonic()
        native_code = command([args.native, '[grid]'], source / f'{tag}.native.log', env=env)
        if native_code:
            raise RuntimeError(f'Native replay exited {native_code}; see {source / f"{tag}.native.log"}')
        elapsed['native'] = monotonic() - start
        native = delivery(source / f'{tag}.native.ts', truth, frames, native_code)
        reference = None
        if args.reference and modcod <= 17:
            capture = source / f'{tag}.reference.ts'
            start = monotonic()
            reference_code = command([args.reference, noisy, capture, '--modcod', name, '--frame-size', size,
                                      '--ldpc-iterations', '25'],
                                     source / f'{tag}.reference.log')
            elapsed['reference'] = monotonic() - start
            reference = delivery(capture, truth, frames, reference_code)
        results[offset] = {'es_no_db': snr, 'measured_es_no_db': 10*math.log10(2*power/(factor*factor*noise_power)),
                           'offset_db': offset, 'seed': seed, 'sha256': digest, 'seconds': elapsed,
                           'native': native, 'reference': reference}
        noisy.unlink()
        progress = f'{modcod:02} {name:10} {size:6} {snr:+6.2f} dB: native {native["failed"]}/{native["total"]}'
        if reference is not None:
            progress += f'; external reference {reference["failed"]}/{reference["total"]}'
        elif args.reference:
            progress += '; external reference does not support this MODCOD'
        print(progress, flush=True)
        (source / 'results.json').write_text(json.dumps(sorted(results.values(), key=lambda r: r['es_no_db']), indent=2) + '\n')

    for offset in args.offsets:
        trial(offset)
    if args.refine:
        for receiver in ('native', 'reference'):
            for _ in range(5):
                ordered = sorted((offset, r[receiver]) for offset, r in results.items() if r[receiver] is not None)
                passing = [offset for offset, r in ordered if r['qualifies']]
                if not passing:
                    break
                hi = min(passing)
                failing = [offset for offset, r in ordered if offset < hi and not r['qualifies']]
                if not failing or hi - max(failing) <= 0.5:
                    break
                trial(round((hi + max(failing))/2, 2))
    (source / 'complete').touch()
    print(f'Completed {modcod:02} {name} {size}', flush=True)


def threshold(results, receiver):
    assessed = [point for point in results if point[receiver] is not None]
    if not assessed:
        return 'Unsupported', None
    passed = [point for point in assessed if point[receiver]['qualifies']]
    if not passed:
        return f'>{assessed[-1]["es_no_db"]:.2f} (none qualified)', None
    level = passed[0]['es_no_db']
    below = [point['es_no_db'] for point in assessed if point['es_no_db'] < level]
    evidence = passed[0][receiver]
    lo, hi = evidence['ci']
    bracket = f'({max(below):.2f}, {level:.2f}]' if below else f'≤{level:.2f}'
    return (f'{bracket}; {evidence["failed"]}/{evidence["total"]}, CI {100*lo:.1f}–{100*hi:.1f}%', level)


def report(output, historical, compare_reference=True):
    historical_data = {}
    if historical:
        for point in json.loads(historical.read_text())['cases']:
            if (point['level'] != 'clean' and point['normal_exit_correct_capture']
                    and point['contiguous_correct_capture'] and point['unique_source_packets'] > 0):
                key = point['modcod']
                previous = historical_data.get(key)
                if previous is None or float(point['level']) < float(previous['level']):
                    historical_data[key] = point
    rows = []
    for modcod, (name, ideal) in enumerate(MODES, 1):
        for size in ('normal', 'short'):
            if size == 'short' and name.endswith('9/10'):
                continue
            path = output / f'{modcod:02}-{size}' / 'results.json'
            expected = ideal + (0.25 if size == 'short' else 0)
            if path.exists():
                results = json.loads(path.read_text())
                native, level = threshold(results, 'native')
                reference, ref = threshold(results, 'reference')
            else:
                native, reference, level, ref = 'Not measured', 'Unsupported' if modcod > 17 else 'Not measured', None, None
            offset = f'{level-expected:+.2f}' if level is not None else '—'
            paired = f'{level-ref:+.2f}' if level is not None and ref is not None else '—'
            historical_point = historical_data.get(name.lower() + ('-s' if size == 'short' else ''))
            if historical_point:
                p = historical_point
                old = f'{float(p["level"]):.2f}; {p["unique_source_packets"]}/{p["source_packets"]} packets'
            else:
                old = 'None qualified' if historical else 'Not loaded'
            row = f'| {name} | {size} | {expected:.2f} | {native} | {offset} |'
            rows.append(f'{row} {reference} | {paired} | {old} |' if compare_reference else row)
    introduction = ('# DVB-S2 AWGN replay comparison\n\n'
                    'Es/N0 in dB. Table 13 is a QEF PER reference, not this replay target. Short expected values '
                    'add 0.25 dB (midpoint of the ETSI 0.2–0.3 dB guidance). Offsets from ETSI are descriptive, '
                    'not measured implementation loss at QEF. Paired differences are at the same finite target.\n\n'
                    'Target: ≤5% failed interior frame-delivery proxies, normal process exit, and zero corrupt, '
                    'duplicate or reordered output packets. A frame proxy passes if every packet beginning and '
                    'CRC-confirmed within that frame was recovered. Interior is physical frames 16–111 in a '
                    '136-frame record; acquisition/tail guards are excluded from the denominator, not integrity checks. '
                    'Both receivers see the same IQ (500 ksym/s, 1 MS/s, roll-off 0.25, pilots on, Gold 0), '
                    'with the same 25-iteration LDPC cap. '
                    'Intervals are descriptive 95% Wilson binomial intervals; frame outcomes can be correlated. '
                    'Brackets use adjacent sampled levels, not interpolation. See per-mode JSON for all points, '
                    'seeds, actual Es/N0, hashes and process status. Original pinned reference has no APSK receiver.\n\n'
                    'Historical gr-dvbs2acm values are first byte-correct contiguous captures, including partial '
                    'captures, at 100 ksym/s, 2 SPS and roll-off 0.20. They are not a paired threshold, and '
                    'the original temporary run is unavailable. See the separate archived-IQ comparison for '
                    'the later historical run. Do not subtract these unpaired values as an implementation loss.\n\n'
                    '| MODCOD | Frame | Expected | Native attained; failed/n, 95% CI | Native − expected | Reference attained; failed/n, 95% CI | Native − reference | gr-dvbs2acm first correct capture |\n'
                    '|---|---|---:|---|---:|---|---:|---|\n')
    if not compare_reference:
        introduction = ('# DVB-S2 AWGN-only margins\n\n'
                        'Es/N₀ in dB. Expected is ETSI Table 13 for normal frames, plus 0.25 dB for short frames. '
                        'Attained is the lowest sampled Es/N₀ with at most 5% failed interior frame-delivery proxies '
                        'and no corrupt, duplicate, or reordered packets. Brackets and Wilson intervals describe '
                        'this finite replay, not a QEF implementation-loss measurement.\n\n'
                        '| MODCOD | Frame | Expected | Native attained; failed/n, 95% CI | Native − expected |\n'
                        '|---|---|---:|---|---:|\n')
    with tempfile.NamedTemporaryFile(mode='w', dir=output, delete=False) as file:
        file.write(introduction + '\n'.join(rows) + '\n')
        path = Path(file.name)
    path.replace(output / 'PERFORMANCE.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--modcod', type=int, choices=range(1, 29), nargs='+', default=range(1, 29))
    parser.add_argument('--size', choices=('normal', 'short'), nargs='+', default=('normal', 'short'))
    parser.add_argument('--offsets', type=float, nargs='+', default=(-0.5, 0.5, 2.0, 5.0))
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse complete modes from an identical run.')
    parser.add_argument('--historical', type=Path)
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2))
    parser.add_argument('--seed', type=int, default=0xD2B52600)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.native = args.native.resolve()
    if args.reference:
        args.reference = args.reference.resolve()
    args.output.mkdir(exist_ok=True)
    work = [(modcod, size) for modcod in args.modcod for size in args.size
            if not (size == 'short' and MODES[modcod - 1][0].endswith('9/10'))]
    with ThreadPoolExecutor(args.workers) as workers:
        for _ in workers.map(lambda mode: test_mode(args, *mode), work):
            report(args.output, args.historical, compare_reference=args.reference is not None)


if __name__ == '__main__':
    main()
