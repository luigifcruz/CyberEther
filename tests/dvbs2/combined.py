import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.interpolate import CubicSpline

from performance import MODES, PACKET_BYTES, command, delivery

FRAMES = 24
GUARD = 4
SAMPLE_RATE = 1000000
EXTRA_ESNO_DB = 2.0
CFO_HZ = 2500
CLOCK_PPM = 50
CFO_STEP_HZ = 250
CFO_RAMP_HZ = 180
PHASE_STEP_RAD_PER_SQRT_SECOND = 0.10
SEED = 0xD2B52900


def impair(clean, sign, esno, rng):
    clock = 1 + sign * CLOCK_PPM * 1e-6
    i = np.arange(int((len(clean) - 1) / clock) + 1, dtype=np.float64)
    time = i / SAMPLE_RATE
    warped = CubicSpline(np.arange(len(clean)), clean)(i * clock)
    duration = time[-1]
    after_step = np.maximum(time - duration / 2, 0)
    phase = sign * (0.73 + 2 * np.pi * (CFO_HZ * time + CFO_STEP_HZ * after_step
                                        + CFO_RAMP_HZ * time**2 / (2 * duration)))
    phase += np.cumsum(rng.standard_normal(len(time))) * (PHASE_STEP_RAD_PER_SQRT_SECOND / math.sqrt(SAMPLE_RATE))
    signal = warped * np.exp(1j * phase)
    noise = rng.standard_normal((len(signal), 2), dtype=np.float32).view(np.complex64).ravel()
    gain = math.sqrt(np.mean(np.abs(signal)**2) / 10**(esno / 10))  # 2 SPS, complex noise variance 2.
    measured = 10 * math.log10(2 * np.mean(np.abs(signal)**2) / (gain**2 * np.mean(np.abs(noise)**2)))
    return (signal + noise * gain).astype('<c8'), measured


def reuse_fixtures(root, fixture_dir, modcods):
    archive = json.loads((fixture_dir / 'combined.json').read_text())
    cases = {}
    with (fixture_dir / 'cases.csv').open() as previous, (root / 'cases.csv').open('w') as manifest:
        writer = csv.writer(manifest, lineterminator='\n')
        for row in csv.reader(previous):
            tag, modcod = row[:2]
            if int(modcod) not in modcods:
                continue
            source = Path(row[-1]).parent
            capture = (fixture_dir / f'{tag}.cf32').resolve()
            result = archive['results'][tag]
            with capture.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != result['sha256']:
                    raise RuntimeError(f'Changed IQ fixture: {capture}')
            (root / capture.name).symlink_to(capture)
            writer.writerow(row)
            ids = set(range(result['first_packet'], result['last_packet'] + 1))
            keys = ('mode', 'size', 'esno_db', 'measured_esno_db', 'sign', 'seed', 'sha256', 'first_packet', 'last_packet')
            cases[tag] = (source, ids, {key: result[key] for key in keys})
    if not cases:
        raise ValueError('No requested MODCODs in the retained IQ')
    return cases, archive['settings']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('--modcod', type=int, choices=range(1, 29), nargs='+', default=range(1, 29))
    parser.add_argument('--fixtures', type=Path, help='Reuse retained IQ and verify every recorded hash.')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    if args.fixtures:
        cases, settings = reuse_fixtures(root, args.fixtures, args.modcod)
    else:
        cases, settings = generate_fixtures(root, args.modcod)
    return replay(root, args.native, cases, settings)


def generate_fixtures(root, modcods):
    cases = {}
    with (root / 'cases.csv').open('w') as manifest:
        writer = csv.writer(manifest, lineterminator='\n')
        for modcod in modcods:
            mode, expected = MODES[modcod - 1]
            for short in (False, True):
                if short and mode.endswith('9/10'):
                    continue
                size = 'short' if short else 'normal'
                source = root / f'{modcod:02}-{size}'
                source.mkdir()
                generator = Path(__file__).with_name('generate.py').resolve()
                subprocess.run([sys.executable, generator, str(FRAMES), '--modcod', str(modcod),
                                *(['--short'] if short else [])], cwd=source, check=True)
                clean = np.fromfile(source / 'tx.cf32', dtype='<c8')
                with (source / 'ledger.csv').open() as stream:
                    ids = {int(p['id']) for p in csv.DictReader(stream)
                           if GUARD <= int(p['first_bbframe']) and int(p['next_crc_bbframe']) < FRAMES - GUARD}
                assert ids and max(ids) - min(ids) + 1 == len(ids)
                for sign in (-1, 1):
                    seed = SEED + 4 * modcod + 2 * short + int(sign > 0)
                    esno = expected + 0.25 * short + EXTRA_ESNO_DB
                    iq, measured = impair(clean, sign, esno, np.random.default_rng(seed))
                    tag = f'{source.name}-{sign:+}'
                    iq.tofile(root / f'{tag}.cf32')
                    writer.writerow([tag, modcod, size, 'on', '0.25', SAMPLE_RATE, source / 'transmitted.ts'])
                    cases[tag] = (source, ids, dict(mode=mode, size=size, esno_db=esno, measured_esno_db=measured,
                                  sign=sign, seed=seed, sha256=hashlib.sha256(iq.view(np.uint8)).hexdigest(),
                                  first_packet=min(ids), last_packet=max(ids)))

    settings = dict(frames=FRAMES, guard_frames=GUARD, sample_rate=SAMPLE_RATE, rolloff=0.25, pilots=True,
                    extra_esno_db=EXTRA_ESNO_DB, cfo_hz=CFO_HZ, clock_ppm=CLOCK_PPM, cfo_step_hz=CFO_STEP_HZ,
                    cfo_ramp_hz=CFO_RAMP_HZ, phase_step_rad_per_sqrt_second=PHASE_STEP_RAD_PER_SQRT_SECOND)
    return cases, settings


def replay(root, native, cases, settings):
    env = {**os.environ, 'JETSTREAM_TEST_DVBS2_GRID': str(root), 'JETSTREAM_TEST_DVBS2_MEASURE': str(root),
           'JETSTREAM_TEST_DVBS2_SYMBOL_RATE': '500000', 'JETSTREAM_TEST_DVBS2_ROLLOFF': '0.25',
           'JETSTREAM_TEST_DVBS2_LDPC_LIMIT': '25'}
    env.pop('JETSTREAM_TEST_DVBS2_ONLY', None)
    rc = command([native.resolve(), '[grid]'], root / 'native.log', env=env)
    if rc:
        raise RuntimeError(f'Native replay exited {rc}; see {root / "native.log"}')
    results = {}
    for tag, (source, ids, result) in cases.items():
        truth = (source / 'transmitted.ts').read_bytes()
        capture = root / f'{tag}.native.ts'
        stats = delivery(capture, truth, {ident: {ident} for ident in ids}, rc)
        data = capture.read_bytes() if capture.exists() else b''
        payload = b''.join(packet for i in range(0, len(data), PACKET_BYTES)
                           if int.from_bytes((packet := data[i:i + PACKET_BYTES])[4:12], 'big') in ids)
        expected = truth[min(ids)*PACKET_BYTES:(max(ids)+1)*PACKET_BYTES]
        result.update(stats)
        result['pass'] = rc == 0 and not (stats['corrupt'] or stats['duplicate'] or stats['reordered']) and payload == expected
        results[tag] = result
    (root / 'combined.json').write_text(json.dumps(dict(settings=settings, results=results), indent=2) + '\n')
    passed = sum(row['pass'] for row in results.values())
    print(f'Exact combined-impairment payloads: {passed}/{len(results)}', flush=True)
    return int(passed != len(results))


if __name__ == '__main__':
    sys.exit(main())
