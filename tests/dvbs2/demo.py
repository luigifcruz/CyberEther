import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def graph(name, path, port):
    examples = Path(__file__).resolve().parents[2] / 'examples' / 'dvbs2'
    template = (examples / f'{name}.yml').read_text()
    return template.replace(
        "filepath: 'build/dvbs2-example/" + path.name + "'",
        f'filepath: {json.dumps(str(path))}',
    ).replace('port: 5500', f'port: {port}')


parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--seconds', type=int, default=18)
parser.add_argument('--port', type=int, default=5500)
args = parser.parse_args()
output = args.output.resolve()
output.mkdir(exist_ok=False)
video = output / 'video.ts'
subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'warning', '-filter_threads', '1',
                '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=15',
                '-t', str(args.seconds), '-threads', '1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-b:v', '200k', '-maxrate', '280k', '-bufsize', '200k', '-g', '15',
                '-muxrate', '480k', '-mpegts_flags', '+resend_headers', '-f', 'mpegts', video], check=True)
frame_count = (video.stat().st_size - 24 * 188) // 4016
subprocess.run([sys.executable, Path(__file__).with_name('generate.py').resolve(), str(frame_count),
                '--source-ts', video], cwd=output, check=True)
clean = np.fromfile(output / 'tx.cf32', dtype='<c8')
# Mild seeded impairments for the demo, not a benchmark threshold; the GUI Noise
# Generator can add additional Gaussian IQ noise interactively in either graph.
seed, cfo, ppm, esno = 0xD2B520, 2500, 20, 10
rng = np.random.default_rng(seed)
variance = float(np.mean(np.abs(clean)**2, dtype=np.float64)) / 10**(esno/10)
with (output / 'impaired.cf32').open('wb') as file:
    for first in range(0, clean.size, 1 << 19):
        index = np.arange(first, min(first + (1 << 19), clean.size), dtype=np.float64)
        clock = index / (1 + ppm*1e-6)
        left = clock.astype(np.int64)
        fraction = (clock-left).astype(np.float32)
        samples = clean[left]*(1-fraction) + clean[np.minimum(left+1, clean.size-1)]*fraction
        carrier = np.exp(2j*np.pi*cfo*index/1e6).astype(np.complex64)
        noise = rng.standard_normal((index.size, 2), dtype=np.float32).view(np.complex64).ravel()
        (samples*carrier + noise*np.float32(np.sqrt(variance))).astype('<c8', copy=False).tofile(file)
(output / 'clean.yml').write_text(graph('clean', output / 'tx.cf32', args.port))
(output / 'impaired.yml').write_text(graph('impaired', output / 'impaired.cf32', args.port))
(output / 'channel.json').write_text(json.dumps({'seed': seed, 'cfo_hz': cfo, 'clock_ppm': ppm,
                                                'es_no_db': esno, 'port': args.port}, indent=2) + '\n')