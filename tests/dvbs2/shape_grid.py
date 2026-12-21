import argparse
import csv
from pathlib import Path

import numpy as np
from gnuradio.filter import firdes

parser = argparse.ArgumentParser()
parser.add_argument('symbols', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
args.output.mkdir(exist_ok=False)

with (args.output / 'cases.csv').open('w') as manifest:
    writer = csv.writer(manifest, lineterminator='\n')
    for source in sorted(args.symbols.glob('*-*-*')):
        modcod, size, pilots = source.name.split('-')
        unshaped = np.fromfile(source / 'physical.cf32', dtype='<c8')[::2]
        for rolloff in ('0.20', '0.25', '0.35'):
            for sps in (2, 4):
                rate = sps * 500000
                case = f'{source.name}-{rolloff}-{sps}'
                upsampled = np.zeros(len(unshaped) * sps + 40 * sps, dtype=np.complex64)
                upsampled[:len(unshaped) * sps:sps] = unshaped
                taps = np.asarray(firdes.root_raised_cosine(sps, rate, 500000, float(rolloff), 20 * sps + 1), dtype=np.float32)
                np.convolve(upsampled, taps, mode='full').astype('<c8').tofile(args.output / f'{case}.cf32')
                writer.writerow([case, modcod, size, pilots, rolloff, rate, (source / 'transmitted.ts').resolve()])