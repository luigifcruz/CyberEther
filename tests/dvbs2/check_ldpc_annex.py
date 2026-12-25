"""Check every extracted code against independent GNU Radio encoder output."""

import sys
from pathlib import Path

import numpy as np
from gnuradio import blocks, dtv, gr

from extract_ldpc import extract


def main():
    rng = np.random.default_rng(471)
    sparse = '--emit-cases' in sys.argv[2:]
    if sparse:
        print('// GNU Radio DTV 3.10.9.2 parity transitions. Generated with check_ldpc_annex.py --emit-cases.')
    for name, codeword, info, rows in extract(Path(sys.argv[1])):
        frame = dtv.FECFRAME_NORMAL if codeword == 64800 else dtv.FECFRAME_SHORT
        rate = getattr(dtv, 'C' + name.split('_', 2)[2])
        source = rng.integers(0, 2, info, dtype=np.uint8)
        if sparse:
            source.fill(0)
            source[[0, 359, 360, info - 1]] = 1
        tb = gr.top_block()
        encoded = blocks.vector_sink_b()
        tb.connect(blocks.vector_source_b(source),
                   dtv.dvb_ldpc_bb(dtv.STANDARD_DVBS2, frame, rate, dtv.MOD_OTHER),
                   encoded)
        tb.run()
        actual = np.asarray(encoded.data(), dtype=np.uint8)
        assert len(actual) == codeword and np.array_equal(actual[:info], source), name
        parity = codeword - info
        offset = np.arange(360) * (parity // 360)
        expected = np.zeros(parity, dtype=np.uint8)
        for group, row in enumerate(rows):
            values = source[group*360:(group+1)*360]
            for address in row:
                expected[(address + offset) % parity] ^= values
        np.bitwise_xor.accumulate(expected, out=expected)
        if not np.array_equal(expected, actual[info:]):
            raise ValueError(f'{name}: parity mismatch against GNU Radio')
        if sparse:
            transitions = np.flatnonzero(np.diff(actual[info:], prepend=0))
            indices = ', '.join(map(str, transitions.tolist()))
            print(f'    {{"{name}", {codeword}, {info}, {{{indices}}}}},')
        else:
            print(name, codeword, info, 'parity exact')


if __name__ == '__main__':
    main()
