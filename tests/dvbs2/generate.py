import argparse
import csv
from pathlib import Path

import numpy as np
from gnuradio import blocks, dtv, gr
from gnuradio.filter import firdes

rates = ('1_4', '1_3', '2_5', '1_2', '3_5', '2_3', '3_4', '4_5', '5_6', '8_9', '9_10')
modulations = (
    ('QPSK', 2, rates),
    ('8PSK', 3, ('3_5', '2_3', '3_4', '5_6', '8_9', '9_10')),
    ('16APSK', 4, ('2_3', '3_4', '4_5', '5_6', '8_9', '9_10')),
    ('32APSK', 5, ('3_4', '4_5', '5_6', '8_9', '9_10')),
)
modes = [(name, bits, rate) for name, bits, supported in modulations for rate in supported]
parser = argparse.ArgumentParser()
parser.add_argument('count', type=int)
parser.add_argument('--modcod', type=int, choices=range(1, 29), default=4)
parser.add_argument('--short', action='store_true')
parser.add_argument('--no-pilots', action='store_true')
parser.add_argument('--backend-only', action='store_true')
parser.add_argument('--symbols-only', action='store_true')
parser.add_argument('--gold', type=int, default=0)
parser.add_argument('--source-ts', type=Path)
args = parser.parse_args()
count = args.count
name, width, rate = modes[args.modcod - 1]
if args.short and rate == '9_10':
    parser.error('DVB-S2 short frames do not support 9/10')
if count < 1:
    parser.error('count must be positive')
if not 0 <= args.gold < (1 << 18) - 1:
    parser.error('Gold index must be between 0 and 262142')

rate_index = rates.index(rate)
ldpc_bits = 16200 if args.short else 64800
bch_bits = ((3240, 5400, 6480, 7200, 9720, 10800, 11880, 12600, 13320, 14400)
            if args.short else
            (16200, 21600, 25920, 32400, 38880, 43200, 48600, 51840, 54000, 57600, 58320))[rate_index]
parity = 168 if args.short else (128 if rate in ('8_9', '9_10') else 160 if rate in ('2_3', '5_6') else 192)
k = bch_bits - parity
symbols = ldpc_bits // width
slots = (k - 80) // 8
packet_size = 188
source_count = (count * slots + packet_size - 1) // packet_size + 24
if args.source_ts:
    truth = args.source_ts.read_bytes()
    assert len(truth) >= count * slots and len(truth) % packet_size == 0
else:
    truth = b''.join(bytes([0x47, 1, 0, 0x10 | (i % 16)]) + i.to_bytes(8, 'big') + bytes((i*71+j*37+j*j)%256 for j in range(176)) for i in range(source_count))
Path('source.ts').write_bytes(truth)
s = dtv.STANDARD_DVBS2
f = dtv.FECFRAME_SHORT if args.short else dtv.FECFRAME_NORMAL
r, m = getattr(dtv, f'C{rate}'), getattr(dtv, f'MOD_{name}')
tb = gr.top_block()
source = blocks.file_source(1, 'source.ts', False)
header = dtv.dvb_bbheader_bb(s, f, r, dtv.RO_0_25, dtv.INPUTMODE_NORMAL, dtv.INBAND_OFF, 0, 0)
head = blocks.head(1, count*k)
bb_sink = blocks.file_sink(1, 'bb.bits')
scrambler = dtv.dvb_bbscrambler_bb(s,f,r)
bch = dtv.dvb_bch_bb(s,f,r)
ldpc = dtv.dvb_ldpc_bb(s,f,r,dtv.MOD_OTHER)
interleaver = dtv.dvbs2_interleaver_bb(f,r,m)
mapper = dtv.dvbs2_modulator_bc(f,r,m,dtv.INTERPOLATION_OFF)
tb.connect(source, header, head, scrambler, bch, ldpc, interleaver, mapper)
if not args.backend_only:
    pilots = dtv.PILOTS_OFF if args.no_pilots else dtv.PILOTS_ON
    physical = dtv.dvbs2_physical_cc(f, r, m, pilots, args.gold)
    pl_sink = blocks.file_sink(8, 'physical.cf32')
    tb.connect(mapper, physical, pl_sink)
taps_by_stage = [
    (scrambler, 'scrambled.bits', 1, k),
    (bch, 'bch.bits', 1, bch_bits),
    (ldpc, 'ldpc.bits', 1, ldpc_bits),
    (interleaver, 'mapper.indices', 1, symbols),
    (mapper, 'mapped.cf32', 8, symbols),
]
sinks = []
for stage, path, width, _ in taps_by_stage:
    capture = blocks.file_sink(width, path)
    tb.connect(stage, capture)
    sinks.append(capture)
tb.connect(head, bb_sink)
tb.run()
bb_sink.close()
for sink in sinks:
    sink.close()
for _, path, width, per_frame in taps_by_stage:
    assert Path(path).stat().st_size == count*width*per_frame, path
if not args.backend_only:
    pl_sink.close()
    raw = np.fromfile('physical.cf32', dtype='<c8')
    pilot_symbols = 0 if args.no_pilots else 36 * ((symbols // 90 - 1) // 16)
    assert len(raw) == count * (90 + symbols + pilot_symbols) * 2 and not raw[1::2].any()
    if not args.symbols_only:
        taps = np.asarray(firdes.root_raised_cosine(2, 1000000, 500000, 0.25, 41), dtype=np.float32)
        np.convolve(np.pad(raw, (0, 80)), taps, mode='full').astype('<c8').tofile('tx.cf32')
bits = np.fromfile('bb.bits',dtype=np.uint8)
assert len(bits) == count*k and np.max(bits) == 1
bb = np.packbits(bits.reshape(count,k),axis=1)
assert all(int.from_bytes(row[2:4],'big') == 1504 and int.from_bytes(row[4:6],'big') == slots*8 and row[6] == 0x47 for row in bb)
data = bytearray(bb[:,10:].tobytes())
for offset in range(0,len(data),packet_size):
    data[offset] = 0x47
assert data == truth[:len(data)]
complete = (len(data)-1)//packet_size
Path('transmitted.ts').write_bytes(data[:complete*packet_size])
with open('ledger.csv','w') as output:
    writer = csv.writer(output)
    writer.writerow(['id','first_bbframe','last_bbframe','next_crc_bbframe','interior'])
    for i in range(complete):
        a, b, c = (i*packet_size//slots, (i*packet_size+packet_size-1)//slots, (i+1)*packet_size//slots)
        writer.writerow([i,a,b,c,int(a>=8 and c<count-8)])
print(f'GNU Radio {gr.version()}, {count} PLFRAMEs, {complete} complete packets with following CRC slot')
