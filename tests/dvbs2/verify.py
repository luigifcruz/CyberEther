"""Verify a numbered TS replay against the complete transmitter ledger."""

import argparse
import csv
from pathlib import Path

PACKET_BYTES = 188


def verify(expected, ledger, received, first_missing, last_missing):
    if len(expected) % PACKET_BYTES or len(received) % PACKET_BYTES:
        raise ValueError('partial TS packet')
    if not ledger or not received:
        raise ValueError('empty ledger or replay')

    previous = -1
    delivered = 0
    for start in range(0, len(received), PACKET_BYTES):
        packet = received[start:start + PACKET_BYTES]
        packet_id = int.from_bytes(packet[4:12], 'big')
        if packet_id <= previous:
            raise ValueError(f'duplicate or reordered packet {packet_id} after {previous}')
        begin = packet_id * PACKET_BYTES
        truth = expected[begin:begin + PACKET_BYTES]
        if not truth:
            raise ValueError(f'packet {packet_id} outside transmitter ledger')
        if packet != truth:
            byte = next(i for i, (a, b) in enumerate(zip(packet, truth)) if a != b)
            raise ValueError(f'packet {packet_id}: mismatch at byte {byte}')
        for skipped in range(previous + 1, packet_id):
            if skipped in ledger and not first_missing <= skipped <= last_missing:
                raise ValueError(f'missing interior packet {skipped}')
        if packet_id in ledger:
            if first_missing <= packet_id <= last_missing:
                raise ValueError(f'expected packet {packet_id} to be missing')
            delivered += 1
        previous = packet_id

    trailing = [i for i in ledger if i > previous and not first_missing <= i <= last_missing]
    if trailing:
        raise ValueError(f'missing interior packet {min(trailing)}')
    return delivered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected', type=Path)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('received', type=Path)
    parser.add_argument('--missing', nargs=2, type=int, metavar=('FIRST', 'LAST'))
    args = parser.parse_args()
    with args.ledger.open(newline='') as stream:
        ledger = {int(row['id']) for row in csv.DictReader(stream) if row['interior'] == '1'}
    first, last = args.missing or (0, -1)
    if args.missing and (first > last or first not in ledger or last not in ledger):
        parser.error('missing interval must be ordered and inside the interior ledger')
    try:
        count = verify(args.expected.read_bytes(), ledger, args.received.read_bytes(), first, last)
    except ValueError as error:
        parser.exit(1, f'{error}\n')
    print(f'{count}/{len(ledger)} byte-exact interior packets')


if __name__ == '__main__':
    main()
