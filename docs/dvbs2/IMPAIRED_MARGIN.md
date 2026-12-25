# DVB-S2 combined-impairment margins

Revalidated on receiver revision `d33a3a7552`. Worst observed margin: **+1.50 dB** (QPSK 1/4 normal). All 52 modes attained the target.

Es/N₀ in dB. Expected is the ETSI normal-frame AWGN reference; short adds 0.25 dB. Attained is the lowest tested point where both signed trials delivered the complete declared TS payload byte-for-byte. Only AWGN amplitude varies. These are finite sampled points, not QEF thresholds. The run used 500 ksym/s, 1 MS/s, pilots, 0.25 roll-off, and 25 LDPC iterations. Each signed trial includes ±2,500 Hz carrier offset, a same-sign 250 Hz step and 180 Hz ramp, ±50 ppm sample-clock drift, and 0.10 rad/√s Wiener phase noise. The first and last four frames of each 24-frame burst are declared guards. See the [margin sweep](../../tests/dvbs2/impaired_margin.py) and [scoring script](../../tests/dvbs2/combined.py).

| MODCOD | Frame | Expected | Attained | Sampled bracket | Margin | Note |
|---|---|---:|---:|---:|---:|---|
| QPSK1/4 | normal | -2.35 | -0.85 | (-1.35, -0.85] | +1.50 | — |
| QPSK1/4 | short | -2.10 | -0.60 | (-1.10, -0.60] | +1.50 | — |
| QPSK1/3 | normal | -1.24 | 0.26 | (-0.24, 0.26] | +1.50 | — |
| QPSK1/3 | short | -0.99 | 0.51 | (0.01, 0.51] | +1.50 | — |
| QPSK2/5 | normal | -0.30 | 0.20 | (-0.30, 0.20] | +0.50 | — |
| QPSK2/5 | short | -0.05 | 0.45 | (-0.05, 0.45] | +0.50 | — |
| QPSK1/2 | normal | 1.00 | 2.50 | (2.00, 2.50] | +1.50 | — |
| QPSK1/2 | short | 1.25 | 2.25 | (1.75, 2.25] | +1.00 | — |
| QPSK3/5 | normal | 2.23 | 2.73 | (2.23, 2.73] | +0.50 | — |
| QPSK3/5 | short | 2.48 | 2.98 | (2.48, 2.98] | +0.50 | — |
| QPSK2/3 | normal | 3.10 | 3.60 | (3.10, 3.60] | +0.50 | — |
| QPSK2/3 | short | 3.35 | 3.85 | (3.35, 3.85] | +0.50 | — |
| QPSK3/4 | normal | 4.03 | 4.53 | (4.03, 4.53] | +0.50 | — |
| QPSK3/4 | short | 4.28 | 4.28 | (3.78, 4.28] | +0.00 | — |
| QPSK4/5 | normal | 4.68 | 5.18 | (4.68, 5.18] | +0.50 | — |
| QPSK4/5 | short | 4.93 | 4.93 | (4.43, 4.93] | +0.00 | — |
| QPSK5/6 | normal | 5.18 | 5.18 | (4.68, 5.18] | +0.00 | — |
| QPSK5/6 | short | 5.43 | 5.43 | (4.93, 5.43] | +0.00 | — |
| QPSK8/9 | normal | 6.20 | 6.20 | (5.70, 6.20] | +0.00 | — |
| QPSK8/9 | short | 6.45 | 6.45 | (5.95, 6.45] | +0.00 | — |
| QPSK9/10 | normal | 6.42 | 6.42 | (5.92, 6.42] | +0.00 | — |
| 8PSK3/5 | normal | 5.50 | 7.00 | (6.50, 7.00] | +1.50 | — |
| 8PSK3/5 | short | 5.75 | 6.25 | (5.75, 6.25] | +0.50 | — |
| 8PSK2/3 | normal | 6.62 | 8.12 | (7.62, 8.12] | +1.50 | — |
| 8PSK2/3 | short | 6.87 | 7.37 | (6.87, 7.37] | +0.50 | — |
| 8PSK3/4 | normal | 7.91 | 8.41 | (7.91, 8.41] | +0.50 | — |
| 8PSK3/4 | short | 8.16 | 8.66 | (8.16, 8.66] | +0.50 | — |
| 8PSK5/6 | normal | 9.35 | 9.85 | (9.35, 9.85] | +0.50 | — |
| 8PSK5/6 | short | 9.60 | 9.60 | (9.10, 9.60] | +0.00 | — |
| 8PSK8/9 | normal | 10.69 | 10.69 | (10.19, 10.69] | +0.00 | — |
| 8PSK8/9 | short | 10.94 | 10.94 | (10.44, 10.94] | +0.00 | — |
| 8PSK9/10 | normal | 10.98 | 10.98 | (10.48, 10.98] | +0.00 | — |
| 16APSK2/3 | normal | 8.97 | 9.97 | (9.47, 9.97] | +1.00 | — |
| 16APSK2/3 | short | 9.22 | 9.72 | (9.22, 9.72] | +0.50 | — |
| 16APSK3/4 | normal | 10.21 | 10.71 | (10.21, 10.71] | +0.50 | — |
| 16APSK3/4 | short | 10.46 | 10.96 | (10.46, 10.96] | +0.50 | — |
| 16APSK4/5 | normal | 11.03 | 11.53 | (11.03, 11.53] | +0.50 | — |
| 16APSK4/5 | short | 11.28 | 11.78 | (11.28, 11.78] | +0.50 | — |
| 16APSK5/6 | normal | 11.61 | 12.11 | (11.61, 12.11] | +0.50 | — |
| 16APSK5/6 | short | 11.86 | 12.36 | (11.86, 12.36] | +0.50 | — |
| 16APSK8/9 | normal | 12.89 | 13.39 | (12.89, 13.39] | +0.50 | — |
| 16APSK8/9 | short | 13.14 | 13.14 | (12.64, 13.14] | +0.00 | — |
| 16APSK9/10 | normal | 13.13 | 13.63 | (13.13, 13.63] | +0.50 | — |
| 32APSK3/4 | normal | 12.73 | 13.23 | (12.73, 13.23] | +0.50 | — |
| 32APSK3/4 | short | 12.98 | 13.48 | (12.98, 13.48] | +0.50 | — |
| 32APSK4/5 | normal | 13.64 | 14.14 | (13.64, 14.14] | +0.50 | — |
| 32APSK4/5 | short | 13.89 | 13.89 | (13.39, 13.89] | +0.00 | — |
| 32APSK5/6 | normal | 14.28 | 14.78 | (14.28, 14.78] | +0.50 | — |
| 32APSK5/6 | short | 14.53 | 14.53 | (14.03, 14.53] | +0.00 | — |
| 32APSK8/9 | normal | 15.69 | 16.19 | (15.69, 16.19] | +0.50 | — |
| 32APSK8/9 | short | 15.94 | 15.94 | (15.44, 15.94] | +0.00 | — |
| 32APSK9/10 | normal | 16.05 | 16.05 | (15.55, 16.05] | +0.00 | — |
