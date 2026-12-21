# DVB-S2 AWGN-only margins

Revalidated on receiver revision `d33a3a7552`. Worst observed margin: **+2.00 dB** (QPSK 1/4 short). All 52 modes attained the target.

Es/N₀ in dB. Expected is ETSI Table 13 for normal frames, plus 0.25 dB for short frames. Attained is the lowest sampled Es/N₀ with at most 5% failed interior frame-delivery proxies and no corrupt, duplicate, or reordered packets. Brackets and Wilson intervals describe this finite replay, not a QEF implementation-loss measurement. The channel was AWGN only at 500 ksym/s, 1 MS/s, with pilots, roll-off 0.25, and 25 LDPC iterations. Scoring used frames 16–111 in a 136-frame capture. See the [AWGN replay and scoring script](../../tests/dvbs2/performance.py).

| MODCOD | Frame | Expected | Native attained; failed/n, 95% CI | Native − expected |
|---|---|---:|---|---:|
| QPSK1/4 | normal | -2.35 | (-1.10, -0.73]; 3/96, CI 1.1–8.8% | +1.62 |
| QPSK1/4 | short | -2.10 | (-0.48, -0.10]; 2/95, CI 0.6–7.4% | +2.00 |
| QPSK1/3 | normal | -1.24 | (-0.36, 0.01]; 4/96, CI 1.6–10.2% | +1.25 |
| QPSK1/3 | short | -0.99 | (-0.99, -0.49]; 3/96, CI 1.1–8.8% | +0.50 |
| QPSK2/5 | normal | -0.30 | (-0.30, 0.20]; 2/96, CI 0.6–7.3% | +0.50 |
| QPSK2/5 | short | -0.05 | (0.83, 1.20]; 3/96, CI 1.1–8.8% | +1.25 |
| QPSK1/2 | normal | 1.00 | (1.00, 1.50]; 0/96, CI 0.0–3.8% | +0.50 |
| QPSK1/2 | short | 1.25 | (0.75, 1.25]; 2/96, CI 0.6–7.3% | +0.00 |
| QPSK3/5 | normal | 2.23 | (2.23, 2.73]; 0/96, CI 0.0–3.8% | +0.50 |
| QPSK3/5 | short | 2.48 | (2.48, 2.98]; 0/96, CI 0.0–3.8% | +0.50 |
| QPSK2/3 | normal | 3.10 | (3.10, 3.60]; 0/96, CI 0.0–3.8% | +0.50 |
| QPSK2/3 | short | 3.35 | (2.85, 3.35]; 1/96, CI 0.2–5.7% | +0.00 |
| QPSK3/4 | normal | 4.03 | (4.03, 4.53]; 0/96, CI 0.0–3.8% | +0.50 |
| QPSK3/4 | short | 4.28 | (3.78, 4.28]; 0/96, CI 0.0–3.8% | +0.00 |
| QPSK4/5 | normal | 4.68 | (4.68, 5.18]; 0/96, CI 0.0–3.8% | +0.50 |
| QPSK4/5 | short | 4.93 | (4.43, 4.93]; 0/96, CI 0.0–3.8% | +0.00 |
| QPSK5/6 | normal | 5.18 | (4.68, 5.18]; 1/96, CI 0.2–5.7% | +0.00 |
| QPSK5/6 | short | 5.43 | (4.93, 5.43]; 0/96, CI 0.0–3.8% | +0.00 |
| QPSK8/9 | normal | 6.20 | (5.70, 6.20]; 4/96, CI 1.6–10.2% | +0.00 |
| QPSK8/9 | short | 6.45 | (5.95, 6.45]; 0/96, CI 0.0–3.8% | +0.00 |
| QPSK9/10 | normal | 6.42 | (5.92, 6.42]; 1/96, CI 0.2–5.7% | +0.00 |
| 8PSK3/5 | normal | 5.50 | (5.50, 6.00]; 2/96, CI 0.6–7.3% | +0.50 |
| 8PSK3/5 | short | 5.75 | (5.75, 6.25]; 0/96, CI 0.0–3.8% | +0.50 |
| 8PSK2/3 | normal | 6.62 | (6.62, 7.12]; 0/96, CI 0.0–3.8% | +0.50 |
| 8PSK2/3 | short | 6.87 | (6.37, 6.87]; 2/96, CI 0.6–7.3% | +0.00 |
| 8PSK3/4 | normal | 7.91 | (7.91, 8.41]; 0/96, CI 0.0–3.8% | +0.50 |
| 8PSK3/4 | short | 8.16 | (7.66, 8.16]; 1/96, CI 0.2–5.7% | +0.00 |
| 8PSK5/6 | normal | 9.35 | (9.35, 9.85]; 0/96, CI 0.0–3.8% | +0.50 |
| 8PSK5/6 | short | 9.60 | (9.10, 9.60]; 0/96, CI 0.0–3.8% | +0.00 |
| 8PSK8/9 | normal | 10.69 | (10.19, 10.69]; 0/96, CI 0.0–3.8% | +0.00 |
| 8PSK8/9 | short | 10.94 | (10.44, 10.94]; 0/96, CI 0.0–3.8% | +0.00 |
| 8PSK9/10 | normal | 10.98 | (10.48, 10.98]; 1/96, CI 0.2–5.7% | +0.00 |
| 16APSK2/3 | normal | 8.97 | (8.97, 9.47]; 1/96, CI 0.2–5.7% | +0.50 |
| 16APSK2/3 | short | 9.22 | (8.72, 9.22]; 3/96, CI 1.1–8.8% | +0.00 |
| 16APSK3/4 | normal | 10.21 | (10.21, 10.71]; 0/96, CI 0.0–3.8% | +0.50 |
| 16APSK3/4 | short | 10.46 | (9.96, 10.46]; 1/96, CI 0.2–5.7% | +0.00 |
| 16APSK4/5 | normal | 11.03 | (11.03, 11.53]; 0/96, CI 0.0–3.8% | +0.50 |
| 16APSK4/5 | short | 11.28 | (10.78, 11.28]; 1/96, CI 0.2–5.7% | +0.00 |
| 16APSK5/6 | normal | 11.61 | (11.61, 12.11]; 0/96, CI 0.0–3.8% | +0.50 |
| 16APSK5/6 | short | 11.86 | (11.36, 11.86]; 3/96, CI 1.1–8.8% | +0.00 |
| 16APSK8/9 | normal | 12.89 | (12.39, 12.89]; 1/96, CI 0.2–5.7% | +0.00 |
| 16APSK8/9 | short | 13.14 | (12.64, 13.14]; 1/96, CI 0.2–5.7% | +0.00 |
| 16APSK9/10 | normal | 13.13 | (12.63, 13.13]; 0/96, CI 0.0–3.8% | +0.00 |
| 32APSK3/4 | normal | 12.73 | (12.73, 13.23]; 0/96, CI 0.0–3.8% | +0.50 |
| 32APSK3/4 | short | 12.98 | (12.98, 13.48]; 0/96, CI 0.0–3.8% | +0.50 |
| 32APSK4/5 | normal | 13.64 | (13.64, 14.14]; 0/96, CI 0.0–3.8% | +0.50 |
| 32APSK4/5 | short | 13.89 | (13.39, 13.89]; 4/96, CI 1.6–10.2% | +0.00 |
| 32APSK5/6 | normal | 14.28 | (14.28, 14.78]; 0/96, CI 0.0–3.8% | +0.50 |
| 32APSK5/6 | short | 14.53 | (14.03, 14.53]; 2/96, CI 0.6–7.3% | +0.00 |
| 32APSK8/9 | normal | 15.69 | (15.69, 16.19]; 0/96, CI 0.0–3.8% | +0.50 |
| 32APSK8/9 | short | 15.94 | (15.44, 15.94]; 1/96, CI 0.2–5.7% | +0.00 |
| 32APSK9/10 | normal | 16.05 | (15.55, 16.05]; 1/96, CI 0.2–5.7% | +0.00 |
