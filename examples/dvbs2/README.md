# DVB-S2 Receiver examples

These flowgraphs recover MPEG-TS video from clean and impaired recordings without SDR hardware. Both use QPSK 1/2 normal frames at 500 ksym/s, with pilots and roll-off 0.25. The impaired recording adds AWGN, carrier offset and sample clock offset. Increase Noise Variance in the flowgraph to add noise interactively.

From the repository root, with GNU Radio DTV, NumPy, SciPy and FFmpeg with libx264 installed, generate the inputs in a directory that does not yet exist:

```sh
python3 tests/dvbs2/demo.py build/dvbs2-example
```

Start CyberEther from the repository root and open `examples/dvbs2/clean.yml` or `examples/dvbs2/impaired.yml`. The generator also writes copies with absolute IQ paths into the output directory if you start CyberEther from elsewhere.

Start the player before opening the flowgraph:

```sh
ffplay udp://127.0.0.1:5500
```

Open one flowgraph at a time; they share the UDP port. These are playback examples, not RF sensitivity tests.
