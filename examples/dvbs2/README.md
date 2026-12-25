# DVB-S2 Receiver examples

## File playback

The clean and impaired flowgraphs recover MPEG-TS video from recordings without SDR hardware. Both use QPSK 1/2 normal frames at 500 ksym/s, with pilots and roll-off 0.25. The impaired recording adds AWGN, carrier offset and sample clock offset. Increase Noise Variance in the flowgraph to add noise interactively.

From the repository root, with GNU Radio DTV, NumPy, SciPy and FFmpeg with libx264 installed, generate the inputs in a directory that does not yet exist:

```sh
python3 tests/dvbs2/demo.py build/dvbs2-example
```

Start CyberEther from the repository root and open `examples/dvbs2/clean.yml` or `examples/dvbs2/impaired.yml`. The generator also writes copies with absolute IQ paths into the output directory if you start CyberEther from elsewhere.

The picture appears in the **Frame** block. Native video decoding requires FFmpeg 6 or newer shared libraries. If CyberEther cannot find them, set `CYBERETHER_FFMPEG_DIRECTORY` to their directory before launching.

These are playback examples, not RF sensitivity tests.

## Live RTL-SDR with Pluto transmit

[Open the live graph](live-rtlsdr.yml) in a native Linux build of CyberEther with RTL-SDR support. It shows an RF spectrum and waterfall, the recovered constellation, and decoded video in **Frame**. The graph starts with no device selected so it does not depend on a particular serial number.

1. Connect the RTL-SDR and Pluto on Linux. Use antennas or a properly attenuated coax link, not a direct unattenuated cable. Transmit only on a frequency and at a power permitted at your location. The example uses **1291 MHz**. If you change it, update both the graph and the transmitter.
2. Open `examples/dvbs2/live-rtlsdr.yml` from this checkout. If you launch CyberEther from `build/`, run `./cyberether ../examples/dvbs2/live-rtlsdr.yml`. In the SDR block, choose your RTL-SDR under **Device**. The graph requests **30 dB** manual RX gain with bias tee off and receives at **1 MS/s**.
3. Watch **Frame** in CyberEther.
4. If you do not already have a video MPEG-TS file, generate one with FFmpeg and libx264 from the repository root:

   ```sh
   ffmpeg -f lavfi -i 'testsrc2=size=320x180:rate=15' -t 18 \
     -c:v libx264 -pix_fmt yuv420p -b:v 200k -maxrate 280k \
     -bufsize 200k -g 15 -muxrate 480k \
     -mpegts_flags +resend_headers -f mpegts build/dvbs2-live.ts
   ```

5. Run `dvbs2-tx` from [gr-dvbs2rx](https://github.com/igorauad/gr-dvbs2rx) with Pluto support. It is installed separately from CyberEther. Adjust the Pluto address if needed. The transmitter and receiver both use QPSK 1/2 normal frames, 500 ksym/s, pilots on, roll-off 0.25 and Gold code 0:

   ```sh
   dvbs2-tx -m QPSK1/2 --frame-size normal --pilots -r 0.25 --gold-code 0 \
     -s 500000 --samp-rate 2000000 -f 1291000000 \
     --source file --in-file build/dvbs2-live.ts --in-repeat \
     --sink plutosdr --plutosdr-addr ip:192.168.2.1 --plutosdr-attn 30
   ```

   The last argument sets **TX attenuation**, not RTL-SDR gain. Start attenuated. Stop transmission with Ctrl+C.

Look for the signal in the waterfall, PL lock, a QPSK constellation, and video in **Frame**. Check the SDR buffer loss and receiver BBFRAME FER readouts if video breaks up. The receiver profile is selected manually and must match the transmitter. This repeating video demo checks live decoding, not packet-perfect delivery. For a continuity measurement, use a finite numbered TS source without `--in-repeat`, capture the decoded MPEG-TS, and compare packet IDs and bytes against the source within the received span.
