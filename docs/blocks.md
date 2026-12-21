---
title: Blocks
description: The catalog of blocks that ship with CyberEther.
order: 220
category: Usage
---

Every node you place on a CyberEther canvas is a block. This catalog lists every built-in block, organized by the five domains shown in the block picker: **Core**, **DSP**, **IO**, **Visualization**, and **ML**.

The **Type** column lists each block's stable identifier, which is what gets written into `.yml` flowgraph files and used when creating blocks programmatically. Every block also ships with detailed usage notes and parameter descriptions inside the app itself: right-click any block on the canvas and select **Documentation** to read it.

## Common Pipeline Patterns

If you are browsing the catalog to figure out which blocks work together, here are three classic chains:

- **Spectrum analysis:** Connect `signal_generator` (set to `CF32`) or `sdr` to `spectrum_analyzer`, or chain `fft`, `amplitude`, and `range` into `lineplot` and `waterfall`.
- **Live FM radio:** Connect `sdr` to `filter`, `fm`, `rational_resampler`, and `audio`.
- **Custom prototyping:** Connect `sdr` or `file_reader` to `python`, then to `constellation` or `lineplot`.

## Core

Tensor plumbing, math, reshaping, metadata helpers, and custom Python scripts and Samurai kernels that glue signal chains together.

| Block | Type | Summary |
|---|---|---|
| Add | `add` | Adds two tensors element by element, with broadcasting. |
| Arithmetic | `arithmetic` | Reduces a tensor along an axis using an arithmetic operation. |
| Cast | `cast` | Casts the input to a type. |
| Comparator | `comparator` | Compares inputs for numerical similarity. |
| Complex Merge | `complex_merge` | Merges two signals into a complex one. |
| Complex Split | `complex_split` | Splits complex samples into two real signals. |
| Duplicate | `duplicate` | Copies and transfers signal data. |
| Expand Dims | `expand_dims` | Inserts a new dimension of size 1 at a specified axis. |
| Flatten | `flatten` | Flattens a tensor to one dimension. |
| Multiply | `multiply` | Multiplies two tensors element by element, with broadcasting. |
| Multiply Constant | `multiply_constant` | Multiplies input by a constant value. |
| Ones Tensor | `ones_tensor` | Creates a tensor filled with ones. |
| Pad | `pad` | Adds zeros to the end of a tensor. |
| Permutation | `permutation` | Reorders tensor axes with a user-defined permutation. |
| Python | `python` | Runs custom Python compute code. |
| Range | `range` | Normalizes input using an affine range mapping. |
| Remove Indices | `remove_indices` | Removes entries by index. |
| Reshape | `reshape` | Changes the shape of a tensor. |
| Samurai | `samurai` | Runs a custom Samurai GPU kernel. |
| Selector | `selector` | Selects one input or one channel of an axis. |
| Signal Attributes | `signal_attributes` | Sets the sample rate and center frequency of a signal. |
| Signal Axes | `signal_axes` | Assigns signal roles to tensor dimensions. |
| Slice | `slice` | Extracts a subset of a tensor. |
| Squeeze Dims | `squeeze_dims` | Removes a dimension of size 1 at a specified axis. |
| Throttle | `throttle` | Limits data flow rate by introducing time delays. |
| Unpad | `unpad` | Removes padding from a tensor. |

## DSP

Signal-processing transforms, filters, demodulators, resamplers, waveform generators, channel decoders, and broadcast receivers.

| Block | Type | Summary |
|---|---|---|
| ADS-B Decoder | `adsb` | Decodes ADS-B Mode S frames and sends aircraft positions to a map. |
| AGC | `agc` | Normalizes a signal to a target RMS level. |
| AIS Decoder | `ais` | Decodes AIS ship reports for a map. |
| AM Demodulator | `am` | Demodulates an amplitude-modulated signal. |
| Amplitude | `amplitude` | Calculates the amplitude of a signal in decibels. |
| ATSC 1.0 Channel | `atsc1_channel` | Plays one program of an ATSC stream. |
| ATSC 1.0 Receiver | `atsc1_receiver` | Receives 8-VSB broadcasts as MPEG-TS. |
| ATSC 3.0 Channel | `atsc3_channel` | Plays one service of an ATSC pipe. |
| ATSC 3.0 Receiver | `atsc3_receiver` | Decodes a broadcast pipe into IP datagrams. |
| BCH Decoder | `bch_decoder` | Corrects BCH codewords. |
| DAB Channel | `dab_channel` | Plays one service of a DAB ensemble. |
| DAB Receiver | `dab_receiver` | Decodes a DAB ensemble and its services. |
| Decimator | `decimator` | Decimates a signal along its sample axis. |
| Deinterleaver | `deinterleaver` | Undoes interleaving on symbols or soft bits. |
| DVB-S2 Receiver | `dvbs2_receiver` | Recovers a single constant-coding DVB-S2 MPEG transport stream. See [AWGN-only margins](dvbs2/AWGN_MARGIN.md) and [combined-impairment margins](dvbs2/IMPAIRED_MARGIN.md). |
| FFT | `fft` | Performs the Fast Fourier Transform. |
| Filter | `filter` | Filters and resamples a signal. |
| Filter Taps | `filter_taps` | Generates FIR bandpass filter coefficients. |
| FM Demodulator | `fm` | Demodulates a frequency-modulated signal. |
| Fold | `fold` | Folds the input signal along its sample axis. |
| Invert | `invert` | Shifts a signal so that the following FFT is centered. |
| LDPC Decoder | `ldpc_decoder` | Decodes LDPC codewords from soft bits. |
| MPEG-TS Deframer | `mpegts_deframer` | Turns decoded packets into an MPEG-TS stream. |
| MPEG-TS Program | `mpegts_program` | Keeps one program of a transport stream. |
| OFDM Sync | `ofdm_sync` | Removes guard intervals from OFDM symbols. |
| Overlap Add | `overlap_add` | Sums overlap with buffer for streaming convolution. |
| Phase Correction | `phase_correction` | Applies a phase rotation to a complex signal. |
| Pilot Equalizer | `pilot_equalizer` | Equalizes OFDM carriers and gathers cells. |
| PSK Demodulator | `psk_demod` | Demodulates PSK signals with carrier and timing recovery. |
| Rational Resampler | `rational_resampler` | Resamples a signal by a rational factor. |
| RRC Filter | `rrc_filter` | Applies a root-raised-cosine matched filter to a PSK signal. |
| Reed-Solomon Decoder | `rs_decoder` | Corrects Reed-Solomon codewords. |
| Signal Generator | `signal_generator` | Generates synthetic waveforms, noise, and chirps. |
| Soft Demapper | `soft_demapper` | Turns constellation symbols into soft bits. |
| Squelch | `squelch` | Passes input only when signal strength is above a threshold. |
| Viterbi Decoder | `viterbi_decoder` | Decodes convolutional codes from soft bits. |
| Window | `window` | Generates a Blackman window function. |

## IO

Sources and sinks connecting CyberEther to radios, audio playback devices, files, and network streams. For radio drivers, WebUSB, sweeps, and audio setup, see [Hardware And Devices](/docs/hardware).

| Block | Type | Summary |
|---|---|---|
| Audio | `audio` | Plays audio through a sound device. |
| File Reader | `file_reader` | Reads signal samples from a file. |
| File Writer | `file_writer` | Writes signal samples to a file. |
| SDR | `sdr` | Receives samples from a USB radio. |
| SDR Sweep | `sdr_sweep` | Sweeps a radio across a wide band. |
| TCP Receiver | `tcp_receiver` | Receives data streams over TCP. |
| TCP Transmitter | `tcp_transmitter` | Sends data streams over TCP. |
| UDP Receiver | `udp_receiver` | Receives data streams over UDP. |
| UDP Transmitter | `udp_transmitter` | Sends data streams over UDP. |
| Video Decoder | `video_decoder` | Decodes compressed video and audio. |
| WebSocket Receiver | `websocket_receiver` | Receives data streams over WebSocket. |
| WebSocket Transmitter | `websocket_transmitter` | Sends data streams over WebSocket. |
| ZeroMQ Receiver | `zeromq_receiver` | Receives data streams over ZeroMQ. |
| ZeroMQ Transmitter | `zeromq_transmitter` | Sends data streams over ZeroMQ. |

## Visualization

Interactive views and live documentation notes rendered on the GPU directly inside their node or in detached dock tiles.

| Block | Type | Summary |
|---|---|---|
| Constellation | `constellation` | Displays a constellation scatter plot. |
| Eye Diagram | `eye_diagram` | Displays an eye diagram of an oversampled signal. |
| Frame | `frame` | Displays images and heat maps. |
| Lineplot | `lineplot` | Displays a live line plot of each buffer. |
| Map | `map` | Displays targets, receivers, and circles on a world map. |
| Note | `note` | Displays formatted Markdown text inside a node. |
| Spectrum Analyzer | `spectrum_analyzer` | Displays a spectrum trace and waterfall of complex samples. |
| Waterfall | `waterfall` | Displays the spectrum over time as a scrolling waterfall. |
| 3D Waterfall | `waterfall_3d` | Displays spectrum history as a 3D surface. |

## ML

Neural-network inference on live signal tensors, available in builds compiled with ONNX Runtime (`-Dinference=enabled`).

| Block | Type | Summary |
|---|---|---|
| ONNX Inference | `onnx_inference` | Runs an ONNX model on input tensors. |

## Extending the Catalog

Need a block that is not listed here? You have three options:

- Write custom processing in minutes with no compiler using the [Python Block](/docs/python-block).
- Add community or third-party `.cep` bundles by following [Installing Plugins](/docs/installing-plugins).
- Build native high-performance C++ blocks and compute modules with [Blocks And Modules](/docs/blocks-and-modules).
