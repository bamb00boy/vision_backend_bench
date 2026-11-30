# Results

The speed and the energy of every backend of vbb, each with every model it can be given, were
measured on an Apple M1 Pro (8 cores: 6 for performance, 2 for efficiency; 16 GB) under macOS
27.2.1, on 29 November 2026. The Mac was plugged in, with Low Power Mode off. Each of the 21
setups was run three times in each pipeline, 126 runs in all, by
[scripts/measure.sh](../scripts/measure.sh), and the runs were summarised by `vbb-results`. The
figures are the medians of a setup's three runs. How they were measured, and how far they can be
trusted, is described after the findings.

## Findings

In the threaded pipeline (vbb's default), from the least energy per frame to the most:

| Backend | Model | Inference (p50) | Throughput | Chip's energy per frame | CPU / GPU / Neural Engine | vbb's own, on the CPU |
|---|---|---:|---:|---:|---|---:|
| `coreml-all` | NeuralNetwork, rewritten | 2.5 ms | 385 fps | 6.6 mJ | 2.7 / 0.0 / 4.0 | 3.1 mJ |
| `coreml-ane` | ML Program, 16-bit, rewritten | 1.9 ms | 453 fps | 8.2 mJ | 6.1 / 0.0 / 2.2 | 4.1 mJ |
| `coreml-ane` | NeuralNetwork, rewritten | 2.5 ms | 386 fps | 8.7 mJ | 4.8 / 0.0 / 3.9 | 3.3 mJ |
| `coreml-all` | ML Program, 16-bit, rewritten | 1.9 ms | 441 fps | 8.8 mJ | 6.7 / 0.0 / 2.1 | 4.3 mJ |
| `coreml-all` | NeuralNetwork | 4.6 ms | 210 fps | 9.3 mJ | 5.4 / 0.9 / 3.0 | 3.1 mJ |
| `coreml-gpu` | ML Program, 32-bit | 5.6 ms | 173 fps | 19.4 mJ | 7.2 / 12.3 / 0.0 | 8.4 mJ |
| `ort-coreml-gpu` | ONNX | 8.0 ms | 124 fps | 20.8 mJ | 9.8 / 10.9 / 0.0 | 7.7 mJ |
| `coreml-gpu` | ML Program, 16-bit | 5.6 ms | 175 fps | 21.6 mJ | 11.5 / 10.2 / 0.0 | 8.0 mJ |
| `mpsgraph` | ONNX | 4.8 ms | 207 fps | 21.7 mJ | 8.2 / 13.5 / 0.0 | 7.1 mJ |
| `coreml-all` | ML Program, 16-bit | 6.2 ms | 160 fps | 24.9 mJ | 20.9 / 0.0 / 4.0 | 16.7 mJ |
| `coreml-ane` | ML Program, 16-bit | 6.2 ms | 160 fps | 27.4 mJ | 23.3 / 0.0 / 4.0 | 16.7 mJ |
| `mlx-gpu` | ONNX | 4.1 ms | 244 fps | 31.5 mJ ¹ | 1.2 / 30.3 / 0.0 | 4.8 mJ |
| `coreml-gpu` | NeuralNetwork | 4.8 ms | 204 fps | 32.3 mJ | 10.5 / 22.0 / 0.0 | 7.3 mJ |
| `coreml-ane` | NeuralNetwork | 5.0 ms | 197 fps | 41.4 mJ | 35.8 / 0.0 / 5.7 | 32.8 mJ |
| `ort-coreml-ane` | ONNX | 4.5 ms | 212 fps | 46.9 mJ | 42.1 / 0.0 / 4.9 | 35.8 mJ |
| `ort-coreml-all` | ONNX | 4.6 ms | 212 fps | 47.0 mJ | 42.1 / 0.0 / 4.8 | 35.7 mJ |
| `coreml-cpu` | NeuralNetwork | 14.0 ms | 71 fps | 75.4 mJ | 75.6 / -0.2 / 0.0 | 79.2 mJ |
| `ort-coreml-cpu` | ONNX | 12.8 ms | 78 fps | 77.4 mJ | 77.4 / 0.0 / 0.0 | 52.9 mJ |
| `coreml-cpu` | ML Program, 32-bit | 13.5 ms | 73 fps | 84.2 mJ | 84.2 / 0.0 / 0.0 | 58.5 mJ |
| `ort-cpu` | ONNX | 13.6 ms | 74 fps | 143.8 mJ | 143.8 / 0.1 / 0.0 | 122.5 mJ |
| `mlx-cpu` | ONNX | 63.0 ms | 16 fps | 305.2 mJ | 305.1 / 0.1 / 0.0 | 254.2 mJ |

¹ Too low, by 3 to 4 mJ at least (see
[How far the figures can be trusted](#how-far-the-figures-can-be-trusted)).

The chip's energy is that of the CPU, the GPU and the Neural Engine above their idle power, from
powermetrics; vbb's own is the CPU energy of vbb's threads, as accounted by macOS. A setup's three
runs differed by about a quarter of its median, on average (the ranges are given in the full
tables below), so differences of a few millijoules between setups aren't meaningful.

- **The Neural Engine was the fastest and the most frugal, once the model could be run on it
  whole.** With the models rewritten for it, YOLOX-Nano was run by Core ML in 1.9 ms (the 16-bit
  ML Program) or 2.5 ms (the NeuralNetwork model), for 6.6 to 8.8 mJ a frame: less than half the
  energy of the best GPU setups (19 to 22 mJ), and about a twentieth of that of ONNX Runtime on the
  CPU (144 mJ). At 453 frames per second, 3.7 W above idle were drawn by the chip, against
  10.6 W for `ort-cpu` at 74.
- **Without the rewrites, parts of the model were left to the CPU, and most of the gain was
  lost** (see [The Neural Engine's fallback](#the-neural-engines-fallback)): 160 to 197 frames per
  second, for 25 to 41 mJ a frame, most of it on the CPU.
- **With `coreml-all`, the NeuralNetwork model's fallback was given to the GPU instead of the
  CPU**, by Core ML itself, and nearly as little energy was used as with the rewritten models
  (9.3 mJ), at about half their speed. For the ML Program, the CPU was still used.
- **Through ONNX Runtime, the Neural Engine was as fast as with Core ML itself and the same
  format (4.5 against 5.0 ms), but the model was not rewritten for it**: the ONNX model is
  converted to the NeuralNetwork format by ONNX Runtime when it's loaded, with the same parts left
  to the CPU, and 47 mJ were used per frame. The rewrites are made in vbb's Core ML export only;
  were the ONNX model itself rewritten, they would presumably be gained there too, but that wasn't
  tried.
- **On the GPU**, 19 to 32 mJ were used per frame. The model was run fastest there by MLX (4.1 ms,
  244 frames per second), but with the most energy spent on the GPU (30 mJ); about two thirds as
  much was used in all with Core ML's ML Program in 32-bit floats, and with MPSGraph.
- **On the CPU**, about 40% less energy was used by Core ML, whose CPU path is served by Apple's
  Accelerate libraries, than by ONNX Runtime's own code (84 against 144 mJ), at the same speed
  (13.5 ms). MLX on the CPU was the slowest (63 ms) and the most costly (305 mJ).
- **The threaded pipeline gained most on the GPU and the Neural Engine**, where the model took
  least time: 75% over the sequential one with MPSGraph, 23% to 50% with Core ML on the GPU, 26%
  to 36% with the rewritten models on the Neural Engine, and 6% with `ort-cpu`. At 453 frames per
  second, the threaded pipeline was held back by the decoding of the video, not by the model: a
  frame's read took 2.0 ms (p50) there, the same as when the video is only read, frame after frame
  (`--dry-run`: 2.0 ms), against 0.45 ms in the sequential pipeline, in which the decoder works
  ahead while the model runs.
- **On the GPU, the inference itself took longer in the sequential pipeline**: 7.5 ms against
  4.8 ms with MPSGraph, and 7.8 against 5.6 ms with Core ML's 32-bit ML Program, but not with MLX.
  The cause wasn't investigated; the GPU is left idle between frames in the sequential pipeline
  only, by which its clock may be lowered.
- **The Neural Engine was the slowest to start**: an ML Program was loaded for it by Core ML in
  0.8 s, and a NeuralNetwork model in 1.5 to 1.8 s (also through ONNX Runtime), against 0.05 to
  0.3 s for the CPU and the GPU. On the GPU, the first run took 30 to 170 ms, against 8 to 35 ms on
  the Neural Engine.

### The Neural Engine's fallback

Where Core ML plans to run each operation is read from its compute plan and printed by vbb. In the
models made directly from the ONNX file, two parts of YOLOX were planned for the CPU: the six
slices of its Focus layer, at the very start (in the NeuralNetwork model), and the two larger
max-pools, of 9×9 and 13×13, of its SPP layer, in the middle of the network (in both models). Each
frame was therefore taken from the Neural Engine to the CPU and back, and the CPU was kept busy
with it.

In the models rewritten for the Neural Engine by
[scripts/export_coreml.py](../scripts/export_coreml.py), these are written as operations that it
runs: the Focus layer and the convolution after it as one 6×6 convolution of stride 2, and each
of the two max-pools as a chain of 5×5 ones (two for the 9×9, three for the 13×13). The same
numbers are computed: on the golden frame, the same figures were found for each rewritten model as
for the model it was made from (see [backends.md](backends.md#correctness)). In the NeuralNetwork model,
all 360 layers are then planned for the Neural Engine; in the ML Program, all but the conversions
of the input and the output, at its two ends.

| `coreml-ane`, threaded | Planned for the CPU | Inference (p50) | Throughput | Chip's energy per frame | vbb's own, on the CPU |
|---|---|---:|---:|---:|---:|
| ML Program, 16-bit | the 2 max-pools, and the input's and output's conversions | 6.2 ms | 160 fps | 27.4 mJ | 16.7 mJ |
| the same, rewritten | the input's and output's conversions | 1.9 ms | 453 fps | 8.2 mJ | 4.1 mJ |
| NeuralNetwork | the 6 slices and the 2 max-pools | 5.0 ms | 197 fps | 41.4 mJ | 32.8 mJ |
| the same, rewritten | nothing | 2.5 ms | 386 fps | 8.7 mJ | 3.3 mJ |

The 16-bit ML Program is the less precise of the two on the Neural Engine, rewritten or not: its
boxes overlapped YOLOX's by at least 0.75 on the golden frame, against 0.99 with the NeuralNetwork
model.

### ONNX Runtime's spinning threads

ONNX Runtime's worker threads were found, during these measurements, to spin while they waited,
each on a core of its own, for the whole of each run in which Core ML ran the model on the Neural
Engine; the inference was slowed by it, and the CPU's energy raised. For the four `ort-coreml-*`
backends, the spinning is now turned off (`session.intra_op.allow_spinning`); for `ort-cpu`, where
the threads do the work themselves, it's kept, as the inference is faster with it (16.8 against
18.6 ms, for about 5% more energy). These figures were measured in trial runs before the session,
with Low Power Mode on:

| | With spinning (before) | Without (now) |
|---|---:|---:|
| `ort-coreml-ane`, inference (p50) | 8.4 ms | 5.0 to 6.3 ms |
| `ort-coreml-ane`, vbb's own CPU energy per frame | 45 mJ | 25.5 mJ |
| `ort-coreml-all`, threaded throughput | 114 fps | 170 fps |
| `ort-coreml-ane` with 6 threads, inference (p50) | 11.2 ms | 5.0 ms |

### Low Power Mode

macOS's Low Power Mode was found to be on, for the battery and the charger alike, when these
measurements were begun, and it was turned off for the session. With it on, `ort-cpu`'s inference
took 16.8 ms, and about 85 mJ of CPU energy were used by vbb per frame, in trial runs; with it
off, 13.6 ms and 122 mJ: with it on, the chip was slower, but less energy was spent on each frame.
The figures of [benchmarks.md](benchmarks.md) that were measured before these (all but the
pipeline's) were most likely measured with it on, as `ort-cpu`'s inference took 16.8 ms throughout
that time. Their comparisons with one another hold, but not their values.

## How the figures were measured

### The session

The setups were run by [scripts/measure.sh](../scripts/measure.sh) in turn: a round of all 21 in
the threaded pipeline, then all 21 in the sequential one, three times over, so that a slow change
in the machine's state, such as its temperature or work begun in the background, would be spread
over all of them. Before each run, the machine was left to settle for 5 s. In each run, 600
frames of the test video (1080p, H.264, decoded by AVFoundation) were timed, after 30 warm-up
frames, with the video restarted when it ended (`--loop`), and ONNX Runtime was given 2 threads.
The session took 38 minutes. The Mac was kept awake, with its display on, and was otherwise left
alone; its thermal state wasn't found to have changed (`pmset -g therm`, at the start and the end).

### Speed

The times of each stage and the throughput are measured as for any run of vbb (see
[architecture.md](architecture.md#flow)).
For each setup, the median of its three runs is given, and the range of its throughput and its
energy.

### Energy

Two energies are measured:

- **vbb's own CPU energy**, as accounted to its threads by macOS (`proc_pid_rusage`'s
  `ri_energy_nj`), over the timed frames. It's measured in every run, without sudo. Neither the
  GPU's nor the Neural Engine's energy is in it, nor any work done for vbb by other processes.
- **The chip's energy**, from a log written by `powermetrics` (which is run with sudo) with its
  `cpu_power`, `gpu_power` and `ane_power` samplers, a sample every 100 ms. Before the model is
  loaded, vbb waits, idle, so that the chip's idle power is measured; the energy per frame of each
  of the CPU, the GPU and the Neural Engine is then (its average power over the timed frames − its
  idle power) × the time of the timed frames / their number. The power drawn by the rest of the
  system is thus taken out, as far as it's the same while vbb runs as while it waits.

In this session, vbb waited for 5 s, of which the last 3 s were used for the idle power, as
described below; vbb now waits for 7 s, of which the last 5 are used.

The time of each of powermetrics' samples is given only to the second, but its length to a
hundredth of a millisecond. From the points at which the seconds change, the times of the samples
are worked out, as is described in [src/powermetrics.cpp](../src/powermetrics.cpp), to within a
millisecond. As a check, the chip's power was found to fall at the end of each run within 4 ms of
the end given by vbb's own times, in the median run, and within 25 ms in 80% of the runs, as far
as can be told from samples of about 118 ms.

### What the session showed about the method

The times at which vbb waited and ran are kept in each report, so that the chip's energy can be
worked out again from the log, by `vbb-results --power-log`. Two flaws of the method were found
in the session's log, and fixed, and every figure above was worked out again from the log after
it.

- **The times of a long log couldn't be fitted by one start.** The samples' lengths, as given by
  powermetrics (about 118 ms each, rather than 100), were found to add up to about a millisecond
  more than the time that passed in every 10 minutes. With one start for the whole log, as was
  first assumed, the times of 87 of the 126 runs could only be placed to within half a second. The
  log is now cut into stretches, each as long as one start fits it (about 10 minutes, in this
  log), and the times are found to within half a millisecond in each.
- **vbb's wait wasn't idle throughout.** Averaged over the 126 waits, the chip's power was found to
  be raised from about 0.5 to 1.5 s after vbb was started (to 2.6 to 2.8 W, against 1.1 to 2.1 W
  in the rest of the wait), though vbb itself only waited, and again from about 3 to 4 s (to 2.1 to
  2.7 W). The first 2 s of each wait are now left out; the second rise is still in the part that's
  used, and its cause isn't known. With 0, 1, 2 or 3 s left out, a setup's three runs differed by
  33%, 32%, 27% and 29% of their median, on average, and the chip's CPU energy above idle fell short
  of vbb's own (which it can't truly do) by more than 0.3 W in 18, 15, 11 and 13 of the 126 runs.
  These differences are small, and 2 s was chosen on the very runs it was judged by, so it's a
  reasonable choice rather than an established one.

An idle power averaged over all the session's waits, instead of each run's own, was also tried,
as a steadier baseline. It was found no better: its runs differed by 34% of their median, and as
many runs (11) fell short. From one sixth of the session to another, the idle power varied from 1.2
to 2.2 W, so the power drawn by the rest of the system during a run is presumably better measured
by the wait just before it.

### How far the figures can be trusted

- **powermetrics' figures are macOS's own estimates**, not measurements at the wall, and how they
  are made isn't documented; they may differ between versions of macOS, and between Macs.
- **The idle power varied from wait to wait**, by 0.8 W (as a standard deviation) about its mean
  of 1.7 W, with the rest of the system's work: in the sixth of the session in which the
  sequential pipeline's first round was run, it averaged 2.2 W. An error of 0.8 W in the idle power
  is 1.8 mJ over a frame of 2.2 ms (the fastest), and 11 mJ over one of 13.5 ms. The medians of
  three runs, with their ranges, are given for that reason, and the shortest runs (1.3 to 2.1 s,
  of the rewritten models on the Neural Engine) are the least certain. Two setups for which the
  same plan was made by Core ML, `coreml-ane` and `coreml-all` with the rewritten NeuralNetwork
  model, differed by 2 mJ in the threaded pipeline and by 4 mJ in the sequential one.
- **The chip's CPU energy above idle should be at least vbb's own**, and it was so, by 0.6 W, in
  the median run, but not in every run, nor in every setup's median: it fell short by more than
  0.3 W in 11 runs, of 10 setups, where the wait must have been raised by other work. For `mlx-gpu`,
  threaded, the CPU's idle power was 2.0 and 3.2 W before two of its three runs, so that 0.2 to
  0.3 W was left above it for a run in which 1.1 to 1.2 W was used by vbb alone: its CPU energy (1.2
  mJ, against vbb's own 4.8 mJ) is too low, and so is its total, by 3 to 4 mJ at least. For
  `coreml-cpu` with the NeuralNetwork model, threaded, it fell 3.5 mJ short of vbb's 79 mJ.
- **vbb's own CPU energy is the steadier figure**, and is given beside the chip's. In the setups
  run on the CPU, the chip's CPU energy was otherwise 10 to 51 mJ above it (21 mJ for `ort-cpu`,
  threaded): energy spent by the rest of the CPU, and by other processes, rather than by vbb's
  threads.
- One Mac, one model (YOLOX-Nano, at 416×416, one frame at a time) and one video were measured.

## All the figures

As printed by `vbb-results --power-log` for the session's 126 reports.

### Threaded pipeline, queues of 4 frames

| Backend | Model | Runs | Load ms | First run ms | fps | fps range |
|---|---|---:|---:|---:|---:|---:|
| `ort-cpu` | `yolox_nano.onnx` | 3 | 126.7 | 20.6 | 73.9 | 69.2–75.5 |
| `ort-coreml-cpu` | `yolox_nano.onnx` | 3 | 311.7 | 25.8 | 77.7 | 75.2–78.1 |
| `ort-coreml-gpu` | `yolox_nano.onnx` | 3 | 303.9 | 112.7 | 124.1 | 124.0–125.9 |
| `ort-coreml-ane` | `yolox_nano.onnx` | 3 | 1790.5 | 17.5 | 212.2 | 201.1–215.2 |
| `ort-coreml-all` | `yolox_nano.onnx` | 3 | 1592.1 | 14.5 | 211.5 | 188.6–212.9 |
| `coreml-cpu` | `yolox_nano_fp32.mlpackage` | 3 | 190.3 | 18.6 | 73.3 | 66.0–73.9 |
| `coreml-gpu` | `yolox_nano_fp32.mlpackage` | 3 | 215.5 | 118.5 | 172.5 | 171.1–185.1 |
| `coreml-gpu` | `yolox_nano_fp16.mlpackage` | 3 | 227.7 | 125.6 | 175.1 | 155.3–178.6 |
| `coreml-ane` | `yolox_nano_fp16.mlpackage` | 3 | 842.3 | 13.5 | 159.8 | 159.7–159.9 |
| `coreml-all` | `yolox_nano_fp16.mlpackage` | 3 | 820.6 | 13.3 | 160.4 | 159.5–160.9 |
| `coreml-ane` | `yolox_nano_fp16_ane.mlpackage` | 3 | 765.4 | 7.8 | 453.2 | 435.6–453.3 |
| `coreml-all` | `yolox_nano_fp16_ane.mlpackage` | 3 | 791.7 | 7.5 | 440.8 | 431.4–456.3 |
| `coreml-cpu` | `yolox_nano_nn.mlmodel` | 3 | 108.6 | 30.4 | 71.0 | 70.1–71.1 |
| `coreml-gpu` | `yolox_nano_nn.mlmodel` | 3 | 140.4 | 66.3 | 203.8 | 198.8–203.8 |
| `coreml-ane` | `yolox_nano_nn.mlmodel` | 3 | 1713.2 | 16.7 | 196.6 | 194.5–198.0 |
| `coreml-all` | `yolox_nano_nn.mlmodel` | 3 | 1612.4 | 34.5 | 209.7 | 203.7–218.6 |
| `coreml-ane` | `yolox_nano_nn_ane.mlmodel` | 3 | 1451.3 | 9.4 | 386.1 | 378.9–392.1 |
| `coreml-all` | `yolox_nano_nn_ane.mlmodel` | 3 | 1480.8 | 10.2 | 385.3 | 373.5–395.7 |
| `mpsgraph` | `yolox_nano.onnx` | 3 | 86.1 | 171.2 | 207.2 | 203.7–207.5 |
| `mlx-gpu` | `yolox_nano.onnx` | 3 | 69.4 | 59.3 | 243.8 | 236.9–245.2 |
| `mlx-cpu` | `yolox_nano.onnx` | 3 | 51.0 | 139.2 | 15.9 | 15.7–15.9 |

The p50 and p95 of each stage, in milliseconds:

| Backend | Model | Read | Letterbox | Convert | Inference | Postprocess | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `ort-cpu` | `yolox_nano.onnx` | 0.58 / 0.88 | 0.40 / 0.44 | 0.05 / 0.08 | 13.57 / 14.36 | 0.05 / 0.07 | 148.47 / 153.74 |
| `ort-coreml-cpu` | `yolox_nano.onnx` | 0.53 / 0.87 | 0.42 / 0.46 | 0.06 / 0.09 | 12.77 / 13.69 | 0.05 / 0.07 | 141.66 / 145.33 |
| `ort-coreml-gpu` | `yolox_nano.onnx` | 0.59 / 0.77 | 0.47 / 0.51 | 0.06 / 0.09 | 8.03 / 8.42 | 0.05 / 0.08 | 88.80 / 91.18 |
| `ort-coreml-ane` | `yolox_nano.onnx` | 0.54 / 0.87 | 0.43 / 0.49 | 0.05 / 0.09 | 4.50 / 6.04 | 0.05 / 0.07 | 50.54 / 61.68 |
| `ort-coreml-all` | `yolox_nano.onnx` | 0.55 / 0.97 | 0.44 / 0.49 | 0.05 / 0.10 | 4.57 / 6.01 | 0.05 / 0.07 | 51.17 / 60.89 |
| `coreml-cpu` | `yolox_nano_fp32.mlpackage` | 0.60 / 1.06 | 0.40 / 0.45 | 0.07 / 0.11 | 13.53 / 14.64 | 0.04 / 0.07 | 149.85 / 155.08 |
| `coreml-gpu` | `yolox_nano_fp32.mlpackage` | 0.57 / 0.68 | 0.44 / 0.48 | 0.05 / 0.09 | 5.63 / 6.67 | 0.04 / 0.07 | 63.06 / 72.38 |
| `coreml-gpu` | `yolox_nano_fp16.mlpackage` | 0.56 / 0.70 | 0.44 / 0.48 | 0.05 / 0.09 | 5.58 / 7.11 | 0.04 / 0.07 | 61.34 / 76.16 |
| `coreml-ane` | `yolox_nano_fp16.mlpackage` | 0.53 / 0.70 | 0.40 / 0.44 | 0.05 / 0.08 | 6.18 / 6.71 | 0.04 / 0.06 | 68.69 / 70.86 |
| `coreml-all` | `yolox_nano_fp16.mlpackage` | 0.54 / 0.71 | 0.40 / 0.45 | 0.05 / 0.08 | 6.15 / 6.82 | 0.04 / 0.06 | 68.31 / 71.03 |
| `coreml-ane` | `yolox_nano_fp16_ane.mlpackage` | 2.03 / 4.37 | 0.38 / 0.45 | 0.05 / 0.08 | 1.86 / 2.59 | 0.04 / 0.07 | 5.19 / 9.79 |
| `coreml-all` | `yolox_nano_fp16_ane.mlpackage` | 2.05 / 4.42 | 0.38 / 0.45 | 0.05 / 0.08 | 1.85 / 2.63 | 0.04 / 0.07 | 5.35 / 8.34 |
| `coreml-cpu` | `yolox_nano_nn.mlmodel` | 0.55 / 0.99 | 0.40 / 0.45 | 0.06 / 0.09 | 13.99 / 14.72 | 0.04 / 0.07 | 154.59 / 157.79 |
| `coreml-gpu` | `yolox_nano_nn.mlmodel` | 0.54 / 0.86 | 0.41 / 0.50 | 0.05 / 0.09 | 4.79 / 5.95 | 0.04 / 0.07 | 53.50 / 61.75 |
| `coreml-ane` | `yolox_nano_nn.mlmodel` | 0.53 / 0.76 | 0.40 / 0.46 | 0.05 / 0.09 | 4.95 / 6.05 | 0.04 / 0.06 | 55.36 / 62.55 |
| `coreml-all` | `yolox_nano_nn.mlmodel` | 0.71 / 1.03 | 0.60 / 0.77 | 0.08 / 0.11 | 4.55 / 6.56 | 0.06 / 0.11 | 51.82 / 63.77 |
| `coreml-ane` | `yolox_nano_nn_ane.mlmodel` | 0.64 / 2.02 | 0.54 / 0.61 | 0.07 / 0.09 | 2.51 / 2.99 | 0.05 / 0.09 | 28.20 / 30.80 |
| `coreml-all` | `yolox_nano_nn_ane.mlmodel` | 0.65 / 2.07 | 0.55 / 0.64 | 0.08 / 0.09 | 2.53 / 3.00 | 0.06 / 0.10 | 28.33 / 30.14 |
| `mpsgraph` | `yolox_nano.onnx` | 0.56 / 0.76 | 0.44 / 0.48 | 0.06 / 0.09 | 4.80 / 5.41 | 0.05 / 0.07 | 53.05 / 58.35 |
| `mlx-gpu` | `yolox_nano.onnx` | 0.67 / 0.98 | 0.52 / 0.62 | 0.09 / 0.13 | 4.05 / 4.38 | 0.06 / 0.09 | 44.88 / 47.48 |
| `mlx-cpu` | `yolox_nano.onnx` | 0.66 / 0.93 | 0.42 / 0.47 | 0.07 / 0.10 | 63.01 / 64.22 | 0.05 / 0.08 | 693.34 / 702.57 |

The energy per frame, in millijoules: the chip's, above its idle power, from powermetrics' log, and vbb's own on the CPU, as accounted by macOS:

| Backend | Model | Idle W | CPU | GPU | Neural Engine | Total | Total range | vbb, CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ort-cpu` | `yolox_nano.onnx` | 1.41 | 143.76 | 0.08 | 0.00 | 143.82 | 137.79–148.60 | 122.48 |
| `ort-coreml-cpu` | `yolox_nano.onnx` | 1.46 | 77.37 | 0.03 | 0.00 | 77.42 | 70.31–93.71 | 52.89 |
| `ort-coreml-gpu` | `yolox_nano.onnx` | 1.85 | 9.75 | 10.86 | 0.00 | 20.78 | 19.47–24.11 | 7.72 |
| `ort-coreml-ane` | `yolox_nano.onnx` | 1.37 | 42.10 | -0.03 | 4.87 | 46.94 | 45.65–47.77 | 35.82 |
| `ort-coreml-all` | `yolox_nano.onnx` | 1.60 | 42.05 | 0.00 | 4.82 | 46.97 | 43.83–49.52 | 35.72 |
| `coreml-cpu` | `yolox_nano_fp32.mlpackage` | 1.51 | 84.15 | 0.01 | 0.00 | 84.16 | 83.17–105.03 | 58.50 |
| `coreml-gpu` | `yolox_nano_fp32.mlpackage` | 2.48 | 7.21 | 12.27 | 0.00 | 19.43 | 7.51–22.60 | 8.43 |
| `coreml-gpu` | `yolox_nano_fp16.mlpackage` | 1.54 | 11.51 | 10.21 | 0.00 | 21.63 | 19.72–26.31 | 7.99 |
| `coreml-ane` | `yolox_nano_fp16.mlpackage` | 1.16 | 23.32 | 0.04 | 3.95 | 27.38 | 20.59–35.04 | 16.71 |
| `coreml-all` | `yolox_nano_fp16.mlpackage` | 1.86 | 20.93 | 0.00 | 3.97 | 24.88 | 21.80–25.52 | 16.68 |
| `coreml-ane` | `yolox_nano_fp16_ane.mlpackage` | 1.54 | 6.12 | -0.03 | 2.16 | 8.15 | 6.79–8.46 | 4.07 |
| `coreml-all` | `yolox_nano_fp16_ane.mlpackage` | 1.27 | 6.68 | 0.01 | 2.08 | 8.75 | 8.48–9.07 | 4.25 |
| `coreml-cpu` | `yolox_nano_nn.mlmodel` | 2.78 | 75.63 | -0.23 | 0.00 | 75.39 | 71.94–102.15 | 79.15 |
| `coreml-gpu` | `yolox_nano_nn.mlmodel` | 1.32 | 10.53 | 21.98 | 0.00 | 32.33 | 31.70–37.89 | 7.31 |
| `coreml-ane` | `yolox_nano_nn.mlmodel` | 1.57 | 35.77 | -0.02 | 5.73 | 41.42 | 41.14–41.55 | 32.84 |
| `coreml-all` | `yolox_nano_nn.mlmodel` | 1.17 | 5.37 | 0.87 | 2.97 | 9.26 | 6.19–10.31 | 3.09 |
| `coreml-ane` | `yolox_nano_nn_ane.mlmodel` | 1.14 | 4.80 | -0.01 | 3.87 | 8.68 | 8.61–9.27 | 3.27 |
| `coreml-all` | `yolox_nano_nn_ane.mlmodel` | 1.91 | 2.66 | -0.01 | 3.95 | 6.61 | 5.88–6.73 | 3.14 |
| `mpsgraph` | `yolox_nano.onnx` | 1.37 | 8.23 | 13.49 | 0.00 | 21.73 | 14.00–26.31 | 7.06 |
| `mlx-gpu` | `yolox_nano.onnx` | 2.07 | 1.22 | 30.31 | 0.00 | 31.53 | 31.14–45.56 | 4.84 |
| `mlx-cpu` | `yolox_nano.onnx` | 1.50 | 305.13 | 0.10 | 0.00 | 305.23 | 298.33–385.64 | 254.24 |

A small negative figure is one where the power during the run was a little below the idle power:
the GPU's or the Neural Engine's, where it wasn't used.

### Sequential pipeline

| Backend | Model | Runs | Load ms | First run ms | fps | fps range |
|---|---|---:|---:|---:|---:|---:|
| `ort-cpu` | `yolox_nano.onnx` | 3 | 119.9 | 17.6 | 69.9 | 69.5–70.3 |
| `ort-coreml-cpu` | `yolox_nano.onnx` | 3 | 323.7 | 17.0 | 72.1 | 71.1–72.6 |
| `ort-coreml-gpu` | `yolox_nano.onnx` | 3 | 331.7 | 111.8 | 115.3 | 114.3–117.4 |
| `ort-coreml-ane` | `yolox_nano.onnx` | 3 | 1636.3 | 13.5 | 183.6 | 180.4–186.7 |
| `ort-coreml-all` | `yolox_nano.onnx` | 3 | 1665.2 | 11.9 | 178.6 | 176.3–180.8 |
| `coreml-cpu` | `yolox_nano_fp32.mlpackage` | 3 | 193.2 | 15.0 | 69.7 | 69.4–70.5 |
| `coreml-gpu` | `yolox_nano_fp32.mlpackage` | 3 | 220.7 | 117.5 | 114.9 | 114.3–116.0 |
| `coreml-gpu` | `yolox_nano_fp16.mlpackage` | 3 | 222.4 | 117.8 | 126.7 | 125.7–126.8 |
| `coreml-ane` | `yolox_nano_fp16.mlpackage` | 3 | 836.6 | 16.9 | 140.2 | 140.1–141.0 |
| `coreml-all` | `yolox_nano_fp16.mlpackage` | 3 | 841.8 | 14.2 | 137.6 | 137.2–138.3 |
| `coreml-ane` | `yolox_nano_fp16_ane.mlpackage` | 3 | 772.0 | 11.8 | 357.5 | 321.4–363.7 |
| `coreml-all` | `yolox_nano_fp16_ane.mlpackage` | 3 | 779.7 | 9.8 | 349.4 | 340.7–353.3 |
| `coreml-cpu` | `yolox_nano_nn.mlmodel` | 3 | 82.7 | 19.9 | 65.4 | 64.2–65.9 |
| `coreml-gpu` | `yolox_nano_nn.mlmodel` | 3 | 134.4 | 73.7 | 165.5 | 165.1–166.4 |
| `coreml-ane` | `yolox_nano_nn.mlmodel` | 3 | 1599.8 | 14.8 | 167.4 | 166.0–168.5 |
| `coreml-all` | `yolox_nano_nn.mlmodel` | 3 | 1631.3 | 28.3 | 203.6 | 202.4–206.9 |
| `coreml-ane` | `yolox_nano_nn_ane.mlmodel` | 3 | 1465.4 | 10.1 | 283.2 | 277.5–296.1 |
| `coreml-all` | `yolox_nano_nn_ane.mlmodel` | 3 | 1469.1 | 10.5 | 290.5 | 290.2–299.2 |
| `mpsgraph` | `yolox_nano.onnx` | 3 | 70.5 | 157.5 | 118.4 | 117.8–122.1 |
| `mlx-gpu` | `yolox_nano.onnx` | 3 | 81.5 | 30.1 | 200.5 | 191.5–201.9 |
| `mlx-cpu` | `yolox_nano.onnx` | 3 | 54.6 | 88.1 | 15.7 | 14.9–15.7 |

The p50 and p95 of each stage, in milliseconds:

| Backend | Model | Read | Letterbox | Convert | Inference | Postprocess | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `ort-cpu` | `yolox_nano.onnx` | 0.51 / 0.69 | 0.31 / 0.33 | 0.05 / 0.05 | 13.34 / 14.08 | 0.04 / 0.06 | 14.27 / 15.06 |
| `ort-coreml-cpu` | `yolox_nano.onnx` | 0.50 / 0.71 | 0.31 / 0.33 | 0.04 / 0.05 | 12.79 / 13.58 | 0.04 / 0.07 | 13.68 / 14.75 |
| `ort-coreml-gpu` | `yolox_nano.onnx` | 0.49 / 0.58 | 0.36 / 0.37 | 0.05 / 0.05 | 7.93 / 8.39 | 0.05 / 0.07 | 8.87 / 9.45 |
| `ort-coreml-ane` | `yolox_nano.onnx` | 0.47 / 0.55 | 0.31 / 0.35 | 0.04 / 0.05 | 4.36 / 5.33 | 0.04 / 0.06 | 5.24 / 6.25 |
| `ort-coreml-all` | `yolox_nano.onnx` | 0.47 / 0.58 | 0.31 / 0.35 | 0.04 / 0.05 | 4.45 / 5.51 | 0.04 / 0.06 | 5.34 / 6.78 |
| `coreml-cpu` | `yolox_nano_fp32.mlpackage` | 0.46 / 0.86 | 0.31 / 0.33 | 0.04 / 0.05 | 13.27 / 14.16 | 0.04 / 0.06 | 14.14 / 15.34 |
| `coreml-gpu` | `yolox_nano_fp32.mlpackage` | 0.49 / 0.55 | 0.36 / 0.39 | 0.05 / 0.06 | 7.84 / 8.15 | 0.04 / 0.06 | 8.78 / 9.19 |
| `coreml-gpu` | `yolox_nano_fp16.mlpackage` | 0.47 / 0.56 | 0.36 / 0.38 | 0.05 / 0.06 | 7.07 / 7.32 | 0.04 / 0.06 | 7.99 / 8.41 |
| `coreml-ane` | `yolox_nano_fp16.mlpackage` | 0.46 / 0.55 | 0.31 / 0.34 | 0.04 / 0.05 | 6.17 / 6.54 | 0.04 / 0.05 | 7.02 / 7.47 |
| `coreml-all` | `yolox_nano_fp16.mlpackage` | 0.47 / 0.56 | 0.31 / 0.35 | 0.04 / 0.05 | 6.25 / 6.86 | 0.04 / 0.06 | 7.12 / 7.78 |
| `coreml-ane` | `yolox_nano_fp16_ane.mlpackage` | 0.45 / 0.53 | 0.31 / 0.39 | 0.04 / 0.06 | 1.78 / 2.45 | 0.04 / 0.06 | 2.64 / 3.40 |
| `coreml-all` | `yolox_nano_fp16_ane.mlpackage` | 0.46 / 0.57 | 0.31 / 0.40 | 0.04 / 0.06 | 1.83 / 2.44 | 0.04 / 0.06 | 2.71 / 3.44 |
| `coreml-cpu` | `yolox_nano_nn.mlmodel` | 0.53 / 0.72 | 0.31 / 0.33 | 0.04 / 0.08 | 14.16 / 14.93 | 0.04 / 0.06 | 15.09 / 15.96 |
| `coreml-gpu` | `yolox_nano_nn.mlmodel` | 0.49 / 0.59 | 0.31 / 0.36 | 0.04 / 0.05 | 5.01 / 5.62 | 0.04 / 0.06 | 5.90 / 6.70 |
| `coreml-ane` | `yolox_nano_nn.mlmodel` | 0.46 / 0.54 | 0.31 / 0.35 | 0.04 / 0.05 | 4.94 / 6.00 | 0.04 / 0.06 | 5.80 / 6.93 |
| `coreml-all` | `yolox_nano_nn.mlmodel` | 0.46 / 0.53 | 0.31 / 0.35 | 0.05 / 0.06 | 3.93 / 4.42 | 0.04 / 0.06 | 4.80 / 5.39 |
| `coreml-ane` | `yolox_nano_nn_ane.mlmodel` | 0.46 / 0.61 | 0.31 / 0.40 | 0.05 / 0.06 | 2.46 / 3.19 | 0.04 / 0.06 | 3.35 / 4.52 |
| `coreml-all` | `yolox_nano_nn_ane.mlmodel` | 0.45 / 0.52 | 0.31 / 0.38 | 0.05 / 0.06 | 2.43 / 2.93 | 0.04 / 0.06 | 3.29 / 3.85 |
| `mpsgraph` | `yolox_nano.onnx` | 0.50 / 0.60 | 0.37 / 0.40 | 0.05 / 0.06 | 7.54 / 7.97 | 0.05 / 0.07 | 8.51 / 9.07 |
| `mlx-gpu` | `yolox_nano.onnx` | 0.46 / 0.55 | 0.31 / 0.36 | 0.05 / 0.06 | 3.96 / 4.66 | 0.04 / 0.07 | 4.83 / 5.72 |
| `mlx-cpu` | `yolox_nano.onnx` | 0.56 / 0.66 | 0.31 / 0.33 | 0.04 / 0.05 | 62.62 / 63.84 | 0.04 / 0.06 | 63.58 / 65.00 |

The energy per frame, in millijoules: the chip's, above its idle power, from powermetrics' log, and vbb's own on the CPU, as accounted by macOS:

| Backend | Model | Idle W | CPU | GPU | Neural Engine | Total | Total range | vbb, CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ort-cpu` | `yolox_nano.onnx` | 1.85 | 140.11 | -0.23 | 0.00 | 139.56 | 133.01–144.46 | 126.55 |
| `ort-coreml-cpu` | `yolox_nano.onnx` | 1.20 | 69.86 | 0.00 | 0.00 | 69.86 | 69.73–76.40 | 53.01 |
| `ort-coreml-gpu` | `yolox_nano.onnx` | 0.89 | 14.37 | 11.41 | 0.00 | 25.88 | 25.15–32.11 | 9.32 |
| `ort-coreml-ane` | `yolox_nano.onnx` | 1.24 | 39.77 | -0.02 | 4.96 | 44.75 | 42.37–44.81 | 36.09 |
| `ort-coreml-all` | `yolox_nano.onnx` | 1.41 | 38.89 | -0.05 | 4.98 | 43.68 | 40.83–43.89 | 36.05 |
| `coreml-cpu` | `yolox_nano_fp32.mlpackage` | 1.40 | 68.20 | -0.02 | 0.00 | 68.18 | 63.01–74.88 | 58.31 |
| `coreml-gpu` | `yolox_nano_fp32.mlpackage` | 1.07 | 13.13 | 11.13 | 0.00 | 24.34 | 23.67–27.99 | 8.46 |
| `coreml-gpu` | `yolox_nano_fp16.mlpackage` | 1.78 | 7.41 | 9.75 | 0.00 | 17.12 | 16.94–20.96 | 8.43 |
| `coreml-ane` | `yolox_nano_fp16.mlpackage` | 1.49 | 18.07 | -0.09 | 4.39 | 22.55 | 19.04–22.66 | 16.88 |
| `coreml-all` | `yolox_nano_fp16.mlpackage` | 1.51 | 18.39 | -0.03 | 4.37 | 22.72 | 11.70–23.28 | 16.91 |
| `coreml-ane` | `yolox_nano_fp16_ane.mlpackage` | 1.94 | 9.01 | 0.00 | 3.02 | 11.99 | 9.88–25.71 | 4.97 |
| `coreml-all` | `yolox_nano_fp16_ane.mlpackage` | 2.20 | 9.32 | -0.07 | 3.08 | 12.28 | 6.13–12.53 | 5.01 |
| `coreml-cpu` | `yolox_nano_nn.mlmodel` | 1.98 | 100.12 | -0.31 | 0.00 | 99.81 | 68.54–102.24 | 78.94 |
| `coreml-gpu` | `yolox_nano_nn.mlmodel` | 1.42 | 12.80 | 22.52 | 0.00 | 35.32 | 31.56–38.95 | 7.88 |
| `coreml-ane` | `yolox_nano_nn.mlmodel` | 1.02 | 40.04 | -0.03 | 5.84 | 45.85 | 40.99–51.08 | 33.22 |
| `coreml-all` | `yolox_nano_nn.mlmodel` | 1.42 | 7.85 | 0.72 | 5.30 | 13.65 | 9.86–16.20 | 5.78 |
| `coreml-ane` | `yolox_nano_nn_ane.mlmodel` | 1.92 | 6.02 | -0.01 | 4.43 | 10.34 | 8.65–11.13 | 5.46 |
| `coreml-all` | `yolox_nano_nn_ane.mlmodel` | 1.31 | 9.74 | 0.00 | 4.51 | 14.27 | 10.82–15.07 | 5.57 |
| `mpsgraph` | `yolox_nano.onnx` | 1.46 | 9.20 | 11.16 | 0.00 | 20.23 | 19.58–21.03 | 7.41 |
| `mlx-gpu` | `yolox_nano.onnx` | 1.72 | 7.99 | 30.66 | 0.00 | 38.25 | 37.81–40.15 | 7.81 |
| `mlx-cpu` | `yolox_nano.onnx` | 1.69 | 301.55 | 0.32 | 0.00 | 301.64 | 258.42–343.88 | 256.90 |

## Repeating the measurements

The chip's power is logged by powermetrics, in one terminal, with sudo, while the session is run
in another; the log is stopped (Ctrl-C) once the summary has been written:

![A measuring session, from the power log to the tables](diagrams/measuring_session.svg)

```bash
sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100 -b 1 -o results/raw/powermetrics.txt
./scripts/measure.sh    # about 45 minutes; its options are listed by --help
```

The reports, vbb's output for each run, a description of the session and its summary are
written to a new folder in `results/raw/m8/`, which is ignored by git. The summary can be made
again from the reports and the log at any time:

```bash
./build/release/apps/vbb-results --power-log results/raw/powermetrics.txt results/raw/m8/<session>/*.json
```

The Mac is best plugged in, with Low Power Mode off (`sudo pmset -a lowpowermode 0`), and left
alone for the session; a warning is printed by the script when it's on its battery or in Low Power
Mode.
