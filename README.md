# vision_backend_bench

[![ci](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml)

In this C++20 program, a video is read, an object detector is run on every frame, and the time
and energy taken by each stage are recorded. The same frames are run on interchangeable backends
(ONNX Runtime, Core ML, MPSGraph and MLX), so that the backends can be compared.

## Build

```bash
./scripts/bootstrap.sh     # once: CMake, Ninja, uv, clang tools, ONNX Runtime, OpenCV, MLX -> deps/
source scripts/env.sh      # in every new shell: deps/bin is put first on PATH
cmake --preset release && cmake --build --preset release && ctest --preset release
```

Only a C/C++ compiler is needed outside the repository: Xcode (or its Command Line Tools) on
macOS, `build-essential` on Linux. Everything else is installed into `deps/`, at the versions and
SHA-256 checksums pinned in [scripts/bootstrap.sh](scripts/bootstrap.sh), and what is installed
is listed in `deps/MANIFEST.txt`. Apple's MLX (about 180 MB) is installed on macOS only, and is
left out with `VBB_APPLE=OFF ./scripts/bootstrap.sh`. All of it is removed with
`rm -rf deps build .venv`.

## Run

```bash
./scripts/get_samples.sh   # the test video -> samples/clip_1080p.mp4 (75 MB, checksum-verified)
./scripts/get_models.sh    # the model -> models/yolox_nano.onnx (3.5 MB, checksum-verified)
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano.onnx --loop
./build/release/apps/vbb --help
```

Every frame is read, letterboxed, converted, run through the model and post-processed, and each
of these stages is timed. By default, each stage is run on a thread of its own, so that different
frames are worked on at the same time, and the stages are linked by queues of 4 frames. 30
warm-up frames are run first, then 600 are timed. Only 594 frames are contained in the test clip,
so with `--loop` it is restarted from the beginning when it ends. On an Apple M1 Pro:

```
video:  samples/clip_1080p.mp4 (1920x1080, 30.00 fps, decoded by AVFOUNDATION)
model:  models/yolox_nano.onnx (input 1x3x416x416), run by ort-cpu with 2 thread(s)
run:    threaded: each stage on a thread of its own, 4 frame(s) per queue
load:   154.7 ms for the model, 27.9 ms for its first run
frames: 600 timed, after 30 warm-up, with the video restarted 1 time(s)

stage          p50 ms   p95 ms  mean ms
read            0.648    1.082    0.762
letterbox       0.472    0.520    0.485
convert         0.068    0.085    0.069
inference      16.736   17.731   16.799
postprocess     0.054    0.084    0.057
latency       184.660  190.071  184.830
(the latency is counted from the start of a frame's read to its boxes, so the
 time spent waiting in the queues is included)

speed:  59.5 frames per second, by the wall clock; 12.1 boxes per frame
```

With `--sequential`, each frame is instead taken through every stage before the next one is read.
These runs were made one after another on the M1 Pro, with 2 threads for ONNX Runtime:

| Pipeline | Throughput | Latency (p50) |
|---|---:|---:|
| sequential | 55.9 fps | 17.8 ms |
| threaded, queues of 4 frames (the default) | 59.5 fps | 184.7 ms |
| threaded, queues of 1 frame (`--queue 1`) | 59.4 fps | 84.0 ms |

The same boxes are found by both pipelines. The throughput of the threaded one is set by its
slowest stage, the model: at 16.8 ms per frame, no more than 59.5 frames per second can be
finished, and that rate is reached, because the other stages are hidden behind the model. Its
latency is higher because the video is read as fast as it can be decoded, so the queues ahead of
the model are kept full, and each frame waits behind those already queued. With smaller queues,
the latency is lowered and the throughput is unchanged.

- With `--threads N`, the number of CPU threads given to ONNX Runtime is set (2 by default). On
  the M1 Pro, with its 6 performance cores, inference was fastest with 5 or 6 threads (about
  10.5 ms), and about 90 frames per second were reached by the threaded pipeline. With 8 threads,
  inference was slowed to 13.2 ms: the work was also given to the two slower efficiency cores, and
  each step was held up by them. These are single runs, between which differences of up to 10%
  were seen.
- With `--queue N`, the number of frames held by each queue is set.
- With `--prepare gpu`, the frames are prepared for the model on the GPU instead, by vbb's own
  Metal kernel, in builds with the Apple layer (see [GPU kernels](#gpu-kernels)).
- With `--json FILE`, the settings, every frame's times and their summary, and the throughput are
  written to FILE.
- With `--draw FILE`, a copy of the video is written with the boxes drawn on. The encoding isn't
  timed, but the reading is slowed by it, so it's best left off when the times are wanted.
- With `--dry-run`, only the reading of the video is timed, and no model is needed.

The test video is "Crowds of people cross a street junction" from [Mixkit](https://mixkit.co),
used under the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree). The model
is YOLOX-Nano from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache License 2.0), as
it was exported to ONNX for YOLOX's 0.1.1rc0 release; the decoding of its output and the
non-maximum suppression are done by vbb itself, in C++.

## Backends

The engine by which the model is run is chosen with `--backend`:

| Backend | Engine | Run on | Model |
|---|---|---|---|
| `ort-cpu` (default) | ONNX Runtime | the CPU | ONNX |
| `ort-coreml-cpu`, `-gpu`, `-ane`, `-all` | Core ML, through ONNX Runtime | the CPU, the GPU, the Neural Engine, or Core ML's choice | ONNX |
| `coreml-cpu`, `-gpu`, `-ane`, `-all` | Core ML itself | the same | Core ML, made from the ONNX model |
| `mpsgraph` | Apple's MPSGraph | the GPU | ONNX |
| `mlx-gpu`, `mlx-cpu` | Apple's MLX | the GPU, the CPU | ONNX |

The Core ML, MPSGraph and MLX backends are built with the Apple layer (`-DVBB_APPLE=ON`, the default
on macOS); the ONNX file is the one from `scripts/get_models.sh`.

**Core ML, through ONNX Runtime.** The ONNX model is converted for Core ML by ONNX Runtime's Core ML
execution provider when it's loaded, and how much of it is taken by Core ML is printed by vbb: 361
of the 362 nodes for the CPU and the GPU, and 359 for the Neural Engine. Core ML programs are made
by ONNX Runtime in 32-bit floats, which can't be run by the Neural Engine (Core ML falls back to the
CPU for them), so the older NeuralNetwork format, which is run in 16-bit floats, is used for `-ane`
and `-all`.

**Core ML itself.** The `coreml-*` backends are written in Objective-C++, and are given a Core ML
model, which is made from the ONNX model by [scripts/export_coreml.py](scripts/export_coreml.py)
with coremltools, in three forms: an ML Program (Core ML's current format) in 32-bit floats and in
16-bit floats, and a NeuralNetwork model.

```bash
python scripts/export_coreml.py   # -> models/yolox_nano_fp32.mlpackage, yolox_nano_fp16.mlpackage, yolox_nano_nn.mlmodel
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano_nn.mlmodel \
  --backend coreml-ane --loop
```

Python with coremltools and onnx is needed for the script (coremltools 9.0 and onnx 1.23.2 were
used). Where Core ML plans to run each operation of the model is read from its compute plan and
printed by vbb, such as "Core ML plans its 367 layers for the Neural Engine (359), the CPU (8)".

**MPSGraph and MLX.** ONNX models can't be read by MPSGraph or MLX, so for these backends the ONNX
file is read by vbb's own reader (in [src/onnx_model.cpp](src/onnx_model.cpp), without the ONNX or
protobuf libraries), and each node of the graph is carried out with the engine's own operations.
What each node asks for is worked out once for both engines, with ONNX's rules applied (in
[src/onnx_ops.cpp](src/onnx_ops.cpp), which is tested on every platform). Only the operations found
in YOLOX's models are supported (Conv, Sigmoid, Mul, Add, Concat, MaxPool, Resize, Slice, Reshape
and Transpose); a model with any other is refused when it's loaded.

- With MPSGraph, which is called from Objective-C++, the graph is built in ONNX's own NCHW layout
  and compiled into one executable when the model is loaded. At MPSGraph's default optimisation
  level, parts of a graph may be placed on the Neural Engine or the CPU by MPSGraph itself; with
  the level at which that's left out (`MPSGraphOptimizationLevel0`), the same times were measured.
- With MLX, the whole graph is compiled into one function, for which GPU kernels are made on the
  very first run (about 5 s); later runs were found to be started in under 0.1 s. MLX is taken from
  Apple's `mlx-metal` package on PyPI, in which its Metal kernels are compiled in advance, so no
  Metal compiler is needed.

These were measured on an Apple M1 Pro with macOS 27, over 600 frames, with 2 CPU threads for ONNX
Runtime. The load and inference times and the threaded throughput are the medians of three runs,
made in turn in one session; the sequential throughput is from one run (and for `mlx-cpu`, all of
its figures are from one earlier run).

| Backend | Model | Load | Inference (p50) | Threaded | Sequential |
|---|---|---:|---:|---:|---:|
| `ort-cpu` | ONNX | 0.05 s | 16.8 ms | 59.3 fps | 55.7 fps |
| `ort-coreml-cpu` | ONNX | 0.32 s | 15.6 ms | 61.9 fps | 59.8 fps |
| `ort-coreml-gpu` | ONNX | 0.36 s | 8.2 ms | 119.7 fps | 106.8 fps |
| `ort-coreml-ane` | ONNX | 2.1 s | 8.7 ms | 112.5 fps | 103.7 fps |
| `ort-coreml-all` | ONNX | 2.1 s | 8.7 ms | 114.0 fps | 103.9 fps |
| `coreml-cpu` | ML Program, 32-bit | 0.23 s | 16.4 ms | 60.4 fps | 57.8 fps |
| `coreml-gpu` | ML Program, 32-bit | 0.27 s | 8.0 ms | 123.0 fps | 109.3 fps |
| `coreml-gpu` | ML Program, 16-bit | 0.27 s | 7.2 ms | 138.1 fps | 120.1 fps |
| `coreml-ane` | ML Program, 16-bit | 1.0 s | 7.5 ms | 123.1 fps | 114.8 fps |
| `coreml-all` | ML Program, 16-bit | 1.1 s | 7.5 ms | 132.3 fps | 113.3 fps |
| `coreml-cpu` | NeuralNetwork | 0.08 s | 16.9 ms | 58.5 fps | 54.7 fps |
| `coreml-gpu` | NeuralNetwork | 0.15 s | 6.5 to 12.0 ms | 84 to 128 fps | 138.3 fps |
| `coreml-ane` | NeuralNetwork | 2.0 s | 5.7 ms | 172.5 fps | 143.8 fps |
| `coreml-all` | NeuralNetwork | 2.0 s | 4.6 ms | 183.7 fps | 106.3 fps |
| `mpsgraph` | ONNX | 0.05 s | 5.4 ms | 175.5 fps | 114.2 fps |
| `mlx-gpu` | ONNX | 0.05 s | 5.5 ms | 167.7 fps | 105.7 fps |
| `mlx-cpu` | ONNX | 0.05 s | 81.5 ms | 12.1 fps | 12.0 fps |

- The model was run fastest by Core ML itself, with the NeuralNetwork model, on the Neural Engine
  and the GPU together (`coreml-all`, 4.6 ms; the 8 layers that are left out by the Neural Engine
  are given to the GPU instead of the CPU), then by MPSGraph and MLX on the GPU (5.4 and 5.5 ms),
  and by Core ML on the Neural Engine alone (5.7 ms). Of these, only MPSGraph and MLX compute in
  32-bit floats.
- Through ONNX Runtime, nothing was gained on the Neural Engine (8.7 ms). The same computation, with
  the same output bit for bit, was run in 5.7 ms by Core ML itself; where the other 3 ms are spent
  through ONNX Runtime wasn't investigated.
- With an ML Program in 16-bit floats, the Neural Engine was slower (7.5 ms) and less precise
  (see Correctness) than with the NeuralNetwork format. An ML Program in 32-bit floats isn't run by
  the Neural Engine at all: everything is planned for the CPU by Core ML, as is printed by vbb.
- More is gained from the threaded pipeline when the model is faster: 54% with MPSGraph, 59% with
  MLX, 20% with Core ML on the Neural Engine and 12% with Core ML on the GPU, against 6% on the CPU.
  In the sequential pipeline, 40 to 60% more time per inference was taken by MPSGraph, MLX and
  `coreml-all` than in the threaded one, but not by Core ML's GPU and Neural Engine paths; the cause
  wasn't investigated.
- The times varied from run to run, by up to 10% in most cases, but by much more for the
  NeuralNetwork model on the GPU (6.5 ms in one run, 12.0 ms in the other two).

## Correctness

vbb's results are compared with those of YOLOX's own Python code, stage by stage, on one frame of
the test video. The reference files are made once with
[scripts/make_golden.py](scripts/make_golden.py), for which Python with numpy, opencv-python,
onnxruntime, torch and torchvision is needed; until they exist, the golden tests are skipped.

```bash
python scripts/make_golden.py   # the reference files -> models/golden/
ctest --preset release
```

With the same OpenCV (4.14.0) and ONNX Runtime (1.32.0) on both sides, every stage was found to be
identical to YOLOX's, bit for bit: the 416×416 input made from the frame, the model's raw output,
the decoding of all 3549 of its rows, and the 10 boxes that are kept.

The other backends are compared with the same reference: their raw output for the frame's input,
and the boxes found in it. Wherever 32-bit floats are used, every raw output was within 0.0002 of
YOLOX's: within 0.00008 with MLX, 0.00015 with MPSGraph, and 0.0002 with Core ML, on the CPU and the
GPU. In 16-bit floats, single raw outputs differed by up to 0.82, so the boxes are compared
instead.

| Backend | Model | Overlap with YOLOX's boxes | Scores within |
|---|---|---:|---:|
| `coreml-gpu` | ML Program, 16-bit | at least 0.997 | 0.0034 |
| `coreml-gpu` | NeuralNetwork | at least 0.994 | 0.015 |
| `ort-coreml-ane`, `coreml-ane` | NeuralNetwork | at least 0.992 | 0.0096 |
| `coreml-ane` | ML Program, 16-bit | at least 0.751 | 0.063 |

In each case, YOLOX's 10 boxes were all found. With the NeuralNetwork format on the Neural Engine,
one more box was kept, with a score of 0.3002, only just above the threshold of 0.3, where YOLOX's
own score for it fell just below. There, the same output was found through ONNX Runtime and from the
model made by vbb's script, bit for bit, as it was on the GPU with the ML Program in 32-bit floats. With the ML Program in 16-bit floats, the
results on the Neural Engine were found to be far less close, and looser tolerances are used for
them in the tests. Neither the deployment target, nor the way the SiLU activations and the
max-pooling were written, was found to make a difference there: only the format did.

## Benchmarks

The steps of the pipeline are also measured on their own with Google Benchmark:

```bash
./build/release/bench/vbb_bench --benchmark_filter='ToCHW|Letterbox' \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

Before a frame is given to the model, it is letterboxed (scaled to fit the 416×416 input with its
aspect ratio kept, and padded) and converted from interleaved 8-bit BGR (HWC) to planar floats
(CHW). The scaled size is computed exactly as in YOLOX's own preprocessing (truncated, not
rounded), so that each frame is scaled to the same size as by the reference Python code, down to
the pixel. The conversion is written twice, as a plain loop and with Arm NEON intrinsics, and the two
are checked against each other bit for bit in the tests. These medians of five repetitions were
measured on an Apple M1 Pro, in a release build:

| Benchmark | Median | What is measured |
|---|---:|---|
| `BM_ToCHW_NoSimd` | 144.5 µs | the plain loop, compiled with vectorisation turned off |
| `BM_ToCHW_Scalar` | 52.4 µs | the same loop at `-O3`, where it is vectorised by clang |
| `BM_ToCHW_Neon` | 52.5 µs | the NEON version |
| `BM_Letterbox1080p` | 361 µs | one 1920×1080 frame letterboxed into 416×416 |

The conversion is made about 2.8 times faster by SIMD, but nothing is gained from the hand-written
NEON over the plain loop: at `-O3`, the loop is already vectorised by clang, 16 pixels at a time
(as is reported by `-Rpass=loop-vectorize`), and the same speed is reached. The NEON version is
still used on Arm, so that the speed doesn't depend on the loop being vectorised by the compiler;
elsewhere, the plain loop is used.

## GPU kernels

The preparation of the frames is also written as two GPU kernels of vbb's own, in Metal's shading
language ([src/metal/kernels.metal](src/metal/kernels.metal)): the conversion on its own, and the
letterbox and the conversion fused into one kernel, by which `--prepare gpu` is served. The
kernels' source is embedded into the library when it's built, and compiled by macOS when it's first
needed, so no Metal compiler has to be installed; they're run from Objective-C++
([src/metal/metal_prepare.mm](src/metal/metal_prepare.mm)).

In the fused kernel, the frame is resized in the fixed-point arithmetic of OpenCV's own code for
8-bit images, with its weights and its rounding, so that the same input is made as on the CPU, bit
for bit, wherever that code is used by OpenCV: for frames made smaller by a factor of 2 or more
(such as 720p, 1080p and 4K frames for a 416×416 input) and for frames made larger. For other
sizes, the resizing is handed by OpenCV to other code for Arm (its HAL, carotene and KleidiCV),
which rounds differently, and values were found to differ from it by at most 1. On the golden
frame, YOLOX's own input is made bit for bit, and on the test video, the same boxes are found with
`--prepare gpu` as without it.

```bash
./build/release/bench/vbb_bench --benchmark_filter='ToCHW|Prepare' \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

| Benchmark | Median | GPU time | What is measured |
|---|---:|---:|---|
| `BM_ToCHW_Neon` | 52.8 µs | | the conversion on the CPU |
| `BM_ToCHW_Metal` | 355 µs | 37 µs | the conversion on the GPU, with the data copied in and out |
| `BM_Prepare1080p_Cpu` | 425 µs | | `letterbox()` and `to_chw()`, for one 1080p frame |
| `BM_Prepare1080p_Metal` | 488 µs | 40 µs | the same, by the fused kernel |

The work itself was done by the GPU in about a tenth of the CPU's time, but each call took longer
than on the CPU because of the round trip around it: the copying of the data (the 6 MB frame in,
the 2 MB input out), which took about 0.2 ms of the CPU's time, and the waiting for the GPU to
start the work and to report its end. Half as much of the CPU's time was spent on the preparation,
though.

In the pipeline, where frames are prepared only every few milliseconds, the preparation on the GPU
took longer still: 0.7 ms with MPSGraph, by which the GPU is kept busy, and about 1.0 ms otherwise,
against 0.53 ms on the CPU. The throughput wasn't changed by it with ONNX Runtime (58 fps) or
MPSGraph (174 to 181 fps), but with the NeuralNetwork model on the Neural Engine, the inference
itself was slowed from 5.8 to 7.7–8.0 ms, and the throughput fell from 161–167 to 115–128 fps;
the cause wasn't investigated. For this model and video, the frames are therefore best prepared
on the CPU, the default.

## License

Apache License 2.0; the full text is given in [LICENSE](LICENSE).
