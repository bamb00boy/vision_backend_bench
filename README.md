# vision_backend_bench

[![ci](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml)

In this C++20 program, a video is read, an object detector is run on every frame, and the time
and energy taken by each stage are recorded. The same frames are run on interchangeable backends
(ONNX Runtime, Core ML and Apple's MLX), so that the backends can be compared.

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

| Backend | Engine | Run on | Precision |
|---|---|---|---|
| `ort-cpu` (default) | ONNX Runtime | the CPU | 32-bit |
| `ort-coreml-cpu` | Core ML, through ONNX Runtime | the CPU | 32-bit |
| `ort-coreml-gpu` | Core ML, through ONNX Runtime | the GPU | 32-bit |
| `ort-coreml-ane` | Core ML, through ONNX Runtime | the Neural Engine | 16-bit |
| `ort-coreml-all` | Core ML, through ONNX Runtime | Core ML's choice | 16-bit |
| `mlx-gpu` | Apple's MLX | the GPU | 32-bit |
| `mlx-cpu` | Apple's MLX | the CPU | 32-bit |

The Core ML and MLX backends are built with the Apple layer (`-DVBB_APPLE=ON`, the default on
macOS).
Core ML is reached through ONNX Runtime's Core ML execution provider, by which the ONNX model is
converted for Core ML when it's loaded. How much of the model is taken by Core ML is printed by
vbb: 361 of the 362 nodes for the CPU and the GPU, and 359 for the Neural Engine. Core ML programs
are made by ONNX Runtime in 32-bit floats, which can't be run by the Neural Engine (Core ML falls
back to the CPU for them, as was confirmed with Core ML's compute plan), so the older
NeuralNetwork format, which is run in 16-bit floats, is used for the Neural Engine and for
`ort-coreml-all`.

ONNX models can't be read by MLX, so for the MLX backends the ONNX file is read by vbb's own reader
(in [src/onnx_model.cpp](src/onnx_model.cpp), without the ONNX or protobuf libraries), and each node
of the graph is carried out with MLX's operations. Only the operations found in YOLOX's models are
supported (Conv, Sigmoid, Mul, Add, Concat, MaxPool, Resize, Slice, Reshape and Transpose); a model
with any other is refused when it's loaded. The whole graph is compiled by MLX into one function,
for which GPU kernels are made on the very first run (about 5 s); later runs were found to be
started in under 0.1 s.
MLX is taken from Apple's `mlx-metal` package on PyPI, in which its Metal kernels are compiled in
advance, so no Metal compiler is needed.

These were measured on an Apple M1 Pro, over 600 frames, with 2 CPU threads for ONNX Runtime
(single runs):

| Backend | Load | Inference (p50) | Threaded | Sequential |
|---|---:|---:|---:|---:|
| `ort-cpu` | 0.1 s | 16.8 ms | 58.2 fps | 55.7 fps |
| `ort-coreml-cpu` | 0.3 s | 15.6 ms | 63.6 fps | 52.9 fps |
| `ort-coreml-gpu` | 0.35 s | 8.2 ms | 125.3 fps | 106.6 fps |
| `ort-coreml-ane` | 2.0 s | 8.4 ms | 109.9 fps | 105.1 fps |
| `ort-coreml-all` | 2.0 s | 8.4 ms | 119.0 fps | 104.9 fps |
| `mlx-gpu` | 0.1 s | 5.7 ms | 161.1 fps | 119.3 fps |
| `mlx-cpu` | 0.05 s | 81.5 ms | 12.1 fps | 12.0 fps |

- The model was run fastest by MLX on the GPU, in 30% less time than by Core ML on the GPU, and
  in full 32-bit precision. On the CPU, MLX was the slowest by far.
- No time was saved on the Neural Engine over the GPU with this model. Instead, 2 s were spent at
  load on compiling it for the Neural Engine, and its results were rounded to 16 bits.
- More is gained from the threaded pipeline when the model is faster: 35% with MLX on the GPU and
  18% with Core ML on the GPU, against 4% on the CPU.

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

The Core ML backends are compared with the same reference. In 32-bit floats (on the CPU and the
GPU), every raw output was within 0.0002 of YOLOX's. In 16-bit floats (on the Neural Engine), the
same 10 boxes were found, with an overlap of at least 0.992 with YOLOX's and scores within 0.01;
one more box was kept, with a score of 0.3002, only just above the threshold of 0.3, where YOLOX's
own score for it fell just below. In the MLX backends, in which 32-bit floats are used too, every
raw output was within 0.00008 of YOLOX's, on the GPU and on the CPU.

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

## License

Apache License 2.0; the full text is given in [LICENSE](LICENSE).
