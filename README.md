# vision_backend_bench

[![ci](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml)

In this C++20 program, a video is read, an object detector is run on every frame, and the time
and energy taken by each stage are recorded. The same frames are run on interchangeable backends
(ONNX Runtime, Core ML, MPSGraph, Metal), so that the backends can be compared.

## Build

```bash
./scripts/bootstrap.sh     # once: CMake, Ninja, uv, clang tools, ONNX Runtime, OpenCV -> deps/
source scripts/env.sh      # in every new shell: deps/bin is put first on PATH
cmake --preset release && cmake --build --preset release && ctest --preset release
```

Only a C/C++ compiler is needed outside the repository: Xcode (or its Command Line Tools) on
macOS, `build-essential` on Linux. Everything else is installed into `deps/`, at the versions and
SHA-256 checksums pinned in [scripts/bootstrap.sh](scripts/bootstrap.sh), and what is installed
is listed in `deps/MANIFEST.txt`. All of it is removed with `rm -rf deps build .venv`.

## Run

```bash
./scripts/get_samples.sh   # the test video -> samples/clip_1080p.mp4 (75 MB, checksum-verified)
./scripts/get_models.sh    # the model -> models/yolox_nano.onnx (3.5 MB, checksum-verified)
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano.onnx --loop
./build/release/apps/vbb --help
```

Every frame is taken through the whole pipeline, one stage after another, and each stage is
timed. 30 warm-up frames are run first, then 600 are timed. Only 594 frames are contained in the
test clip, so with `--loop` it is restarted from the beginning when it ends. On an Apple M1 Pro:

```
video:  samples/clip_1080p.mp4 (1920x1080, 30.00 fps, decoded by AVFOUNDATION)
model:  models/yolox_nano.onnx (input 1x3x416x416), run by ort-cpu with 2 thread(s)
load:   158.4 ms for the model, 25.6 ms for its first run
frames: 600 timed, after 30 warm-up, with the video restarted 1 time(s)

stage          p50 ms   p95 ms  mean ms
read            0.542    0.919    0.629
letterbox       0.395    0.474    0.451
convert         0.057    0.069    0.062
inference      16.821   21.573   18.325
postprocess     0.051    0.079    0.054
total          17.914   23.105   19.522

speed:  51.2 frames per second, from the mean total; 12.1 boxes per frame
```

- With `--threads N`, the number of CPU threads given to ONNX Runtime is set (2 by default). On
  the M1 Pro, inference was fastest with 6, one per performance core (9.7 ms at the p50). With 8,
  it was slowed to 13.2 ms: the work was also given to the two slower efficiency cores, and each
  step was held up by them.
- With `--json FILE`, every frame's times, and their summary, are written to FILE.
- With `--draw FILE`, a copy of the video is written with the boxes drawn on. The encoding isn't
  timed, but the reading is slowed by it, so it's best left off when the times are wanted.
- With `--dry-run`, only the reading of the video is timed, and no model is needed.

The test video is "Crowds of people cross a street junction" from [Mixkit](https://mixkit.co),
used under the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree). The model
is YOLOX-Nano from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache License 2.0), as
it was exported to ONNX for YOLOX's 0.1.1rc0 release; the decoding of its output and the
non-maximum suppression are done by vbb itself, in C++.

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
