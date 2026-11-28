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

So far, only the first stage of the pipeline is timed by `vbb`: the reading and decoding of a
video.

```bash
./scripts/get_samples.sh   # the test video -> samples/clip_1080p.mp4 (75 MB, checksum-verified)
./build/release/apps/vbb --video samples/clip_1080p.mp4 --dry-run --loop
./build/release/apps/vbb --help
```

With `--dry-run`, 30 warm-up frames are read and then 600 are timed. Only 594 frames are
contained in the test clip, so with `--loop` it is restarted from the beginning when it ends.

The test video is "Crowds of people cross a street junction" from [Mixkit](https://mixkit.co),
used under the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree).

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
