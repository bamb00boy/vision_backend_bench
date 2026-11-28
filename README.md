# vision_backend_bench

[![ci](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml)

A C++20 program that reads a video, runs an object detector on every frame, and records how long
each stage takes and how much energy it uses, on interchangeable backends (ONNX Runtime, Core ML,
MPSGraph, Metal).

## Build

```bash
./scripts/bootstrap.sh     # once: CMake, Ninja, uv, clang tools, ONNX Runtime, OpenCV -> deps/
source scripts/env.sh      # in every new shell: puts deps/bin first on PATH
cmake --preset release && cmake --build --preset release && ctest --preset release
```

The only thing needed outside the repository is a C/C++ compiler: Xcode (or its Command Line
Tools) on macOS, `build-essential` on Linux. Everything else is installed into `deps/`, at the
versions and SHA-256 checksums pinned in [scripts/bootstrap.sh](scripts/bootstrap.sh), and
`deps/MANIFEST.txt` lists what is installed. To remove it all: `rm -rf deps build .venv`.

## Run

So far `vbb` times how fast a video is read and decoded, the first stage of the pipeline:

```bash
./scripts/get_samples.sh   # the test video -> samples/clip_1080p.mp4 (75 MB, checksum-verified)
./build/release/apps/vbb --video samples/clip_1080p.mp4 --dry-run --loop
./build/release/apps/vbb --help
```

`--dry-run` reads 30 warm-up frames, then times 600. The test clip has 594 frames, so `--loop`
starts it again from the beginning when it ends.

The test video is "Crowds of people cross a street junction" from [Mixkit](https://mixkit.co),
used under the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree).

## License

Apache License 2.0. See [LICENSE](LICENSE).
