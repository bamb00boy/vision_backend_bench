# vision_backend_bench

<!-- CI badge: replace OWNER/REPO once the repository is on GitHub.
[![ci](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
-->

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

## License

Apache License 2.0. See [LICENSE](LICENSE).
