# vision_backend_bench

[![ci](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bamb00boy/vision_backend_bench/actions/workflows/ci.yml)

A video object detector and benchmark, written in C++20 (`vbb`).

- **In:** a video, and the YOLOX-Nano model.
- **Done:** every frame is read, prepared, run through the model and post-processed, in a
  multi-threaded pipeline.
- **Out:** the boxes, the time taken by each stage, and the energy used per frame.
- **Compared:** the same frames on 12 backends, on the CPU, the GPU and the Neural Engine of a Mac:
  ONNX Runtime, Core ML, MPSGraph and MLX.

**Contents:** [Results](#results-at-a-glance) · [Which backend to use](#which-backend-to-use) ·
[Quick start](#quick-start) · [Options](#options) · [Structure](#structure) · [Flow](#flow) ·
[States](#states) · [Backends](#backends) · [Energy](#energy) ·
[Correctness](#correctness) · [Design notes](#design-notes) · [Limitations](#limitations) ·
[Documentation](#documentation)

## Results at a glance

On an Apple M1 Pro with macOS 27.2.1, plugged in, with Low Power Mode off; threaded pipeline, medians
of three runs of 600 frames.

| Run on | Backend and model | Inference (p50) | Throughput | Energy per frame |
|---|---|---:|---:|---:|
| **Neural Engine**, fastest | `coreml-ane`, 16-bit ML Program, rewritten | 1.9 ms | 453 fps | 8 mJ |
| **Neural Engine**, more precise | `coreml-ane`, NeuralNetwork, rewritten | 2.5 ms | 386 fps | 9 mJ |
| **GPU**, fastest | `mlx-gpu`, ONNX | 4.1 ms | 244 fps | 32 mJ ¹ |
| **GPU**, least energy | `coreml-gpu`, 32-bit ML Program | 5.6 ms | 173 fps | 19 mJ |
| **CPU**, Core ML | `coreml-cpu`, 32-bit ML Program | 13.5 ms | 73 fps | 84 mJ |
| **CPU**, ONNX Runtime | `ort-cpu`, ONNX | 13.6 ms | 74 fps | 144 mJ |

- **The Neural Engine was the fastest and used the least energy**, once the model was rewritten so that
  it could be run on it whole: less than half the energy of the GPU, and about a twentieth of that of
  ONNX Runtime on the CPU.
- **Without the rewrites**, parts of the model were left to the CPU: 160 to 197 fps, for 25 to 41 mJ.
- **On the CPU**, about 40% less energy was used by Core ML than by ONNX Runtime, at the same speed.
- **At 453 fps**, the pipeline was held back by the decoding of the video, not by the model.
- **The energy is an estimate by macOS**, and a setup's three runs differed by about a quarter of their
  median, so differences of a few millijoules aren't meaningful.

¹ Too low, by 3 to 4 mJ at least (see
[docs/results.md](docs/results.md#how-far-the-figures-can-be-trusted)).

<details>
<summary><b>All 21 setups</b></summary>

| Backend | Model | Load | Inference (p50) | Threaded | Sequential | Energy per frame |
|---|---|---:|---:|---:|---:|---:|
| `ort-cpu` | ONNX | 0.13 s | 13.6 ms | 74 fps | 70 fps | 144 mJ |
| `ort-coreml-cpu` | ONNX | 0.31 s | 12.8 ms | 78 fps | 72 fps | 77 mJ |
| `ort-coreml-gpu` | ONNX | 0.30 s | 8.0 ms | 124 fps | 115 fps | 21 mJ |
| `ort-coreml-ane` | ONNX | 1.8 s | 4.5 ms | 212 fps | 184 fps | 47 mJ |
| `ort-coreml-all` | ONNX | 1.6 s | 4.6 ms | 212 fps | 179 fps | 47 mJ |
| `coreml-cpu` | ML Program, 32-bit | 0.19 s | 13.5 ms | 73 fps | 70 fps | 84 mJ |
| `coreml-gpu` | ML Program, 32-bit | 0.22 s | 5.6 ms | 173 fps | 115 fps | 19 mJ |
| `coreml-gpu` | ML Program, 16-bit | 0.23 s | 5.6 ms | 175 fps | 127 fps | 22 mJ |
| `coreml-ane` | ML Program, 16-bit | 0.84 s | 6.2 ms | 160 fps | 140 fps | 27 mJ |
| `coreml-all` | ML Program, 16-bit | 0.82 s | 6.2 ms | 160 fps | 138 fps | 25 mJ |
| `coreml-ane` | ML Program, 16-bit, rewritten | 0.77 s | 1.9 ms | 453 fps | 358 fps | 8 mJ |
| `coreml-all` | ML Program, 16-bit, rewritten | 0.79 s | 1.9 ms | 441 fps | 349 fps | 9 mJ |
| `coreml-cpu` | NeuralNetwork | 0.11 s | 14.0 ms | 71 fps | 65 fps | 75 mJ |
| `coreml-gpu` | NeuralNetwork | 0.14 s | 4.8 ms | 204 fps | 166 fps | 32 mJ |
| `coreml-ane` | NeuralNetwork | 1.7 s | 5.0 ms | 197 fps | 167 fps | 41 mJ |
| `coreml-all` | NeuralNetwork | 1.6 s | 4.6 ms | 210 fps | 204 fps | 9 mJ |
| `coreml-ane` | NeuralNetwork, rewritten | 1.5 s | 2.5 ms | 386 fps | 283 fps | 9 mJ |
| `coreml-all` | NeuralNetwork, rewritten | 1.5 s | 2.5 ms | 385 fps | 291 fps | 7 mJ |
| `mpsgraph` | ONNX | 0.09 s | 4.8 ms | 207 fps | 118 fps | 22 mJ |
| `mlx-gpu` | ONNX | 0.07 s | 4.1 ms | 244 fps | 201 fps | 32 mJ ¹ |
| `mlx-cpu` | ONNX | 0.05 s | 63.0 ms | 16 fps | 16 fps | 305 mJ |

The inference time and the energy (the chip's, above its idle power) are those of the threaded
pipeline. ONNX Runtime was given 2 CPU threads.

</details>

## Which backend to use

For this model, on this Mac:

| When | Backend | Why |
|---|---|---|
| **speed and battery life matter** | `coreml-ane`, NeuralNetwork, rewritten | 386 fps for 9 mJ a frame, with boxes that overlap YOLOX's by at least 0.99 |
| **only speed matters** | `coreml-ane`, 16-bit ML Program, rewritten | 453 fps, but single boxes overlap YOLOX's by as little as 0.75 |
| **32-bit results are needed** | `mlx-gpu` or `mpsgraph` for speed, `coreml-gpu` for energy | 244, 207 and 173 fps, with no raw output off by 0.0002 or more |
| **the start must be quick** | `ort-cpu`, `mpsgraph` or `mlx-gpu` | loaded in about 0.1 s, against 0.8 to 1.8 s for the Neural Engine (but MLX's very first run takes about 5 s) |
| **it must run on Linux too** | `ort-cpu` | 74 fps, identical to YOLOX's results bit for bit |

- **Not worth using:** `mlx-cpu` (16 fps), and a 32-bit ML Program on the Neural Engine, by which it isn't
  run at all (Core ML falls back to the CPU).
- **Worth checking for any model:** where its operations are planned to be run. The few that were left
  to the CPU cost half to 70% of the time here, and 70 to 80% of the energy.
- The overlaps are those of the 10 boxes of one frame (see [Correctness](#correctness)).

## Quick start

**1. Build**

```bash
./scripts/bootstrap.sh     # once: CMake, Ninja, uv, clang tools, ONNX Runtime, OpenCV, MLX -> deps/
source scripts/env.sh      # in every new shell: deps/bin is put first on PATH
cmake --preset release && cmake --build --preset release && ctest --preset release
```

**2. Run**

```bash
./scripts/get_samples.sh   # the test video -> samples/clip_1080p.mp4 (75 MB, checksum-verified)
./scripts/get_models.sh    # the model -> models/yolox_nano.onnx (3.5 MB, checksum-verified)
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano.onnx --loop
```

- **Needed:** a C/C++ compiler (Xcode or its Command Line Tools on macOS, `build-essential` on Linux),
  and curl, tar and unzip.
- **Needed on Linux too:** FFmpeg's development packages (`pkg-config libavcodec-dev libavformat-dev
  libswscale-dev`), without which `.mp4` files can't be read.
- **Installed:** everything else goes into `deps/`, at pinned versions and SHA-256 checksums
  ([scripts/bootstrap.sh](scripts/bootstrap.sh)), and is listed in `deps/MANIFEST.txt`.
- **Optional:** MLX (about 180 MB, macOS only) is left out with `VBB_APPLE=OFF ./scripts/bootstrap.sh`.
- **Removed:** with `rm -rf deps build .venv`.

<details>
<summary><b>What is printed by a run</b></summary>

```
video:  samples/clip_1080p.mp4 (1920x1080, 30.00 fps, decoded by AVFOUNDATION)
model:  models/yolox_nano.onnx (input 1x3x416x416), run by ort-cpu with 2 thread(s)
run:    threaded: each stage on a thread of its own, 4 frame(s) per queue
load:   32.5 ms for the model, 21.9 ms for its first run
frames: 600 timed, after 30 warm-up, with the video restarted 1 time(s)

stage          p50 ms   p95 ms  mean ms
read            0.579    0.738    0.658
letterbox       0.395    0.471    0.412
convert         0.051    0.081    0.060
inference      13.472   14.289   13.469
postprocess     0.046    0.069    0.049
latency       148.070  152.235  148.211
(the latency is counted from the start of a frame's read to its boxes, so the
 time spent waiting in the queues is included)

speed:  74.2 frames per second, by the wall clock; 12.1 boxes per frame
energy: vbb's own threads: 122.09 mJ of CPU energy per frame, as accounted by macOS
```

</details>

## Options

| Option | Effect |
|---|---|
| `--backend NAME` | the engine by which the model is run (see [Backends](#backends)); `ort-cpu` by default |
| `--frames N`, `--warmup N` | the frames timed (600), after those run first, untimed (30) |
| `--loop` | the video is restarted when it ends (594 frames are contained in the test clip) |
| `--sequential` | each frame is taken through every stage before the next is read |
| `--queue N` | the frames held by each queue of the threaded pipeline (4) |
| `--threads N` | the CPU threads given to ONNX Runtime (2) |
| `--prepare gpu` | the frames are prepared by vbb's Metal kernel instead of on the CPU |
| `--json FILE` | the settings, every frame's times, the throughput and the energy are written to FILE |
| `--draw FILE` | a copy of the video is written with the boxes drawn on (the reading is slowed by it) |
| `--power-log FILE` | the chip's energy is measured too (see [Energy](#energy)) |
| `--dry-run` | only the reading of the video is timed; no model is needed |

All of them are listed by `vbb --help`. The effect of the pipeline, the queues, the threads and the GPU
preparation was measured in [docs/benchmarks.md](docs/benchmarks.md).

## Structure

![The parts of vbb, and what they are built on](docs/diagrams/structure.svg)

- **Portable core** (blue): Linux and macOS, with OpenCV and ONNX Runtime.
- **Apple layer** (orange): macOS only, and never needed by the core.
- **Every engine is hidden behind one interface**, `Backend`, and chosen by its name.

| Folder | Contents |
|---|---|
| [include/vbb/](include/vbb/), [src/](src/) | the library |
| [apps/](apps/) | `vbb`, by which a video is run, and `vbb-results`, by which many runs are summarised |
| [tests/](tests/), [bench/](bench/) | the GoogleTest tests, and the Google Benchmark benchmarks |
| [scripts/](scripts/) | the setup, the downloads, the Core ML export, and the measuring session |
| [docs/](docs/) | the documentation and the diagrams |

## Flow

How one frame is taken through the threaded pipeline (the default):

<img src="docs/diagrams/frame_flow.svg" alt="The threaded pipeline: the way of one frame" width="640">

- **Each stage has a thread of its own**, so up to four frames are worked on at once.
- **The stages are linked by bounded queues**: a fast stage is held back by a slow one, and the memory
  in use stays bounded.
- **Buffers are reused**: nothing is allocated per frame except the model's output.
- **The same boxes are found** as with `--sequential`, in the same order.

## States

How one run of `vbb` goes from its options to its report:

<img src="docs/diagrams/run_states.svg" alt="The states of one run of vbb" width="560">

- **Cold start:** the loading of the model, and its first run, are timed on their own.
- **Warm-up:** 30 frames are run first, and not timed.
- **Errors:** every thread is stopped and joined, and the first error is reported.

## Backends

![The backends: one interface, four engines](docs/diagrams/classes_backends.svg)

| Backend | Engine | Run on | Model |
|---|---|---|---|
| `ort-cpu` (default) | ONNX Runtime | the CPU | ONNX |
| `ort-coreml-cpu`, `-gpu`, `-ane`, `-all` | Core ML, through ONNX Runtime | the CPU, the GPU, the Neural Engine, or Core ML's choice | ONNX |
| `coreml-cpu`, `-gpu`, `-ane`, `-all` | Core ML itself | the same | Core ML, made from the ONNX model |
| `mpsgraph` | Apple's MPSGraph | the GPU | ONNX |
| `mlx-gpu`, `mlx-cpu` | Apple's MLX | the GPU, the CPU | ONNX |

- **ONNX Runtime:** its worker threads are kept from spinning while the model is run by Core ML, by which
  the inference on the Neural Engine was brought from 8.4 to about 5 ms.
- **Core ML:** the models are made by [scripts/export_coreml.py](scripts/export_coreml.py) in five forms;
  in two of them, the parts that can't be run by the Neural Engine are rewritten. Where each operation is
  planned to be run is printed.
- **MPSGraph and MLX:** the ONNX file is read by vbb's own reader, without the ONNX or protobuf
  libraries, and each node is carried out with the engine's own operations.

```bash
python scripts/export_coreml.py   # with coremltools and onnx -> models/yolox_nano_*.mlpackage, .mlmodel
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano_nn_ane.mlmodel \
  --backend coreml-ane --loop
```

More in [docs/backends.md](docs/backends.md).

## Energy

| | vbb's own | The chip's |
|---|---|---|
| **What** | the CPU energy of vbb's threads | the CPU, the GPU and the Neural Engine, above their idle power |
| **From** | macOS's accounting | a log written by `powermetrics` |
| **sudo** | not needed | needed, for `powermetrics` only |
| **When** | in every run (not in a virtual machine) | with `--power-log` |

```bash
# in one terminal
sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100 -b 1 -o results/raw/powermetrics.txt
# in another: one run ...
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano_nn_ane.mlmodel \
  --backend coreml-ane --loop --power-log results/raw/powermetrics.txt
# ... or every backend with every model, in both pipelines, three times (about 45 minutes)
./scripts/measure.sh
```

- **Idle power:** it's measured over the last 5 s of a wait of 7 s, before the model is loaded.
- **Times:** powermetrics' samples are matched to vbb's own times to within a millisecond.
- **Summary:** the tables are made by `vbb-results`, by which the energy is worked out again from the
  whole log.
- **Method and limits:** they're described in [docs/results.md](docs/results.md#how-the-figures-were-measured).

## Correctness

Every stage is compared with YOLOX's own Python code, on one frame of the test video.

- **`ort-cpu`:** identical to YOLOX's, bit for bit, at every stage.
- **The other backends in 32-bit floats:** no raw output differed by 0.0002 or more.
- **The backends in 16-bit floats:** YOLOX's 10 boxes were all found, with overlaps of at least 0.99; but
  of at least 0.75 only with the 16-bit ML Program on the Neural Engine.

```bash
python scripts/make_golden.py   # the reference files (until they exist, the golden tests are skipped)
ctest --preset release
```

The figures are in [docs/backends.md](docs/backends.md#correctness).

## Design notes

| Question | Answer |
|---|---|
| **Threads** | one for each of the reading, the preparation and the inference; the post-processing is done on the caller's. A backend is only used by one thread |
| **Backpressure** | queues of a fixed size: a stage that is too fast is made to wait |
| **Buffers** | lent by pools, with one owner at a time, and given back by RAII: nothing is allocated per frame but the model's output |
| **Errors** | the first exception is kept, everything is stopped and joined, and it's thrown again to the caller |
| **NEON** | as fast as the loop vectorised by clang, and kept so that the speed doesn't depend on that; checked bit for bit |
| **Objective-C++** | confined to three `.mm` files and a header of theirs, behind C++ headers without any Apple type |
| **Dependencies** | outside the repository, only a compiler and common tools, and FFmpeg's packages on Linux; the rest is installed into it, at pinned versions |

The reasons, and what was decided against, are given in
[docs/architecture.md](docs/architecture.md#design-notes).

## Limitations

- **One of each:** one Mac (an M1 Pro), one macOS version, one model (YOLOX-Nano, at 416×416, one frame at
  a time) and one video were measured.
- **Energy:** the chip's is macOS's own estimate, and noisy for the fastest setups, whose runs last only 1.3
  to 2.1 s.
- **Latency:** the video is read as fast as it can be decoded, so the queues are kept full. Frames that
  arrive at a camera's pace weren't measured.
- **16-bit floats:** on the Neural Engine, boxes and scores differ from the reference, by much more with
  the ML Program than with the older NeuralNetwork format.
- **The rewrites are made in the Core ML models only:** through ONNX Runtime, the Neural Engine is still
  held back by the same two parts of the model.
- **MPSGraph and MLX:** only the 10 operations found in YOLOX's models are supported.
- **CI:** the portable core is tested on Linux and macOS. The Apple layer is tested locally, as GitHub's
  Macs are virtual machines.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | the structure, the flow and the states, in ten UML diagrams |
| [docs/backends.md](docs/backends.md) | how each backend works, and how closely it agrees with YOLOX |
| [docs/results.md](docs/results.md) | the speed and the energy of every backend, the method, and its limits |
| [docs/benchmarks.md](docs/benchmarks.md) | the pipeline's settings, the SIMD conversion, and the GPU kernels |
| [docs/diagrams/](docs/diagrams/) | the diagrams' PlantUML sources (made into images by [scripts/render_diagrams.sh](scripts/render_diagrams.sh)) |

## License

- **Code:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Model:** YOLOX-Nano, from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache License
  2.0), as it was exported to ONNX for its 0.1.1rc0 release. The decoding of its output and the
  non-maximum suppression are done by vbb itself, in C++.
- **Test video:** "Crowds of people cross a street junction", from [Mixkit](https://mixkit.co), used under
  the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree).
