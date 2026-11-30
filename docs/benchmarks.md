# Benchmarks

The pipeline's settings and its single steps, measured on their own, on an Apple M1 Pro in a release
build. The backends' speed and energy are in [results.md](results.md).

- **Low Power Mode.** The figures of [The pipeline](#the-pipeline) were measured with it off. All of
  the others were measured earlier, most likely with it on (see
  [results.md](results.md#low-power-mode)): their comparisons with one another hold, but not their
  values.

## The pipeline

With `ort-cpu` and 2 threads; the medians of three runs of each, made in turn.

| Pipeline | Throughput | Latency (p50) |
|---|---:|---:|
| sequential (`--sequential`) | 68.8 fps | 14.4 ms |
| threaded, queues of 4 frames (the default) | 74.2 fps | 148.1 ms |
| threaded, queues of 1 frame (`--queue 1`) | 74.3 fps | 67.3 ms |

- The same boxes are found by both pipelines.
- **Throughput** is set by the slowest stage, the model: at 13.5 ms per frame, no more than 74 frames
  per second can be finished. That rate is reached by the threaded pipeline, because the other stages
  are hidden behind the model.
- **Latency** is higher in the threaded pipeline because the video is read as fast as it can be
  decoded: the queues ahead of the model are kept full, and each frame waits behind those already
  queued.
- With smaller queues, the latency is lowered and the throughput is unchanged.

## The number of threads

With `--threads N`, the number of CPU threads given to ONNX Runtime is set (2 by default).

- With 5 or 6 threads, on the M1 Pro's 6 performance cores, the inference was fastest (about 10.5 ms),
  and about 90 frames per second were reached by the threaded pipeline.
- With 8 threads, the inference was slowed to 13.2 ms: the work was also given to the two slower
  efficiency cores, and each step was held up by them.
- These were single runs, between which differences of up to 10% were seen.

## The preparation on the CPU

```bash
./build/release/bench/vbb_bench --benchmark_filter='ToCHW|Letterbox' \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

Before a frame is given to the model, it's letterboxed (scaled to fit the 416×416 input with its
aspect ratio kept, and padded) and converted from interleaved 8-bit BGR (HWC) to planar floats (CHW).

| Benchmark | Median of 5 | What is measured |
|---|---:|---|
| `BM_ToCHW_NoSimd` | 144.5 µs | the plain loop, compiled with vectorisation turned off |
| `BM_ToCHW_Scalar` | 52.4 µs | the same loop at `-O3`, where it is vectorised by clang |
| `BM_ToCHW_Neon` | 52.5 µs | the NEON version |
| `BM_Letterbox1080p` | 361 µs | one 1920×1080 frame letterboxed into 416×416 |

- The scaled size is computed exactly as in YOLOX's own preprocessing (truncated, not rounded), so that
  each frame is scaled to the same size as by the reference Python code, down to the pixel.
- The conversion is written twice, as a plain loop and with Arm NEON intrinsics, and the two are checked
  against each other bit for bit in the tests.
- **The conversion is made about 2.8 times faster by SIMD, but nothing is gained from the hand-written
  NEON**: at `-O3`, the loop is already vectorised by clang, 16 pixels at a time (as is reported by
  `-Rpass=loop-vectorize`).
- The NEON version is still used on Arm, so that the speed doesn't depend on the loop being vectorised
  by the compiler; elsewhere, the plain loop is used.

## The preparation on the GPU

```bash
./build/release/bench/vbb_bench --benchmark_filter='ToCHW|Prepare' \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

The preparation is also written as two GPU kernels, in Metal's shading language
([kernels.metal](../src/metal/kernels.metal)): the conversion on its own, and the letterbox and the
conversion fused into one kernel, by which `--prepare gpu` is served.

- The kernels' source is embedded into the library when it's built, and compiled by macOS when it's
  first needed, so no Metal compiler has to be installed. They're run from Objective-C++
  ([metal_prepare.mm](../src/metal/metal_prepare.mm)).
- In the fused kernel, the frame is resized in the fixed-point arithmetic of OpenCV's own code for
  8-bit images, with its weights and its rounding, so that the same input is made as on the CPU, bit
  for bit, wherever that code is used by OpenCV: for frames made smaller by a factor of 2 or more (such
  as 720p, 1080p and 4K frames for a 416×416 input) and for frames made larger.
- For other sizes, the resizing is handed by OpenCV to other code for Arm (its HAL, carotene and
  KleidiCV), which rounds differently, and values were found to differ from it by at most 1.
- On the golden frame, YOLOX's own input is made bit for bit, and on the test video, the same boxes are
  found with `--prepare gpu` as without it.

| Benchmark | Median of 5 | GPU time | What is measured |
|---|---:|---:|---|
| `BM_ToCHW_Neon` | 52.8 µs | | the conversion on the CPU |
| `BM_ToCHW_Metal` | 355 µs | 37 µs | the conversion on the GPU, with the data copied in and out |
| `BM_Prepare1080p_Cpu` | 425 µs | | `letterbox()` and `to_chw()`, for one 1080p frame |
| `BM_Prepare1080p_Metal` | 488 µs | 40 µs | the same, by the fused kernel |

- **The work itself was done by the GPU in about a tenth of the CPU's time, but each call took longer**,
  because of the round trip around it: the copying of the data (the 6 MB frame in, the 2 MB input out),
  which took about 0.2 ms of the CPU's time, and the waiting for the GPU to start the work and to report
  its end. Half as much of the CPU's time was spent on the preparation, though.
- **In the pipeline**, where frames are prepared only every few milliseconds, it took longer still:
  0.7 ms with MPSGraph, by which the GPU is kept busy, and about 1.0 ms otherwise, against 0.53 ms on
  the CPU.
- **The throughput** wasn't changed by it with ONNX Runtime (58 fps) or MPSGraph (174 to 181 fps). With
  the NeuralNetwork model on the Neural Engine, the inference itself was slowed from 5.8 to 7.7–8.0 ms,
  and the throughput fell from 161–167 to 115–128 fps; the cause wasn't investigated.
- For this model and video, the frames are therefore best prepared on the CPU, the default.
