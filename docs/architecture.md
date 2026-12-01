# Architecture

How vbb is put together, in UML: first its structure, then its flow and its states. The diagrams are
written in [PlantUML](https://plantuml.com), in [docs/diagrams/](diagrams/), and the images are made
from them by [scripts/render_diagrams.sh](../scripts/render_diagrams.sh).

- [Structure](#structure): [the parts](#the-parts), [the backends](#the-backends),
  [the pipeline](#the-pipeline), [the threading](#the-threading),
  [measuring and reporting](#measuring-and-reporting)
- [Flow](#flow): [one frame](#one-frame), [the threads](#the-threads),
  [a measuring session](#a-measuring-session)
- [States](#states): [one run](#one-run), [one queue](#one-queue)
- [Design notes](#design-notes)
- [Making the diagrams](#making-the-diagrams)

## Structure

### The parts

![The parts of vbb, and what they are built on](diagrams/structure.svg)

- The main dependencies are drawn: an arrow points from a part to one that it uses.
- **The portable core** (blue) is built on Linux and macOS, with OpenCV and ONNX Runtime.
- **The Apple layer** (orange) is built on macOS only (`VBB_APPLE`). It's never needed by the core.
- **Each engine is hidden behind `Backend`**: ONNX Runtime, Core ML, MPSGraph and MLX are only seen by
  the files in [src/backends/](../src/backends/).
- **MPSGraph and MLX share vbb's own reading of the ONNX graph**, since ONNX files can't be read by
  either.

### The backends

![The backends: one interface, four engines](diagrams/classes_backends.svg)

- A backend is made by its name, with `make_backend()`, and used through `Backend` alone.
- A backend is used by one thread at a time.
- Twelve names are served by four classes: the compute units and the model's format are settings of
  a class, kept in tables in [registry.cpp](../src/backends/registry.cpp).
- `ModelInput` only points to its data, which is kept in one of the pipeline's buffers, so the input
  isn't copied on its way to the backend; the data of a `ModelOutput` is owned by it.

### The pipeline

![The pipeline: what a run is given, what it uses, and what it returns](diagrams/classes_pipeline.svg)

- The same stages are run by `run_sequential()`, one after another, and by `run_threaded()`, each on
  a thread of its own. The same boxes are found by both, in the same order.
- Every frame's times are kept in `RunResult`, not only their summary.
- The system's time at the start and the end of the timed frames is kept too, so that the run can be
  found again in powermetrics' log.

### The threading

![The machinery of run_threaded()](diagrams/classes_threading.svg)

- **No buffer is allocated per frame**, except for the model's output: buffers are lent by the pools,
  and given back when their handles are destroyed.
- **The stages are only held back by the queues**: there are enough buffers for every place in which a
  frame can be.
- **No thread is left behind**: everything is first stopped by `ThreadGroup`, and then its threads are
  joined, on every way out of `run_threaded()`.

### Measuring and reporting

![Measuring and reporting](diagrams/classes_measuring.svg)

- vbb's own CPU energy is read from macOS by `process_energy()`, and the chip's power from
  powermetrics' log by `read_powermetrics()`.
- The chip's energy is worked out by the same `chip_power()` in `vbb`, right after a run, and in
  `vbb-results`, from the whole log.
- The reports are read back by vbb's own JSON reader.

## Flow

### One frame

![The threaded pipeline: the way of one frame](diagrams/frame_flow.svg)

- Up to four frames are worked on at once, each in a different stage, with three queues between them.
- The stage before a full queue is made to wait, so a fast stage is held back by a slow one
  (backpressure), and the memory in use stays bounded.
- The post-processing, and the callback, are run on the thread by which the run was started.

### The threads

![run_threaded(): the threads, and how a run ends](diagrams/threads.svg)

- **At a normal end**, the queue after each stage is closed by it, and what is left in a queue is still
  handed out.
- **At an error**, everything is closed at once, so no thread is left waiting, and the first exception
  is thrown again to the caller, once every thread has been joined.

### A measuring session

![A measuring session, from the power log to the tables](diagrams/measuring_session.svg)

- sudo is only needed for powermetrics, which is started by the user.
- The times at which vbb waited and ran are kept in each report, so the chip's energy can be worked
  out again from the log at any time.
- The method is described in [results.md](results.md#how-the-figures-were-measured).

## States

### One run

![The states of one run of vbb](diagrams/run_states.svg)

- The warm-up frames are taken through every stage like the others, but aren't timed.
- The first run of the model, which is part of the cold start, is timed on its own.
- The exit code is 0 for a run that was finished, 1 for an error, and 2 for a wrong option.

### One queue

![The states of a BoundedQueue](diagrams/queue_states.svg)

- `push()` and `pop()` are the only operations that wait, and every waiting thread is woken by
  `close()`.

## Design notes

### The threading model

- **Four stages, three threads and the caller's.** The reading, the preparation and the inference have a
  thread each; the post-processing is done on the calling thread, so that the callback is called there.
- **The model is run by one thread only.** Many engines can't be called from several threads at once, and
  ONNX Runtime has threads of its own (2 by default, so that the pipeline's aren't competed with).
- **Decided against:** several threads by which the model is run, as they'd compete with the engine's own;
  and `std::jthread`, which is still marked as experimental in the libc++ of Xcode 16, so `std::thread`
  is used in a small RAII group.

### Backpressure

- **Bounded queues**, of 4 frames by default: enough for an occasional slow frame to be absorbed, and
  few enough for the memory to stay bounded.
- **A mutex and two condition variables** are used, not a lock-free ring: the locking is expected to
  take microseconds, against milliseconds of work per frame, and it's understood by ThreadSanitizer.
- **Ending is part of the design.** A queue that is closed still hands out what is left, so that a run
  ends without a frame being lost; on an error, everything is closed at once.

### Who owns each buffer

| Buffer | Made | Owned by | Given back |
|---|---|---|---|
| decoded frame (6 MB for 1080p) | 3 × queue + 4 at the start; memory taken on first use | the frame's `Item` | after the letterbox, or after the callback if there is one |
| letterboxed image | one | the preparing thread | never: it's reused |
| model's input (2 MB) | queue + 2 at the start | the frame's `Item` | right after the inference |
| model's output (1.2 MB) | for every frame, by the engine | the frame's `Item` | freed after the post-processing |
| boxes | for every frame | `RunResult` | kept |

- A buffer always has one owner: handles are `std::unique_ptr`s, whose deleter gives the buffer back to
  its pool, so none can be leaked, forgotten or given back twice.
- There are enough buffers for every queue to be full and every stage to hold a frame, so a stage is
  never held back by a pool, only by a queue.

### Why NEON

- The conversion from HWC bytes to CHW floats is run on every frame, over 519,168 values.
- The hand-written NEON isn't faster than the plain loop, which is vectorised by clang at `-O3`
  ([benchmarks.md](benchmarks.md#the-preparation-on-the-cpu)). It's kept so that the speed doesn't depend
  on that, and as a check: both give the same output, bit for bit.

### The Objective-C++ boundary

- **Three files** are written in Objective-C++ (`coreml_backend.mm`, `mpsgraph_backend.mm` and
  `metal_prepare.mm`), with a header for what they share (`apple_support.hpp`), and compiled with ARC.
- **No Apple type is found in a C++ header:** the compute units are an `enum class` of vbb's own, and the
  Objective-C objects of `MetalPrepare` are hidden behind a pointer to an incomplete type (PIMPL).
- **Each call into Apple's frameworks is made in an autorelease pool of its own**, since vbb's threads
  have none, and memory would grow with every frame otherwise. A C++ exception is caught inside the pool,
  and thrown again after it.
- MLX has a C++ interface, so its backend is plain C++.

### Two clocks

- The stages are timed with `steady_clock`, which is never moved.
- The start and the end of the timed frames are also kept in the system's time, as that is the clock
  shared with powermetrics.

## Making the diagrams

```bash
./scripts/render_diagrams.sh              # every docs/diagrams/*.puml -> .svg
./scripts/render_diagrams.sh structure    # only those named
```

- Java and PlantUML's jar are needed, and are looked for on the computer: nothing is installed or
  downloaded by the script. Their paths can also be given, as `VBB_JAVA` and `VBB_PLANTUML`.
- Graphviz isn't needed: PlantUML's own layout engine is used.
- The colours and fonts are set once, in [style.iuml](diagrams/style.iuml).
