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

## Making the diagrams

```bash
./scripts/render_diagrams.sh              # every docs/diagrams/*.puml -> .svg
./scripts/render_diagrams.sh structure    # only those named
```

- Java and PlantUML's jar are needed, and are looked for on the computer: nothing is installed or
  downloaded by the script. Their paths can also be given, as `VBB_JAVA` and `VBB_PLANTUML`.
- Graphviz isn't needed: PlantUML's own layout engine is used.
- The colours and fonts are set once, in [style.iuml](diagrams/style.iuml).
