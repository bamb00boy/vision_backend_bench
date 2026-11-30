#include "vbb/pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vbb/bounded_queue.hpp"
#include "vbb/buffer_pool.hpp"
#include "vbb/energy.hpp"
#include "vbb/metal_prepare.hpp"
#include "vbb/preprocess.hpp"
#include "vbb/timing.hpp"

namespace vbb {
namespace {

// The model's input size, from its [1, 3, H, W] shape; std::invalid_argument is thrown for any
// other shape.
cv::Size input_size(const std::array<std::int64_t, 4>& shape, const char* caller) {
  if (shape[0] != 1 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0) {
    throw std::invalid_argument(std::string(caller) +
                                ": a model input of shape [1, 3, H, W] is needed");
  }
  return {static_cast<int>(shape[3]), static_cast<int>(shape[2])};
}

// The next frame is decoded into `frame`, and `timer` is started just before the read that
// succeeds. With `loop`, the video is rewound when it ends, and neither the failed read nor the
// rewind is timed. false is returned when no frame is left, or when none is found even after a
// rewind, so that a video without frames can't be restarted forever.
bool read_frame(VideoReader& reader, cv::Mat& frame, bool loop, int& loops, Timer& timer) {
  timer.start();
  if (reader.read(frame)) return true;
  if (!loop || !reader.rewind()) return false;
  ++loops;
  timer.start();
  return reader.read(frame);
}

// The times of one frame.
struct FrameTimes {
  double read = 0.0;
  double letterbox = 0.0;
  double convert = 0.0;
  double inference = 0.0;
  double postprocess = 0.0;
  double latency = 0.0;
};

void reserve(RunResult& r, int frames) {
  // Only an optimisation, so it's capped: a huge --frames isn't refused because of it.
  const auto n = static_cast<std::size_t>(std::clamp(frames, 0, 65536));
  for (std::vector<double>* v : {&r.ms.read, &r.ms.letterbox, &r.ms.convert, &r.ms.inference,
                                 &r.ms.postprocess, &r.ms.latency}) {
    v->reserve(n);
  }
  r.detections.reserve(n);
}

double unix_seconds() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// The wall clock of a run, with what macOS had accounted to the process, and the system's time,
// when the clock was started.
struct RunClock {
  Timer wall;
  ProcessEnergy energy;
  double unix_s = 0.0;

  void start() {
    wall.start();
    energy = process_energy();
    unix_s = unix_seconds();
  }
};

// A finished frame is counted. A warm-up frame is only counted; when it's the last of the warm-up,
// the clock is started again. A timed frame's times and boxes are kept, and the wall time and the
// energy accounted so far.
void record(RunResult& r, const RunOptions& options, const FrameTimes& t,
            std::vector<Detection>&& dets, RunClock& clock) {
  if (r.warmup < options.warmup) {
    if (++r.warmup == options.warmup) clock.start();
    return;
  }
  r.ms.read.push_back(t.read);
  r.ms.letterbox.push_back(t.letterbox);
  r.ms.convert.push_back(t.convert);
  r.ms.inference.push_back(t.inference);
  r.ms.postprocess.push_back(t.postprocess);
  r.ms.latency.push_back(t.latency);
  r.detections.push_back(std::move(dets));
  r.wall_ms = clock.wall.ms();
  const ProcessEnergy now = process_energy();
  r.energy_known = now.known && clock.energy.known;
  if (r.energy_known) r.cpu_energy_j = now.cpu_j - clock.energy.cpu_j;
  r.start_unix_s = clock.unix_s;
  r.end_unix_s = unix_seconds();
}

// The threads of a run. When the group is destroyed, on every way out of run_threaded(),
// exceptions included, `stop` is called first, so that no thread is left waiting on a queue or a
// pool, and then every thread is joined: a join can't hang, and no thread is left unjoined.
// (std::jthread, which joins by itself, isn't used: in the libc++ of Xcode 16 it's still marked as
// experimental, and it isn't available without an extra flag.)
class ThreadGroup {
 public:
  explicit ThreadGroup(std::function<void()> stop) : stop_(std::move(stop)) { threads_.reserve(3); }
  ThreadGroup(const ThreadGroup&) = delete;
  ThreadGroup& operator=(const ThreadGroup&) = delete;
  // No exception may leave a destructor. Closing the queues and joining the threads can only fail
  // if the program's invariants are already broken (a mutex that can't be locked, a thread that
  // can't be joined), and then nothing sensible can be done, so the program is ended explicitly,
  // as it would be by std::jthread's destructor in the same case.
  ~ThreadGroup() {
    try {
      stop_();
      for (std::thread& t : threads_) t.join();
    } catch (...) {
      std::terminate();
    }
  }

  template <class F>
  void start(F&& body) {
    threads_.emplace_back(std::forward<F>(body));
  }

 private:
  std::function<void()> stop_;
  std::vector<std::thread> threads_;
};

// One frame on its way through run_threaded().
struct Item {
  BufferPool<cv::Mat>::Handle frame;  // the decoded frame
  cv::Size frame_size;
  BufferPool<std::vector<float>>::Handle input;  // the model's input
  Letterbox g;
  ModelOutput out;
  Timer since_read;  // started when the frame's read began, for its latency
  FrameTimes t;
};

}  // namespace

RunResult run_sequential(VideoReader& reader, Backend& backend, const RunOptions& options,
                         const FrameCallback& on_frame) {
  const std::array<std::int64_t, 4> shape = backend.input_shape();
  const cv::Size input = input_size(shape, "run_sequential");
  // The buffers are allocated once and reused for every frame.
  std::vector<float> chw(3 * static_cast<std::size_t>(input.area()));
  const ModelInput model_input{.data = chw.data(), .shape = shape};
  cv::Mat frame;
  cv::Mat boxed;
  std::optional<MetalPrepare> gpu;  // for the preparation on the GPU; it's made once, here
  if (options.prepare == Prepare::kGpu) gpu.emplace();

  RunResult r;
  reserve(r, options.frames);
  const auto frames = static_cast<std::size_t>(std::max(options.frames, 0));
  bool first_run = true;
  RunClock clock;
  clock.start();
  Timer frame_timer;
  Timer stage;
  while (r.ms.latency.size() < frames) {
    if (!read_frame(reader, frame, options.loop, r.loops, frame_timer)) break;
    FrameTimes t;
    t.read = frame_timer.ms();

    Letterbox g;
    if (gpu) {
      // The letterbox and the conversion at once, on the GPU; the time is given to the letterbox.
      stage.start();
      g = gpu->letterbox_to_chw(frame, input, chw.data());
      t.letterbox = stage.ms();
    } else {
      stage.start();
      g = letterbox(frame, boxed, input);
      t.letterbox = stage.ms();

      stage.start();
      to_chw(boxed, chw.data());
      t.convert = stage.ms();
    }

    stage.start();
    const ModelOutput out = backend.run(model_input);
    t.inference = stage.ms();
    if (first_run) {
      r.first_run_ms = t.inference;
      first_run = false;
    }

    stage.start();
    std::vector<Detection> dets = postprocess(out, input, g, frame.size(), options.post);
    t.postprocess = stage.ms();
    t.latency = frame_timer.ms();

    if (on_frame) on_frame(frame, dets);
    record(r, options, t, std::move(dets), clock);
  }
  return r;
}

RunResult run_threaded(VideoReader& reader, Backend& backend, const RunOptions& options,
                       const FrameCallback& on_frame) {
  const std::array<std::int64_t, 4> shape = backend.input_shape();
  const cv::Size input = input_size(shape, "run_threaded");
  if (options.queue < 1) {
    throw std::invalid_argument("run_threaded: queues of at least 1 frame are needed");
  }
  const auto capacity = static_cast<std::size_t>(options.queue);
  const std::int64_t wanted =
      std::int64_t{std::max(options.warmup, 0)} + std::int64_t{std::max(options.frames, 0)};

  // There are enough buffers for every place a frame can be at once: each of the three queues
  // full, and one frame in each of the four stages. So the stages are held back by the queues,
  // never by the pools. A frame buffer is allocated by OpenCV on its first use, so only as many
  // are allocated as are really in use.
  BufferPool<cv::Mat> frames(3 * capacity + 4, [] { return cv::Mat(); });
  const std::size_t floats = 3 * static_cast<std::size_t>(input.area());
  BufferPool<std::vector<float>> inputs(capacity + 2,
                                        [floats] { return std::vector<float>(floats); });
  BoundedQueue<Item> to_prepare(capacity);
  BoundedQueue<Item> to_infer(capacity);
  BoundedQueue<Item> to_post(capacity);

  // Every queue and pool is closed, so that every waiting thread is woken and can end.
  const auto stop_all = [&] {
    to_prepare.close();
    to_infer.close();
    to_post.close();
    frames.close();
    inputs.close();
  };
  std::mutex error_mutex;
  std::exception_ptr error;
  // Called in a catch block: the first exception is kept, to be thrown again once every thread has
  // been joined, and everything is stopped.
  const auto fail = [&] {
    {
      const std::scoped_lock lock(error_mutex);
      if (!error) error = std::current_exception();
    }
    stop_all();
  };

  RunResult r;
  reserve(r, options.frames);
  int loops = 0;              // written by the reading thread only, and read after it's joined
  double first_run_ms = 0.0;  // written by the inference thread only, and read after it's joined
  RunClock clock;
  clock.start();
  {
    // Even when this block is left by an exception while the threads are still running, they are
    // woken by stop_all() before they're joined, by the group's destructor.
    ThreadGroup threads(stop_all);
    threads.start([&] {
      try {
        for (std::int64_t i = 0; i < wanted; ++i) {
          Item item;
          item.frame = frames.acquire();
          if (!item.frame) break;
          if (!read_frame(reader, *item.frame, options.loop, loops, item.since_read)) break;
          item.t.read = item.since_read.ms();
          item.frame_size = item.frame->size();
          if (!to_prepare.push(std::move(item))) break;
        }
      } catch (...) {
        fail();
      }
      to_prepare.close();
    });
    threads.start([&] {
      try {
        cv::Mat boxed;                    // used by this thread only
        std::optional<MetalPrepare> gpu;  // likewise, for the preparation on the GPU
        if (options.prepare == Prepare::kGpu) gpu.emplace();
        Timer stage;
        while (std::optional<Item> item = to_prepare.pop()) {
          if (gpu) {
            // The model's input buffer is needed first, as the kernel's result is copied into it.
            item->input = inputs.acquire();
            if (!item->input) break;
            stage.start();
            item->g = gpu->letterbox_to_chw(*item->frame, input, item->input->data());
            item->t.letterbox = stage.ms();  // the letterbox and the conversion at once
            if (!on_frame) item->frame.reset();
          } else {
            stage.start();
            item->g = letterbox(*item->frame, boxed, input);
            item->t.letterbox = stage.ms();
            // Without a callback, the frame isn't needed again, and its buffer is given back now.
            if (!on_frame) item->frame.reset();
            item->input = inputs.acquire();
            if (!item->input) break;
            stage.start();
            to_chw(boxed, item->input->data());
            item->t.convert = stage.ms();
          }
          if (!to_infer.push(std::move(*item))) break;
        }
      } catch (...) {
        fail();
      }
      to_infer.close();
    });
    threads.start([&] {
      try {
        bool first = true;
        Timer stage;
        while (std::optional<Item> item = to_infer.pop()) {
          stage.start();
          item->out = backend.run({.data = item->input->data(), .shape = shape});
          item->t.inference = stage.ms();
          item->input.reset();  // given back as soon as the model is done with it
          if (first) {
            first_run_ms = item->t.inference;
            first = false;
          }
          if (!to_post.push(std::move(*item))) break;
        }
      } catch (...) {
        fail();
      }
      to_post.close();
    });

    // The post-processing is done on this thread, so that the callback is called on it.
    try {
      Timer stage;
      while (std::optional<Item> item = to_post.pop()) {
        stage.start();
        std::vector<Detection> dets =
            postprocess(item->out, input, item->g, item->frame_size, options.post);
        item->t.postprocess = stage.ms();
        item->t.latency = item->since_read.ms();
        if (on_frame) on_frame(*item->frame, dets);
        record(r, options, item->t, std::move(dets), clock);
      }
    } catch (...) {
      fail();
    }
  }  // everything is stopped (a no-op after a normal end), and the threads are joined
  r.loops = loops;
  r.first_run_ms = first_run_ms;
  if (error) std::rethrow_exception(error);
  return r;
}

}  // namespace vbb
