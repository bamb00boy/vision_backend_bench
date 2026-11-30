#pragma once
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "vbb/backend.hpp"
#include "vbb/postprocess.hpp"
#include "vbb/types.hpp"
#include "vbb/video_reader.hpp"

namespace vbb {

// Where the frames are prepared for the model: on the CPU, by letterbox() and then to_chw(), or on
// the GPU, by one of vbb's Metal kernels that does both (MetalPrepare; only in builds with the
// Apple layer, and refused elsewhere).
enum class Prepare : std::uint8_t { kCpu, kGpu };

// How a video is run through the model.
struct RunOptions {
  int warmup = 30;    // frames run first through every stage, untimed
  int frames = 600;   // frames timed after the warm-up
  bool loop = false;  // the video is restarted from its first frame when it ends
  int queue = 4;      // run_threaded() only: the number of frames held by each queue
  Prepare prepare = Prepare::kCpu;
  PostprocessOptions post;
};

// The time taken by each stage, in milliseconds, with one entry per timed frame.
struct StageTimes {
  std::vector<double> read;  // the decoding of the frame
  // letterbox(); or, when the frames are prepared on the GPU, the whole preparation, in which the
  // letterbox and the conversion are done at once (including the copying to and from the GPU)
  std::vector<double> letterbox;
  std::vector<double> convert;      // to_chw(); 0 when the frames are prepared on the GPU
  std::vector<double> inference;    // Backend::run()
  std::vector<double> postprocess;  // the decoding of the output, NMS and the mapping back
  // From the start of the frame's read to its boxes. In run_threaded(), the time spent waiting in
  // the queues between stages is included.
  std::vector<double> latency;
};

// What was measured and found in a run.
struct RunResult {
  int warmup = 0;             // frames run before the timing started
  int loops = 0;              // times the video was started again from its first frame
  double first_run_ms = 0.0;  // the first inference, which is part of the cold start
  // The wall-clock time in which the timed frames were finished: from the boxes of the last
  // warm-up frame (or from the start, without a warm-up) to the boxes of the last timed frame.
  double wall_ms = 0.0;
  StageTimes ms;
  std::vector<std::vector<Detection>> detections;  // the boxes of each timed frame
  // What macOS accounted to this process over the same time as wall_ms (see ProcessEnergy): the
  // energy of its threads on the CPU. It's 0, and energy_known is false, where it isn't known.
  bool energy_known = false;
  double cpu_energy_j = 0.0;
  // When that time began and ended by the system's clock, in seconds since 1970, so that other
  // measurements of it, such as the chip's power logged by powermetrics, can be matched to it.
  double start_unix_s = 0.0;
  double end_unix_s = 0.0;

  // Timed frames finished per second, by the wall clock: the throughput.
  [[nodiscard]] double fps() const {
    return wall_ms > 0.0 ? 1000.0 * static_cast<double>(ms.latency.size()) / wall_ms : 0.0;
  }
};

// Called for every frame, warm-up frames included, once its boxes are known, for example so that
// they are drawn onto it. It's called on the thread by which the run was started, in the frames'
// order, and the time it takes isn't counted in any stage.
using FrameCallback = std::function<void(cv::Mat& frame, std::span<const Detection> boxes)>;

// The frames of `reader` are taken through the stages one after another, on the calling thread:
// read, letterbox, convert, inference and postprocess. A model with an input of shape
// [1, 3, H, W] must be loaded in `backend`. The run stops when `options.frames` frames are timed,
// or when the video ends without `options.loop`.
RunResult run_sequential(VideoReader& reader, Backend& backend, const RunOptions& options,
                         const FrameCallback& on_frame = {});

// The same stages, each on a thread of its own, so that different frames are worked on at the same
// time: the video is read on one thread, frames are prepared on a second, the model is run on a
// third (the only one by which `backend` is used), and the post-processing is done on the calling
// thread. The stages are linked by queues of `options.queue` frames, and the buffers are taken
// from pools made at the start, so nothing is allocated per frame except the model's output. The
// same boxes are found as by run_sequential(), in the same order. When an exception is thrown in
// any stage, every thread is stopped, and the exception is thrown again here.
RunResult run_threaded(VideoReader& reader, Backend& backend, const RunOptions& options,
                       const FrameCallback& on_frame = {});

}  // namespace vbb
