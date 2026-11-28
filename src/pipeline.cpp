#include "vbb/pipeline.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vbb/preprocess.hpp"
#include "vbb/timing.hpp"

namespace vbb {

RunResult run_sequential(VideoReader& reader, Backend& backend, const RunOptions& options,
                         const FrameCallback& on_frame) {
  const std::array<std::int64_t, 4> shape = backend.input_shape();
  if (shape[0] != 1 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0) {
    throw std::invalid_argument("run_sequential: a model input of shape [1, 3, H, W] is needed");
  }
  const cv::Size input(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
  // The buffers are allocated once and reused for every frame.
  std::vector<float> chw(3 * static_cast<std::size_t>(input.area()));
  const ModelInput model_input{.data = chw.data(), .shape = shape};
  cv::Mat boxed;

  RunResult r;
  const auto frames = static_cast<std::size_t>(std::max(options.frames, 0));
  for (std::vector<double>* v : {&r.ms.read, &r.ms.letterbox, &r.ms.convert, &r.ms.inference,
                                 &r.ms.postprocess, &r.ms.total}) {
    v->reserve(frames);
  }
  r.detections.reserve(frames);

  bool first_run = true;
  Timer frame_timer;
  Timer stage;
  while (r.ms.total.size() < frames) {
    frame_timer.start();
    std::optional<cv::Mat> frame = reader.next();
    if (!frame) {
      // Neither the failed read nor the rewind is timed. When no frame is found even after a
      // rewind, the run is ended, rather than the video being restarted forever.
      if (!options.loop || !reader.rewind()) break;
      ++r.loops;
      frame_timer.start();
      frame = reader.next();
      if (!frame) break;
    }
    const double read_ms = frame_timer.ms();

    stage.start();
    const Letterbox g = letterbox(*frame, boxed, input);
    const double letterbox_ms = stage.ms();

    stage.start();
    to_chw(boxed, chw.data());
    const double convert_ms = stage.ms();

    stage.start();
    const ModelOutput out = backend.run(model_input);
    const double inference_ms = stage.ms();
    if (first_run) {
      r.first_run_ms = inference_ms;
      first_run = false;
    }

    stage.start();
    std::vector<Detection> dets = postprocess(out, input, g, frame->size(), options.post);
    const double postprocess_ms = stage.ms();
    const double total_ms = frame_timer.ms();

    if (on_frame) on_frame(*frame, dets);
    if (r.warmup < options.warmup) {
      ++r.warmup;
      continue;
    }
    r.ms.read.push_back(read_ms);
    r.ms.letterbox.push_back(letterbox_ms);
    r.ms.convert.push_back(convert_ms);
    r.ms.inference.push_back(inference_ms);
    r.ms.postprocess.push_back(postprocess_ms);
    r.ms.total.push_back(total_ms);
    r.detections.push_back(std::move(dets));
  }
  return r;
}

}  // namespace vbb
