#pragma once
#include <functional>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "vbb/backend.hpp"
#include "vbb/postprocess.hpp"
#include "vbb/types.hpp"
#include "vbb/video_reader.hpp"

namespace vbb {

// How a video is run through the model.
struct RunOptions {
  int warmup = 30;    // frames run first through every stage, untimed
  int frames = 600;   // frames timed after the warm-up
  bool loop = false;  // the video is restarted from its first frame when it ends
  PostprocessOptions post;
};

// The time taken by each stage, in milliseconds, with one entry per timed frame.
struct StageTimes {
  std::vector<double> read;         // the decoding of the frame
  std::vector<double> letterbox;    // letterbox()
  std::vector<double> convert;      // to_chw()
  std::vector<double> inference;    // Backend::run()
  std::vector<double> postprocess;  // the decoding of the output, NMS and the mapping back
  std::vector<double> total;        // all five, from the start of the read to the boxes
};

// What was measured and found in a run.
struct RunResult {
  int warmup = 0;             // frames run before the timing started
  int loops = 0;              // times the video was started again from its first frame
  double first_run_ms = 0.0;  // the first inference, which is part of the cold start
  StageTimes ms;
  std::vector<std::vector<Detection>> detections;  // the boxes of each timed frame
};

// Called for every frame, warm-up frames included, once its boxes are known, for example so that
// they are drawn onto it. The time it takes isn't counted.
using FrameCallback = std::function<void(cv::Mat& frame, std::span<const Detection> boxes)>;

// The frames of `reader` are taken through the stages one after another: read, letterbox, convert,
// inference and postprocess. A model with an input of shape [1, 3, H, W] must be loaded in
// `backend`. The run stops when `options.frames` frames are timed, or when the video ends without
// `options.loop`.
RunResult run_sequential(VideoReader& reader, Backend& backend, const RunOptions& options,
                         const FrameCallback& on_frame = {});

}  // namespace vbb
