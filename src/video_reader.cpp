#include "vbb/video_reader.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "vbb/timing.hpp"

namespace vbb {

VideoReader::VideoReader(const std::filesystem::path& path) {
  // Checked first because OpenCV's own message for a missing file is less clear.
  if (!std::filesystem::exists(path)) throw std::runtime_error("no such video: " + path.string());
  if (!cap_.open(path.string())) throw std::runtime_error("can't open video: " + path.string());
  width_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
  height_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
  fps_ = cap_.get(cv::CAP_PROP_FPS);
  backend_ = cap_.getBackendName();
}

std::optional<cv::Mat> VideoReader::next() {
  // read() decodes into frame_'s existing memory whenever the size and type are unchanged.
  if (!cap_.read(frame_) || frame_.empty()) return std::nullopt;
  return frame_;
}

ReadTimes time_reads(VideoReader& reader, int warmup, int frames) {
  ReadTimes t;
  while (t.warmup < warmup && reader.next()) ++t.warmup;
  t.ms.reserve(static_cast<std::size_t>(std::max(frames, 0)));
  Timer timer;
  for (int i = 0; i < frames; ++i) {
    timer.start();
    const bool got_frame = reader.next().has_value();
    const double ms = timer.ms();
    if (!got_frame) break;
    t.ms.push_back(ms);
  }
  return t;
}

}  // namespace vbb
