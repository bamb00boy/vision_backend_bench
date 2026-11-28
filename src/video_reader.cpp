#include "vbb/video_reader.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "vbb/timing.hpp"

namespace vbb {

VideoReader::VideoReader(const std::filesystem::path& path) : path_(path.string()) {
  // Checked first because OpenCV's own message for a missing file is less clear.
  if (!std::filesystem::exists(path)) throw std::runtime_error("no such video: " + path_);
  if (!cap_.open(path_)) throw std::runtime_error("the video couldn't be opened: " + path_);
  width_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
  height_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
  fps_ = cap_.get(cv::CAP_PROP_FPS);
  backend_ = cap_.getBackendName();
}

std::optional<cv::Mat> VideoReader::next() {
  if (!read(frame_)) return std::nullopt;
  return frame_;
}

bool VideoReader::read(cv::Mat& frame) {
  // The frame is decoded by OpenCV into the existing memory whenever its size and type are
  // unchanged.
  return cap_.read(frame) && !frame.empty();
}

bool VideoReader::rewind() {
  // Seeking is quick where it's supported by the decoder; reopening the file is supported
  // everywhere.
  return cap_.set(cv::CAP_PROP_POS_FRAMES, 0) || cap_.open(path_);
}

ReadTimes time_reads(VideoReader& reader, int warmup, int frames, bool loop) {
  ReadTimes t;
  // One frame is read and the time it took is returned, or nothing once the video is over. With
  // `loop`, the video is rewound to its first frame at the end instead, and only the read after
  // the rewind is timed.
  const auto read = [&]() -> std::optional<double> {
    Timer timer;
    timer.start();
    if (reader.next()) return timer.ms();
    if (!loop || !reader.rewind()) return std::nullopt;
    ++t.loops;
    timer.start();
    if (reader.next()) return timer.ms();
    return std::nullopt;  // a video with no frames at all
  };

  while (t.warmup < warmup && read()) ++t.warmup;
  t.ms.reserve(static_cast<std::size_t>(std::max(frames, 0)));
  while (std::cmp_less(t.ms.size(), frames)) {
    const std::optional<double> ms = read();
    if (!ms) break;
    t.ms.push_back(*ms);
  }
  return t;
}

}  // namespace vbb
