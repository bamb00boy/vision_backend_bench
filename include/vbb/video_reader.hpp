#pragma once
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/videoio.hpp>

namespace vbb {

// Reads a video file one frame at a time, decoding every frame into the same buffer.
class VideoReader {
 public:
  // Throws std::runtime_error if the file doesn't exist or can't be opened as a video.
  explicit VideoReader(const std::filesystem::path& path);

  // The next frame (8-bit BGR), or nothing once the video has ended. The frame shares the
  // reader's buffer, so it is only valid until the next call.
  std::optional<cv::Mat> next();

  // Goes back to the first frame. False if that failed.
  bool rewind();

  [[nodiscard]] int width() const { return width_; }
  [[nodiscard]] int height() const { return height_; }
  [[nodiscard]] double fps() const { return fps_; }
  // OpenCV's name for the decoder in use, such as "AVFOUNDATION" or "FFMPEG".
  [[nodiscard]] const std::string& backend() const { return backend_; }

 private:
  std::string path_;
  cv::VideoCapture cap_;
  cv::Mat frame_;
  int width_ = 0;
  int height_ = 0;
  double fps_ = 0.0;
  std::string backend_;
};

// How long each read took.
struct ReadTimes {
  int warmup = 0;          // frames read, untimed, before timing started
  int loops = 0;           // times the video was started again from the first frame
  std::vector<double> ms;  // one entry per timed frame
};

// Reads `warmup` frames without timing them, then times up to `frames` more reads. When the
// video ends it stops early, or with `loop` starts again from the first frame; the rewind itself
// isn't timed.
ReadTimes time_reads(VideoReader& reader, int warmup, int frames, bool loop = false);

}  // namespace vbb
