#pragma once
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/videoio.hpp>

namespace vbb {

// A video file is read one frame at a time, with each frame decoded into a buffer that is reused.
class VideoReader {
 public:
  // std::runtime_error is thrown if the file doesn't exist or can't be opened as a video.
  explicit VideoReader(const std::filesystem::path& path);

  // The next frame (8-bit BGR), or nothing once the video has ended. The reader's buffer is
  // shared by the frame, so the frame is only valid until the next call.
  std::optional<cv::Mat> next();

  // The next frame (8-bit BGR) is decoded into `frame`, whose memory is reused when its size and
  // type are unchanged; false is returned once the video has ended. Unlike next(), the frame
  // belongs to the caller, so frames can be kept while the following ones are read.
  bool read(cv::Mat& frame);

  // The video is taken back to its first frame; false is returned if that failed.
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

// The time taken by each read.
struct ReadTimes {
  int warmup = 0;          // frames read, untimed, before timing started
  int loops = 0;           // times the video was started again from the first frame
  std::vector<double> ms;  // one entry per timed frame
};

// `warmup` frames are read untimed, then up to `frames` more reads are timed. When the video ends,
// the timing is stopped early, or with `loop` the video is restarted from its first frame; the
// rewind itself isn't timed.
ReadTimes time_reads(VideoReader& reader, int warmup, int frames, bool loop = false);

}  // namespace vbb
