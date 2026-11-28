#include "vbb/preprocess.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace vbb {

Letterbox letterbox_geometry(cv::Size frame, cv::Size input) {
  if (frame.width <= 0 || frame.height <= 0 || input.width <= 0 || input.height <= 0) {
    throw std::invalid_argument("letterbox: a frame and an input of at least 1x1 are required");
  }
  // The arithmetic of YOLOX's preproc() is copied exactly: r = min(H / h, W / w) in doubles, and
  // each side truncated as with int(side * r) in Python, so that the same size is produced as by
  // the reference code, down to the pixel. Even its floating-point quirk is kept: for 1440x900,
  // 1440 * (416 / 1440) comes out just below 416, so the frame is resized to 415x260. A side is
  // never made smaller than 1 pixel.
  const double scale = std::min(static_cast<double>(input.height) / frame.height,
                                static_cast<double>(input.width) / frame.width);
  Letterbox g;
  g.scale = static_cast<float>(scale);
  g.width = std::clamp(static_cast<int>(frame.width * scale), 1, input.width);
  g.height = std::clamp(static_cast<int>(frame.height * scale), 1, input.height);
  return g;
}

Letterbox letterbox(const cv::Mat& frame, cv::Mat& out, cv::Size input, std::uint8_t pad) {
  if (frame.type() != CV_8UC3)
    throw std::invalid_argument("letterbox: an 8-bit BGR frame is needed");
  const Letterbox g = letterbox_geometry(frame.size(), input);
  out.create(input, CV_8UC3);  // only allocated on the first call, or when the size changes

  // The frame is resized straight into its place in `out`, then only the padding is painted: the
  // strip to the right of the frame, and the strip below it.
  cv::Mat content = out(cv::Rect(g.x, g.y, g.width, g.height));
  cv::resize(frame, content, content.size(), 0, 0, cv::INTER_LINEAR);
  const cv::Scalar fill = cv::Scalar::all(pad);
  if (g.width < input.width) {
    out(cv::Rect(g.width, 0, input.width - g.width, input.height)).setTo(fill);
  }
  if (g.height < input.height) {
    out(cv::Rect(0, g.height, g.width, input.height - g.height)).setTo(fill);
  }
  return g;
}

void hwc_u8_to_chw_f32(const std::uint8_t* src, float* c0, float* c1, float* c2, std::size_t n,
                       float scale) {
#if defined(__ARM_NEON)
  hwc_u8_to_chw_f32_neon(src, c0, c1, c2, n, scale);
#else
  hwc_u8_to_chw_f32_scalar(src, c0, c1, c2, n, scale);
#endif
}

void to_chw(const cv::Mat& image, float* chw, float scale) {
  if (image.type() != CV_8UC3 || !image.isContinuous()) {
    throw std::invalid_argument("to_chw: a continuous 8-bit BGR image is needed");
  }
  const std::size_t n = image.total();
  hwc_u8_to_chw_f32(image.ptr<std::uint8_t>(), chw, chw + n, chw + 2 * n, n, scale);
}

}  // namespace vbb
