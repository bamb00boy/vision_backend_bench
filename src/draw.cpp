#include "vbb/draw.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>

#include <opencv2/imgproc.hpp>

#include "vbb/coco.hpp"

namespace vbb {
namespace {

// A small fixed palette, so that a class is always drawn in the same colour (BGR).
constexpr std::array<std::array<double, 3>, 10> kPalette = {{
    {56, 56, 255},
    {151, 157, 255},
    {31, 112, 255},
    {29, 178, 255},
    {49, 210, 207},
    {10, 249, 72},
    {23, 204, 146},
    {134, 219, 61},
    {211, 188, 0},
    {255, 115, 100},
}};

cv::Scalar colour(int cls) {
  const auto& c = kPalette[static_cast<std::size_t>(std::abs(cls)) % kPalette.size()];
  return {c[0], c[1], c[2]};
}

}  // namespace

void draw_detections(cv::Mat& frame, std::span<const Detection> boxes) {
  constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
  constexpr double kScale = 0.6;
  const cv::Scalar white(255, 255, 255);
  for (const Detection& d : boxes) {
    const cv::Point p1(static_cast<int>(std::lround(d.x1)), static_cast<int>(std::lround(d.y1)));
    const cv::Point p2(static_cast<int>(std::lround(d.x2)), static_cast<int>(std::lround(d.y2)));
    const cv::Scalar c = colour(d.cls);
    cv::rectangle(frame, p1, p2, c, 2);

    std::array<char, 64> label{};
    std::snprintf(label.data(), label.size(), "%s %d%%", std::string(coco_name(d.cls)).c_str(),
                  static_cast<int>(std::lround(d.score * 100.0f)));
    int baseline = 0;
    const cv::Size text = cv::getTextSize(label.data(), kFont, kScale, 1, &baseline);
    // The label is put above the box, or inside it when there's no room above it.
    const int top =
        p1.y - text.height - baseline - 4 >= 0 ? p1.y - text.height - baseline - 4 : p1.y;
    cv::rectangle(frame, {p1.x, top}, {p1.x + text.width + 4, top + text.height + baseline + 4}, c,
                  cv::FILLED);
    cv::putText(frame, label.data(), {p1.x + 2, top + text.height + 2}, kFont, kScale, white, 1,
                cv::LINE_AA);
  }
}

}  // namespace vbb
