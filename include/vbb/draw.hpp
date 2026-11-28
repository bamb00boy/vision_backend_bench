#pragma once
#include <span>

#include <opencv2/core/mat.hpp>

#include "vbb/types.hpp"

namespace vbb {

// The boxes are drawn onto `frame` (8-bit BGR), each labelled with its class name and score.
void draw_detections(cv::Mat& frame, std::span<const Detection> boxes);

}  // namespace vbb
