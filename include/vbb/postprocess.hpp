#pragma once
#include <span>
#include <vector>

#include <opencv2/core/types.hpp>

#include "vbb/preprocess.hpp"
#include "vbb/types.hpp"

namespace vbb {

// The thresholds of the post-processing. The defaults are those of YOLOX's own demos.
struct PostprocessOptions {
  float score_thr = 0.3f;  // a box is kept if its objectness x best class score is at least this
  float iou_thr = 0.45f;   // a box is removed if its IoU with a better box of its class is above it
};

// YOLOX's raw output, of shape [1, N, 5 + C], is decoded into boxes in the coordinates of the
// model's input. For each stride in {8, 16, 32}, one row is expected per grid cell, row by row,
// with x, y, w, h, the objectness and the C class scores (the last two already passed through a
// sigmoid). The boxes with a score of at least `score_thr` are returned in the order of the rows.
// std::invalid_argument is thrown if the shape doesn't match `input`.
std::vector<Detection> decode_yolox(const ModelOutput& out, cv::Size input, float score_thr);

// The intersection over union of two boxes: 1 for identical boxes, 0 for boxes that don't overlap
// or have no area.
[[nodiscard]] float iou(const Detection& a, const Detection& b);

// Non-maximum suppression, class by class: the boxes are sorted by score, best first, and a box is
// removed if its IoU with a better box of the same class is above `iou_thr`.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_thr);

// The boxes are mapped from the model's input back to the frame: the letterbox's offset is
// subtracted, its scale is divided out, and each box is clipped to the frame.
void unletterbox(std::span<Detection> dets, const Letterbox& g, cv::Size frame);

// decode_yolox(), nms() and unletterbox() in turn: the boxes of one frame, in its coordinates.
std::vector<Detection> postprocess(const ModelOutput& out, cv::Size input, const Letterbox& g,
                                   cv::Size frame, const PostprocessOptions& options = {});

}  // namespace vbb
