// The rules of YOLOX's own postprocess() (yolox/utils/boxes.py) are followed exactly, and the two
// are compared in the golden tests: the score is the objectness times the best class score, boxes
// are kept at or above the score threshold, and NMS is done per class with torchvision's rule (a
// box is removed when its IoU with a better one is above the threshold).
#include "vbb/postprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vbb {
namespace {

constexpr std::array<int, 3> kStrides = {8, 16, 32};

}  // namespace

std::vector<Detection> decode_yolox(const ModelOutput& out, cv::Size input, float score_thr) {
  std::size_t cells = 0;
  for (const int stride : kStrides) {
    cells += static_cast<std::size_t>(input.width / stride) *
             static_cast<std::size_t>(input.height / stride);
  }
  if (out.shape.size() != 3 || out.shape[0] != 1 || out.shape[2] < 6 ||
      std::cmp_not_equal(out.shape[1], cells) ||
      out.data.size() != cells * static_cast<std::size_t>(out.shape[2])) {
    throw std::invalid_argument("decode_yolox: an output of shape [1, " + std::to_string(cells) +
                                ", 5 + classes] is needed for a " + std::to_string(input.width) +
                                "x" + std::to_string(input.height) + " input");
  }
  const auto width = static_cast<std::size_t>(out.shape[2]);
  const int classes = static_cast<int>(width) - 5;

  std::vector<Detection> dets;
  const float* row = out.data.data();
  for (const int stride : kStrides) {
    const auto s = static_cast<float>(stride);
    for (int gy = 0; gy < input.height / stride; ++gy) {
      for (int gx = 0; gx < input.width / stride; ++gx, row += width) {
        // The class scores are at most 1, having been through a sigmoid, so the score of a row
        // whose objectness is already below the threshold can't reach it either. Such rows, most
        // of them, are skipped before their class scores are looked at; the result is unchanged.
        if (row[4] < score_thr) continue;
        int best = 0;
        for (int c = 1; c < classes; ++c) {
          if (row[5 + c] > row[5 + best]) best = c;
        }
        const float score = row[4] * row[5 + best];
        // Written as !(>=), so that a NaN score is dropped as well.
        if (!(score >= score_thr)) continue;
        const float cx = (row[0] + static_cast<float>(gx)) * s;
        const float cy = (row[1] + static_cast<float>(gy)) * s;
        const float w = std::exp(row[2]) * s;
        const float h = std::exp(row[3]) * s;
        dets.push_back({.x1 = cx - w / 2,
                        .y1 = cy - h / 2,
                        .x2 = cx + w / 2,
                        .y2 = cy + h / 2,
                        .score = score,
                        .cls = best});
      }
    }
  }
  return dets;
}

float iou(const Detection& a, const Detection& b) {
  const float ix = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float iy = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = ix * iy;
  // The areas are computed in separate statements, as in torchvision, so that no multiply-add is
  // fused into one rounding by the compiler and the result is the same as torchvision's.
  const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
  const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
  const float uni = area_a + area_b - inter;
  return uni > 0.0f ? inter / uni : 0.0f;
}

std::vector<Detection> nms(std::vector<Detection> dets, float iou_thr) {
  // A stable sort is used, so that boxes of equal score are kept in the order they were found.
  std::ranges::stable_sort(dets, std::greater{}, &Detection::score);
  std::vector<Detection> keep;
  std::vector<bool> removed(dets.size(), false);
  for (std::size_t i = 0; i < dets.size(); ++i) {
    if (removed[i]) continue;
    keep.push_back(dets[i]);
    for (std::size_t j = i + 1; j < dets.size(); ++j) {
      if (!removed[j] && dets[j].cls == dets[i].cls && iou(dets[i], dets[j]) > iou_thr) {
        removed[j] = true;
      }
    }
  }
  return keep;
}

void unletterbox(std::span<Detection> dets, const Letterbox& g, cv::Size frame) {
  const auto x0 = static_cast<float>(g.x);
  const auto y0 = static_cast<float>(g.y);
  const auto w = static_cast<float>(frame.width);
  const auto h = static_cast<float>(frame.height);
  for (Detection& d : dets) {
    d.x1 = std::clamp((d.x1 - x0) / g.scale, 0.0f, w);
    d.y1 = std::clamp((d.y1 - y0) / g.scale, 0.0f, h);
    d.x2 = std::clamp((d.x2 - x0) / g.scale, 0.0f, w);
    d.y2 = std::clamp((d.y2 - y0) / g.scale, 0.0f, h);
  }
}

std::vector<Detection> postprocess(const ModelOutput& out, cv::Size input, const Letterbox& g,
                                   cv::Size frame, const PostprocessOptions& options) {
  std::vector<Detection> dets = nms(decode_yolox(out, input, options.score_thr), options.iou_thr);
  unletterbox(dets, g, frame);
  return dets;
}

}  // namespace vbb
