#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vbb {

// One detected object: a box in pixel coordinates, its score, and its class (COCO numbering).
struct Detection {
  float x1, y1, x2, y2, score;
  int cls;
};

// The model's input tensor, NCHW float32. It points into a buffer that is owned elsewhere.
struct ModelInput {
  const float* data = nullptr;
  std::array<std::int64_t, 4> shape{};
  [[nodiscard]] std::size_t count() const {
    return static_cast<std::size_t>(shape[0] * shape[1] * shape[2] * shape[3]);
  }
};

// The model's output tensor. Its data is owned by the tensor itself.
struct ModelOutput {
  std::vector<float> data;
  std::vector<std::int64_t> shape;
};

}  // namespace vbb
