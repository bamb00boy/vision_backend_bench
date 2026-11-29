// Builds without the Apple layer have no Metal: a MetalPrepare can't be made, and the GPU
// preparation is refused with a message that says why.
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "vbb/metal_prepare.hpp"

namespace vbb {

struct MetalPrepare::Impl {};

MetalPrepare::MetalPrepare() {
  throw std::runtime_error(
      "the GPU preparation needs Metal, which is only in builds with the Apple layer, on macOS");
}

MetalPrepare::~MetalPrepare() = default;

void MetalPrepare::to_chw(const std::uint8_t* /*src*/, std::size_t /*n*/, float* /*chw*/,
                          float /*scale*/) {
  throw std::logic_error("MetalPrepare can't be made without the Apple layer");
}

Letterbox MetalPrepare::letterbox_to_chw(const cv::Mat& /*frame*/, cv::Size /*input*/,
                                         float* /*chw*/, std::uint8_t /*pad*/, float /*scale*/) {
  throw std::logic_error("MetalPrepare can't be made without the Apple layer");
}

double MetalPrepare::gpu_ms() const { return 0.0; }

}  // namespace vbb
