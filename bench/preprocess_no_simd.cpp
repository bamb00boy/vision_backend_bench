// A copy of the plain conversion, kept apart from src/ so that it can be compiled without
// vectorisation. The cost of the conversion without any SIMD is measured with it, for comparison
// with the -O3 build of the same loop (which is vectorised by the compiler) and with the NEON
// version.
#include "preprocess_no_simd.hpp"

#include <cstddef>
#include <cstdint>

namespace vbb_bench {

void hwc_u8_to_chw_f32_no_simd(const std::uint8_t* src, float* c0, float* c1, float* c2,
                               std::size_t n, float scale) {
  for (std::size_t i = 0; i < n; ++i) {
    c0[i] = static_cast<float>(src[3 * i + 0]) * scale;
    c1[i] = static_cast<float>(src[3 * i + 1]) * scale;
    c2[i] = static_cast<float>(src[3 * i + 2]) * scale;
  }
}

}  // namespace vbb_bench
