// The plain C++ conversion, kept in a file of its own so that it is compiled exactly as written,
// at -O3. Whether it is vectorised by the compiler anyway is shown with -Rpass=loop-vectorize.
#include <cstddef>
#include <cstdint>

#include "vbb/preprocess.hpp"

namespace vbb {

void hwc_u8_to_chw_f32_scalar(const std::uint8_t* src, float* c0, float* c1, float* c2,
                              std::size_t n, float scale) {
  for (std::size_t i = 0; i < n; ++i) {
    c0[i] = static_cast<float>(src[3 * i + 0]) * scale;
    c1[i] = static_cast<float>(src[3 * i + 1]) * scale;
    c2[i] = static_cast<float>(src[3 * i + 2]) * scale;
  }
}

}  // namespace vbb
