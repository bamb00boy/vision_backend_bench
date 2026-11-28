// The no-SIMD baseline of the HWC to CHW conversion, used only by the benchmarks.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vbb_bench {

// The same loop as vbb::hwc_u8_to_chw_f32_scalar, but compiled with the compiler's vectorisers
// turned off (see bench/CMakeLists.txt), so that one pixel at a time is converted.
void hwc_u8_to_chw_f32_no_simd(const std::uint8_t* src, float* c0, float* c1, float* c2,
                               std::size_t n, float scale);

}  // namespace vbb_bench
