// The Arm NEON conversion. On CPUs without NEON, nothing is compiled from this file.
#if defined(__ARM_NEON)
#include <array>
#include <cstddef>
#include <cstdint>

#include <arm_neon.h>

#include "vbb/preprocess.hpp"

namespace vbb {

void hwc_u8_to_chw_f32_neon(const std::uint8_t* src, float* c0, float* c1, float* c2, std::size_t n,
                            float scale) {
  const float32x4_t s = vdupq_n_f32(scale);
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    // 16 pixels (48 bytes) are loaded and de-interleaved: one channel of all 16 pixels is held in
    // each of val[0], val[1] and val[2].
    const uint8x16x3_t px = vld3q_u8(src + 3 * i);
    const std::array<float*, 3> dst = {c0 + i, c1 + i, c2 + i};
    for (std::size_t c = 0; c < 3; ++c) {
      // Each channel is widened from 8 to 16 to 32 bits, converted to float and scaled, then
      // stored four floats at a time.
      const uint16x8_t lo = vmovl_u8(vget_low_u8(px.val[c]));
      const uint16x8_t hi = vmovl_u8(vget_high_u8(px.val[c]));
      vst1q_f32(dst[c] + 0, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), s));
      vst1q_f32(dst[c] + 4, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), s));
      vst1q_f32(dst[c] + 8, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), s));
      vst1q_f32(dst[c] + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), s));
    }
  }
  for (; i < n; ++i) {  // the leftover pixels, when n isn't a multiple of 16
    c0[i] = static_cast<float>(src[3 * i + 0]) * scale;
    c1[i] = static_cast<float>(src[3 * i + 1]) * scale;
    c2[i] = static_cast<float>(src[3 * i + 2]) * scale;
  }
}

}  // namespace vbb
#endif
