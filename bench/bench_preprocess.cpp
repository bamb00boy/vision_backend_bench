// The frame preparation steps: the HWC to CHW conversion of one 416x416 model input, and the
// letterboxing of one 1080p frame. The conversion is measured three ways:
//   NoSimd  the plain loop with vectorisation turned off, as the baseline;
//   Scalar  the same loop as it's built at -O3, where it's vectorised by the compiler (as is
//           reported by -Rpass=loop-vectorize);
//   Neon    the hand-written NEON version, where NEON is available.
#include <cstddef>
#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>
#include <opencv2/core.hpp>

#include "preprocess_no_simd.hpp"
#include "vbb/preprocess.hpp"

namespace {

constexpr std::size_t kPixels = std::size_t{416} * 416;

// One conversion per iteration, by whichever version `convert` is. The bytes processed are counted
// as the 3 * kPixels input bytes, so the reported rates can be compared between the versions.
template <auto convert>
void BM_ToCHW(benchmark::State& st) {
  std::vector<std::uint8_t> hwc(3 * kPixels);
  for (std::size_t i = 0; i < hwc.size(); ++i) hwc[i] = static_cast<std::uint8_t>(i * 31);
  std::vector<float> chw(3 * kPixels);
  for (auto _ : st) {
    convert(hwc.data(), chw.data(), chw.data() + kPixels, chw.data() + 2 * kPixels, kPixels, 1.0f);
    benchmark::DoNotOptimize(chw.data());
    benchmark::ClobberMemory();
  }
  st.SetBytesProcessed(static_cast<std::int64_t>(st.iterations()) * 3 *
                       static_cast<std::int64_t>(kPixels));
}

// One 1080p frame letterboxed into the 416x416 input per iteration: cv::resize plus the padding.
void BM_Letterbox1080p(benchmark::State& st) {
  cv::Mat frame(1080, 1920, CV_8UC3);
  cv::randu(frame, 0, 256);
  cv::Mat out;
  for (auto _ : st) {
    vbb::Letterbox g = vbb::letterbox(frame, out, {416, 416});
    benchmark::DoNotOptimize(g);
    benchmark::DoNotOptimize(out.data);
    benchmark::ClobberMemory();
  }
  st.SetBytesProcessed(static_cast<std::int64_t>(st.iterations()) *
                       static_cast<std::int64_t>(frame.total() * frame.elemSize()));
}

}  // namespace

BENCHMARK(BM_ToCHW<vbb_bench::hwc_u8_to_chw_f32_no_simd>)->Name("BM_ToCHW_NoSimd");
BENCHMARK(BM_ToCHW<vbb::hwc_u8_to_chw_f32_scalar>)->Name("BM_ToCHW_Scalar");
#if defined(__ARM_NEON)
BENCHMARK(BM_ToCHW<vbb::hwc_u8_to_chw_f32_neon>)->Name("BM_ToCHW_Neon");
#endif
BENCHMARK(BM_Letterbox1080p);
