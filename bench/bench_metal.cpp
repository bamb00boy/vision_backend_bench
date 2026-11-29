// The frame preparation on the GPU, by vbb's Metal kernels (MetalPrepare), next to the same work on
// the CPU. The wall time of each GPU iteration includes copying the data into the GPU's buffers,
// running the kernel, waiting for it, and copying the result out; the GPU's own time, from the
// kernel's start to its end on the GPU, is reported as the counter gpu_us.
#include <cstddef>
#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>
#include <opencv2/core.hpp>

#include "vbb/metal_prepare.hpp"
#include "vbb/preprocess.hpp"

#if defined(VBB_HAS_APPLE)
namespace {

constexpr std::size_t kPixels = std::size_t{416} * 416;

// The conversion of one 416x416 model input, as BM_ToCHW_* in bench_preprocess.cpp, on the GPU.
void BM_ToCHW_Metal(benchmark::State& st) {
  vbb::MetalPrepare gpu;
  std::vector<std::uint8_t> hwc(3 * kPixels);
  for (std::size_t i = 0; i < hwc.size(); ++i) hwc[i] = static_cast<std::uint8_t>(i * 31);
  std::vector<float> chw(3 * kPixels);
  double gpu_ms = 0.0;
  for (auto _ : st) {
    gpu.to_chw(hwc.data(), kPixels, chw.data());
    gpu_ms += gpu.gpu_ms();
    benchmark::DoNotOptimize(chw.data());
    benchmark::ClobberMemory();
  }
  st.counters["gpu_us"] = benchmark::Counter(1000.0 * gpu_ms, benchmark::Counter::kAvgIterations);
  st.SetBytesProcessed(static_cast<std::int64_t>(st.iterations()) * 3 *
                       static_cast<std::int64_t>(kPixels));
}

cv::Mat frame_1080p() {
  cv::Mat frame(1080, 1920, CV_8UC3);
  cv::randu(frame, 0, 256);
  return frame;
}

// The whole preparation of one 1080p frame for the 416x416 input on the CPU: letterbox(), then
// to_chw().
void BM_Prepare1080p_Cpu(benchmark::State& st) {
  const cv::Mat frame = frame_1080p();
  cv::Mat boxed;
  std::vector<float> chw(3 * kPixels);
  for (auto _ : st) {
    vbb::Letterbox g = vbb::letterbox(frame, boxed, {416, 416});
    vbb::to_chw(boxed, chw.data());
    benchmark::DoNotOptimize(g);
    benchmark::DoNotOptimize(chw.data());
    benchmark::ClobberMemory();
  }
}

// The same on the GPU, by one kernel.
void BM_Prepare1080p_Metal(benchmark::State& st) {
  vbb::MetalPrepare gpu;
  const cv::Mat frame = frame_1080p();
  std::vector<float> chw(3 * kPixels);
  double gpu_ms = 0.0;
  for (auto _ : st) {
    vbb::Letterbox g = gpu.letterbox_to_chw(frame, {416, 416}, chw.data());
    gpu_ms += gpu.gpu_ms();
    benchmark::DoNotOptimize(g);
    benchmark::DoNotOptimize(chw.data());
    benchmark::ClobberMemory();
  }
  st.counters["gpu_us"] = benchmark::Counter(1000.0 * gpu_ms, benchmark::Counter::kAvgIterations);
}

}  // namespace

// The GPU's work is waited for, not computed by this process, so the number of iterations is
// decided by the wall clock.
BENCHMARK(BM_ToCHW_Metal)->UseRealTime();
BENCHMARK(BM_Prepare1080p_Cpu);
BENCHMARK(BM_Prepare1080p_Metal)->UseRealTime();
#endif
