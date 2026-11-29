#include "vbb/metal_prepare.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vbb/preprocess.hpp"

#if defined(VBB_HAS_APPLE)
namespace {

// A frame like a real image: random pixels, smoothed, so that neighbouring values are related.
cv::Mat smooth_frame(int width, int height) {
  cv::Mat frame(height, width, CV_8UC3);
  cv::RNG rng(7);
  rng.fill(frame, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(frame, frame, cv::Size(5, 5), 1.5);
  return frame;
}

// What the CPU makes of `frame`: letterbox(), then to_chw().
std::vector<float> on_the_cpu(const cv::Mat& frame, cv::Size input, float scale = 1.0f) {
  cv::Mat boxed;
  (void)vbb::letterbox(frame, boxed, input);
  std::vector<float> chw(3 * static_cast<std::size_t>(input.area()));
  vbb::to_chw(boxed, chw.data(), scale);
  return chw;
}

// The number of values that differ between `a` and `b`, as bits, and the largest difference.
struct Comparison {
  std::size_t differing = 0;
  float largest = 0.0f;
};
Comparison compare(const std::vector<float>& a, const std::vector<float>& b) {
  Comparison c;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) ++c.differing;
    c.largest = std::max(c.largest, std::abs(a[i] - b[i]));
  }
  return c;
}

}  // namespace

TEST(MetalPrepare, ConvertsAsThePlainLoopDoesBitForBit) {
  vbb::MetalPrepare gpu;
  std::mt19937 rng(42);  // NOLINT(bugprone-random-generator-seed): a fixed seed, for repeatability
  std::uniform_int_distribution<int> byte(0, 255);
  for (const std::size_t n : {std::size_t{1}, std::size_t{15}, std::size_t{16}, std::size_t{17},
                              std::size_t{1000}, std::size_t{416} * 416}) {
    std::vector<std::uint8_t> hwc(3 * n);
    for (std::uint8_t& v : hwc) v = static_cast<std::uint8_t>(byte(rng));
    for (const float scale : {1.0f, 1.0f / 255.0f}) {
      std::vector<float> cpu(3 * n);
      std::vector<float> metal(3 * n);
      vbb::hwc_u8_to_chw_f32_scalar(hwc.data(), cpu.data(), cpu.data() + n, cpu.data() + 2 * n, n,
                                    scale);
      gpu.to_chw(hwc.data(), n, metal.data(), scale);
      EXPECT_EQ(compare(cpu, metal).differing, 0u) << n << " pixels, scale " << scale;
    }
  }
  EXPECT_GT(gpu.gpu_ms(), 0.0);
}

// OpenCV's own resizing code is used for these sizes: frames made smaller by a factor of 2 or more
// (the usual videos), and frames made larger. There, the GPU's result is the CPU's, bit for bit.
TEST(MetalPrepare, LetterboxesAsTheCpuDoesBitForBit) {
  vbb::MetalPrepare gpu;
  const cv::Size input(416, 416);
  for (const cv::Size size :
       {cv::Size(1920, 1080), cv::Size(1280, 720), cv::Size(3840, 2160), cv::Size(1366, 768),
        cv::Size(1440, 900), cv::Size(1080, 1920), cv::Size(100, 80)}) {
    const cv::Mat frame = smooth_frame(size.width, size.height);
    std::vector<float> metal(3 * static_cast<std::size_t>(input.area()));
    const vbb::Letterbox g = gpu.letterbox_to_chw(frame, input, metal.data());
    const vbb::Letterbox expected = vbb::letterbox_geometry(size, input);
    EXPECT_EQ(g.width, expected.width);
    EXPECT_EQ(g.height, expected.height);
    EXPECT_EQ(g.scale, expected.scale);
    const Comparison c = compare(on_the_cpu(frame, input), metal);
    EXPECT_EQ(c.differing, 0u) << size << ": the largest difference is " << c.largest;
  }
}

// For frames made smaller by less than a factor of 2, OpenCV hands the resizing to other code (its
// "HAL" for Arm), which rounds a little differently: values differ by at most 1 there.
TEST(MetalPrepare, LetterboxesWithinOneWhereOpenCvUsesOtherCode) {
  vbb::MetalPrepare gpu;
  const cv::Size input(416, 416);
  for (const cv::Size size : {cv::Size(640, 480), cv::Size(700, 393), cv::Size(417, 300)}) {
    const cv::Mat frame = smooth_frame(size.width, size.height);
    std::vector<float> metal(3 * static_cast<std::size_t>(input.area()));
    (void)gpu.letterbox_to_chw(frame, input, metal.data());
    EXPECT_LE(compare(on_the_cpu(frame, input), metal).largest, 1.0f) << size;
  }
}

TEST(MetalPrepare, PadsAndScalesAsAsked) {
  vbb::MetalPrepare gpu;
  const cv::Size input(416, 416);
  const cv::Mat frame(1080, 1920, CV_8UC3, cv::Scalar(10, 20, 30));
  std::vector<float> metal(3 * static_cast<std::size_t>(input.area()));
  const vbb::Letterbox g = gpu.letterbox_to_chw(frame, input, metal.data(), 50, 0.5f);
  const auto plane = static_cast<std::size_t>(input.area());
  // A flat colour stays flat when it's resized, so every pixel is known exactly.
  for (std::size_t c = 0; c < 3; ++c) {
    const float colour = 0.5f * static_cast<float>(10 * (c + 1));
    EXPECT_EQ(metal[c * plane], colour);             // inside the frame
    EXPECT_EQ(metal[c * plane + plane - 1], 25.0f);  // the padding
    EXPECT_EQ(metal[c * plane + static_cast<std::size_t>(g.height) * 416], 25.0f);
  }
}

TEST(MetalPrepare, PreparesTheGoldenFrameAsYoloxDoes) {
  const std::filesystem::path golden = std::filesystem::path(VBB_MODELS_DIR) / "golden";
  if (!std::filesystem::exists(golden / "input.bin")) {
    GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  }
  const cv::Mat frame = cv::imread((golden / "frame.png").string(), cv::IMREAD_COLOR);
  ASSERT_FALSE(frame.empty());
  std::vector<float> expected(3 * std::size_t{416} * 416);
  std::ifstream file(golden / "input.bin", std::ios::binary);
  file.read(reinterpret_cast<char*>(expected.data()),
            static_cast<std::streamsize>(expected.size() * sizeof(float)));
  ASSERT_TRUE(file);
  vbb::MetalPrepare gpu;
  std::vector<float> metal(expected.size());
  (void)gpu.letterbox_to_chw(frame, {416, 416}, metal.data());
  // YOLOX's own preprocessing in Python, with the same OpenCV: the very same input, bit for bit.
  EXPECT_EQ(compare(expected, metal).differing, 0u);
}

TEST(MetalPrepare, RefusesAFrameThatIsntBgr) {
  vbb::MetalPrepare gpu;
  std::vector<float> chw(3 * std::size_t{416} * 416);
  EXPECT_THROW((void)gpu.letterbox_to_chw(cv::Mat(100, 100, CV_8UC1), {416, 416}, chw.data()),
               std::invalid_argument);
  EXPECT_THROW((void)gpu.letterbox_to_chw(cv::Mat(), {416, 416}, chw.data()),
               std::invalid_argument);
}
#else
TEST(MetalPrepare, IsRefusedWithoutTheAppleLayer) {
  EXPECT_THROW(vbb::MetalPrepare{}, std::runtime_error);
}
#endif
