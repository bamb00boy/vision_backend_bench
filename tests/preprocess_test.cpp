#include "vbb/preprocess.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

namespace {

cv::Size input_size() { return {416, 416}; }
cv::Vec3b pad_colour() { return {114, 114, 114}; }

// The number of pixels of `image` inside `area` that are equal to `value`.
int count_equal(const cv::Mat& image, cv::Rect area, const cv::Vec3b& value) {
  int count = 0;
  for (int y = area.y; y < area.y + area.height; ++y) {
    for (int x = area.x; x < area.x + area.width; ++x) count += image.at<cv::Vec3b>(y, x) == value;
  }
  return count;
}

}  // namespace

TEST(LetterboxGeometry, FitsA1080pFrame) {
  const vbb::Letterbox g = vbb::letterbox_geometry({1920, 1080}, input_size());
  EXPECT_FLOAT_EQ(g.scale, 416.0f / 1920.0f);
  EXPECT_EQ(g.width, 416);
  EXPECT_EQ(g.height, 234);
  EXPECT_EQ(g.x, 0);
  EXPECT_EQ(g.y, 0);
}

TEST(LetterboxGeometry, FitsPortraitSquareAndSmallFrames) {
  const vbb::Letterbox portrait = vbb::letterbox_geometry({1080, 1920}, input_size());
  EXPECT_EQ(portrait.width, 234);
  EXPECT_EQ(portrait.height, 416);
  const vbb::Letterbox square = vbb::letterbox_geometry({416, 416}, input_size());
  EXPECT_FLOAT_EQ(square.scale, 1.0f);
  EXPECT_EQ(square.width, 416);
  EXPECT_EQ(square.height, 416);
  // Small frames are scaled up, as in YOLOX.
  const vbb::Letterbox small = vbb::letterbox_geometry({100, 50}, input_size());
  EXPECT_FLOAT_EQ(small.scale, 4.16f);
  EXPECT_EQ(small.width, 416);
  EXPECT_EQ(small.height, 208);
}

// The sizes are truncated, as in YOLOX's preproc(), not rounded. For 1366x768, 768 * (416 / 1366)
// is 233.9, which is taken as 233 rows. For 1440x900, 1440 * (416 / 1440) comes out just below 416
// in floating point, so only 415 columns are filled.
TEST(LetterboxGeometry, TruncatesTheSizeAsYoloxDoes) {
  const vbb::Letterbox g1366 = vbb::letterbox_geometry({1366, 768}, input_size());
  EXPECT_EQ(g1366.width, 416);
  EXPECT_EQ(g1366.height, 233);
  const vbb::Letterbox g1440 = vbb::letterbox_geometry({1440, 900}, input_size());
  EXPECT_EQ(g1440.width, 415);
  EXPECT_EQ(g1440.height, 260);
}

TEST(LetterboxGeometry, RejectsEmptySizes) {
  EXPECT_THROW((void)vbb::letterbox_geometry({0, 1080}, input_size()), std::invalid_argument);
  EXPECT_THROW((void)vbb::letterbox_geometry({1920, 1080}, {0, 0}), std::invalid_argument);
}

TEST(Letterbox, ResizesTheFrameAndPadsTheRest) {
  const cv::Mat frame(1080, 1920, CV_8UC3, cv::Scalar(10, 20, 30));
  cv::Mat out;
  const vbb::Letterbox g = vbb::letterbox(frame, out, input_size());
  ASSERT_EQ(out.size(), input_size());
  ASSERT_EQ(out.type(), CV_8UC3);
  // A flat colour isn't changed by bilinear resizing.
  EXPECT_EQ(count_equal(out, {0, 0, 416, g.height}, {10, 20, 30}), 416 * 234);
  EXPECT_EQ(count_equal(out, {0, g.height, 416, 416 - g.height}, pad_colour()), 416 * 182);
}

TEST(Letterbox, PadsBothStripsWhenNeitherSideIsFilled) {
  // Only 415x260 is filled by a 1440x900 frame, so a 1-pixel column on the right is padded as well
  // as the rows below the frame.
  const cv::Mat frame(900, 1440, CV_8UC3, cv::Scalar(10, 20, 30));
  cv::Mat out;
  const vbb::Letterbox g = vbb::letterbox(frame, out, input_size());
  ASSERT_EQ(g.width, 415);
  ASSERT_EQ(g.height, 260);
  EXPECT_EQ(count_equal(out, {0, 0, 415, 260}, {10, 20, 30}), 415 * 260);
  EXPECT_EQ(count_equal(out, {0, 0, 416, 416}, pad_colour()), 416 * 416 - 415 * 260);
}

TEST(Letterbox, ReusesItsOutputAsTheFrameShapeChanges) {
  cv::Mat out;
  (void)vbb::letterbox(cv::Mat(1080, 1920, CV_8UC3, cv::Scalar::all(1)), out, input_size());
  const std::uint8_t* memory = out.data;
  // A portrait frame next: the old content below row 234 has to be replaced by frame or padding.
  const vbb::Letterbox g =
      vbb::letterbox(cv::Mat(1920, 1080, CV_8UC3, cv::Scalar::all(2)), out, input_size());
  EXPECT_EQ(out.data, memory);
  EXPECT_EQ(count_equal(out, {0, 0, g.width, 416}, {2, 2, 2}), 234 * 416);
  EXPECT_EQ(count_equal(out, {g.width, 0, 416 - g.width, 416}, pad_colour()), 182 * 416);
}

TEST(HwcToChw, SplitsTheChannelsIntoPlanes) {
  // A 2x2 image: four pixels of three channels each.
  const std::vector<std::uint8_t> hwc = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::vector<float> chw(12);
  vbb::hwc_u8_to_chw_f32_scalar(hwc.data(), chw.data(), chw.data() + 4, chw.data() + 8, 4, 1.0f);
  EXPECT_EQ(chw, (std::vector<float>{1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12}));
}

TEST(HwcToChw, ScalesEveryValue) {
  const std::vector<std::uint8_t> hwc = {0, 51, 255};
  std::vector<float> chw(3);
  vbb::hwc_u8_to_chw_f32(hwc.data(), &chw[0], &chw[1], &chw[2], 1, 1.0f / 255.0f);
  EXPECT_FLOAT_EQ(chw[0], 0.0f);
  EXPECT_FLOAT_EQ(chw[1], 0.2f);
  EXPECT_FLOAT_EQ(chw[2], 1.0f);
}

#if defined(__ARM_NEON)
TEST(HwcToChw, NeonMatchesScalarBitForBit) {
  // A fixed seed is used so that the test is repeatable.
  std::mt19937 rng(42);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_int_distribution<int> byte(0, 255);
  // The leftover-pixel loop is tested by sizes around multiples of 16; 416 x 416 is the model's
  // input.
  for (const std::size_t n : {0, 1, 15, 16, 17, 31, 32, 33, 1000, 416 * 416}) {
    for (const float scale : {1.0f, 1.0f / 255.0f}) {
      std::vector<std::uint8_t> hwc(3 * n);
      for (std::uint8_t& v : hwc) v = static_cast<std::uint8_t>(byte(rng));
      std::vector<float> scalar(3 * n);
      std::vector<float> neon(3 * n);
      vbb::hwc_u8_to_chw_f32_scalar(hwc.data(), scalar.data(), scalar.data() + n,
                                    scalar.data() + 2 * n, n, scale);
      vbb::hwc_u8_to_chw_f32_neon(hwc.data(), neon.data(), neon.data() + n, neon.data() + 2 * n, n,
                                  scale);
      for (std::size_t i = 0; i < 3 * n; ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(scalar[i]), std::bit_cast<std::uint32_t>(neon[i]))
            << "n = " << n << ", scale = " << scale << ", value " << i;
      }
    }
  }
}
#else
TEST(HwcToChw, NeonMatchesScalarBitForBit) { GTEST_SKIP() << "Arm NEON isn't available here"; }
#endif

TEST(ToChw, WritesTheLetterboxAsThreePlanes) {
  const cv::Mat frame(1080, 1920, CV_8UC3, cv::Scalar(10, 20, 30));
  cv::Mat boxed;
  (void)vbb::letterbox(frame, boxed, input_size());
  const std::size_t n = std::size_t{416} * 416;
  std::vector<float> chw(3 * n);
  vbb::to_chw(boxed, chw.data());
  EXPECT_FLOAT_EQ(chw[0], 10.0f);           // B of the top-left pixel
  EXPECT_FLOAT_EQ(chw[n], 20.0f);           // G
  EXPECT_FLOAT_EQ(chw[2 * n], 30.0f);       // R
  EXPECT_FLOAT_EQ(chw[n - 1], 114.0f);      // B of the bottom-right pixel, in the padding
  EXPECT_FLOAT_EQ(chw[3 * n - 1], 114.0f);  // R of the same pixel
}

TEST(ToChw, RejectsImagesThatArentContinuous) {
  const cv::Mat image(10, 10, CV_8UC3);
  // The rows of a part of an image aren't stored one after another.
  const cv::Mat part = image(cv::Rect(0, 0, 5, 5));
  std::vector<float> chw(std::size_t{3} * 25);
  EXPECT_THROW(vbb::to_chw(part, chw.data()), std::invalid_argument);
}
