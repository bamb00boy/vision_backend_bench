#include "vbb/pipeline.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace {

// A clip of flat grey frames, written with OpenCV's built-in MJPEG encoder into a file of its own
// for each test, so that tests can be run in parallel.
std::filesystem::path write_clip(int frames, int grey = 100, cv::Size size = {64, 48}) {
  const std::string test = ::testing::UnitTest::GetInstance()->current_test_info()->name();
  const std::filesystem::path path =
      std::filesystem::path(VBB_TEST_OUTPUT_DIR) / ("pipeline_" + test + ".avi");
  cv::VideoWriter writer(path.string(), cv::CAP_OPENCV_MJPEG,
                         cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, size);
  if (!writer.isOpened())
    throw std::runtime_error("the clip couldn't be written: " + path.string());
  for (int i = 0; i < frames; ++i) writer.write(cv::Mat(size, CV_8UC3, cv::Scalar::all(grey)));
  return path;
}

// A stand-in for a real model: whatever it's given, one person is "seen" in the stride-8 cell in
// column 10, row 20, from (68, 130) to (100, 194) in the input, at a score of 0.9 x 0.8. The first
// and last values of each input are kept, so that the conversion can be checked.
class FakeBackend final : public vbb::Backend {
 public:
  explicit FakeBackend(std::array<std::int64_t, 4> shape = {1, 3, 416, 416}) : shape_(shape) {}

  [[nodiscard]] std::string_view name() const override { return "fake"; }
  void load(const std::filesystem::path& /*model*/) override {}
  [[nodiscard]] std::array<std::int64_t, 4> input_shape() const override { return shape_; }

  vbb::ModelOutput run(const vbb::ModelInput& in) override {
    ++runs;
    first_value = in.data[0];
    last_value = in.data[in.count() - 1];
    vbb::ModelOutput out;
    out.shape = {1, 3549, 85};
    out.data.assign(std::size_t{3549} * 85, 0.0f);
    float* r = &out.data[std::size_t{20 * 52 + 10} * 85];
    r[0] = 0.5f;
    r[1] = 0.25f;
    r[2] = std::log(4.0f);
    r[3] = std::log(8.0f);
    r[4] = 0.9f;
    r[5] = 0.8f;
    return out;
  }

  int runs = 0;
  float first_value = -1.0f;
  float last_value = -1.0f;

 private:
  std::array<std::int64_t, 4> shape_;
};

}  // namespace

TEST(RunSequential, TimesEveryStageOfEveryFrame) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const vbb::RunResult r = vbb::run_sequential(reader, backend, {.warmup = 3, .frames = 5});
  EXPECT_EQ(r.warmup, 3);
  EXPECT_EQ(r.loops, 0);
  EXPECT_EQ(backend.runs, 8);
  for (const std::vector<double>* stage : {&r.ms.read, &r.ms.letterbox, &r.ms.convert,
                                           &r.ms.inference, &r.ms.postprocess, &r.ms.total}) {
    ASSERT_EQ(stage->size(), 5u);
  }
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_GE(r.ms.total[i], r.ms.inference[i]);
    EXPECT_GE(r.ms.total[i], r.ms.read[i]);
  }
  EXPECT_GE(r.first_run_ms, 0.0);
}

TEST(RunSequential, FindsTheBoxesInFrameCoordinates) {
  vbb::VideoReader reader(write_clip(4));
  FakeBackend backend;
  const vbb::RunResult r = vbb::run_sequential(reader, backend, {.warmup = 1, .frames = 3});
  ASSERT_EQ(r.detections.size(), 3u);
  for (const std::vector<vbb::Detection>& dets : r.detections) {
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_EQ(dets[0].cls, 0);
    EXPECT_FLOAT_EQ(dets[0].score, 0.9f * 0.8f);
    // A 64x48 frame is letterboxed at a scale of 6.5, so (68, 130) to (100, 194) in the input is
    // (10.5, 20) to (15.4, 29.8) in the frame.
    EXPECT_NEAR(dets[0].x1, 68.0f / 6.5f, 1e-3f);
    EXPECT_NEAR(dets[0].y1, 130.0f / 6.5f, 1e-3f);
    EXPECT_NEAR(dets[0].x2, 100.0f / 6.5f, 1e-3f);
    EXPECT_NEAR(dets[0].y2, 194.0f / 6.5f, 1e-3f);
  }
}

TEST(RunSequential, GivesTheModelTheLetterboxedFrame) {
  vbb::VideoReader reader(write_clip(2, 100));
  FakeBackend backend;
  (void)vbb::run_sequential(reader, backend, {.warmup = 0, .frames = 1});
  // The top-left pixel comes from the frame (JPEG is lossy, hence the margin), and the bottom-right
  // one is padding, since only 416x312 of the input is filled by a 64x48 frame.
  EXPECT_NEAR(backend.first_value, 100.0f, 3.0f);
  EXPECT_FLOAT_EQ(backend.last_value, 114.0f);
}

TEST(RunSequential, CallsBackForEveryFrame) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  int calls = 0;
  std::size_t boxes = 0;
  (void)vbb::run_sequential(reader, backend, {.warmup = 2, .frames = 4},
                            [&](cv::Mat& frame, std::span<const vbb::Detection> found) {
                              EXPECT_EQ(frame.size(), cv::Size(64, 48));
                              ++calls;
                              boxes += found.size();
                            });
  EXPECT_EQ(calls, 6);  // the warm-up frames too
  EXPECT_EQ(boxes, 6u);
}

TEST(RunSequential, StopsWhenTheVideoEnds) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const vbb::RunResult r = vbb::run_sequential(reader, backend, {.warmup = 3, .frames = 100});
  EXPECT_EQ(r.ms.total.size(), 7u);
  EXPECT_EQ(r.loops, 0);
}

TEST(RunSequential, LoopsUntilItHasEnoughFrames) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const vbb::RunResult r =
      vbb::run_sequential(reader, backend, {.warmup = 3, .frames = 20, .loop = true});
  EXPECT_EQ(r.ms.total.size(), 20u);
  EXPECT_EQ(r.loops, 2);  // frames 3-9, then 0-9, then 0-2
}

TEST(RunSequential, RejectsAModelWhoseInputIsntOneColourImage) {
  vbb::VideoReader reader(write_clip(2));
  FakeBackend backend({1, 1, 416, 416});
  EXPECT_THROW((void)vbb::run_sequential(reader, backend, {}), std::invalid_argument);
}
