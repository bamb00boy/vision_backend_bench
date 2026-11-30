#include "vbb/pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "vbb/backend.hpp"
#include "vbb/energy.hpp"

namespace {

// A clip of flat grey frames, frame i being of grey level `grey` + i x `step`. It's written with
// OpenCV's built-in MJPEG encoder into a file of its own for each test, so that tests can be run
// in parallel.
std::filesystem::path write_clip(int frames, int grey = 100, int step = 0,
                                 cv::Size size = {64, 48}) {
  std::string test = ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::ranges::replace(test, '/', '_');  // parameterised tests are named "Test/Parameter"
  const std::filesystem::path path =
      std::filesystem::path(VBB_TEST_OUTPUT_DIR) / ("pipeline_" + test + ".avi");
  cv::VideoWriter writer(path.string(), cv::CAP_OPENCV_MJPEG,
                         cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, size);
  if (!writer.isOpened())
    throw std::runtime_error("the clip couldn't be written: " + path.string());
  for (int i = 0; i < frames; ++i) {
    writer.write(cv::Mat(size, CV_8UC3, cv::Scalar::all(grey + i * step)));
  }
  return path;
}

// A stand-in for a real model: whatever it's given, one person is "seen" in the stride-8 cell in
// column 10, row 20, from (68, 130) to (100, 194) in the input, at a score of 0.9 x 0.8. With
// `track_input`, the box is moved by the input's first value instead, so that a box of its own is
// found in each frame of a clip whose frames differ. With `fail_on_run`, an exception is thrown by
// that run. The first and last values of each input are kept, so that the conversion can be
// checked.
class FakeBackend final : public vbb::Backend {
 public:
  explicit FakeBackend(std::array<std::int64_t, 4> shape = {1, 3, 416, 416}) : shape_(shape) {}

  [[nodiscard]] std::string_view name() const override { return "fake"; }
  void load(const std::filesystem::path& /*model*/) override {}
  [[nodiscard]] std::array<std::int64_t, 4> input_shape() const override { return shape_; }

  vbb::ModelOutput run(const vbb::ModelInput& in) override {
    if (++runs == fail_on_run) throw std::runtime_error("the fake model failed");
    first_value = in.data[0];
    last_value = in.data[in.count() - 1];
    vbb::ModelOutput out;
    out.shape = {1, 3549, 85};
    out.data.assign(std::size_t{3549} * 85, 0.0f);
    float* r = &out.data[std::size_t{20 * 52 + 10} * 85];
    r[0] = track_input ? in.data[0] / 255.0f : 0.5f;
    r[1] = 0.25f;
    r[2] = std::log(4.0f);
    r[3] = std::log(8.0f);
    r[4] = 0.9f;
    r[5] = 0.8f;
    return out;
  }

  bool track_input = false;
  int fail_on_run = 0;
  int runs = 0;
  float first_value = -1.0f;
  float last_value = -1.0f;

 private:
  std::array<std::int64_t, 4> shape_;
};

using Runner = vbb::RunResult (*)(vbb::VideoReader&, vbb::Backend&, const vbb::RunOptions&,
                                  const vbb::FrameCallback&);

// Every behaviour below is checked for both run_sequential() and run_threaded().
class Pipeline : public ::testing::TestWithParam<Runner> {
 protected:
  vbb::RunResult run(vbb::VideoReader& reader, vbb::Backend& backend,
                     const vbb::RunOptions& options, const vbb::FrameCallback& on_frame = {}) {
    return GetParam()(reader, backend, options, on_frame);
  }
};

INSTANTIATE_TEST_SUITE_P(Both, Pipeline,
                         ::testing::Values(&vbb::run_sequential, &vbb::run_threaded),
                         [](const ::testing::TestParamInfo<Runner>& info) {
                           return info.param == &vbb::run_sequential ? "Sequential" : "Threaded";
                         });

bool same_boxes(const std::vector<std::vector<vbb::Detection>>& a,
                const std::vector<std::vector<vbb::Detection>>& b) {
  const auto same = [](const vbb::Detection& p, const vbb::Detection& q) {
    return p.x1 == q.x1 && p.y1 == q.y1 && p.x2 == q.x2 && p.y2 == q.y2 && p.score == q.score &&
           p.cls == q.cls;
  };
  return std::ranges::equal(
      a, b, [&](const auto& p, const auto& q) { return std::ranges::equal(p, q, same); });
}

std::filesystem::path model_path() {
  return std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx";
}
std::filesystem::path clip_path() {
  return std::filesystem::path(VBB_SAMPLES_DIR) / "clip_1080p.mp4";
}

}  // namespace

TEST_P(Pipeline, TimesEveryStageOfEveryFrame) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const vbb::RunResult r = run(reader, backend, {.warmup = 3, .frames = 5});
  EXPECT_EQ(r.warmup, 3);
  EXPECT_EQ(r.loops, 0);
  EXPECT_EQ(backend.runs, 8);
  for (const std::vector<double>* stage : {&r.ms.read, &r.ms.letterbox, &r.ms.convert,
                                           &r.ms.inference, &r.ms.postprocess, &r.ms.latency}) {
    ASSERT_EQ(stage->size(), 5u);
  }
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_GE(r.ms.latency[i], r.ms.inference[i]);
    EXPECT_GE(r.ms.latency[i], r.ms.read[i]);
  }
  EXPECT_GT(r.wall_ms, 0.0);
  EXPECT_GT(r.fps(), 0.0);
  EXPECT_GE(r.first_run_ms, 0.0);
}

TEST_P(Pipeline, RecordsWhenTheTimedFramesWereRunAndTheEnergyUsed) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const auto unix_now = [] {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
        .count();
  };
  const double before = unix_now();
  const vbb::RunResult r = run(reader, backend, {.warmup = 3, .frames = 5});
  const double after = unix_now();
  // The system's time at the start and the end of the timed frames, by which they're matched to
  // powermetrics' log; their span is that of the wall clock.
  EXPECT_LE(before, r.start_unix_s);
  EXPECT_LT(r.start_unix_s, r.end_unix_s);
  EXPECT_LE(r.end_unix_s, after);
  EXPECT_NEAR(r.end_unix_s - r.start_unix_s, r.wall_ms / 1000.0, 0.01);
  // The energy is recorded wherever macOS accounts it to processes: not on other systems, nor in
  // a virtual machine, such as GitHub's Mac runners.
  EXPECT_EQ(r.energy_known, vbb::process_energy().known);
  if (r.energy_known) EXPECT_GE(r.cpu_energy_j, 0.0);
}

TEST_P(Pipeline, FindsTheBoxesInFrameCoordinates) {
  vbb::VideoReader reader(write_clip(4));
  FakeBackend backend;
  const vbb::RunResult r = run(reader, backend, {.warmup = 1, .frames = 3});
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

TEST_P(Pipeline, GivesTheModelTheLetterboxedFrame) {
  vbb::VideoReader reader(write_clip(2, 100));
  FakeBackend backend;
  (void)run(reader, backend, {.warmup = 0, .frames = 1});
  // The top-left pixel comes from the frame (JPEG is lossy, hence the margin), and the bottom-right
  // one is padding, since only 416x312 of the input is filled by a 64x48 frame.
  EXPECT_NEAR(backend.first_value, 100.0f, 3.0f);
  EXPECT_FLOAT_EQ(backend.last_value, 114.0f);
}

TEST_P(Pipeline, CallsBackForEveryFrameOnTheCallingThread) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const std::thread::id caller = std::this_thread::get_id();
  int calls = 0;
  std::size_t boxes = 0;
  (void)run(reader, backend, {.warmup = 2, .frames = 4},
            [&](cv::Mat& frame, std::span<const vbb::Detection> found) {
              EXPECT_EQ(std::this_thread::get_id(), caller);
              EXPECT_EQ(frame.size(), cv::Size(64, 48));
              ++calls;
              boxes += found.size();
            });
  EXPECT_EQ(calls, 6);  // the warm-up frames too
  EXPECT_EQ(boxes, 6u);
}

TEST_P(Pipeline, StopsWhenTheVideoEnds) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const vbb::RunResult r = run(reader, backend, {.warmup = 3, .frames = 100});
  EXPECT_EQ(r.ms.latency.size(), 7u);
  EXPECT_EQ(r.loops, 0);
}

TEST_P(Pipeline, LoopsUntilItHasEnoughFrames) {
  vbb::VideoReader reader(write_clip(10));
  FakeBackend backend;
  const vbb::RunResult r = run(reader, backend, {.warmup = 3, .frames = 20, .loop = true});
  EXPECT_EQ(r.ms.latency.size(), 20u);
  EXPECT_EQ(r.loops, 2);  // frames 3-9, then 0-9, then 0-2
}

TEST_P(Pipeline, RejectsAModelWhoseInputIsntOneColourImage) {
  vbb::VideoReader reader(write_clip(2));
  FakeBackend backend({1, 1, 416, 416});
  EXPECT_THROW((void)run(reader, backend, {}), std::invalid_argument);
}

TEST_P(Pipeline, PassesOnAnErrorFromTheModel) {
  vbb::VideoReader reader(write_clip(20));
  FakeBackend backend;
  backend.fail_on_run = 5;
  EXPECT_THROW((void)run(reader, backend, {.warmup = 2, .frames = 10}), std::runtime_error);
}

TEST_P(Pipeline, PassesOnAnErrorFromTheCallback) {
  vbb::VideoReader reader(write_clip(20));
  FakeBackend backend;
  int calls = 0;
  EXPECT_THROW((void)run(reader, backend, {.warmup = 2, .frames = 10},
                         [&](cv::Mat& /*frame*/, std::span<const vbb::Detection> /*found*/) {
                           if (++calls == 3) throw std::runtime_error("the callback failed");
                         }),
               std::runtime_error);
}

#if defined(VBB_HAS_APPLE)
// The frames of the 1080p test clip are prepared by the GPU exactly as by the CPU (OpenCV's own
// resizing code is used for that size), so the very same boxes are found.
TEST_P(Pipeline, FindsTheSameBoxesWithTheFramesPreparedOnTheGpu) {
  if (!std::filesystem::exists(model_path()) || !std::filesystem::exists(clip_path())) {
    GTEST_SKIP() << "./scripts/get_models.sh and ./scripts/get_samples.sh are needed";
  }
  vbb::RunOptions options{.warmup = 0, .frames = 20};
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend("ort-cpu", {.threads = 1});
  backend->load(model_path());
  vbb::VideoReader first(clip_path());
  const vbb::RunResult cpu = run(first, *backend, options);
  options.prepare = vbb::Prepare::kGpu;
  vbb::VideoReader second(clip_path());
  const vbb::RunResult gpu = run(second, *backend, options);
  ASSERT_EQ(gpu.detections.size(), 20u);
  EXPECT_TRUE(same_boxes(cpu.detections, gpu.detections));
  // The whole preparation is timed as the letterbox, and nothing is left for the conversion.
  EXPECT_TRUE(std::ranges::all_of(gpu.ms.letterbox, [](double ms) { return ms > 0.0; }));
  EXPECT_TRUE(std::ranges::all_of(gpu.ms.convert, [](double ms) { return ms == 0.0; }));
}
#else
TEST_P(Pipeline, RefusesTheGpuPreparationWithoutTheAppleLayer) {
  vbb::VideoReader reader(write_clip(3));
  FakeBackend backend;
  EXPECT_THROW((void)run(reader, backend, {.frames = 2, .prepare = vbb::Prepare::kGpu}),
               std::runtime_error);
}
#endif

TEST(RunThreaded, FindsTheSameBoxesInTheSameOrderAsRunSequential) {
  // Each frame is brighter than the one before, and the fake model's box is moved by each frame's
  // grey level, so a box of its own is found in every frame, and frames handed on out of order
  // would be noticed.
  const std::filesystem::path clip = write_clip(10, 0, 20);
  const vbb::RunOptions options{.warmup = 3, .frames = 15, .loop = true, .queue = 2};
  FakeBackend one;
  one.track_input = true;
  vbb::VideoReader first(clip);
  const vbb::RunResult sequential = vbb::run_sequential(first, one, options);
  FakeBackend other;
  other.track_input = true;
  vbb::VideoReader second(clip);
  const vbb::RunResult threaded = vbb::run_threaded(second, other, options);
  ASSERT_EQ(threaded.detections.size(), 15u);
  EXPECT_TRUE(same_boxes(sequential.detections, threaded.detections));
  EXPECT_EQ(sequential.loops, threaded.loops);
  // The boxes differ from frame to frame, so the order is checked by the comparison above.
  EXPECT_NE(threaded.detections[0][0].x1, threaded.detections[1][0].x1);
}

TEST(RunThreaded, RejectsQueuesOfNoFrames) {
  vbb::VideoReader reader(write_clip(2));
  FakeBackend backend;
  EXPECT_THROW((void)vbb::run_threaded(reader, backend, {.queue = 0}), std::invalid_argument);
}

TEST(RunThreaded, FindsTheSameBoxesAsRunSequentialWithTheRealModel) {
  if (!std::filesystem::exists(model_path()) || !std::filesystem::exists(clip_path())) {
    GTEST_SKIP() << "./scripts/get_models.sh and ./scripts/get_samples.sh are needed";
  }
  // One thread is given to ONNX Runtime, so that the same bits are given by every run.
  const vbb::RunOptions options{.warmup = 0, .frames = 30};
  const std::unique_ptr<vbb::Backend> one = vbb::make_backend("ort-cpu", {.threads = 1});
  one->load(model_path());
  vbb::VideoReader first(clip_path());
  const vbb::RunResult sequential = vbb::run_sequential(first, *one, options);
  const std::unique_ptr<vbb::Backend> other = vbb::make_backend("ort-cpu", {.threads = 1});
  other->load(model_path());
  vbb::VideoReader second(clip_path());
  const vbb::RunResult threaded = vbb::run_threaded(second, *other, options);
  ASSERT_EQ(threaded.detections.size(), 30u);
  EXPECT_TRUE(same_boxes(sequential.detections, threaded.detections));
  EXPECT_GT(std::ranges::count_if(threaded.detections, [](const auto& d) { return !d.empty(); }),
            0);
}
