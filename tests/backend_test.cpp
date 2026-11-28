#include "vbb/backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

namespace {

// The model is downloaded by scripts/get_models.sh. The tests that need it are skipped without it.
std::filesystem::path model_path() {
  return std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx";
}

// One thread is used, so that every run is the same, and so that no threads are started inside
// ONNX Runtime, whose code isn't instrumented for ThreadSanitizer.
std::unique_ptr<vbb::Backend> loaded_ort() {
  std::unique_ptr<vbb::Backend> backend = vbb::make_backend("ort-cpu", {.threads = 1});
  backend->load(model_path());
  return backend;
}

constexpr std::array<std::int64_t, 4> kShape = {1, 3, 416, 416};
constexpr std::size_t kCount = std::size_t{3} * 416 * 416;

// The model is run on a flat grey image, in which nothing is to be found, and its output is
// checked: the right shape, finite values, scores between 0 and 1, and no object.
void expect_nothing_in_a_grey_image(vbb::Backend& backend) {
  const std::vector<float> grey(kCount, 114.0f);  // the letterbox's padding colour
  const vbb::ModelOutput out = backend.run({.data = grey.data(), .shape = kShape});
  ASSERT_EQ(out.shape, (std::vector<std::int64_t>{1, 3549, 85}));
  ASSERT_EQ(out.data.size(), std::size_t{3549} * 85);
  float best = 0.0f;
  for (std::size_t r = 0; r < 3549; ++r) {
    const float* row = &out.data[r * 85];
    ASSERT_TRUE(std::all_of(row, row + 85, [](float v) { return std::isfinite(v); })) << r;
    // The objectness and the class scores have been through a sigmoid inside the model.
    ASSERT_TRUE(std::all_of(row + 4, row + 85, [](float v) { return v >= 0.0f && v <= 1.0f; }))
        << r;
    best = std::max(best, row[4]);
  }
  EXPECT_LT(best, 0.1f) << "an object was found in a flat grey image";
}

}  // namespace

TEST(MakeBackend, NamesTheKnownBackendsWhenTheNameIsUnknown) {
  try {
    (void)vbb::make_backend("tpu");
    FAIL() << "nothing was thrown";
  } catch (const std::invalid_argument& e) {
    const std::string message = e.what();
    EXPECT_NE(message.find("unknown backend 'tpu'"), std::string::npos) << message;
    EXPECT_NE(message.find("ort-cpu"), std::string::npos) << message;
  }
}

TEST(MakeBackend, ListsOrtCpu) {
  const auto names = vbb::backend_names();
  EXPECT_NE(std::ranges::find(names, std::string_view{"ort-cpu"}), names.end());
  EXPECT_EQ(vbb::make_backend("ort-cpu")->name(), "ort-cpu");
}

TEST(MakeBackend, RejectsZeroThreads) {
  EXPECT_THROW((void)vbb::make_backend("ort-cpu", {.threads = 0}), std::invalid_argument);
}

TEST(OrtBackend, ThrowsForAMissingModel) {
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend("ort-cpu");
  EXPECT_THROW(backend->load("no/such/model.onnx"), std::runtime_error);
}

TEST(OrtBackend, ThrowsForAFileThatIsntAModel) {
  const std::filesystem::path path =
      std::filesystem::path(VBB_TEST_OUTPUT_DIR) / "not_a_model.onnx";
  std::ofstream(path) << "this isn't an ONNX model";
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend("ort-cpu");
  EXPECT_THROW(backend->load(path), std::exception);
}

TEST(OrtBackend, RefusesToRunBeforeAModelIsLoaded) {
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend("ort-cpu");
  std::vector<float> input(kCount);
  EXPECT_THROW((void)backend->run({.data = input.data(), .shape = kShape}), std::logic_error);
}

TEST(OrtBackend, ReadsTheInputShapeFromTheModel) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  EXPECT_EQ(loaded_ort()->input_shape(), kShape);
}

TEST(OrtBackend, RunsTheModelOnAGreyImage) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  expect_nothing_in_a_grey_image(*loaded_ort());
  EXPECT_TRUE(
      loaded_ort()->notes().empty());  // nothing to remark on for ONNX Runtime's own CPU code
}

TEST(OrtBackend, GivesTheSameOutputOnEveryRun) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  const std::unique_ptr<vbb::Backend> backend = loaded_ort();
  std::mt19937 rng(3);  // NOLINT(bugprone-random-generator-seed): a fixed seed, for repeatability
  std::uniform_real_distribution<float> pixel(0.0f, 255.0f);
  std::vector<float> input(kCount);
  for (float& v : input) v = pixel(rng);
  const vbb::ModelOutput first = backend->run({.data = input.data(), .shape = kShape});
  const vbb::ModelOutput second = backend->run({.data = input.data(), .shape = kShape});
  EXPECT_EQ(first.data, second.data);
}

TEST(OrtBackend, RejectsAnInputOfTheWrongShape) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  const std::unique_ptr<vbb::Backend> backend = loaded_ort();
  std::vector<float> input(std::size_t{3} * 320 * 320);
  EXPECT_THROW((void)backend->run({.data = input.data(), .shape = {1, 3, 320, 320}}),
               std::invalid_argument);
}

#if defined(VBB_HAS_APPLE)
// The backends in which Core ML is reached through ONNX Runtime, on each set of compute units.
class CoreMLBackend : public ::testing::TestWithParam<const char*> {};

INSTANTIATE_TEST_SUITE_P(Ort, CoreMLBackend,
                         ::testing::Values("ort-coreml-cpu", "ort-coreml-gpu", "ort-coreml-ane",
                                           "ort-coreml-all"),
                         [](const ::testing::TestParamInfo<const char*>& info) {
                           std::string name = info.param;
                           std::ranges::replace(name, '-', '_');
                           return name;
                         });

TEST_P(CoreMLBackend, IsListed) {
  const auto names = vbb::backend_names();
  EXPECT_NE(std::ranges::find(names, std::string_view{GetParam()}), names.end());
  EXPECT_EQ(vbb::make_backend(GetParam())->name(), GetParam());
}

TEST_P(CoreMLBackend, RunsTheModelOnAGreyImage) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend(GetParam(), {.threads = 1});
  backend->load(model_path());
  EXPECT_EQ(backend->input_shape(), kShape);
  // How much of the model is taken by Core ML is reported, as it was logged by ONNX Runtime.
  EXPECT_NE(backend->notes().find("nodes are run by Core ML, in 1 partition"), std::string::npos)
      << backend->notes();
  expect_nothing_in_a_grey_image(*backend);
}
#endif
