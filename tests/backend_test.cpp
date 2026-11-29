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

#include "onnx_bytes.hpp"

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
  const std::unique_ptr<vbb::Backend> backend = loaded_ort();
  expect_nothing_in_a_grey_image(*backend);
  // Nothing is remarked on for ONNX Runtime's own CPU code, and the thread count is reported.
  EXPECT_TRUE(backend->notes().empty());
  EXPECT_EQ(backend->cpu_threads(), 1);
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
// The backends of the Apple layer, each with a phrase expected in its notes, the number of CPU
// threads it's expected to report when 1 is asked for, and the model it's given (in models/).
struct AppleCase {
  const char* name;
  const char* note;
  int threads;
  const char* model = "yolox_nano.onnx";
};

class AppleBackend : public ::testing::TestWithParam<AppleCase> {};

std::string apple_case_name(const ::testing::TestParamInfo<AppleCase>& info) {
  std::string name = info.param.name;
  std::ranges::replace(name, '-', '_');
  return name;
}

// The Core ML models are made from the ONNX model by scripts/export_coreml.py, in 32-bit floats
// for the CPU and in 16-bit floats for the other compute units. How Core ML plans to run each is
// reported (for the CPU, everything on the CPU).
INSTANTIATE_TEST_SUITE_P(
    CoreMLDirect, AppleBackend,
    ::testing::Values(AppleCase{"coreml-cpu", "Core ML plans its", 0, "yolox_nano_fp32.mlpackage"},
                      AppleCase{"coreml-gpu", "Core ML plans its", 0, "yolox_nano_fp16.mlpackage"},
                      AppleCase{"coreml-ane", "Core ML plans its", 0, "yolox_nano_fp16.mlpackage"},
                      AppleCase{"coreml-all", "Core ML plans its", 0, "yolox_nano_fp16.mlpackage"}),
    apple_case_name);

// MPSGraph, to which no thread count is given either.
INSTANTIATE_TEST_SUITE_P(MPSGraph, AppleBackend,
                         ::testing::Values(AppleCase{"mpsgraph", "369 nodes are run by MPSGraph",
                                                     0}),
                         apple_case_name);

// Core ML, reached through ONNX Runtime: how much of the model is taken by Core ML is reported, as
// it was logged by ONNX Runtime, and ONNX Runtime's threads are used for the rest.
INSTANTIATE_TEST_SUITE_P(
    CoreML, AppleBackend,
    ::testing::Values(AppleCase{"ort-coreml-cpu", "nodes are run by Core ML, in 1 partition", 1},
                      AppleCase{"ort-coreml-gpu", "nodes are run by Core ML, in 1 partition", 1},
                      AppleCase{"ort-coreml-ane", "nodes are run by Core ML, in 1 partition", 1},
                      AppleCase{"ort-coreml-all", "nodes are run by Core ML, in 1 partition", 1}),
    apple_case_name);

// MLX, to which no thread count is given.
#if defined(VBB_HAS_MLX)
INSTANTIATE_TEST_SUITE_P(MLX, AppleBackend,
                         ::testing::Values(AppleCase{"mlx-gpu", "369 nodes are run by MLX", 0},
                                           AppleCase{"mlx-cpu", "369 nodes are run by MLX", 0}),
                         apple_case_name);
#endif

TEST_P(AppleBackend, IsListed) {
  const auto names = vbb::backend_names();
  EXPECT_NE(std::ranges::find(names, std::string_view{GetParam().name}), names.end());
  EXPECT_EQ(vbb::make_backend(GetParam().name)->name(), GetParam().name);
}

TEST_P(AppleBackend, RunsTheModelOnAGreyImage) {
  const std::filesystem::path model = std::filesystem::path(VBB_MODELS_DIR) / GetParam().model;
  if (!std::filesystem::exists(model)) {
    GTEST_SKIP() << model.filename() << " is made by ./scripts/get_models.sh (.onnx) and "
                 << "scripts/export_coreml.py (.mlpackage)";
  }
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend(GetParam().name, {.threads = 1});
  backend->load(model);
  EXPECT_EQ(backend->input_shape(), kShape);
  EXPECT_NE(backend->notes().find(GetParam().note), std::string::npos) << backend->notes();
  EXPECT_EQ(backend->cpu_threads(), GetParam().threads);
  expect_nothing_in_a_grey_image(*backend);
}
#endif

#if defined(VBB_HAS_MLX)
namespace {

// A model with an operation that isn't supported by the MLX backend (Relu) is written to `file`,
// field by field: x [1, 3, 4, 4] -> y. Each test is given a file of its own, as tests may be run
// at the same time.
std::filesystem::path write_relu_model(const char* file) {
  onnx_bytes::Bytes dims;
  for (const std::int64_t d : {1, 3, 4, 4}) {
    onnx_bytes::Bytes dim;
    onnx_bytes::whole(dim, 1, d);
    onnx_bytes::bytes(dims, 1, dim);
  }
  onnx_bytes::Bytes tensor_type;
  onnx_bytes::whole(tensor_type, 1, 1);
  onnx_bytes::bytes(tensor_type, 2, dims);
  onnx_bytes::Bytes type;
  onnx_bytes::bytes(type, 1, tensor_type);
  onnx_bytes::Bytes x;
  onnx_bytes::text(x, 1, "x");
  onnx_bytes::bytes(x, 2, type);
  onnx_bytes::Bytes y;
  onnx_bytes::text(y, 1, "y");
  onnx_bytes::Bytes node;
  onnx_bytes::text(node, 1, "x");
  onnx_bytes::text(node, 2, "y");
  onnx_bytes::text(node, 4, "Relu");
  onnx_bytes::Bytes graph;
  onnx_bytes::bytes(graph, 1, node);
  onnx_bytes::bytes(graph, 11, x);
  onnx_bytes::bytes(graph, 12, y);
  onnx_bytes::Bytes model;
  onnx_bytes::bytes(model, 7, graph);
  const std::filesystem::path path = std::filesystem::path(VBB_TEST_OUTPUT_DIR) / file;
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(model.data()),
             static_cast<std::streamsize>(model.size()));
  return path;
}

}  // namespace

// The model is refused when it's loaded, and the operation is named.
TEST(MlxBackend, NamesTheOperationsItCantRun) {
  const std::filesystem::path path = write_relu_model("relu.onnx");
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend("mlx-gpu");
  try {
    backend->load(path);
    FAIL() << "the model was loaded";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("Relu"), std::string::npos) << e.what();
  }
}

// A model that's refused after another was loaded leaves the backend with no model: it isn't run
// with what was kept of the one before.
TEST(MlxBackend, IsLeftWithNoModelWhenALoadFails) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend("mlx-cpu");
  backend->load(model_path());
  EXPECT_THROW(backend->load(write_relu_model("relu_after_yolox.onnx")), std::runtime_error);
  EXPECT_TRUE(backend->notes().empty()) << backend->notes();
  EXPECT_EQ(backend->input_shape(), (std::array<std::int64_t, 4>{}));
  // The message is checked, as std::invalid_argument, thrown for an input of the wrong shape, is
  // a std::logic_error too.
  std::vector<float> input(kCount);
  try {
    (void)backend->run({.data = input.data(), .shape = kShape});
    FAIL() << "the model was run";
  } catch (const std::logic_error& e) {
    EXPECT_NE(std::string(e.what()).find("before load()"), std::string::npos) << e.what();
  }
}
#endif
