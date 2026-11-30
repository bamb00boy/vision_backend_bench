// vbb is compared here with YOLOX's own Python code, stage by stage, on the reference files made by
// scripts/make_golden.py. Each stage is fed YOLOX's output of the stage before it, so that a
// failure points at one stage; in the last test, vbb's whole chain is run from the frame. The tests
// are skipped when the reference files haven't been made.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "vbb/backend.hpp"
#include "vbb/postprocess.hpp"
#include "vbb/preprocess.hpp"
#include "vbb/types.hpp"

namespace {

cv::Size input_size() { return {416, 416}; }
constexpr std::size_t kInputCount = std::size_t{3} * 416 * 416;
constexpr std::size_t kRows = 3549;

std::filesystem::path golden(const char* name) {
  return std::filesystem::path(VBB_MODELS_DIR) / "golden" / name;
}

bool have_golden() {
  return std::filesystem::exists(golden("golden.json")) &&
         std::filesystem::exists(std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx");
}

// The float32 values of a file written by numpy's tofile(), in the machine's own byte order.
std::vector<float> read_floats(const std::filesystem::path& path) {
  std::vector<float> values(std::filesystem::file_size(path) / sizeof(float));
  std::ifstream file(path, std::ios::binary);
  // The bytes are read straight into the floats.
  file.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
  return values;
}

// Boxes stored as rows of x1, y1, x2, y2, score, class.
std::vector<vbb::Detection> read_boxes(const std::filesystem::path& path) {
  const std::vector<float> v = read_floats(path);
  std::vector<vbb::Detection> boxes;
  for (std::size_t i = 0; i + 6 <= v.size(); i += 6) {
    boxes.push_back({.x1 = v[i],
                     .y1 = v[i + 1],
                     .x2 = v[i + 2],
                     .y2 = v[i + 3],
                     .score = v[i + 4],
                     .cls = static_cast<int>(v[i + 5])});
  }
  return boxes;
}

vbb::ModelOutput yolox_output() {
  return {.data = read_floats(golden("output.bin")),
          .shape = {1, static_cast<std::int64_t>(kRows), 85}};
}

float largest_box_difference(const vbb::Detection& a, const vbb::Detection& b) {
  return std::max(
      {std::abs(a.x1 - b.x1), std::abs(a.y1 - b.y1), std::abs(a.x2 - b.x2), std::abs(a.y2 - b.y2)});
}

// Each expected box must be matched by one found box of the same class whose corners are within
// `box_tol` pixels and whose score is within `score_tol`, and nothing else may be found. Boxes
// whose scores are within `margin` of the threshold are left out on both sides, because there a
// tiny difference in the score may decide whether a box is kept.
void expect_same_boxes(std::vector<vbb::Detection> found, std::vector<vbb::Detection> expected,
                       float box_tol, float score_tol, float threshold, float margin) {
  const auto near_threshold = [&](const vbb::Detection& d) {
    return std::abs(d.score - threshold) < margin;
  };
  std::erase_if(found, near_threshold);
  std::erase_if(expected, near_threshold);
  ASSERT_EQ(found.size(), expected.size());
  std::vector<bool> used(found.size(), false);
  for (const vbb::Detection& e : expected) {
    bool matched = false;
    for (std::size_t i = 0; i < found.size() && !matched; ++i) {
      if (!used[i] && found[i].cls == e.cls && largest_box_difference(found[i], e) <= box_tol &&
          std::abs(found[i].score - e.score) <= score_tol) {
        used[i] = true;
        matched = true;
      }
    }
    EXPECT_TRUE(matched) << "no match for the box of class " << e.cls << " at (" << e.x1 << ", "
                         << e.y1 << ") to (" << e.x2 << ", " << e.y2 << "), score " << e.score;
  }
}

std::unique_ptr<vbb::Backend> loaded_ort() {
  std::unique_ptr<vbb::Backend> backend = vbb::make_backend("ort-cpu", {.threads = 1});
  backend->load(std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx");
  return backend;
}

}  // namespace

TEST(Golden, PreparationMatchesYolox) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  const cv::Mat frame = cv::imread(golden("frame.png").string(), cv::IMREAD_COLOR);
  ASSERT_FALSE(frame.empty());
  cv::Mat boxed;
  (void)vbb::letterbox(frame, boxed, input_size());
  std::vector<float> chw(kInputCount);
  vbb::to_chw(boxed, chw.data());

  const std::vector<float> expected = read_floats(golden("input.bin"));
  ASSERT_EQ(expected.size(), chw.size());
  std::size_t differing = 0;
  float largest = 0.0f;
  for (std::size_t i = 0; i < chw.size(); ++i) {
    differing += chw[i] != expected[i];
    largest = std::max(largest, std::abs(chw[i] - expected[i]));
  }
  // The same OpenCV version is used on both sides, so the very same pixels are expected.
  EXPECT_EQ(differing, 0u) << "the largest difference is " << largest;
}

TEST(Golden, InferenceMatchesOnnxRuntimeInPython) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  const std::vector<float> input = read_floats(golden("input.bin"));
  ASSERT_EQ(input.size(), kInputCount);
  const vbb::ModelOutput out = loaded_ort()->run({.data = input.data(), .shape = {1, 3, 416, 416}});
  const std::vector<float> expected = read_floats(golden("output.bin"));
  ASSERT_EQ(out.data.size(), expected.size());
  float largest = 0.0f;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    largest = std::max(largest, std::abs(out.data[i] - expected[i]));
  }
  EXPECT_LE(largest, 1e-4f);
}

TEST(Golden, DecodingMatchesYolox) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  // Every row is decoded (a threshold of 0) and compared with YOLOX's decoding of the same row.
  const std::vector<vbb::Detection> found = vbb::decode_yolox(yolox_output(), input_size(), 0.0f);
  const std::vector<vbb::Detection> expected = read_boxes(golden("decoded.bin"));
  ASSERT_EQ(found.size(), kRows);
  ASSERT_EQ(expected.size(), kRows);
  float largest = 0.0f;
  for (std::size_t i = 0; i < kRows; ++i) {
    ASSERT_EQ(found[i].cls, expected[i].cls) << "row " << i;
    ASSERT_EQ(found[i].score, expected[i].score) << "row " << i;
    largest = std::max(largest, largest_box_difference(found[i], expected[i]));
  }
  // Only std::exp may differ from numpy's, by a unit in the last place or so.
  EXPECT_LE(largest, 1e-3f);
}

TEST(Golden, DetectionsMatchYolox) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  const vbb::PostprocessOptions post;
  const std::vector<vbb::Detection> found =
      vbb::nms(vbb::decode_yolox(yolox_output(), input_size(), post.score_thr), post.iou_thr);
  const std::vector<vbb::Detection> expected = read_boxes(golden("detections.bin"));
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(found.size(), expected.size());
  expect_same_boxes(found, expected, 1e-3f, 1e-6f, post.score_thr, 0.0f);
}

TEST(Golden, TheWholeChainMatchesYolox) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  // vbb's own stages from the frame: letterbox, conversion, inference, decoding and NMS.
  const cv::Mat frame = cv::imread(golden("frame.png").string(), cv::IMREAD_COLOR);
  ASSERT_FALSE(frame.empty());
  cv::Mat boxed;
  (void)vbb::letterbox(frame, boxed, input_size());
  std::vector<float> chw(kInputCount);
  vbb::to_chw(boxed, chw.data());
  const vbb::ModelOutput out = loaded_ort()->run({.data = chw.data(), .shape = {1, 3, 416, 416}});
  const vbb::PostprocessOptions post;
  const std::vector<vbb::Detection> found =
      vbb::nms(vbb::decode_yolox(out, input_size(), post.score_thr), post.iou_thr);
  expect_same_boxes(found, read_boxes(golden("detections.bin")), 1e-2f, 1e-4f, post.score_thr,
                    1e-3f);
}

#if defined(VBB_HAS_APPLE)
namespace {

// How closely a backend of the Apple layer, given a model (in models/), is expected to agree with
// YOLOX's reference.
struct BackendCase {
  const char* backend;
  float max_output_diff;  // the largest difference allowed in any of the model's raw outputs
  float min_iou;          // the overlap with YOLOX's box needed for a box to count as the same
  float score_tol;        // the largest difference allowed between their scores
  float margin;           // boxes whose scores are this close to the threshold are left out
  const char* model = "yolox_nano.onnx";
};

// How a case is named by GoogleTest in its messages.
void PrintTo(const BackendCase& c, std::ostream* os) { *os << c.backend << " with " << c.model; }

// The scores of `boxes`, for messages.
std::string scores_text(const std::vector<vbb::Detection>& boxes) {
  std::string text;
  for (const vbb::Detection& d : boxes)
    text += (text.empty() ? "" : ", ") + std::to_string(d.score);
  return text;
}

// The found boxes are matched with YOLOX's: each of YOLOX's boxes, in turn, with the found box of
// the same class that overlaps it most, if they overlap by at least half (an IoU of 0.5), so that
// they show the same object. Each matched pair must overlap by at least `min_iou`, with scores
// within `score_tol`. Every box on either side must be matched, except those whose scores are
// within `margin` of the threshold: there a small difference in the score may decide whether a box
// is kept at all. A box is left out of the matching on one side only, so a box that has moved into
// that band on one side is still matched with its counterpart on the other.
void expect_similar_boxes(const std::vector<vbb::Detection>& found,
                          const std::vector<vbb::Detection>& expected, float min_iou,
                          float score_tol, float threshold, float margin) {
  const auto certain = [&](const vbb::Detection& d) {
    return std::abs(d.score - threshold) >= margin;
  };
  std::vector<bool> used(found.size(), false);
  float smallest_iou = 1.0f;
  float largest_score_diff = 0.0f;
  std::size_t matched = 0;
  for (const vbb::Detection& e : expected) {
    std::size_t best = found.size();
    float best_iou = 0.5f;
    for (std::size_t i = 0; i < found.size(); ++i) {
      if (!used[i] && found[i].cls == e.cls && vbb::iou(found[i], e) >= best_iou) {
        best = i;
        best_iou = vbb::iou(found[i], e);
      }
    }
    if (best == found.size()) {
      EXPECT_FALSE(certain(e)) << "nothing was found for YOLOX's box of class " << e.cls
                               << ", score " << e.score
                               << "\nthe scores found: " << scores_text(found)
                               << "\nYOLOX's scores: " << scores_text(expected);
      continue;
    }
    used[best] = true;
    ++matched;
    const float score_diff = std::abs(found[best].score - e.score);
    smallest_iou = std::min(smallest_iou, best_iou);
    largest_score_diff = std::max(largest_score_diff, score_diff);
    EXPECT_GE(best_iou, min_iou) << "for YOLOX's box of class " << e.cls << ", score " << e.score;
    EXPECT_LE(score_diff, score_tol) << "for YOLOX's box of class " << e.cls << ", score "
                                     << e.score << " against " << found[best].score;
  }
  for (std::size_t i = 0; i < found.size(); ++i) {
    EXPECT_TRUE(used[i] || !certain(found[i]))
        << "a box of class " << found[i].cls << " was found with a score of " << found[i].score
        << ", which YOLOX hasn't got";
  }
  std::printf("%zu of YOLOX's %zu boxes matched: overlaps of at least %.4f, scores within %.4f\n",
              matched, expected.size(), static_cast<double>(smallest_iou),
              static_cast<double>(largest_score_diff));
}

class GoldenBackend : public ::testing::TestWithParam<BackendCase> {};

// The backend's name, followed for a Core ML model by its precision: coreml_gpu_fp16.
std::string case_name(const ::testing::TestParamInfo<BackendCase>& info) {
  std::string name = info.param.backend;
  const std::string model = info.param.model;
  if (model.starts_with("yolox_nano_")) {
    name += "_" + model.substr(11, model.find('.') - 11);
  }
  std::ranges::replace(name, '-', '_');
  return name;
}

// The tolerances were set from what was measured on an M1 Pro, with room to spare. In 32-bit floats
// (the MLProgram format, on the CPU and the GPU), every raw output was within 0.0002 of the
// reference. In 16-bit floats (the NeuralNetwork format, on the Neural Engine, which is also Core
// ML's choice for "all"), single raw outputs differed by up to 0.58, and the boxes are compared
// instead: YOLOX's boxes were overlapped by at least 0.992, the scores differed by up to 0.0096,
// and one box with a score of 0.3002 was kept that had just been left out by YOLOX, so the boxes
// within 0.02 of the threshold needn't be matched.
INSTANTIATE_TEST_SUITE_P(
    CoreML, GoldenBackend,
    ::testing::Values(BackendCase{"ort-coreml-cpu", 1e-3f, 0.999f, 1e-3f, 1e-3f},
                      BackendCase{"ort-coreml-gpu", 1e-3f, 0.999f, 1e-3f, 1e-3f},
                      BackendCase{"ort-coreml-ane", 1.0f, 0.98f, 0.02f, 0.02f},
                      BackendCase{"ort-coreml-all", 1.0f, 0.98f, 0.02f, 0.02f}),
    case_name);

// MLX computes in 32-bit floats too: every raw output was within 0.00008 of the reference (0.000062
// on the GPU, 0.000076 on the CPU), and the boxes were overlapped by more than 0.99999, so the same
// tolerances as for Core ML in 32-bit floats are used.
#if defined(VBB_HAS_MLX)
INSTANTIATE_TEST_SUITE_P(MLX, GoldenBackend,
                         ::testing::Values(BackendCase{"mlx-gpu", 1e-3f, 0.999f, 1e-3f, 1e-3f},
                                           BackendCase{"mlx-cpu", 1e-3f, 0.999f, 1e-3f, 1e-3f}),
                         case_name);
#endif

// MPSGraph computes in 32-bit floats as well.
INSTANTIATE_TEST_SUITE_P(MPSGraph, GoldenBackend,
                         ::testing::Values(BackendCase{"mpsgraph", 1e-3f, 0.999f, 1e-3f, 1e-3f}),
                         case_name);

// The Core ML models made by scripts/export_coreml.py. Where they're run in 32-bit floats (the ML
// Program in 32-bit floats, and the NeuralNetwork model on the CPU), every raw output was within
// 0.0002 of the reference, and the tolerances of the 32-bit engines are used. In 16-bit floats, on
// the GPU, and with the NeuralNetwork model also on the Neural Engine, single raw outputs differed
// by up to 0.82, YOLOX's boxes were overlapped by at least 0.9923, and the scores differed by up to
// 0.0147, so those of Core ML's 16-bit format through ONNX Runtime are used. But with the ML
// Program in 16-bit floats on the Neural Engine (also Core ML's choice for "all"), single raw
// outputs differed by up to 2.59, one of YOLOX's boxes was overlapped by only 0.7509, and the
// scores differed by up to 0.0631. So that case is held to these looser tolerances, measured on an
// M1 Pro with macOS 27, and there the boxes within 0.07 of the threshold needn't be matched.
INSTANTIATE_TEST_SUITE_P(
    CoreMLDirect, GoldenBackend,
    ::testing::Values(
        BackendCase{"coreml-cpu", 1e-3f, 0.999f, 1e-3f, 1e-3f, "yolox_nano_fp32.mlpackage"},
        BackendCase{"coreml-gpu", 1e-3f, 0.999f, 1e-3f, 1e-3f, "yolox_nano_fp32.mlpackage"},
        BackendCase{"coreml-gpu", 1.0f, 0.98f, 0.02f, 0.02f, "yolox_nano_fp16.mlpackage"},
        BackendCase{"coreml-ane", 4.0f, 0.7f, 0.1f, 0.07f, "yolox_nano_fp16.mlpackage"},
        BackendCase{"coreml-all", 4.0f, 0.7f, 0.1f, 0.07f, "yolox_nano_fp16.mlpackage"},
        BackendCase{"coreml-cpu", 1e-3f, 0.999f, 1e-3f, 1e-3f, "yolox_nano_nn.mlmodel"},
        BackendCase{"coreml-gpu", 1.0f, 0.98f, 0.02f, 0.02f, "yolox_nano_nn.mlmodel"},
        BackendCase{"coreml-ane", 1.0f, 0.98f, 0.02f, 0.02f, "yolox_nano_nn.mlmodel"},
        BackendCase{"coreml-all", 1.0f, 0.98f, 0.02f, 0.02f, "yolox_nano_nn.mlmodel"},
        BackendCase{"coreml-ane", 1.0f, 0.98f, 0.02f, 0.02f, "yolox_nano_nn_ane.mlmodel"},
        BackendCase{"coreml-all", 1.0f, 0.98f, 0.02f, 0.02f, "yolox_nano_nn_ane.mlmodel"},
        BackendCase{"coreml-ane", 4.0f, 0.7f, 0.1f, 0.07f, "yolox_nano_fp16_ane.mlpackage"},
        BackendCase{"coreml-all", 4.0f, 0.7f, 0.1f, 0.07f, "yolox_nano_fp16_ane.mlpackage"}),
    case_name);

}  // namespace

TEST_P(GoldenBackend, MatchesYolox) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  const BackendCase& c = GetParam();
  const std::filesystem::path model = std::filesystem::path(VBB_MODELS_DIR) / c.model;
  if (!std::filesystem::exists(model)) {
    GTEST_SKIP() << model.filename() << " is made by scripts/export_coreml.py";
  }
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend(c.backend, {.threads = 1});
  backend->load(model);
  const std::vector<float> input = read_floats(golden("input.bin"));
  ASSERT_EQ(input.size(), kInputCount);
  const vbb::ModelOutput out = backend->run({.data = input.data(), .shape = {1, 3, 416, 416}});

  const std::vector<float> expected = read_floats(golden("output.bin"));
  ASSERT_EQ(out.data.size(), expected.size());
  float largest = 0.0f;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    largest = std::max(largest, std::abs(out.data[i] - expected[i]));
  }
  EXPECT_LE(largest, c.max_output_diff);
  // Printed, so that the tolerances can be checked against what's measured.
  std::printf("the largest difference in the raw output: %.6f\n", static_cast<double>(largest));

  const vbb::PostprocessOptions post;
  const std::vector<vbb::Detection> found =
      vbb::nms(vbb::decode_yolox(out, input_size(), post.score_thr), post.iou_thr);
  expect_similar_boxes(found, read_boxes(golden("detections.bin")), c.min_iou, c.score_tol,
                       post.score_thr, c.margin);
}
#endif
