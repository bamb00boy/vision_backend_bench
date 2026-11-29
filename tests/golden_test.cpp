// vbb is compared here with YOLOX's own Python code, stage by stage, on the reference files made by
// scripts/make_golden.py. Each stage is fed YOLOX's output of the stage before it, so that a
// failure points at one stage; in the last test, vbb's whole chain is run from the frame. The tests
// are skipped when the reference files haven't been made.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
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

// How closely a backend of the Apple layer is expected to agree with YOLOX's reference.
struct BackendCase {
  const char* backend;
  float max_output_diff;  // the largest difference allowed in any of the model's raw outputs
  float min_iou;          // the overlap with YOLOX's box needed for a box to count as the same
  float score_tol;        // the largest difference allowed between their scores
  float margin;           // boxes whose scores are this close to the threshold are left out
};

// The scores of `boxes`, for messages.
std::string scores_text(const std::vector<vbb::Detection>& boxes) {
  std::string text;
  for (const vbb::Detection& d : boxes)
    text += (text.empty() ? "" : ", ") + std::to_string(d.score);
  return text;
}

// Each of YOLOX's boxes must be matched by one found box of the same class that overlaps it by at
// least `min_iou`, with a score within `score_tol`, and nothing else may be found. As in
// expect_same_boxes(), boxes whose scores are within `margin` of the threshold are left out.
void expect_similar_boxes(std::vector<vbb::Detection> found, std::vector<vbb::Detection> expected,
                          float min_iou, float score_tol, float threshold, float margin) {
  const auto near_threshold = [&](const vbb::Detection& d) {
    return std::abs(d.score - threshold) < margin;
  };
  std::erase_if(found, near_threshold);
  std::erase_if(expected, near_threshold);
  EXPECT_EQ(found.size(), expected.size()) << "the scores found: " << scores_text(found)
                                           << "\nYOLOX's scores: " << scores_text(expected);
  std::vector<bool> used(found.size(), false);
  for (const vbb::Detection& e : expected) {
    std::size_t best = found.size();
    float best_iou = 0.0f;
    for (std::size_t i = 0; i < found.size(); ++i) {
      if (!used[i] && found[i].cls == e.cls && vbb::iou(found[i], e) > best_iou) {
        best = i;
        best_iou = vbb::iou(found[i], e);
      }
    }
    if (best == found.size()) {
      ADD_FAILURE() << "nothing found for YOLOX's box of class " << e.cls << ", score " << e.score;
      continue;
    }
    used[best] = true;
    EXPECT_GE(best_iou, min_iou) << "for YOLOX's box of class " << e.cls << ", score " << e.score;
    EXPECT_LE(std::abs(found[best].score - e.score), score_tol)
        << "for YOLOX's box of class " << e.cls << ", score " << e.score << " against "
        << found[best].score;
  }
}

class GoldenBackend : public ::testing::TestWithParam<BackendCase> {};

std::string case_name(const ::testing::TestParamInfo<BackendCase>& info) {
  std::string name = info.param.backend;
  std::ranges::replace(name, '-', '_');
  return name;
}

// The tolerances were set from what was measured on an M1 Pro, with room to spare. In 32-bit floats
// (the MLProgram format, on the CPU and the GPU), every raw output was within 0.0002 of the
// reference. In 16-bit floats (the NeuralNetwork format, on the Neural Engine, which is also Core
// ML's choice for "all"), single raw outputs differed by up to 0.58, and the boxes are compared
// instead: YOLOX's boxes were overlapped by at least 0.992, the scores differed by up to 0.0096,
// and one box with a score of 0.3002 was kept that had just been left out by YOLOX, so the boxes
// within 0.02 of the threshold aren't compared.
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

}  // namespace

TEST_P(GoldenBackend, MatchesYolox) {
  if (!have_golden()) GTEST_SKIP() << "the reference is made by scripts/make_golden.py";
  const BackendCase& c = GetParam();
  const std::unique_ptr<vbb::Backend> backend = vbb::make_backend(c.backend, {.threads = 1});
  backend->load(std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx");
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

  const vbb::PostprocessOptions post;
  const std::vector<vbb::Detection> found =
      vbb::nms(vbb::decode_yolox(out, input_size(), post.score_thr), post.iou_thr);
  expect_similar_boxes(found, read_boxes(golden("detections.bin")), c.min_iou, c.score_tol,
                       post.score_thr, c.margin);
}
#endif
