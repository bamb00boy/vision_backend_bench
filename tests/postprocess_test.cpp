#include "vbb/postprocess.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

constexpr std::size_t kRows = 52 * 52 + 26 * 26 + 13 * 13;  // 3549 grid cells for 416x416
constexpr std::size_t kWidth = 5 + 80;                      // x, y, w, h, objectness, 80 classes

vbb::Detection box(float x1, float y1, float x2, float y2, float score = 1.0f, int cls = 0) {
  return {.x1 = x1, .y1 = y1, .x2 = x2, .y2 = y2, .score = score, .cls = cls};
}

// An output for a 416x416 input in which every value is 0, so that nothing is found in it.
vbb::ModelOutput empty_output() {
  vbb::ModelOutput out;
  out.shape = {1, static_cast<std::int64_t>(kRows), static_cast<std::int64_t>(kWidth)};
  out.data.assign(kRows * kWidth, 0.0f);
  return out;
}

float* row(vbb::ModelOutput& out, std::size_t index) { return out.data.data() + index * kWidth; }

// A worked example is written into the row of the stride-8 cell in column 10, row 20: x = 0.5,
// y = 0.25, w = ln 4 and h = ln 8, which decode to a person centred on ((0.5 + 10) x 8, (0.25 + 20)
// x 8) = (84, 162), 4 x 8 = 32 wide and 8 x 8 = 64 high, with a score of 0.9 x 0.8.
void write_example(vbb::ModelOutput& out, std::size_t index = 20 * 52 + 10, float x = 0.5f,
                   float objectness = 0.9f) {
  float* r = row(out, index);
  r[0] = x;
  r[1] = 0.25f;
  r[2] = std::log(4.0f);
  r[3] = std::log(8.0f);
  r[4] = objectness;
  r[5] = 0.8f;
}

}  // namespace

TEST(Iou, IsOneForIdenticalAndZeroForSeparateBoxes) {
  EXPECT_FLOAT_EQ(vbb::iou(box(0, 0, 10, 10), box(0, 0, 10, 10)), 1.0f);
  EXPECT_FLOAT_EQ(vbb::iou(box(0, 0, 10, 10), box(20, 20, 30, 30)), 0.0f);
  EXPECT_FLOAT_EQ(vbb::iou(box(0, 0, 10, 10), box(10, 0, 20, 10)), 0.0f);  // only an edge shared
}

TEST(Iou, MatchesWorkedExamples) {
  // Two 10x10 boxes, one shifted by half its width: 50 shared out of 150 covered.
  EXPECT_NEAR(vbb::iou(box(0, 0, 10, 10), box(5, 0, 15, 10)), 1.0f / 3.0f, 1e-6f);
  // A box inside another: 25 out of 100.
  EXPECT_NEAR(vbb::iou(box(0, 0, 10, 10), box(0, 0, 5, 5)), 0.25f, 1e-6f);
}

TEST(Iou, IsZeroForBoxesWithoutArea) {
  EXPECT_FLOAT_EQ(vbb::iou(box(5, 5, 5, 5), box(5, 5, 5, 5)), 0.0f);
}

TEST(Nms, KeepsTheBestOfOverlappingBoxes) {
  // The first two boxes overlap (IoU 0.82); the third is elsewhere in the frame.
  const std::vector<vbb::Detection> kept = vbb::nms(
      {box(0, 0, 10, 10, 0.8f), box(1, 0, 11, 10, 0.9f), box(50, 50, 60, 60, 0.3f)}, 0.45f);
  ASSERT_EQ(kept.size(), 2u);
  EXPECT_FLOAT_EQ(kept[0].score, 0.9f);  // sorted, best first
  EXPECT_FLOAT_EQ(kept[1].score, 0.3f);
}

TEST(Nms, KeepsOverlappingBoxesOfDifferentClasses) {
  const std::vector<vbb::Detection> kept =
      vbb::nms({box(0, 0, 10, 10, 0.9f, 0), box(0, 0, 10, 10, 0.8f, 2)}, 0.45f);
  EXPECT_EQ(kept.size(), 2u);
}

TEST(Nms, RemovesABoxOnlyAboveTheThreshold) {
  // An IoU of 1/3: the second box is kept at a threshold of 0.5 and removed at 0.3.
  const std::vector<vbb::Detection> pair = {box(0, 0, 10, 10, 0.9f), box(5, 0, 15, 10, 0.8f)};
  EXPECT_EQ(vbb::nms(pair, 0.5f).size(), 2u);
  EXPECT_EQ(vbb::nms(pair, 0.3f).size(), 1u);
}

TEST(Nms, LetsNoRemovedBoxRemoveAnother) {
  // Both A and C are overlapped by B (IoU 0.54 each), but A and C hardly overlap (0.25). B is
  // removed by A, so C, which was only overlapped by B, is kept.
  const std::vector<vbb::Detection> kept =
      vbb::nms({box(0, 0, 10, 10, 0.9f), box(3, 0, 13, 10, 0.8f), box(6, 0, 16, 10, 0.7f)}, 0.45f);
  ASSERT_EQ(kept.size(), 2u);
  EXPECT_FLOAT_EQ(kept[0].x1, 0.0f);
  EXPECT_FLOAT_EQ(kept[1].x1, 6.0f);
}

TEST(Nms, HandlesNoBoxes) { EXPECT_TRUE(vbb::nms({}, 0.45f).empty()); }

TEST(DecodeYolox, DecodesTheWorkedExample) {
  vbb::ModelOutput out = empty_output();
  write_example(out);
  const std::vector<vbb::Detection> dets = vbb::decode_yolox(out, {416, 416}, 0.3f);
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_NEAR(dets[0].x1, 68.0f, 1e-4f);
  EXPECT_NEAR(dets[0].y1, 130.0f, 1e-4f);
  EXPECT_NEAR(dets[0].x2, 100.0f, 1e-4f);
  EXPECT_NEAR(dets[0].y2, 194.0f, 1e-4f);
  EXPECT_FLOAT_EQ(dets[0].score, 0.9f * 0.8f);
  EXPECT_EQ(dets[0].cls, 0);
}

TEST(DecodeYolox, TakesTheStridesInOrder) {
  // The first row of each stride's grid is at 0, 52 x 52 and 52 x 52 + 26 x 26.
  vbb::ModelOutput out = empty_output();
  for (const std::size_t index : {std::size_t{0}, std::size_t{2704}, std::size_t{2704 + 676}}) {
    row(out, index)[4] = 1.0f;
    row(out, index)[5] = 1.0f;
  }
  const std::vector<vbb::Detection> dets = vbb::decode_yolox(out, {416, 416}, 0.5f);
  ASSERT_EQ(dets.size(), 3u);
  // With w = h = 0, each box is one stride wide, because e^0 = 1.
  EXPECT_FLOAT_EQ(dets[0].x2 - dets[0].x1, 8.0f);
  EXPECT_FLOAT_EQ(dets[1].x2 - dets[1].x1, 16.0f);
  EXPECT_FLOAT_EQ(dets[2].x2 - dets[2].x1, 32.0f);
}

TEST(DecodeYolox, PicksTheBestClassAndKeepsScoresAtTheThreshold) {
  vbb::ModelOutput out = empty_output();
  float* a = row(out, 100);
  a[4] = 0.5f;
  a[5 + 3] = 0.4f;
  a[5 + 16] = 0.9f;  // a dog: score 0.45
  float* b = row(out, 200);
  b[4] = 0.5f;
  b[5 + 1] = 0.5f;  // score 0.25, below a threshold of 0.3
  const std::vector<vbb::Detection> dets = vbb::decode_yolox(out, {416, 416}, 0.3f);
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_EQ(dets[0].cls, 16);
  EXPECT_FLOAT_EQ(dets[0].score, 0.45f);
  // A score equal to the threshold is kept, as in YOLOX.
  EXPECT_EQ(vbb::decode_yolox(out, {416, 416}, 0.25f).size(), 2u);
}

TEST(DecodeYolox, SkipsRowsEarlyWithoutChangingTheResult) {
  // Rows whose objectness is below the threshold are skipped early. On random rows, the result
  // must be exactly that of decoding every row and filtering afterwards.
  std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed): a fixed seed, for repeatability
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  vbb::ModelOutput out = empty_output();
  for (float& v : out.data) v = unit(rng);
  const std::vector<vbb::Detection> all = vbb::decode_yolox(out, {416, 416}, 0.0f);
  ASSERT_EQ(all.size(), kRows);
  for (const float thr : {0.1f, 0.3f, 0.6f}) {
    std::vector<vbb::Detection> expected;
    for (const vbb::Detection& d : all) {
      if (d.score >= thr) expected.push_back(d);
    }
    const std::vector<vbb::Detection> got = vbb::decode_yolox(out, {416, 416}, thr);
    ASSERT_EQ(got.size(), expected.size()) << "threshold " << thr;
    for (std::size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(got[i].cls, expected[i].cls);
      EXPECT_EQ(got[i].score, expected[i].score);
      EXPECT_EQ(got[i].x1, expected[i].x1);
      EXPECT_EQ(got[i].y2, expected[i].y2);
    }
  }
}

TEST(DecodeYolox, DropsNanScores) {
  vbb::ModelOutput out = empty_output();
  row(out, 5)[4] = std::nanf("");
  row(out, 5)[5] = 1.0f;
  EXPECT_TRUE(vbb::decode_yolox(out, {416, 416}, 0.3f).empty());
}

TEST(DecodeYolox, RejectsAnOutputOfTheWrongShape) {
  vbb::ModelOutput out = empty_output();
  EXPECT_THROW((void)vbb::decode_yolox(out, {640, 640}, 0.3f), std::invalid_argument);
  out.shape = {1, static_cast<std::int64_t>(kRows)};
  EXPECT_THROW((void)vbb::decode_yolox(out, {416, 416}, 0.3f), std::invalid_argument);
}

TEST(Unletterbox, UndoesTheScaleAndClipsToTheFrame) {
  // A 1920x1080 frame letterboxed into 416x416, at a scale of 416 / 1920.
  const vbb::Letterbox g = vbb::letterbox_geometry({1920, 1080}, {416, 416});
  std::vector<vbb::Detection> dets = {box(68, 130, 100, 194), box(-10, 200, 420, 240)};
  vbb::unletterbox(dets, g, {1920, 1080});
  const float k = 1920.0f / 416.0f;
  EXPECT_NEAR(dets[0].x1, 68 * k, 1e-3f);  // about 314
  EXPECT_NEAR(dets[0].y2, 194 * k, 1e-3f);
  // The second box reached past the frame, so it's clipped to the frame's edges.
  EXPECT_FLOAT_EQ(dets[1].x1, 0.0f);
  EXPECT_FLOAT_EQ(dets[1].x2, 1920.0f);
  EXPECT_FLOAT_EQ(dets[1].y2, 1080.0f);
}

TEST(Postprocess, DecodesSuppressesAndMapsBack) {
  // The same person is seen by two neighbouring cells; only the better box is kept, in frame
  // coordinates.
  vbb::ModelOutput out = empty_output();
  write_example(out);
  write_example(out, 20 * 52 + 11, -0.5f, 0.7f);  // the same box, from the cell to the right
  const vbb::Letterbox g = vbb::letterbox_geometry({1920, 1080}, {416, 416});
  const std::vector<vbb::Detection> dets = vbb::postprocess(out, {416, 416}, g, {1920, 1080});
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_FLOAT_EQ(dets[0].score, 0.9f * 0.8f);
  EXPECT_NEAR(dets[0].x1, 68.0f * 1920.0f / 416.0f, 1e-2f);
  EXPECT_NEAR(dets[0].y1, 130.0f * 1920.0f / 416.0f, 1e-2f);
}
