#include "vbb/report.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

// true if the brackets and braces of `json` are balanced outside its strings: a quick check that
// the document isn't cut short or malformed.
bool balanced(const std::string& json) {
  int braces = 0;
  int brackets = 0;
  bool in_string = false;
  for (std::size_t i = 0; i < json.size(); ++i) {
    const char c = json[i];
    if (in_string) {
      if (c == '\\') ++i;  // the escaped character is skipped
      if (c == '"') in_string = false;
      continue;
    }
    if (c == '"') in_string = true;
    braces += (c == '{') - (c == '}');
    brackets += (c == '[') - (c == ']');
    if (braces < 0 || brackets < 0) return false;
  }
  return braces == 0 && brackets == 0 && !in_string;
}

vbb::RunInfo example_info() {
  vbb::RunInfo info;
  info.vbb_version = "0.1";
  info.video = "samples/clip.mp4";
  info.width = 1920;
  info.height = 1080;
  info.fps = 30.0;
  info.decoder = "FFMPEG";
  info.model = "models/yolox_nano.onnx";
  info.backend = "ort-coreml-ane";
  info.backend_notes = "359 of the 362 nodes are run by Core ML";
  info.threads = 2;
  info.input_shape = {1, 3, 416, 416};
  info.load_ms = 40.0;
  info.pipeline = "threaded";
  info.queue = 4;
  info.prepare = "gpu";
  return info;
}

vbb::RunResult example_result() {
  vbb::RunResult r;
  r.warmup = 30;
  r.loops = 1;
  r.first_run_ms = 25.5;
  r.wall_ms = 100.0;  // 2 frames in 100 ms: 20 frames per second
  for (std::vector<double>* stage : {&r.ms.read, &r.ms.letterbox, &r.ms.convert, &r.ms.inference,
                                     &r.ms.postprocess, &r.ms.latency}) {
    *stage = {1.0, 2.0};
  }
  r.detections = {{vbb::Detection{.x1 = 0, .y1 = 0, .x2 = 10, .y2 = 10, .score = 0.9f, .cls = 0}},
                  {}};
  return r;
}

}  // namespace

TEST(Summarize, GivesThePercentilesMeanAndRange) {
  const vbb::Summary s = vbb::summarize(std::vector<double>{4, 1, 100, 3, 2});
  EXPECT_DOUBLE_EQ(s.p50, 3.0);
  EXPECT_DOUBLE_EQ(s.p95, 4.0);  // the value at floor(0.95 x 4) = 3 of [1, 2, 3, 4, 100]
  EXPECT_DOUBLE_EQ(s.mean, 22.0);
  EXPECT_DOUBLE_EQ(s.min, 1.0);
  EXPECT_DOUBLE_EQ(s.max, 100.0);
}

TEST(Summarize, IsZeroForNoValues) {
  const vbb::Summary s = vbb::summarize({});
  EXPECT_EQ(s.p50, 0.0);
  EXPECT_EQ(s.max, 0.0);
}

TEST(JsonString, EscapesQuotesBackslashesAndControlCharacters) {
  EXPECT_EQ(vbb::json_string("plain"), "\"plain\"");
  EXPECT_EQ(vbb::json_string("a\"b\\c\nd\te\x01"), "\"a\\\"b\\\\c\\nd\\te\\u0001\"");
}

TEST(ToJson, HoldsTheSettingsAndEveryStage) {
  const std::string json = vbb::to_json(example_info(), example_result());
  EXPECT_TRUE(balanced(json)) << json;
  for (
      const char* part : {
          R"("video": {"path": "samples/clip.mp4", "width": 1920, "height": 1080, "fps": 30.000)",
          R"("input_shape": [1, 3, 416, 416])",
          R"("backend": {"name": "ort-coreml-ane", "threads": 2, "notes": "359 of the 362 nodes are run by Core ML"})",
          R"("pipeline": {"mode": "threaded", "queue": 4, "prepare": "gpu"})",
          R"("cold_start_ms": {"load": 40.0000, "first_run": 25.5000})",
          R"("frames": {"timed": 2, "warmup": 30, "loops": 1})",
          R"("throughput": {"wall_ms": 100.0000, "fps": 20.000})",
          R"("read": {"p50": 1.0000, "p95": 1.0000, "mean": 1.5000, "min": 1.0000, "max": 2.0000)",
          R"("latency": {)",
          R"("per_frame": [1.0000, 2.0000])",
          R"("detections_per_frame": [1, 0])",
      }) {
    EXPECT_NE(json.find(part), std::string::npos) << "missing: " << part << "\nin:\n" << json;
  }
}

TEST(WriteJson, CreatesTheFolderAndThrowsWhenItCant) {
  const std::filesystem::path dir = std::filesystem::path(VBB_TEST_OUTPUT_DIR) / "report_test";
  std::filesystem::remove_all(dir);
  const std::filesystem::path file = dir / "sub" / "run.json";
  vbb::write_json(file, example_info(), example_result());
  EXPECT_TRUE(std::filesystem::exists(file));
  // A folder can't be written as a file.
  EXPECT_THROW(vbb::write_json(dir / "sub", example_info(), example_result()), std::runtime_error);
}
