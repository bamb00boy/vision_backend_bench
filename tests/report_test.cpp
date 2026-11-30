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

// The chip's power while idle and while the model is run, as read from a powermetrics log.
vbb::ChipPower example_chip() {
  return {.known = true,
          .log = "results/raw/powermetrics.txt",
          .idle = {.cpu_w = 0.5, .gpu_w = 0.1, .ane_w = 0.0, .covered_s = 5.0},
          .run = {.cpu_w = 2.5, .gpu_w = 3.1, .ane_w = 1.0, .covered_s = 0.25},
          .uncertainty_s = 0.02};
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
          R"("throughput": {"wall_ms": 100.0000, "fps": 20.000, )",
          R"("read": {"p50": 1.0000, "p95": 1.0000, "mean": 1.5000, "min": 1.0000, "max": 2.0000)",
          R"("latency": {)",
          R"("per_frame": [1.0000, 2.0000])",
          R"("detections_per_frame": [1, 0])",
      }) {
    EXPECT_NE(json.find(part), std::string::npos) << "missing: " << part << "\nin:\n" << json;
  }
}

// Samples of 100 ms from 1000 s to 1010 s: the CPU at 9 W until 1002 s, as when vbb has just
// started, at 0.5 W until 1005 s, then at 2.5 W. Those after 1005 s were aligned less closely.
vbb::PowerLog example_log() {
  vbb::PowerLog log;
  for (int i = 1; i <= 100; ++i) {
    log.samples.push_back({.end_unix_s = 1000.0 + (0.1 * i),
                           .seconds = 0.1,
                           .cpu_w = i <= 20   ? 9.0
                                    : i <= 50 ? 0.5
                                              : 2.5,
                           .gpu_w = 0.25,
                           .ane_w = 0.0,
                           .uncertainty_s = i <= 50 ? 0.0002 : 0.0005});
  }
  return log;
}

TEST(ChipPower, IsKnownOnlyWhenTheLogCoversTheIdleTimeAndTheRun) {
  const vbb::PowerLog log = example_log();
  const vbb::ChipPower chip = vbb::chip_power(log, 1000.0, 1005.0, 1006.0, 1009.0);
  EXPECT_TRUE(chip.known);
  EXPECT_EQ(chip.idle_from_unix_s, 1000.0);
  EXPECT_EQ(chip.idle_to_unix_s, 1005.0);
  // The first 2 s of the wait aren't used.
  EXPECT_NEAR(chip.idle.cpu_w, 0.5, 1e-9);
  EXPECT_NEAR(chip.idle.covered_s, 5.0 - vbb::kIdleSettleSeconds, 1e-9);
  EXPECT_NEAR(chip.run.cpu_w, 2.5, 1e-9);
  EXPECT_NEAR(chip.run.gpu_w, 0.25, 1e-9);
  EXPECT_EQ(chip.uncertainty_s, 0.0005);  // the largest of the samples' that were used
  // The log ends 2 s before the run does; it starts after most of the idle time; there was no
  // idle time; the wait was too short to be used.
  EXPECT_FALSE(vbb::chip_power(log, 1000.0, 1005.0, 1006.0, 1012.0).known);
  EXPECT_FALSE(vbb::chip_power(log, 995.0, 1000.5, 1006.0, 1009.0).known);
  EXPECT_FALSE(vbb::chip_power(log, 0.0, 0.0, 1006.0, 1009.0).known);
  EXPECT_FALSE(vbb::chip_power(log, 1003.0, 1005.0, 1006.0, 1009.0).known);
}

TEST(EnergyPerFrame, IsThePowerAboveIdleTimesTheTimeOfAFrame) {
  vbb::ChipPower chip = example_chip();
  vbb::RunResult r = example_result();
  r.start_unix_s = 1'764'000'000.0;
  r.end_unix_s = 1'764'000'000.25;  // 2 frames in 0.25 s: 125 ms a frame
  const vbb::ChipEnergy e = vbb::energy_per_frame(chip, r);
  EXPECT_NEAR(e.cpu_mj, 250.0, 1e-9);  // (2.5 - 0.5) W x 125 ms
  EXPECT_NEAR(e.gpu_mj, 375.0, 1e-9);
  EXPECT_NEAR(e.ane_mj, 125.0, 1e-9);
  EXPECT_NEAR(e.total_mj(), 750.0, 1e-9);
  // Nothing is made up when the power or the run's times aren't known.
  r.end_unix_s = r.start_unix_s;
  EXPECT_EQ(vbb::energy_per_frame(chip, r).total_mj(), 0.0);
  r.end_unix_s = 1'764'000'000.25;
  chip.known = false;
  EXPECT_EQ(vbb::energy_per_frame(chip, r).total_mj(), 0.0);
}

TEST(ToJson, HoldsTheEnergyOrSaysItIsntKnown) {
  vbb::RunInfo info = example_info();
  vbb::RunResult r = example_result();
  std::string json = vbb::to_json(info, r);
  EXPECT_TRUE(balanced(json)) << json;
  EXPECT_NE(json.find(R"("energy": {"process": {"known": false, )"), std::string::npos) << json;
  EXPECT_NE(json.find(R"("chip": {"known": false}})"), std::string::npos) << json;
  // When the idle time was measured, it's kept even if the log couldn't be read.
  info.chip.idle_from_unix_s = 1'763'999'990.0;
  info.chip.idle_to_unix_s = 1'763'999'995.0;
  json = vbb::to_json(info, r);
  EXPECT_NE(json.find(R"("chip": {"known": false, "idle_from_unix_s": 1763999990.000, )"
                      R"("idle_to_unix_s": 1763999995.000}})"),
            std::string::npos)
      << json;

  r.energy_known = true;
  r.cpu_energy_j = 0.5;  // over 2 frames
  r.start_unix_s = 1'764'000'000.0;
  r.end_unix_s = 1'764'000'000.25;
  info.chip = example_chip();
  json = vbb::to_json(info, r);
  EXPECT_TRUE(balanced(json)) << json;
  for (
      const char* part : {
          R"("start_unix_s": 1764000000.000, "end_unix_s": 1764000000.250})",
          R"("process": {"known": true, "cpu_j": 0.5000, "cpu_mj_per_frame": 250.0000})",
          R"("chip": {"known": true, "log": "results/raw/powermetrics.txt", "uncertainty_s": 0.0200)",
          R"("idle_w": {"cpu": 0.5000, "gpu": 0.1000, "ane": 0.0000, "covered_s": 5.0000})",
          R"("run_w": {"cpu": 2.5000, "gpu": 3.1000, "ane": 1.0000, "covered_s": 0.2500})",
          R"("mj_per_frame_above_idle": {"cpu": 250.0000, "gpu": 375.0000, "ane": 125.0000, "total": 750.0000}}})",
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
