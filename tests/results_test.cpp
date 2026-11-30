#include "vbb/results.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "vbb/json.hpp"
#include "vbb/report.hpp"

namespace {

// The settings of an example run, made into a report by to_json() and read back.
struct Example {
  std::string pipeline = "threaded";
  std::string backend = "ort-cpu";
  int threads = 2;
  std::string prepare = "cpu";
  std::string model = "yolox_nano.onnx";
  double fps = 60.0;
  double load_ms = 100.0;
  double inference_ms = 5.0;
  bool chip = true;
  double run_cpu_w = 2.5;   // 2 W above the idle power
  double run_gpu_w = 0.25;  // the same as the idle power
};

vbb::RunResult result_of(const Example& e) {
  vbb::RunResult r;
  r.first_run_ms = 10.0;
  r.wall_ms = 2000.0 / e.fps;  // for 2 frames
  r.ms.read = {0.5, 0.75};
  r.ms.letterbox = {0.25, 0.5};
  r.ms.convert = {0.07, 0.14};
  r.ms.inference = {e.inference_ms, e.inference_ms * 2};
  r.ms.postprocess = {0.12, 0.25};
  r.ms.latency = {10.0, 20.0};
  r.energy_known = true;
  r.cpu_energy_j = 0.01;  // 5 mJ a frame
  r.start_unix_s = 1'764'000'000.0;
  r.end_unix_s = 1'764'000'000.25;  // 125 ms a frame
  return r;
}

std::string report_of(const Example& e) {
  vbb::RunInfo info;
  info.backend = e.backend;
  info.threads = e.threads;
  info.model = "models/" + e.model;
  info.input_shape = {1, 3, 416, 416};
  info.pipeline = e.pipeline;
  info.queue = 4;
  info.prepare = e.prepare;
  info.load_ms = e.load_ms;
  if (e.chip) {
    info.chip = {
        .known = true,
        .log = "results/raw/powermetrics.txt",
        .idle = {.cpu_w = 0.5, .gpu_w = 0.25, .ane_w = 0.0, .covered_s = 5.0},
        .run = {.cpu_w = e.run_cpu_w, .gpu_w = e.run_gpu_w, .ane_w = 1.0, .covered_s = 0.25},
        .uncertainty_s = 0.02};
  }
  return vbb::to_json(info, result_of(e));
}

vbb::RunRecord record(const Example& e) { return vbb::run_record(vbb::json::parse(report_of(e))); }

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

}  // namespace

TEST(RunRecord, HoldsTheFiguresOfAReport) {
  const Example e{.backend = "coreml-ane", .threads = 0, .model = "yolox_nano_nn.mlmodel"};
  const vbb::RunRecord r = record(e);
  EXPECT_EQ(r.pipeline, "threaded");
  EXPECT_EQ(r.queue, 4);
  EXPECT_EQ(r.backend, "coreml-ane");
  EXPECT_EQ(r.threads, 0);
  EXPECT_EQ(r.prepare, "cpu");
  EXPECT_EQ(r.model, "yolox_nano_nn.mlmodel");  // without its folder
  EXPECT_DOUBLE_EQ(r.load_ms, 100.0);
  EXPECT_DOUBLE_EQ(r.first_run_ms, 10.0);
  EXPECT_DOUBLE_EQ(r.fps, 60.0);
  const vbb::RunResult result = result_of(e);
  const std::array<const std::vector<double>*, vbb::kStageNames.size()> stages = {
      &result.ms.read,      &result.ms.letterbox,   &result.ms.convert,
      &result.ms.inference, &result.ms.postprocess, &result.ms.latency};
  for (std::size_t i = 0; i < vbb::kStageNames.size(); ++i) {
    const vbb::Summary s = vbb::summarize(*stages[i]);
    EXPECT_DOUBLE_EQ(r.p50_ms.at(i), s.p50) << vbb::kStageNames.at(i);
    EXPECT_DOUBLE_EQ(r.p95_ms.at(i), s.p95) << vbb::kStageNames.at(i);
  }
  EXPECT_DOUBLE_EQ(r.process_mj, 5.0);
  EXPECT_DOUBLE_EQ(r.idle_w, 0.75);
  EXPECT_NEAR(r.cpu_mj, 250.0, 1e-9);  // 2 W x 125 ms
  EXPECT_NEAR(r.gpu_mj, 0.0, 1e-9);
  EXPECT_NEAR(r.ane_mj, 125.0, 1e-9);
  EXPECT_NEAR(r.total_mj, 375.0, 1e-9);
}

TEST(RunRecord, LeavesWhatIsntKnownAsNaN) {
  const vbb::RunRecord r = record({.chip = false});
  EXPECT_DOUBLE_EQ(r.process_mj, 5.0);
  EXPECT_TRUE(std::isnan(r.idle_w));
  EXPECT_TRUE(std::isnan(r.total_mj));

  // A report from before the energy and the frames' preparation were recorded.
  const vbb::RunRecord old = vbb::run_record(vbb::json::parse(R"({
    "backend": {"name": "ort-cpu", "threads": 2}, "model": {"path": "m.onnx"},
    "pipeline": {"mode": "sequential", "queue": 4},
    "cold_start_ms": {"load": 1, "first_run": 2}, "throughput": {"fps": 3}, "frames": {"timed": 600},
    "stages_ms": {"read": {"p50": 1, "p95": 2}, "letterbox": {"p50": 1, "p95": 2},
                  "convert": {"p50": 1, "p95": 2}, "inference": {"p50": 1, "p95": 2},
                  "postprocess": {"p50": 1, "p95": 2}, "latency": {"p50": 1, "p95": 2}}})"));
  EXPECT_EQ(old.prepare, "cpu");
  EXPECT_TRUE(std::isnan(old.process_mj));
  EXPECT_TRUE(std::isnan(old.total_mj));
  EXPECT_THROW((void)vbb::run_record(vbb::json::parse(R"({"backend": {}})")), std::runtime_error);
}

TEST(UsePowerLog, WorksOutTheChipsEnergyAgainFromTheLog) {
  // A run whose log couldn't be read when it ended, so that only its times were recorded.
  vbb::RunInfo info;
  info.backend = "mpsgraph";
  info.model = "models/yolox_nano.onnx";
  info.pipeline = "threaded";
  info.queue = 4;
  info.chip.idle_from_unix_s = 1000.0;
  info.chip.idle_to_unix_s = 1005.0;
  vbb::RunResult result = result_of({});
  result.start_unix_s = 1006.0;
  result.end_unix_s = 1006.25;  // 2 frames: 125 ms a frame
  vbb::RunRecord r = vbb::run_record(vbb::json::parse(vbb::to_json(info, result)));
  EXPECT_EQ(r.frames, 2U);
  EXPECT_EQ(r.start_unix_s, 1006.0);
  EXPECT_EQ(r.end_unix_s, 1006.25);
  EXPECT_EQ(r.idle_from_unix_s, 1000.0);
  EXPECT_EQ(r.idle_to_unix_s, 1005.0);
  EXPECT_TRUE(std::isnan(r.total_mj));

  // Samples of 100 ms from 1000 s to 1010 s: the CPU at 0.5 W until 1005 s, then at 2.5 W.
  vbb::PowerLog log;
  for (int i = 1; i <= 100; ++i) {
    log.samples.push_back({.end_unix_s = 1000.0 + (0.1 * i),
                           .seconds = 0.1,
                           .cpu_w = i <= 50 ? 0.5 : 2.5,
                           .gpu_w = 0.25,
                           .ane_w = 0.0});
  }
  EXPECT_TRUE(vbb::use_power_log(r, log));
  EXPECT_NEAR(r.idle_w, 0.75, 1e-9);
  EXPECT_NEAR(r.cpu_mj, 250.0, 1e-6);  // 2 W above idle x 125 ms
  EXPECT_NEAR(r.gpu_mj, 0.0, 1e-6);
  EXPECT_NEAR(r.ane_mj, 0.0, 1e-6);
  EXPECT_NEAR(r.total_mj, 250.0, 1e-6);

  // A run after the log's end, and one made without --power-log, are left without the chip's
  // figures, even those of their reports.
  vbb::RunRecord late = r;
  late.start_unix_s = 1020.0;
  late.end_unix_s = 1021.0;
  EXPECT_FALSE(vbb::use_power_log(late, log));
  EXPECT_TRUE(std::isnan(late.total_mj));
  vbb::RunRecord without = record({});
  EXPECT_FALSE(std::isnan(without.total_mj));
  EXPECT_FALSE(vbb::use_power_log(without, log));
  EXPECT_TRUE(std::isnan(without.total_mj));
}

TEST(ResultsMarkdown, GivesTheMedianOfEachSetupsRunsInTheOrderFound) {
  const Example b{.backend = "mpsgraph", .threads = 0, .fps = 170.0};
  const std::vector<vbb::RunRecord> runs = {
      record({.fps = 50.0, .load_ms = 120.0, .run_cpu_w = 2.5}),
      record(b),
      record({.fps = 60.0, .load_ms = 100.0, .inference_ms = 6.0, .run_cpu_w = 4.5}),
      record({.fps = 55.0, .load_ms = 140.0, .inference_ms = 7.0, .run_cpu_w = 3.5}),
  };
  const std::string md = vbb::results_markdown(runs);
  SCOPED_TRACE(md);
  EXPECT_TRUE(contains(md, "## Threaded pipeline, queues of 4 frames\n"));
  // The median of each figure, and the range of the throughput.
  const std::string ort = "| `ort-cpu` | `yolox_nano.onnx` |";
  const std::string mps = "| `mpsgraph` | `yolox_nano.onnx` |";
  EXPECT_TRUE(contains(md, ort + " 3 | 120.0 | 10.0 | 55.0 | 50.0–60.0 |\n"));
  EXPECT_TRUE(contains(md, mps + " 1 | 100.0 | 10.0 | 170.0 | 170.0–170.0 |\n"));
  EXPECT_LT(md.find(ort), md.find(mps));
  // The stages: the median of the runs' p50s (5, 6, 7) and of their p95s.
  EXPECT_TRUE(contains(md, ort + " 0.50 / 0.50 | 0.25 / 0.25 | 0.07 / 0.07 | 6.00 / 6.00 |"));
  // The energy: (2, 4 and 3 W above idle) x 125 ms, and 125 mJ on the Neural Engine.
  EXPECT_TRUE(
      contains(md, ort + " 0.75 | 375.00 | 0.00 | 125.00 | 500.00 | 375.00–625.00 | 5.00 |"));
}

TEST(ResultsMarkdown, KeepsThePipelinesAndTheSettingsApart) {
  const std::vector<vbb::RunRecord> runs = {
      record({.pipeline = "sequential", .fps = 40.0}),
      record({.fps = 50.0}),
      record({.threads = 6, .fps = 70.0}),
      record({.prepare = "gpu", .fps = 30.0}),
      record({.pipeline = "sequential", .fps = 44.0}),
  };
  const std::string md = vbb::results_markdown(runs);
  SCOPED_TRACE(md);
  // The threaded pipeline is given first, though a sequential run was found first.
  EXPECT_LT(md.find("## Threaded pipeline, queues of 4 frames\n"),
            md.find("## Sequential pipeline\n"));
  EXPECT_TRUE(
      contains(md, "| `ort-cpu` | `yolox_nano.onnx` | 2 | 100.0 | 10.0 | 42.0 | 40.0–44.0 |"));
  EXPECT_TRUE(contains(md, "| `ort-cpu` | `yolox_nano.onnx` | 1 | 100.0 | 10.0 | 50.0 |"));
  EXPECT_TRUE(contains(md, "| `ort-cpu`, 6 threads | `yolox_nano.onnx` | 1 |"));
  EXPECT_TRUE(contains(md, "| `ort-cpu`, `--prepare gpu` | `yolox_nano.onnx` | 1 |"));
}

TEST(ResultsMarkdown, WritesAFigureRoundedToZeroWithoutItsSign) {
  // The GPU's power during the run a hair below its idle power: -0.00125 mJ, which is written as
  // 0.00, not -0.00. A figure that isn't rounded to zero keeps its sign.
  const std::string md = vbb::results_markdown(std::vector<vbb::RunRecord>{
      record({.run_gpu_w = 0.24999}), record({.backend = "mlx-gpu", .run_gpu_w = 0.2})});
  SCOPED_TRACE(md);
  EXPECT_TRUE(contains(md, "| `ort-cpu` | `yolox_nano.onnx` | 0.75 | 250.00 | 0.00 | 125.00 |"));
  EXPECT_TRUE(contains(md, "| `mlx-gpu` | `yolox_nano.onnx` | 0.75 | 250.00 | -6.25 | 125.00 |"));
  EXPECT_FALSE(contains(md, "-0.00"));
}

TEST(ResultsMarkdown, LeavesOutTheEnergyWhenNoneIsKnown) {
  vbb::RunRecord r = record({.chip = false});
  r.process_mj = vbb::RunRecord::kUnknown;
  const std::string md = vbb::results_markdown(std::vector<vbb::RunRecord>{r});
  EXPECT_FALSE(contains(md, "energy")) << md;
  EXPECT_TRUE(contains(md, "| `ort-cpu` | `yolox_nano.onnx` | 1 |")) << md;
  EXPECT_TRUE(vbb::results_markdown({}).empty());
}
