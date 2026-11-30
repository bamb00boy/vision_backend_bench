#pragma once
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <string_view>

#include "vbb/json.hpp"
#include "vbb/powermetrics.hpp"

// The runs recorded in vbb's reports (--json) are summarised here as Markdown tables, as they are
// printed by vbb-results: one row for each setup, with the medians of its runs.
namespace vbb {

inline constexpr std::array<std::string_view, 6> kStageNames = {
    "read", "letterbox", "convert", "inference", "postprocess", "latency"};

// What is taken from one report. A figure that isn't known, such as the chip's energy when no
// powermetrics log was given, is a NaN.
struct RunRecord {
  // The setup, by which the runs are grouped.
  std::string pipeline;  // "threaded" or "sequential"
  int queue = 0;
  std::string backend;
  int threads = 0;
  std::string prepare;  // "cpu" or "gpu"
  std::string model;    // the model's file name, without its folders

  double load_ms = 0.0;
  double first_run_ms = 0.0;
  double fps = 0.0;
  std::array<double, kStageNames.size()> p50_ms{};  // for each of kStageNames
  std::array<double, kStageNames.size()> p95_ms{};

  static constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();
  double process_mj = kUnknown;  // vbb's own energy on the CPU, per frame
  double idle_w = kUnknown;      // the chip's idle power: CPU, GPU and Neural Engine together
  double cpu_mj = kUnknown;      // the chip's energy per frame, above the idle power
  double gpu_mj = kUnknown;
  double ane_mj = kUnknown;
  double total_mj = kUnknown;

  // When the timed frames were run, and when vbb was idle before (with --power-log), in seconds
  // since 1970, by which the chip's energy can be worked out again from powermetrics' log.
  std::size_t frames = 0;
  double start_unix_s = kUnknown;
  double end_unix_s = kUnknown;
  double idle_from_unix_s = kUnknown;
  double idle_to_unix_s = kUnknown;
};

// The record of a report as it's written by to_json(); std::runtime_error is thrown if a figure
// is missing. The energy, the times and the frames' preparation, which were added to the report
// later, may be left out (the preparation is then taken to be on the CPU).
[[nodiscard]] RunRecord run_record(const json::Value& report);

// The chip's figures of `run` are worked out again from `log`, which may be more complete than it
// was when the run ended, or read better by a later vbb. If the log doesn't cover the run and its
// idle time, or they weren't recorded, they're set to NaN and false is returned.
bool use_power_log(RunRecord& run, const PowerLog& log);

// Markdown tables of the runs: for each pipeline (and size of its queues), a table of the speed,
// one of the stages' times and one of the energy, with a row for each setup, in the order in which
// the setups are first found. The threaded pipeline is given first. Each figure is the median of
// the setup's runs.
[[nodiscard]] std::string results_markdown(std::span<const RunRecord> runs);

}  // namespace vbb
