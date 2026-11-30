#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "vbb/pipeline.hpp"
#include "vbb/powermetrics.hpp"

namespace vbb {

// With --power-log, vbb waits, idle, before the model is loaded, so that the chip's idle power can
// be measured; the first kIdleSettleSeconds of the wait aren't used. Over the 126 runs of
// docs/results.md, the chip's power was found to be raised from about 0.5 to 1.5 s after vbb was
// started (and again from 3 to 4 s), though vbb itself only waited; of 0 to 3 s, the runs' energies
// agreed best with one another, and with vbb's own energy on the CPU, with 2 s left out.
inline constexpr double kIdleSettleSeconds = 2.0;

// The chip's power during a run, from a log written by powermetrics (--power-log): its average
// while vbb was idle, just before the model was loaded, and while the timed frames were run.
struct ChipPower {
  bool known = false;
  std::string log;                // the log's path
  double idle_from_unix_s = 0.0;  // the time for which vbb waited, idle, in seconds since 1970
  double idle_to_unix_s = 0.0;
  AveragePower idle;
  AveragePower run;
  double uncertainty_s = 0.0;  // how far the log's times may be off
};

// The chip's power from `log`, over the idle time and the time of the timed frames (`run_from` to
// `run_to`). The idle time is vbb's wait, from `idle_from` to `idle_to`, less its first
// kIdleSettleSeconds. The power is known only if the log covers nine tenths of each, which it
// doesn't when powermetrics wasn't running throughout, or if the wait was too short to be used.
// The log's path isn't set.
[[nodiscard]] ChipPower chip_power(const PowerLog& log, double idle_from, double idle_to,
                                   double run_from, double run_to);

// The energy per frame above the idle power, in millijoules, for the CPU, the GPU and the Neural
// Engine: (the run's power - the idle power) x the time of the timed frames / their number. All
// are 0 if the power isn't known.
struct ChipEnergy {
  double cpu_mj = 0.0;
  double gpu_mj = 0.0;
  double ane_mj = 0.0;
  [[nodiscard]] double total_mj() const { return cpu_mj + gpu_mj + ane_mj; }
};
[[nodiscard]] ChipEnergy energy_per_frame(const ChipPower& chip, double seconds,
                                          std::size_t frames);
[[nodiscard]] ChipEnergy energy_per_frame(const ChipPower& chip, const RunResult& result);

// The usual statistics of a list of times; all are 0 for an empty list.
struct Summary {
  double p50 = 0.0;
  double p95 = 0.0;
  double mean = 0.0;
  double min = 0.0;
  double max = 0.0;
};
[[nodiscard]] Summary summarize(std::span<const double> ms);

// What a run was made of, as it's recorded in the report.
struct RunInfo {
  std::string vbb_version;
  std::string video;
  int width = 0;
  int height = 0;
  double fps = 0.0;
  std::string decoder;
  std::string model;
  std::string backend;
  std::string backend_notes;  // Backend::notes(), such as how much of the model is run by Core ML
  int threads = 0;  // Backend::cpu_threads(): 0 for an engine to which no thread count is given
  std::array<std::int64_t, 4> input_shape{};
  double load_ms = 0.0;
  std::string pipeline;         // "threaded" or "sequential"
  int queue = 0;                // the capacity of each queue, for the threaded pipeline
  std::string prepare = "cpu";  // where the frames were prepared for the model: "cpu" or "gpu"
  ChipPower chip;               // from --power-log
};

// `text` as a JSON string, with its quotes, and with quotes, backslashes and control characters
// escaped.
[[nodiscard]] std::string json_string(std::string_view text);

// The run as one JSON document: its settings, the cold start, the summary and every frame's time
// for each stage, the energy, and the number of boxes found in each frame.
[[nodiscard]] std::string to_json(const RunInfo& info, const RunResult& result);

// to_json() is written to `path`, whose folder is created if needed. std::runtime_error is thrown
// if the file can't be written.
void write_json(const std::filesystem::path& path, const RunInfo& info, const RunResult& result);

}  // namespace vbb
