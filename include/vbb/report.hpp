#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "vbb/pipeline.hpp"

namespace vbb {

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
};

// `text` as a JSON string, with its quotes, and with quotes, backslashes and control characters
// escaped.
[[nodiscard]] std::string json_string(std::string_view text);

// The run as one JSON document: its settings, the cold start, the summary and every frame's time
// for each stage, and the number of boxes found in each frame.
[[nodiscard]] std::string to_json(const RunInfo& info, const RunResult& result);

// to_json() is written to `path`, whose folder is created if needed. std::runtime_error is thrown
// if the file can't be written.
void write_json(const std::filesystem::path& path, const RunInfo& info, const RunResult& result);

}  // namespace vbb
