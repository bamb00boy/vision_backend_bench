#include "vbb/report.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "vbb/timing.hpp"

namespace vbb {
namespace {

// A number with a fixed count of decimals. std::to_chars is used because, unlike printf, it
// doesn't depend on the locale, which could make a comma the decimal separator.
std::string number(double value, int decimals = 4) {
  if (!std::isfinite(value)) return "null";  // JSON has no NaN or infinity
  std::array<char, 64> buf{};
  const auto [end, ec] =
      std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::fixed, decimals);
  if (ec != std::errc{}) return "null";
  return {buf.data(), end};
}

std::string number_list(std::span<const double> values) {
  std::string text = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) text += ", ";
    text += number(values[i]);
  }
  return text + "]";
}

std::string watts(const AveragePower& p) {
  return R"({"cpu": )" + number(p.cpu_w) + R"(, "gpu": )" + number(p.gpu_w) + R"(, "ane": )" +
         number(p.ane_w) + R"(, "covered_s": )" + number(p.covered_s) + "}";
}

}  // namespace

ChipPower chip_power(const PowerLog& log, double idle_from, double idle_to, double run_from,
                     double run_to) {
  ChipPower chip;
  chip.idle_from_unix_s = idle_from;
  chip.idle_to_unix_s = idle_to;
  const double from = idle_from + kIdleSettleSeconds;  // the start of the wait isn't used
  chip.idle = average_power(log.samples, from, idle_to);
  chip.run = average_power(log.samples, run_from, run_to);
  chip.uncertainty_s = std::max(chip.idle.uncertainty_s, chip.run.uncertainty_s);
  chip.known = idle_to > from && run_to > run_from &&
               chip.idle.covered_s >= 0.9 * (idle_to - from) &&
               chip.run.covered_s >= 0.9 * (run_to - run_from);
  return chip;
}

ChipEnergy energy_per_frame(const ChipPower& chip, double seconds, std::size_t frames) {
  if (!chip.known || frames == 0 || !(seconds > 0.0)) return {};
  const double per_frame_ms = 1000.0 * seconds / static_cast<double>(frames);  // W x ms = mJ
  return {.cpu_mj = (chip.run.cpu_w - chip.idle.cpu_w) * per_frame_ms,
          .gpu_mj = (chip.run.gpu_w - chip.idle.gpu_w) * per_frame_ms,
          .ane_mj = (chip.run.ane_w - chip.idle.ane_w) * per_frame_ms};
}

ChipEnergy energy_per_frame(const ChipPower& chip, const RunResult& result) {
  return energy_per_frame(chip, result.end_unix_s - result.start_unix_s, result.ms.latency.size());
}

Summary summarize(std::span<const double> ms) {
  Summary s;
  if (ms.empty()) return s;
  const std::vector<double> v(ms.begin(), ms.end());
  s.p50 = percentile(v, 50);
  s.p95 = percentile(v, 95);
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  const auto [lo, hi] = std::ranges::minmax_element(v);
  s.min = *lo;
  s.max = *hi;
  return s;
}

std::string json_string(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          std::array<char, 8> esc{};
          std::snprintf(esc.data(), esc.size(), "\\u%04x", static_cast<unsigned>(c));
          out += esc.data();
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

std::string to_json(const RunInfo& info, const RunResult& result) {
  const std::array<std::pair<std::string_view, const std::vector<double>*>, 6> stages = {{
      {"read", &result.ms.read},
      {"letterbox", &result.ms.letterbox},
      {"convert", &result.ms.convert},
      {"inference", &result.ms.inference},
      {"postprocess", &result.ms.postprocess},
      {"latency", &result.ms.latency},
  }};

  std::string j = "{\n";
  j += R"(  "vbb": )" + json_string(info.vbb_version) + ",\n";
  j += R"(  "video": {"path": )" + json_string(info.video) + R"(, "width": )" +
       std::to_string(info.width) + R"(, "height": )" + std::to_string(info.height) +
       R"(, "fps": )" + number(info.fps, 3) + R"(, "decoder": )" + json_string(info.decoder) +
       "},\n";
  j += R"(  "model": {"path": )" + json_string(info.model) + R"(, "input_shape": [)";
  for (std::size_t i = 0; i < info.input_shape.size(); ++i) {
    if (i > 0) j += ", ";
    j += std::to_string(info.input_shape[i]);
  }
  j += "]},\n";
  j += R"(  "backend": {"name": )" + json_string(info.backend) + R"(, "threads": )" +
       std::to_string(info.threads) + R"(, "notes": )" + json_string(info.backend_notes) + "},\n";
  j += R"(  "pipeline": {"mode": )" + json_string(info.pipeline) + R"(, "queue": )" +
       std::to_string(info.queue) + R"(, "prepare": )" + json_string(info.prepare) + "},\n";
  j += R"(  "cold_start_ms": {"load": )" + number(info.load_ms) + R"(, "first_run": )" +
       number(result.first_run_ms) + "},\n";
  j += R"(  "frames": {"timed": )" + std::to_string(result.ms.latency.size()) + R"(, "warmup": )" +
       std::to_string(result.warmup) + R"(, "loops": )" + std::to_string(result.loops) + "},\n";
  j += R"(  "throughput": {"wall_ms": )" + number(result.wall_ms) + R"(, "fps": )" +
       number(result.fps(), 3) + R"(, "start_unix_s": )" + number(result.start_unix_s, 3) +
       R"(, "end_unix_s": )" + number(result.end_unix_s, 3) + "},\n";
  // The energy: vbb's own, as accounted by macOS, and the chip's, from powermetrics' log.
  const auto frames = static_cast<double>(result.ms.latency.size());
  const double per_frame = frames > 0.0 ? 1.0 / frames : 0.0;
  j += R"(  "energy": {"process": {"known": )" +
       std::string(result.energy_known ? "true" : "false") + R"(, "cpu_j": )" +
       number(result.cpu_energy_j) + R"(, "cpu_mj_per_frame": )" +
       number(1000.0 * result.cpu_energy_j * per_frame) + "},\n";
  j += R"(             "chip": {"known": )" + std::string(info.chip.known ? "true" : "false");
  // The time for which vbb was idle is kept even when the log couldn't be read, so that the
  // chip's energy can still be worked out later, from the log, by vbb-results.
  if (info.chip.idle_to_unix_s > info.chip.idle_from_unix_s) {
    j += R"(, "idle_from_unix_s": )" + number(info.chip.idle_from_unix_s, 3) +
         R"(, "idle_to_unix_s": )" + number(info.chip.idle_to_unix_s, 3);
  }
  if (info.chip.known) {
    const ChipEnergy e = energy_per_frame(info.chip, result);
    j += R"(, "log": )" + json_string(info.chip.log) + R"(, "uncertainty_s": )" +
         number(info.chip.uncertainty_s) + R"(, "idle_w": )" + watts(info.chip.idle) +
         R"(, "run_w": )" + watts(info.chip.run) + R"(, "mj_per_frame_above_idle": {"cpu": )" +
         number(e.cpu_mj) + R"(, "gpu": )" + number(e.gpu_mj) + R"(, "ane": )" + number(e.ane_mj) +
         R"(, "total": )" + number(e.total_mj()) + "}";
  }
  j += "}},\n";
  j += R"(  "stages_ms": {)";
  j += '\n';
  for (std::size_t i = 0; i < stages.size(); ++i) {
    const auto& [name, times] = stages[i];
    const Summary s = summarize(*times);
    j += "    " + json_string(name) + R"(: {"p50": )" + number(s.p50) + R"(, "p95": )" +
         number(s.p95) + R"(, "mean": )" + number(s.mean) + R"(, "min": )" + number(s.min) +
         R"(, "max": )" + number(s.max) + R"(, "per_frame": )" + number_list(*times) + "}";
    j += i + 1 < stages.size() ? ",\n" : "\n";
  }
  j += "  },\n";
  j += R"(  "detections_per_frame": [)";
  for (std::size_t i = 0; i < result.detections.size(); ++i) {
    if (i > 0) j += ", ";
    j += std::to_string(result.detections[i].size());
  }
  j += "]\n}\n";
  return j;
}

void write_json(const std::filesystem::path& path, const RunInfo& info, const RunResult& result) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  std::ofstream file(path);
  file << to_json(info, result);
  file.close();
  if (!file) throw std::runtime_error("the report couldn't be written: " + path.string());
}

}  // namespace vbb
