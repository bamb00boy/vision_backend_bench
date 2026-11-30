#include "vbb/results.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "vbb/options.hpp"
#include "vbb/report.hpp"

namespace vbb {
namespace {

// The median of the values that are known; a NaN if none is.
double median(std::vector<double> values) {
  std::erase_if(values, [](double v) { return std::isnan(v); });
  if (values.empty()) return RunRecord::kUnknown;
  std::ranges::sort(values);
  const std::size_t n = values.size();
  return n % 2 == 1 ? values[n / 2] : (values[(n / 2) - 1] + values[n / 2]) / 2.0;
}

std::string fixed(double value, int decimals) {
  if (!std::isfinite(value)) return "–";
  std::array<char, 64> buf{};
  const auto [end, ec] =
      std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::fixed, decimals);
  if (ec != std::errc{}) return "–";
  std::string text(buf.data(), end);
  // A small negative value that is rounded to zero is written without its sign, not as "-0.00".
  if (text.starts_with('-') && text.find_first_not_of("-0.") == std::string::npos) text.erase(0, 1);
  return text;
}

// The lowest and the highest of the values that are known, such as "59.1–59.8".
std::string range(const std::vector<double>& values, int decimals) {
  double low = RunRecord::kUnknown;
  double high = RunRecord::kUnknown;
  for (const double v : values) {
    if (std::isnan(v)) continue;
    low = std::isnan(low) ? v : std::min(low, v);
    high = std::isnan(high) ? v : std::max(high, v);
  }
  if (std::isnan(low)) return "–";
  return fixed(low, decimals) + "–" + fixed(high, decimals);
}

// Text for a cell of a Markdown table, in which a | would end the cell.
std::string code(const std::string& text) {
  std::string out = "`";
  for (const char c : text) {
    if (c == '|') out += '\\';
    out += c;
  }
  return out + "`";
}

struct Setup {
  std::string key;
  std::vector<const RunRecord*> runs;

  template <typename Field>
  [[nodiscard]] std::vector<double> values(Field field) const {
    std::vector<double> v;
    v.reserve(runs.size());
    for (const RunRecord* r : runs) v.push_back(field(*r));
    return v;
  }
  template <typename Field>
  [[nodiscard]] double median_of(Field field) const {
    return median(values(field));
  }

  // The first cells of the setup's rows: its backend, with what was set apart from the defaults,
  // and its model.
  [[nodiscard]] std::string cells() const {
    const RunRecord& r = *runs.front();
    std::string text = "| " + code(r.backend);
    if (r.threads > 0 && r.threads != Options{}.threads) {
      text += ", " + std::to_string(r.threads) + " threads";
    }
    if (r.prepare == "gpu") text += ", " + code("--prepare gpu");
    return text + " | " + code(r.model) + " |";
  }
};

struct Section {
  std::string pipeline;
  int queue = 0;
  std::vector<Setup> setups;

  [[nodiscard]] std::string heading() const {
    if (pipeline != "threaded") return "## Sequential pipeline\n\n";
    return "## Threaded pipeline, queues of " + std::to_string(queue) +
           (queue == 1 ? " frame\n\n" : " frames\n\n");
  }
};

std::vector<Section> sections_of(std::span<const RunRecord> runs) {
  std::vector<Section> sections;
  for (const RunRecord& r : runs) {
    const int queue = r.pipeline == "threaded" ? r.queue : 0;  // a sequential run has no queues
    auto section = std::ranges::find_if(
        sections, [&](const Section& s) { return s.pipeline == r.pipeline && s.queue == queue; });
    if (section == sections.end()) {
      sections.push_back({.pipeline = r.pipeline, .queue = queue, .setups = {}});
      section = std::prev(sections.end());
    }
    const std::string key =
        r.backend + '\t' + std::to_string(r.threads) + '\t' + r.prepare + '\t' + r.model;
    auto setup =
        std::ranges::find_if(section->setups, [&](const Setup& s) { return s.key == key; });
    if (setup == section->setups.end()) {
      section->setups.push_back({.key = key, .runs = {}});
      setup = std::prev(section->setups.end());
    }
    setup->runs.push_back(&r);
  }
  // The threaded pipeline, vbb's default, is put first, then smaller queues before larger ones.
  std::ranges::stable_sort(sections, [](const Section& a, const Section& b) {
    const bool a_threaded = a.pipeline == "threaded";
    const bool b_threaded = b.pipeline == "threaded";
    if (a_threaded != b_threaded) return a_threaded;
    return a.queue < b.queue;
  });
  return sections;
}

void speed_table(const Section& section, std::string& md) {
  md += "| Backend | Model | Runs | Load ms | First run ms | fps | fps range |\n";
  md += "|---|---|---:|---:|---:|---:|---:|\n";
  for (const Setup& s : section.setups) {
    const auto fps = [](const RunRecord& r) { return r.fps; };
    md += s.cells() + ' ' + std::to_string(s.runs.size()) + " | " +
          fixed(s.median_of([](const RunRecord& r) { return r.load_ms; }), 1) + " | " +
          fixed(s.median_of([](const RunRecord& r) { return r.first_run_ms; }), 1) + " | " +
          fixed(s.median_of(fps), 1) + " | " + range(s.values(fps), 1) + " |\n";
  }
}

void stages_table(const Section& section, std::string& md) {
  md += "The p50 and p95 of each stage, in milliseconds:\n\n";
  md += "| Backend | Model | Read | Letterbox | Convert | Inference | Postprocess | Latency |\n";
  md += "|---|---|---:|---:|---:|---:|---:|---:|\n";
  for (const Setup& s : section.setups) {
    md += s.cells();
    for (std::size_t i = 0; i < kStageNames.size(); ++i) {
      md += ' ' + fixed(s.median_of([i](const RunRecord& r) { return r.p50_ms.at(i); }), 2) +
            " / " + fixed(s.median_of([i](const RunRecord& r) { return r.p95_ms.at(i); }), 2) +
            " |";
    }
    md += '\n';
  }
}

void energy_table(const Section& section, std::string& md) {
  const bool known = std::ranges::any_of(section.setups, [](const Setup& s) {
    return !std::isnan(s.median_of([](const RunRecord& r) { return r.process_mj; })) ||
           !std::isnan(s.median_of([](const RunRecord& r) { return r.total_mj; }));
  });
  if (!known) return;
  md +=
      "The energy per frame, in millijoules: the chip's, above its idle power, from powermetrics' "
      "log, and vbb's own on the CPU, as accounted by macOS:\n\n";
  md +=
      "| Backend | Model | Idle W | CPU | GPU | Neural Engine | Total | Total range | vbb, CPU |\n";
  md += "|---|---|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const Setup& s : section.setups) {
    const auto total = [](const RunRecord& r) { return r.total_mj; };
    md += s.cells() + ' ' + fixed(s.median_of([](const RunRecord& r) { return r.idle_w; }), 2) +
          " | " + fixed(s.median_of([](const RunRecord& r) { return r.cpu_mj; }), 2) + " | " +
          fixed(s.median_of([](const RunRecord& r) { return r.gpu_mj; }), 2) + " | " +
          fixed(s.median_of([](const RunRecord& r) { return r.ane_mj; }), 2) + " | " +
          fixed(s.median_of(total), 2) + " | " + range(s.values(total), 2) + " | " +
          fixed(s.median_of([](const RunRecord& r) { return r.process_mj; }), 2) + " |\n";
  }
}

// The number of `object`'s `key`; a NaN if there's none, as in reports from before it was added.
double number_or_unknown(const json::Value& object, std::string_view key) {
  const json::Value* v = object.find(key);
  return v != nullptr ? v->as_number() : RunRecord::kUnknown;
}

}  // namespace

RunRecord run_record(const json::Value& report) {
  RunRecord r;
  const json::Value& pipeline = report.at({"pipeline"});
  r.pipeline = pipeline.at({"mode"}).as_string();
  r.queue = static_cast<int>(pipeline.at({"queue"}).as_number());
  const json::Value* prepare = pipeline.find("prepare");
  r.prepare = prepare != nullptr ? prepare->as_string() : "cpu";
  r.backend = report.at({"backend", "name"}).as_string();
  r.threads = static_cast<int>(report.at({"backend", "threads"}).as_number());
  r.model = std::filesystem::path(report.at({"model", "path"}).as_string()).filename().string();
  r.load_ms = report.at({"cold_start_ms", "load"}).as_number();
  r.first_run_ms = report.at({"cold_start_ms", "first_run"}).as_number();
  const json::Value& throughput = report.at({"throughput"});
  r.fps = throughput.at({"fps"}).as_number();
  r.start_unix_s = number_or_unknown(throughput, "start_unix_s");
  r.end_unix_s = number_or_unknown(throughput, "end_unix_s");
  r.frames = static_cast<std::size_t>(report.at({"frames", "timed"}).as_number());
  for (std::size_t i = 0; i < kStageNames.size(); ++i) {
    const json::Value& stage = report.at({"stages_ms", kStageNames.at(i)});
    r.p50_ms.at(i) = stage.at({"p50"}).as_number();
    r.p95_ms.at(i) = stage.at({"p95"}).as_number();
  }

  const json::Value* energy = report.find("energy");
  if (energy == nullptr) return r;
  const json::Value& process = energy->at({"process"});
  if (process.at({"known"}).as_bool()) r.process_mj = process.at({"cpu_mj_per_frame"}).as_number();
  const json::Value& chip = energy->at({"chip"});
  r.idle_from_unix_s = number_or_unknown(chip, "idle_from_unix_s");
  r.idle_to_unix_s = number_or_unknown(chip, "idle_to_unix_s");
  if (chip.at({"known"}).as_bool()) {
    const json::Value& idle = chip.at({"idle_w"});
    r.idle_w =
        idle.at({"cpu"}).as_number() + idle.at({"gpu"}).as_number() + idle.at({"ane"}).as_number();
    const json::Value& e = chip.at({"mj_per_frame_above_idle"});
    r.cpu_mj = e.at({"cpu"}).as_number();
    r.gpu_mj = e.at({"gpu"}).as_number();
    r.ane_mj = e.at({"ane"}).as_number();
    r.total_mj = e.at({"total"}).as_number();
  }
  return r;
}

bool use_power_log(RunRecord& run, const PowerLog& log) {
  run.idle_w = run.cpu_mj = run.gpu_mj = run.ane_mj = run.total_mj = RunRecord::kUnknown;
  // A NaN fails every comparison, so times that weren't recorded aren't used.
  if (!(run.idle_to_unix_s > run.idle_from_unix_s) || !(run.end_unix_s > run.start_unix_s)) {
    return false;
  }
  const ChipPower chip =
      chip_power(log, run.idle_from_unix_s, run.idle_to_unix_s, run.start_unix_s, run.end_unix_s);
  if (!chip.known || run.frames == 0) return false;
  const ChipEnergy e = energy_per_frame(chip, run.end_unix_s - run.start_unix_s, run.frames);
  run.idle_w = chip.idle.cpu_w + chip.idle.gpu_w + chip.idle.ane_w;
  run.cpu_mj = e.cpu_mj;
  run.gpu_mj = e.gpu_mj;
  run.ane_mj = e.ane_mj;
  run.total_mj = e.total_mj();
  return true;
}

std::string results_markdown(std::span<const RunRecord> runs) {
  if (runs.empty()) return {};
  std::string md =
      "Each figure is the median of a setup's runs, and each range is that of its runs.\n";
  for (const Section& section : sections_of(runs)) {
    md += '\n' + section.heading();
    speed_table(section, md);
    md += '\n';
    stages_table(section, md);
    std::string energy;
    energy_table(section, energy);
    if (!energy.empty()) md += '\n' + energy;
  }
  return md;
}

}  // namespace vbb
