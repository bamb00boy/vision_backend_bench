// vbb-results: the reports written by vbb with --json are read, and their runs are summarised as
// Markdown tables, which are printed, such as with
//   ./build/release/apps/vbb-results results/raw/m8/*.json > results/raw/m8/summary.md
#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vbb/json.hpp"
#include "vbb/powermetrics.hpp"
#include "vbb/results.hpp"

namespace {

constexpr std::string_view kUsage =
    "usage: vbb-results [--power-log FILE] REPORT.json...\n"
    "\n"
    "The reports written by vbb with --json are summarised as Markdown tables: for each pipeline,\n"
    "a row for each setup (backend, model and settings), with the medians of its runs.\n"
    "\n"
    "  --power-log FILE  the chip's energy is worked out again from powermetrics' log, which may\n"
    "                    be more complete than when the runs ended, for the runs that were made\n"
    "                    with vbb --power-log\n";

int run(std::vector<std::string_view> args) {
  if (!args.empty() && (args.front() == "--help" || args.front() == "-h")) {
    std::cout << kUsage;
    return 0;
  }
  std::optional<vbb::PowerLog> log;
  constexpr std::string_view kPowerLog = "--power-log";
  if (!args.empty() && (args.front() == kPowerLog || args.front().starts_with("--power-log="))) {
    std::string path;
    if (args.front() == kPowerLog) {
      if (args.size() >= 2) path = std::string(args[1]);
      args.erase(args.begin(), args.begin() + std::min<std::ptrdiff_t>(2, std::ssize(args)));
    } else {
      path = std::string(args.front().substr(kPowerLog.size() + 1));
      args.erase(args.begin());
    }
    if (path.empty()) throw std::runtime_error("no file was given for --power-log");
    log = vbb::read_powermetrics(path);
  }
  for (const std::string_view arg : args) {
    if (arg.starts_with("--")) {
      throw std::runtime_error("unknown option '" + std::string(arg) +
                               "' (--power-log is given before the reports)");
    }
  }
  if (args.empty()) {
    std::cerr << kUsage;
    return 2;
  }

  std::vector<vbb::RunRecord> runs;
  for (const std::string_view arg : args) {
    const std::string path(arg);
    const vbb::json::Value report = vbb::json::read_file(path);  // its errors name the file
    try {
      runs.push_back(vbb::run_record(report));
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(path + ": " + e.what());
    }
    if (log && !vbb::use_power_log(runs.back(), *log)) {
      std::cerr << "vbb-results: " << path
                << ": the chip's energy is left out: the run isn't covered by the log, or it was"
                   " made without --power-log\n";
    }
  }
  std::cout << vbb::results_markdown(runs);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::vector<std::string_view>(argv + 1, argv + argc));
  } catch (const std::exception& e) {
    std::cerr << "vbb-results: error: " << e.what() << '\n';
    return 1;
  }
}
