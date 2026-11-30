#pragma once
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

// The chip's power, as logged by macOS's powermetrics, which is run by the user, with sudo, while
// vbb runs:
//   sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100 -b 1 -o FILE
// The log is read here, and matched in time to vbb's own measurements.
namespace vbb {

// One sample of the log: the average power of the CPU, the GPU and the Neural Engine over the time
// of the sample, which ends at end_unix_s (seconds since 1970), and how far that time may be off.
struct PowerSample {
  double end_unix_s = 0.0;
  double seconds = 0.0;  // the length of the sample
  double cpu_w = 0.0;
  double gpu_w = 0.0;
  double ane_w = 0.0;
  double uncertainty_s = 0.0;
};

// The samples of a log written by powermetrics in its text format. Each sample's time is given in
// the log only to the second, but its length to a hundredth of a millisecond; from the points at
// which the seconds change, the times are found, usually to within a millisecond, as described in
// the .cpp file. A log in which no sample with all three powers is found is refused with
// std::runtime_error. The file is read by read_powermetrics() a line at a time, so that a log of
// many hours, of more than a gigabyte, needn't be held in memory.
struct PowerLog {
  std::vector<PowerSample> samples;
};
[[nodiscard]] PowerLog parse_powermetrics(std::string_view text);
[[nodiscard]] PowerLog read_powermetrics(const std::filesystem::path& log);

// The average power from `from` to `to` (seconds since 1970), from the samples that overlap that
// time, each weighted by how much of it overlaps. `covered_s` is how much of the time the samples
// cover: less than to - from when the log started late or ended early. `uncertainty_s` is the
// largest of those samples' uncertainties.
struct AveragePower {
  double cpu_w = 0.0;
  double gpu_w = 0.0;
  double ane_w = 0.0;
  double covered_s = 0.0;
  double uncertainty_s = 0.0;
};
[[nodiscard]] AveragePower average_power(std::span<const PowerSample> samples, double from,
                                         double to);

}  // namespace vbb
