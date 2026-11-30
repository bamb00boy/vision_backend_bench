#include "vbb/powermetrics.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

// `unix_s` (whole seconds) as powermetrics writes a time: "Sat Nov 29 16:00:00 2026 +0000", in
// UTC (Howard Hinnant's civil_from_days).
std::string format_time(long long unix_s) {
  const long long days = unix_s >= 0 ? unix_s / 86400 : (unix_s - 86399) / 86400;
  const long long secs = unix_s - days * 86400;
  const long long z = days + 719468;
  const long long era = (z >= 0 ? z : z - 146096) / 146097;
  const long long doe = z - era * 146097;
  const long long yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const long long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const long long mp = (5 * doy + 2) / 153;
  const long long d = doy - (153 * mp + 2) / 5 + 1;
  const long long m = mp < 10 ? mp + 3 : mp - 9;
  const long long y = yoe + era * 400 + (m <= 2 ? 1 : 0);
  constexpr std::array<const char*, 7> kDays = {"Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"};
  constexpr std::array<const char*, 12> kMonths = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  std::array<char, 64> buffer{};
  std::snprintf(buffer.data(), buffer.size(), "%s %s %2lld %02lld:%02lld:%02lld %lld +0000",
                kDays.at(((days % 7) + 7) % 7), kMonths.at(m - 1), d, secs / 3600, secs / 60 % 60,
                secs % 60, y);
  return buffer.data();
}

// One sample as powermetrics writes it, with the cpu_power, gpu_power and ane_power samplers; the
// GPU's power is given a second time in its own section, as by powermetrics.
std::string sample(long long header_s, double ms, double cpu, double gpu, double ane) {
  std::array<char, 512> buffer{};
  std::snprintf(buffer.data(), buffer.size(),
                "*** Sampled system activity (%s) (%.2fms elapsed) ***\n\n"
                "**** Processor usage ****\n\nE-Cluster HW active frequency: 1000 MHz\n"
                "CPU Power: %.0f mW\nGPU Power: %.0f mW\nANE Power: %.0f mW\n"
                "Combined Power (CPU + GPU + ANE): %.0f mW\n\n"
                "**** GPU usage ****\n\nGPU HW active frequency: 400 MHz\nGPU Power: 9999 mW\n\n",
                format_time(header_s).c_str(), ms, cpu, gpu, ane, cpu + gpu + ane);
  return buffer.data();
}

// A log of `n` samples of about 100 ms, starting at `t0`. Their lengths vary by a few milliseconds
// at random, as a real log's do (from a fixed seed, so the same on every run). Each header gives
// the end of its sample (or, with `starts`, its start), rounded down to the second. The true end of
// each sample is put into `ends`. With `drift`, the samples take that much longer than their
// lengths say (5e-6 for 5 parts per million); in a real log, they were found to differ by about
// 1.5 parts per million.
std::string synthetic_log(double t0, int n, bool starts, std::vector<double>& ends,
                          double drift = 0.0) {
  std::string log = "Machine model: Mac\nOS version: 27C0\n\n";
  std::mt19937 rng(11);  // NOLINT(bugprone-random-generator-seed): fixed, for repeatability
  std::uniform_real_distribution<double> jitter(-3.0, 3.0);
  double t = t0;
  for (int i = 0; i < n; ++i) {
    const double ms = 100.0 + jitter(rng);
    const double start = t;
    t += (1.0 + drift) * ms / 1000.0;
    ends.push_back(t);
    const auto header = static_cast<long long>(std::floor(starts ? start : t));
    log += sample(header, ms, 1000.0 + i, 200.0, 50.0);
  }
  return log;
}

// Each sample's uncertainty is less than `most`, and its time is within that uncertainty, and
// `slack` more, of its true end. The count of those that aren't is returned, so that a failure
// isn't reported once for each of thousands of samples.
int misaligned(const vbb::PowerLog& p, const std::vector<double>& ends, double most,
               double slack = 0.0) {
  if (p.samples.size() != ends.size()) return static_cast<int>(ends.size());
  int wrong = 0;
  for (std::size_t i = 0; i < ends.size(); ++i) {
    const vbb::PowerSample& s = p.samples[i];
    if (!(s.uncertainty_s < most) ||
        !(std::abs(s.end_unix_s - ends[i]) <= s.uncertainty_s + slack)) {
      ++wrong;
    }
  }
  return wrong;
}

}  // namespace

TEST(Powermetrics, ReadsEachSamplesPowers) {
  const std::string log =
      sample(1764432000, 100.0, 1234, 56, 7) + sample(1764432000, 100.0, 2000, 300, 0);
  const vbb::PowerLog p = vbb::parse_powermetrics(log);
  ASSERT_EQ(p.samples.size(), 2u);
  EXPECT_DOUBLE_EQ(p.samples[0].cpu_w, 1.234);
  EXPECT_DOUBLE_EQ(p.samples[0].gpu_w, 0.056);  // the first "GPU Power" of the sample
  EXPECT_DOUBLE_EQ(p.samples[0].ane_w, 0.007);
  EXPECT_DOUBLE_EQ(p.samples[1].cpu_w, 2.0);
  EXPECT_DOUBLE_EQ(p.samples[0].seconds, 0.1);
}

TEST(Powermetrics, FindsTheSamplesTimesToWithinTensOfMilliseconds) {
  // A minute of samples: the second changes 60 times, at another point of a sample each time. The
  // true times are within the uncertainty that's given.
  std::vector<double> ends;
  const vbb::PowerLog p = vbb::parse_powermetrics(synthetic_log(1764432000.437, 600, false, ends));
  EXPECT_EQ(misaligned(p, ends, 0.03), 0);
}

TEST(Powermetrics, SaysHowWellAShortLogIsAligned) {
  // Eight seconds of samples pin the times down less closely, but the true times are always within
  // the uncertainty that's given.
  std::vector<double> ends;
  const vbb::PowerLog p = vbb::parse_powermetrics(synthetic_log(1764432000.437, 80, false, ends));
  EXPECT_EQ(misaligned(p, ends, 0.1), 0);
}

TEST(Powermetrics, FindsTheTimesWhenTheHeadersGiveTheSamplesStarts) {
  // The samples' lengths vary a little, so reading these headers as the samples' ends soon stops
  // fitting, and they're read as their starts instead.
  std::vector<double> ends;
  const vbb::PowerLog p = vbb::parse_powermetrics(synthetic_log(1764432000.9, 600, true, ends));
  EXPECT_EQ(misaligned(p, ends, 0.03), 0);
}

TEST(Powermetrics, CutsALogWhoseLengthsDontAddUpToTheTimeIntoStretches) {
  // Twenty minutes of samples that take 5 parts per million longer than their lengths say: 6 ms in
  // all, more than the few tenths of a millisecond to which one start is pinned down by a few
  // minutes of samples, so no one start fits the whole log. Each stretch of it is aligned on its
  // own, to within 2 ms.
  std::vector<double> ends;
  const vbb::PowerLog p =
      vbb::parse_powermetrics(synthetic_log(1764432000.437, 12'000, false, ends, 5e-6));
  EXPECT_EQ(misaligned(p, ends, 0.002, 0.002), 0);
}

TEST(Powermetrics, AlignsEachPartOfALogThatJumpsInTime) {
  std::vector<double> ends;
  std::string log = synthetic_log(1764432000.25, 40, false, ends);
  log += synthetic_log(1764435600.75, 40, false, ends);  // an hour later, as after a sleep
  const vbb::PowerLog p = vbb::parse_powermetrics(log);
  EXPECT_EQ(misaligned(p, ends, 0.1), 0);
}

TEST(Powermetrics, ReadsALogFromAFileAsFromText) {
  std::vector<double> ends;
  const std::string text = synthetic_log(1764432000.437, 300, false, ends);
  const std::filesystem::path path =
      std::filesystem::path(VBB_TEST_OUTPUT_DIR) / "powermetrics_test.txt";
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
  const vbb::PowerLog from_file = vbb::read_powermetrics(path);
  const vbb::PowerLog from_text = vbb::parse_powermetrics(text);
  ASSERT_EQ(from_file.samples.size(), from_text.samples.size());
  for (std::size_t i = 0; i < from_text.samples.size(); ++i) {
    EXPECT_EQ(from_file.samples[i].end_unix_s, from_text.samples[i].end_unix_s) << i;
    EXPECT_EQ(from_file.samples[i].cpu_w, from_text.samples[i].cpu_w) << i;
  }
}

TEST(Powermetrics, AveragesTheSamplesOverlappingATime) {
  const std::vector<vbb::PowerSample> samples = {
      {.end_unix_s = 10.0,
       .seconds = 1.0,
       .cpu_w = 1.0,
       .gpu_w = 0.0,
       .ane_w = 2.0,
       .uncertainty_s = 0.002},
      {.end_unix_s = 11.0,
       .seconds = 1.0,
       .cpu_w = 3.0,
       .gpu_w = 1.0,
       .ane_w = 2.0,
       .uncertainty_s = 0.001},
  };
  // Half of the first sample and all of the second.
  const vbb::AveragePower a = vbb::average_power(samples, 9.5, 11.0);
  EXPECT_DOUBLE_EQ(a.covered_s, 1.5);
  EXPECT_DOUBLE_EQ(a.cpu_w, (0.5 * 1.0 + 1.0 * 3.0) / 1.5);
  EXPECT_DOUBLE_EQ(a.gpu_w, 1.0 / 1.5);
  EXPECT_DOUBLE_EQ(a.ane_w, 2.0);
  EXPECT_DOUBLE_EQ(a.uncertainty_s, 0.002);  // the larger of the two samples'
  // A time the log doesn't reach is covered by nothing.
  EXPECT_EQ(vbb::average_power(samples, 20.0, 30.0).covered_s, 0.0);
}

TEST(Powermetrics, RefusesALogWithoutPowers) {
  EXPECT_THROW((void)vbb::parse_powermetrics("Machine model: Mac\nnothing sampled\n"),
               std::runtime_error);
  EXPECT_THROW((void)vbb::read_powermetrics("no/such/log.txt"), std::runtime_error);
}
