// powermetrics' text output is read here. Each sample begins with a line such as
//   *** Sampled system activity (Sat Nov 29 16:00:00 2026 +0100) (100.53ms elapsed) ***
// and in the samplers' sections that follow, the lines "CPU Power: N mW", "GPU Power: N mW" and
// "ANE Power: N mW" give the average power over the sample. The GPU's power is given twice, in the
// processor's section and in the GPU's own; the first is taken, as it's the one that is added up in
// the line "Combined Power (CPU + GPU + ANE): N mW". (In a log of 343,753 samples, written under
// macOS 27.2.1, the first was found to add up in every sample, and the second differed in 2,891.)
//
// The time in a sample's header is given only to the second, but the samples follow one another
// without gaps, so over a stretch of them, all share the start of the first, T0: the end of sample
// i is T0 + R_i, where R_i is the sum of the lengths of the stretch's samples up to i. The header's
// time is taken to be the end of the sample, the moment it was taken, rounded down to the second;
// then, for every i,
//   H_i <= T0 + R_i < H_i + 1
// so T0 lies in the intersection of these ranges of one second. With samples of about 100 ms, the
// second changes about every tenth sample, at another point of a sample each time, so within a
// minute the intersection narrows to a millisecond or less.
//
// The lengths given by powermetrics don't add up exactly to the time that passes, though: in that
// log, of 11 hours, they were found to add up to about a millisecond more than the time that passed
// in every 10 minutes, so that no one T0 fitted the whole log, nor even 40 minutes of it. The log
// is therefore cut into stretches, each as long as one T0 fits it: a stretch is ended by the first
// sample whose range of T0s doesn't meet the intersection of those of the samples before it. In
// that log, the stretches were about 10 minutes long, with T0 found to within half a millisecond in
// each, and moved on by 1 or 2 ms from one stretch to the next. A log that jumps in time (the Mac
// slept, say) is cut where it jumps, in the same way.
//
// Were the headers the samples' starts instead, the times would be read a sample late; so the log
// is also cut with the headers read as starts, and the reading by which fewer stretches are needed
// is taken. As the samples' lengths vary a little, the wrong reading soon stops fitting (in that
// log, 579 stretches were needed with it, against 65). Were the samples all of one length, both
// would fit, and the times could be a sample out: a shift of both ends of a measured time, which
// would change its energy only by the change in power across that much time.
#include "vbb/powermetrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vbb {
namespace {

// The days from 1970-01-01 to the given date of the Gregorian calendar (Howard Hinnant's
// days_from_civil).
long long days_from_civil(long long y, unsigned m, unsigned d) {
  y -= m <= 2 ? 1 : 0;
  const long long era = (y >= 0 ? y : y - 399) / 400;
  const auto yoe = static_cast<unsigned>(y - era * 400);
  const unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + static_cast<long long>(doe) - 719468;
}

// A time such as "Sat Nov 29 16:00:00 2026 +0100", in seconds since 1970; without the offset from
// UTC, it's taken as the Mac's local time. A NaN is returned for anything else.
double parse_time(const std::string& text) {
  std::array<char, 4> weekday{};
  std::array<char, 4> month{};
  int day = 0;
  int hour = 0;
  int minute = 0;
  int second = 0;
  int year = 0;
  char sign = 0;
  int offset_h = 0;
  int offset_m = 0;
  // The fields that were read are counted, so a conversion that fails isn't missed.
  // NOLINTBEGIN(bugprone-unchecked-string-to-number-conversion)
  const int fields =
      std::sscanf(text.c_str(), "%3s %3s %d %d:%d:%d %d %c%2d%2d", weekday.data(), month.data(),
                  &day, &hour, &minute, &second, &year, &sign, &offset_h, &offset_m);
  // NOLINTEND(bugprone-unchecked-string-to-number-conversion)
  if (fields < 7) return std::numeric_limits<double>::quiet_NaN();
  constexpr std::array<std::string_view, 12> kMonths = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  const auto it = std::ranges::find(kMonths, std::string_view(month.data()));
  if (it == kMonths.end()) return std::numeric_limits<double>::quiet_NaN();
  const auto m = static_cast<unsigned>(it - kMonths.begin() + 1);
  if (fields == 10 && (sign == '+' || sign == '-')) {
    const long long days = days_from_civil(year, m, static_cast<unsigned>(day));
    const long long offset = (sign == '-' ? -1 : 1) * (offset_h * 3600LL + offset_m * 60LL);
    return static_cast<double>(days * 86400 + hour * 3600LL + minute * 60LL + second - offset);
  }
  std::tm tm{};
  tm.tm_year = year - 1900;
  tm.tm_mon = static_cast<int>(m) - 1;
  tm.tm_mday = day;
  tm.tm_hour = hour;
  tm.tm_min = minute;
  tm.tm_sec = second;
  tm.tm_isdst = -1;
  return static_cast<double>(std::mktime(&tm));
}

// The number at the start of `text`, such as "1234 mW" or "100.53ms"; a NaN if there's none.
double leading_number(std::string_view text) {
  const std::string s(text);
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  return end == s.c_str() ? std::numeric_limits<double>::quiet_NaN() : v;
}

// A sample as it's found in the log, before its time is worked out.
struct RawSample {
  double header_s = 0.0;  // the time in the header, to the second
  double seconds = 0.0;
  double cpu_mw = std::numeric_limits<double>::quiet_NaN();
  double gpu_mw = std::numeric_limits<double>::quiet_NaN();
  double ane_mw = std::numeric_limits<double>::quiet_NaN();
};

// The value of a "<name> Power: N mW" line, if `line` is one and the value isn't known yet.
void read_power(std::string_view line, std::string_view name, double& value) {
  if (!std::isnan(value) || !line.starts_with(name)) return;
  line.remove_prefix(name.size());
  if (!line.starts_with(" Power:")) return;
  line.remove_prefix(7);
  value = leading_number(line);
}

// One line of a log: a header begins a sample, and the powers that follow it are the sample's.
void read_line(std::string_view line, std::vector<RawSample>& samples) {
  constexpr std::string_view kHeader = "*** Sampled system activity (";
  if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
  if (line.starts_with(kHeader)) {
    // The time is in the first parentheses, the sample's length in the second.
    const std::size_t time_end = line.find(')', kHeader.size());
    if (time_end == std::string_view::npos) return;
    const std::size_t length_start = line.find('(', time_end);
    if (length_start == std::string_view::npos) return;
    RawSample s;
    s.header_s = parse_time(std::string(line.substr(kHeader.size(), time_end - kHeader.size())));
    s.seconds = leading_number(line.substr(length_start + 1)) / 1000.0;
    if (std::isfinite(s.header_s) && std::isfinite(s.seconds) && s.seconds > 0.0) {
      samples.push_back(s);
    }
    return;
  }
  if (samples.empty()) return;
  RawSample& s = samples.back();
  read_power(line, "CPU", s.cpu_mw);
  read_power(line, "GPU", s.gpu_mw);
  read_power(line, "ANE", s.ane_mw);
}

// A stretch of samples, [first, last), that one start fits: `start` is the time at which the first
// of them began, in the middle of the range of starts that fit, and `uncertainty` is half the width
// of that range.
struct Stretch {
  std::size_t first = 0;
  std::size_t last = 0;
  double start = 0.0;
  double uncertainty = 0.0;
};

// `samples` cut into stretches, each as long as one start fits it, with the headers read as the
// samples' ends (or, with `starts`, as their starts). Each sample's own range of starts is a second
// wide, so each stretch holds at least one sample.
std::vector<Stretch> stretches(std::span<const RawSample> samples, bool starts) {
  std::vector<Stretch> found;
  std::size_t first = 0;
  while (first < samples.size()) {
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
    double r = 0.0;  // from the start of the stretch to the start of sample i
    std::size_t i = first;
    for (; i < samples.size(); ++i) {
      const double at = starts ? r : r + samples[i].seconds;  // the moment that the header gives
      const double new_lo = std::max(lo, samples[i].header_s - at);
      const double new_hi = std::min(hi, samples[i].header_s + 1.0 - at);
      if (!(new_lo < new_hi) && i > first) break;
      lo = new_lo;
      hi = new_hi;
      r += samples[i].seconds;
    }
    found.push_back(
        {.first = first, .last = i, .start = (lo + hi) / 2.0, .uncertainty = (hi - lo) / 2.0});
    first = i;
  }
  return found;
}

// The samples with their times, from the reading of the headers by which fewer stretches are
// needed. Samples without all three powers, such as the last of a log that is still being written,
// are left out.
PowerLog aligned(const std::vector<RawSample>& samples) {
  const std::vector<Stretch> by_ends = stretches(samples, false);
  const std::vector<Stretch> by_starts = stretches(samples, true);
  PowerLog log;
  log.samples.reserve(samples.size());
  for (const Stretch& stretch : by_starts.size() < by_ends.size() ? by_starts : by_ends) {
    double end = stretch.start;
    for (std::size_t i = stretch.first; i < stretch.last; ++i) {
      const RawSample& s = samples[i];
      end += s.seconds;
      if (std::isnan(s.cpu_mw) || std::isnan(s.gpu_mw) || std::isnan(s.ane_mw)) continue;
      log.samples.push_back({.end_unix_s = end,
                             .seconds = s.seconds,
                             .cpu_w = s.cpu_mw / 1000.0,
                             .gpu_w = s.gpu_mw / 1000.0,
                             .ane_w = s.ane_mw / 1000.0,
                             .uncertainty_s = stretch.uncertainty});
    }
  }
  if (log.samples.empty()) {
    throw std::runtime_error(
        "powermetrics: no sample with the CPU's, the GPU's and the ANE's power was found");
  }
  return log;
}

}  // namespace

PowerLog parse_powermetrics(std::string_view text) {
  std::vector<RawSample> samples;
  while (!text.empty()) {
    const std::size_t eol = text.find('\n');
    read_line(text.substr(0, eol), samples);
    text.remove_prefix(eol == std::string_view::npos ? text.size() : eol + 1);
  }
  return aligned(samples);
}

PowerLog read_powermetrics(const std::filesystem::path& log) {
  std::ifstream file(log, std::ios::binary);
  if (!file) throw std::runtime_error("powermetrics: the log couldn't be read: " + log.string());
  std::vector<RawSample> samples;
  std::string line;
  while (std::getline(file, line)) read_line(line, samples);
  if (file.bad())
    throw std::runtime_error("powermetrics: the log couldn't be read: " + log.string());
  return aligned(samples);
}

AveragePower average_power(std::span<const PowerSample> samples, double from, double to) {
  AveragePower a;
  for (const PowerSample& s : samples) {
    const double overlap = std::min(s.end_unix_s, to) - std::max(s.end_unix_s - s.seconds, from);
    if (overlap <= 0.0) continue;
    a.cpu_w += s.cpu_w * overlap;
    a.gpu_w += s.gpu_w * overlap;
    a.ane_w += s.ane_w * overlap;
    a.covered_s += overlap;
    a.uncertainty_s = std::max(a.uncertainty_s, s.uncertainty_s);
  }
  if (a.covered_s > 0.0) {
    a.cpu_w /= a.covered_s;
    a.gpu_w /= a.covered_s;
    a.ane_w /= a.covered_s;
  }
  return a;
}

}  // namespace vbb
