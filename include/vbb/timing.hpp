#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>

namespace vbb {

// Elapsed time is measured with steady_clock, which isn't moved when the system clock is adjusted.
class Timer {
 public:
  void start() { t0_ = std::chrono::steady_clock::now(); }
  // Milliseconds since start().
  [[nodiscard]] double ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_)
        .count();
  }

 private:
  std::chrono::steady_clock::time_point t0_{};
};

// The value at position floor(p / 100 * (n - 1)) of the sorted values, so p = 50 is the median
// and p = 95 the value not exceeded by 95% of the others. p is clamped to [0, 100], and 0 is
// returned for no values. A copy is taken because the values are reordered by std::nth_element.
inline double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  p = std::clamp(p, 0.0, 100.0);
  const auto k = static_cast<std::size_t>(p / 100.0 * static_cast<double>(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
  return v[k];
}

}  // namespace vbb
