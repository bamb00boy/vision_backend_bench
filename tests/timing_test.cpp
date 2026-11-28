#include "vbb/timing.hpp"

#include <vector>

#include <gtest/gtest.h>

// Twenty frame times in ms: a typical frame of about 11 ms, and two 30 ms stutters that would be
// blurred by an average but are shown by p95.
TEST(Percentile, ReportsTheMedianAndTheTail) {
  std::vector<double> times;
  times.insert(times.end(), 6, 10.0);
  times.insert(times.end(), 7, 11.0);
  times.insert(times.end(), 5, 12.0);
  times.insert(times.end(), 2, 30.0);
  EXPECT_DOUBLE_EQ(vbb::percentile(times, 50), 11.0);
  EXPECT_DOUBLE_EQ(vbb::percentile(times, 95), 30.0);
}

TEST(Percentile, HandlesEdgeCases) {
  EXPECT_DOUBLE_EQ(vbb::percentile({}, 50), 0.0);
  EXPECT_DOUBLE_EQ(vbb::percentile({7.0}, 95), 7.0);
  EXPECT_DOUBLE_EQ(vbb::percentile({3.0, 1.0, 2.0}, 0), 1.0);
  EXPECT_DOUBLE_EQ(vbb::percentile({3.0, 1.0, 2.0}, 100), 3.0);
  EXPECT_DOUBLE_EQ(vbb::percentile({3.0, 1.0, 2.0}, 150), 3.0);  // clamped to 100
  EXPECT_DOUBLE_EQ(vbb::percentile({3.0, 1.0, 2.0}, -5), 1.0);   // clamped to 0
}

TEST(Timer, NeverRunsBackwards) {
  vbb::Timer timer;
  timer.start();
  const double first = timer.ms();
  const double second = timer.ms();
  EXPECT_GE(first, 0.0);
  EXPECT_GE(second, first);
}
