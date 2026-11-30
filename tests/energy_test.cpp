#include "vbb/energy.hpp"

#include <chrono>

#include <gtest/gtest.h>

TEST(ProcessEnergy, GrowsWhileTheProcessWorks) {
  const vbb::ProcessEnergy before = vbb::process_energy();
#if defined(__APPLE__)
  ASSERT_TRUE(before.known);
  // 100 ms of work on one core, by which about 0.1 J is used on a performance core of an M1.
  volatile double x = 0.0;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  while (std::chrono::steady_clock::now() < until) x = x + 1.0;
  const vbb::ProcessEnergy after = vbb::process_energy();
  ASSERT_TRUE(after.known);
  EXPECT_GT(after.cpu_j, before.cpu_j);
#else
  EXPECT_FALSE(before.known);  // only macOS accounts energy to processes
#endif
}
