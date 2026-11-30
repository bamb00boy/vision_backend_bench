#include "vbb/energy.hpp"

#include <chrono>

#include <gtest/gtest.h>

#if defined(__APPLE__)
#include <array>
#include <cstddef>
#include <string_view>

#include <sys/sysctl.h>
#endif

namespace {

#if defined(__APPLE__)
// true when macOS runs in a virtual machine, as on GitHub's Mac runners, where no energy is
// accounted to processes: as is said by the kernel, or by the machine's model, such as
// "VirtualMac2,1" (a real Mac's is such as "MacBookPro18,3").
bool in_virtual_machine() {
  int present = 0;
  std::size_t size = sizeof(present);
  if (sysctlbyname("kern.hv_vmm_present", &present, &size, nullptr, 0) == 0 && present != 0) {
    return true;
  }
  std::array<char, 64> model{};
  size = model.size() - 1;  // the last char is left as the end of the string
  return sysctlbyname("hw.model", model.data(), &size, nullptr, 0) == 0 &&
         std::string_view(model.data()).starts_with("VirtualMac");
}
#endif

}  // namespace

TEST(ProcessEnergy, GrowsWhileTheProcessWorks) {
  const vbb::ProcessEnergy before = vbb::process_energy();
#if defined(__APPLE__)
  if (!before.known && in_virtual_machine()) {
    GTEST_SKIP() << "no energy is accounted to processes in a virtual machine";
  }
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
