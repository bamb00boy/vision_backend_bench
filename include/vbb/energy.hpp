#pragma once

namespace vbb {

// What macOS has accounted to this process so far: the energy used by its own threads on the CPU,
// as estimated by the kernel. It isn't affected by other programs, but it covers only the CPU: the
// GPU's and the Neural Engine's work for the process isn't in it. (A field for the GPU's time
// exists in the task's power information, but it was found to stay at 0 while vbb's GPU backends
// ran, so it isn't used.) Nothing is known, and `known` is false, elsewhere than on macOS, and
// where macOS accounts no energy to processes, as in a virtual machine: on GitHub's Mac runners,
// 0 was found to be given.
struct ProcessEnergy {
  bool known = false;
  double cpu_j = 0.0;  // joules, since the process was started
};

[[nodiscard]] ProcessEnergy process_energy();

}  // namespace vbb
