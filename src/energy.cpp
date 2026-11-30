#include "vbb/energy.hpp"

#if defined(__APPLE__)
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace vbb {

ProcessEnergy process_energy() {
#if defined(__APPLE__)
  // The process's resource usage, in the version (6) in which the energy is given, in nanojoules.
  rusage_info_v6 usage{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(&usage)) != 0) {
    return {};
  }
  return {.known = true, .cpu_j = static_cast<double>(usage.ri_energy_nj) / 1e9};
#else
  return {};
#endif
}

}  // namespace vbb
