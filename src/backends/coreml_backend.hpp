#pragma once
#include <cstdint>
#include <memory>
#include <string_view>

#include "vbb/backend.hpp"

namespace vbb {

// The compute units on which Core ML may run a model (Core ML's MLComputeUnits).
enum class ComputeUnits : std::uint8_t {
  kCpuOnly,
  kCpuAndGpu,
  kCpuAndNeuralEngine,
  kAll,
};

// A backend in which a Core ML model (an .mlpackage) is run by Core ML itself, on `units` (macOS
// only; implemented in Objective-C++).
std::unique_ptr<Backend> make_coreml_backend(std::string_view name, ComputeUnits units);

}  // namespace vbb
