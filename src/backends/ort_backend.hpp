// Private to the library: ONNX Runtime is only seen by the files in src/backends/.
#pragma once
#include <memory>
#include <string_view>

#include "vbb/backend.hpp"

namespace vbb {

// How the model is run by ONNX Runtime: with its own CPU code, or through Core ML.
struct OrtConfig {
  std::string_view name;                // the backend's name, such as "ort-coreml-ane"
  const char* coreml_format = nullptr;  // Core ML's model format; none for ONNX Runtime's CPU code
  const char* coreml_units = nullptr;   // the Core ML compute units, such as "CPUAndNeuralEngine"
};

// A backend in which the model is run by ONNX Runtime, as described by `config`.
std::unique_ptr<Backend> make_ort_backend(const BackendOptions& options, const OrtConfig& config);

}  // namespace vbb
