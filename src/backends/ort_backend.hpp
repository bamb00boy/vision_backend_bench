// Private to the library: ONNX Runtime is only seen by the files in src/backends/.
#pragma once
#include <memory>

#include "vbb/backend.hpp"

namespace vbb {

// The "ort-cpu" backend: ONNX Runtime with its CPU execution provider.
std::unique_ptr<Backend> make_ort_backend(const BackendOptions& options);

}  // namespace vbb
