// Private to the library: MLX is only seen by the files in src/backends/.
#pragma once
#include <memory>
#include <string_view>

#include "vbb/backend.hpp"

namespace vbb {

// A backend in which the ONNX model is run by Apple's MLX, on the GPU or on the CPU. The graph is
// read by vbb's own ONNX reader, and each of its operations is carried out with MLX's.
std::unique_ptr<Backend> make_mlx_backend(std::string_view name, bool gpu);

}  // namespace vbb
