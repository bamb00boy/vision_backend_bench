#pragma once
#include <memory>
#include <string_view>

#include "vbb/backend.hpp"

namespace vbb {

// A backend in which the ONNX graph is built as an MPSGraph, Apple's graph engine for the GPU, and
// compiled into one executable (macOS only; implemented in Objective-C++).
std::unique_ptr<Backend> make_mpsgraph_backend(std::string_view name);

}  // namespace vbb
