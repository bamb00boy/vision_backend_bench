// The backends are chosen by name here.
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ort_backend.hpp"
#include "vbb/backend.hpp"

namespace vbb {
namespace {

// The backends in which the model is run by ONNX Runtime. With the Apple layer, Core ML is also
// reached through ONNX Runtime's Core ML execution provider, on the compute units in each name.
// Core ML programs (the MLProgram format) are made by ONNX Runtime in 32-bit floats, which can't be
// run by the Neural Engine: Core ML then falls back to the CPU without a word. So the older
// NeuralNetwork format, which is run by Core ML in 16-bit floats on the Neural Engine, is used
// wherever the Neural Engine is meant to be among the choices.
constexpr std::array kOrtBackends = {
    OrtConfig{.name = "ort-cpu"},
#if defined(VBB_HAS_APPLE)
    OrtConfig{.name = "ort-coreml-cpu", .coreml_format = "MLProgram", .coreml_units = "CPUOnly"},
    OrtConfig{.name = "ort-coreml-gpu", .coreml_format = "MLProgram", .coreml_units = "CPUAndGPU"},
    OrtConfig{.name = "ort-coreml-ane",
              .coreml_format = "NeuralNetwork",
              .coreml_units = "CPUAndNeuralEngine"},
    OrtConfig{.name = "ort-coreml-all", .coreml_format = "NeuralNetwork", .coreml_units = "ALL"},
#endif
};

constexpr auto kNames = [] {
  std::array<std::string_view, kOrtBackends.size()> names{};
  for (std::size_t i = 0; i < names.size(); ++i) names[i] = kOrtBackends[i].name;
  return names;
}();

}  // namespace

std::span<const std::string_view> backend_names() { return kNames; }

std::unique_ptr<Backend> make_backend(std::string_view name, const BackendOptions& options) {
  if (options.threads < 1) throw std::invalid_argument("at least 1 thread is needed by a backend");
  for (const OrtConfig& config : kOrtBackends) {
    if (config.name == name) return make_ort_backend(options, config);
  }

  std::string known;
  for (const std::string_view n : kNames) {
    if (!known.empty()) known += ", ";
    known += n;
  }
  throw std::invalid_argument("unknown backend '" + std::string(name) +
                              "'; the backends in this build are: " + known);
}

}  // namespace vbb
