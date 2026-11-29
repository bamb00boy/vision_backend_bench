// The backends are chosen by name here.
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "coreml_backend.hpp"
#include "mpsgraph_backend.hpp"
#include "ort_backend.hpp"
#include "vbb/backend.hpp"
#if defined(VBB_HAS_MLX)
#include "mlx_backend.hpp"
#endif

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

// The backends in which a model exported for Core ML (an .mlpackage, made by
// scripts/export_coreml.py) is run by Core ML itself, on the compute units in each name.
struct CoreMlConfig {
  std::string_view name;
  ComputeUnits units;
};
#if defined(VBB_HAS_APPLE)
constexpr std::array kCoreMlBackends = {
    CoreMlConfig{.name = "coreml-cpu", .units = ComputeUnits::kCpuOnly},
    CoreMlConfig{.name = "coreml-gpu", .units = ComputeUnits::kCpuAndGpu},
    CoreMlConfig{.name = "coreml-ane", .units = ComputeUnits::kCpuAndNeuralEngine},
    CoreMlConfig{.name = "coreml-all", .units = ComputeUnits::kAll},
};
#else
constexpr std::array<CoreMlConfig, 0> kCoreMlBackends{};
#endif

// The backends in which the ONNX graph is run by vbb's own reading of it: built as an MPSGraph, for
// the GPU, or carried out by Apple's MLX, when MLX was found for the build.
#if defined(VBB_HAS_APPLE)
constexpr std::array kMpsGraphBackends = {std::string_view{"mpsgraph"}};
#else
constexpr std::array<std::string_view, 0> kMpsGraphBackends{};
#endif
struct MlxConfig {
  std::string_view name;
  bool gpu;
};
#if defined(VBB_HAS_MLX)
constexpr std::array kMlxBackends = {MlxConfig{.name = "mlx-gpu", .gpu = true},
                                     MlxConfig{.name = "mlx-cpu", .gpu = false}};
#else
constexpr std::array<MlxConfig, 0> kMlxBackends{};
#endif

constexpr auto kNames = [] {
  std::array<std::string_view, kOrtBackends.size() + kCoreMlBackends.size() +
                                   kMpsGraphBackends.size() + kMlxBackends.size()>
      names{};
  std::size_t i = 0;
  for (const OrtConfig& c : kOrtBackends) names[i++] = c.name;
  for (const CoreMlConfig& c : kCoreMlBackends) names[i++] = c.name;
  for (const std::string_view n : kMpsGraphBackends) names[i++] = n;
  for (const MlxConfig& c : kMlxBackends) names[i++] = c.name;
  return names;
}();

}  // namespace

std::span<const std::string_view> backend_names() { return kNames; }

std::unique_ptr<Backend> make_backend(std::string_view name, const BackendOptions& options) {
  if (options.threads < 1) throw std::invalid_argument("at least 1 thread is needed by a backend");
  for (const OrtConfig& config : kOrtBackends) {
    if (config.name == name) return make_ort_backend(options, config);
  }
#if defined(VBB_HAS_APPLE)
  for (const CoreMlConfig& config : kCoreMlBackends) {
    if (config.name == name) return make_coreml_backend(config.name, config.units);
  }
  for (const std::string_view n : kMpsGraphBackends) {
    if (n == name) return make_mpsgraph_backend(n);
  }
#endif
#if defined(VBB_HAS_MLX)
  for (const MlxConfig& config : kMlxBackends) {
    if (config.name == name) return make_mlx_backend(config.name, config.gpu);
  }
#endif

  std::string known;
  for (const std::string_view n : kNames) {
    if (!known.empty()) known += ", ";
    known += n;
  }
  throw std::invalid_argument("unknown backend '" + std::string(name) +
                              "'; the backends in this build are: " + known);
}

}  // namespace vbb
