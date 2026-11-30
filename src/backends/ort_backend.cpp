#include "ort_backend.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace vbb {
namespace {

std::string shape_text(std::span<const std::int64_t> shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) text += ", ";
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

// The last summary logged by Core ML's execution provider of how much of a model is taken by it:
// "CoreMLExecutionProvider::GetCapability, number of partitions supported by CoreML: 1 number of
// nodes in the graph: 362 number of nodes supported by CoreML: 361".
struct CoreMLSummary {
  std::mutex mutex;
  std::string text;
};
CoreMLSummary& coreml_summary() {
  static CoreMLSummary summary;
  return summary;
}

// Everything logged by ONNX Runtime goes through here: warnings and errors are printed, and Core
// ML's summary is kept. It's called from C, so no exception may leave it.
void log_message(void* /*param*/, OrtLoggingLevel severity, const char* /*category*/,
                 const char* /*logid*/, const char* /*code_location*/, const char* message) {
  try {
    const std::string_view text = message;
    if (text.starts_with("CoreMLExecutionProvider::GetCapability")) {
      CoreMLSummary& summary = coreml_summary();
      const std::scoped_lock lock(summary.mutex);
      summary.text = text;
    }
    // ONNX Runtime's general warning that some nodes are left to its CPU code is left out, since
    // how much of the model is taken by Core ML is reported by vbb itself, from the summary above.
    if (text.starts_with("Some nodes were not assigned to the preferred execution providers") ||
        text.starts_with("Rerunning with verbose output on a non-minimal build")) {
      return;
    }
    if (severity >= ORT_LOGGING_LEVEL_WARNING) std::fprintf(stderr, "onnxruntime: %s\n", message);
  } catch (...) {  // NOLINT(bugprone-empty-catch): a lost log line is the lesser harm here
  }
}

// One environment is shared by every session in the process, as is recommended by ONNX Runtime.
// Its messages are taken from the "info" level, so that Core ML's summary is among them.
Ort::Env& env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_INFO, "vbb", log_message, nullptr);
  return env;
}

// Core ML's summary as a sentence, such as "361 of the 362 nodes are run by Core ML, in 1
// partition (MLProgram format, CPUAndGPU)".
std::string describe_coreml(const std::string& summary, const OrtConfig& config) {
  std::vector<std::string> numbers;
  for (std::size_t i = 0; i < summary.size();) {
    if (std::isdigit(static_cast<unsigned char>(summary[i])) == 0) {
      ++i;
      continue;
    }
    const std::size_t start = i;
    while (i < summary.size() && std::isdigit(static_cast<unsigned char>(summary[i])) != 0) ++i;
    numbers.push_back(summary.substr(start, i - start));
  }
  const std::string how = std::string(config.coreml_format) + " format, " + config.coreml_units;
  if (numbers.size() != 3) {
    return "the share of the model run by Core ML wasn't reported (" + how + ")";
  }
  return numbers[2] + " of the " + numbers[1] + " nodes are run by Core ML, in " + numbers[0] +
         (numbers[0] == "1" ? " partition (" : " partitions (") + how + ")";
}

class OrtBackend final : public Backend {
 public:
  OrtBackend(const BackendOptions& options, const OrtConfig& config)
      : threads_(options.threads), config_(config) {}

  [[nodiscard]] std::string_view name() const override { return config_.name; }
  [[nodiscard]] std::string notes() const override { return notes_; }
  [[nodiscard]] int cpu_threads() const override { return threads_; }

  void load(const std::filesystem::path& model) override {
    // Checked first because ONNX Runtime's own message for a missing file is less clear.
    if (!std::filesystem::exists(model))
      throw std::runtime_error("no such model: " + model.string());

    Ort::SessionOptions options;
    // The thread count is always set: by default, one thread per core is started by ONNX Runtime,
    // and those would compete with the pipeline's own threads. With Core ML, the threads are used
    // for any part of the model that isn't taken by Core ML.
    options.SetIntraOpNumThreads(threads_);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (config_.coreml_format != nullptr) {
      // ONNX Runtime's worker threads were found to spin, each on a core of its own, for the whole
      // of each run in which Core ML ran the model on the Neural Engine. With 2 threads, the
      // inference was slowed from about 5 ms to 8.4 ms by it, and 22 mJ of CPU energy were added
      // to each frame; with 6, it took 11.2 ms. Here, where nearly all of the work is Core ML's,
      // they're made to wait without spinning. On the CPU alone, where the threads do the work,
      // spinning is kept: the inference is faster with it (16.8 ms against 18.6 ms).
      options.AddConfigEntry("session.intra_op.allow_spinning", "0");
      options.AppendExecutionProvider("CoreML", {{"ModelFormat", config_.coreml_format},
                                                 {"MLComputeUnits", config_.coreml_units},
                                                 {"RequireStaticInputShapes", "1"}});
      const std::scoped_lock lock(coreml_summary().mutex);
      coreml_summary().text.clear();
    }
    auto session = std::make_unique<Ort::Session>(env(), model.c_str(), options);
    if (config_.coreml_format != nullptr) {
      std::string summary;
      {
        const std::scoped_lock lock(coreml_summary().mutex);
        summary = coreml_summary().text;
      }
      notes_ = describe_coreml(summary, config_);
    }

    if (session->GetInputCount() != 1 || session->GetOutputCount() < 1) {
      throw std::runtime_error("a model with one input and at least one output is needed: " +
                               model.string());
    }
    // The TypeInfo is kept in a variable: the shape information taken from it is only a view of it.
    const Ort::TypeInfo type = session->GetInputTypeInfo(0);
    const Ort::ConstTensorTypeAndShapeInfo info = type.GetTensorTypeAndShapeInfo();
    const std::vector<std::int64_t> shape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size() != 4 ||
        std::ranges::any_of(shape, [](std::int64_t d) { return d <= 0; })) {
      throw std::runtime_error(
          "a model whose input is a float tensor of a fixed NCHW shape is "
          "needed, not " +
          shape_text(shape) + ": " + model.string());
    }

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session->GetInputNameAllocated(0, allocator).get();
    output_name_ = session->GetOutputNameAllocated(0, allocator).get();
    std::ranges::copy(shape, input_shape_.begin());
    session_ = std::move(session);
  }

  [[nodiscard]] std::array<std::int64_t, 4> input_shape() const override { return input_shape_; }

  ModelOutput run(const ModelInput& in) override {
    if (!session_) throw std::logic_error(std::string(name()) + ": run() was called before load()");
    if (in.shape != input_shape_) {
      throw std::invalid_argument(std::string(name()) + ": an input of shape " +
                                  shape_text(input_shape_) + " is needed, not " +
                                  shape_text(in.shape));
    }
    // The input isn't written to by ONNX Runtime, but a non-const pointer is taken by its API.
    Ort::Value input = Ort::Value::CreateTensor<float>(
        memory_, const_cast<float*>(in.data), in.count(), in.shape.data(), in.shape.size());
    const std::array<const char*, 1> in_names = {input_name_.c_str()};
    const std::array<const char*, 1> out_names = {output_name_.c_str()};
    std::vector<Ort::Value> outs =
        session_->Run(Ort::RunOptions{nullptr}, in_names.data(), &input, 1, out_names.data(), 1);

    const Ort::TensorTypeAndShapeInfo info = outs[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::runtime_error(std::string(name()) + ": a float output is needed");
    }
    const auto* p = outs[0].GetTensorData<float>();
    ModelOutput out;
    out.shape = info.GetShape();
    out.data.assign(p, p + info.GetElementCount());
    return out;
  }

 private:
  int threads_;
  OrtConfig config_;
  std::string notes_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::string input_name_;
  std::string output_name_;
  std::array<std::int64_t, 4> input_shape_{};
};

}  // namespace

std::unique_ptr<Backend> make_ort_backend(const BackendOptions& options, const OrtConfig& config) {
  return std::make_unique<OrtBackend>(options, config);
}

}  // namespace vbb
