#include "ort_backend.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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

class OrtBackend final : public Backend {
 public:
  explicit OrtBackend(const BackendOptions& options) : threads_(options.threads) {}

  [[nodiscard]] std::string_view name() const override { return "ort-cpu"; }

  void load(const std::filesystem::path& model) override {
    // Checked first because ONNX Runtime's own message for a missing file is less clear.
    if (!std::filesystem::exists(model))
      throw std::runtime_error("no such model: " + model.string());

    Ort::SessionOptions options;
    // The thread count is always set: by default, one thread per core is started by ONNX Runtime,
    // and those would compete with the pipeline's own threads.
    options.SetIntraOpNumThreads(threads_);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    auto session = std::make_unique<Ort::Session>(env(), model.c_str(), options);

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
    if (!session_) throw std::logic_error("ort-cpu: run() was called before load()");
    if (in.shape != input_shape_) {
      throw std::invalid_argument("ort-cpu: an input of shape " + shape_text(input_shape_) +
                                  " is needed, not " + shape_text(in.shape));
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
      throw std::runtime_error("ort-cpu: a float output is needed");
    }
    const auto* p = outs[0].GetTensorData<float>();
    ModelOutput out;
    out.shape = info.GetShape();
    out.data.assign(p, p + info.GetElementCount());
    return out;
  }

 private:
  // One environment is shared by every session in the process, as is recommended by ONNX Runtime.
  static Ort::Env& env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "vbb");
    return env;
  }

  int threads_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::string input_name_;
  std::string output_name_;
  std::array<std::int64_t, 4> input_shape_{};
};

}  // namespace

std::unique_ptr<Backend> make_ort_backend(const BackendOptions& options) {
  return std::make_unique<OrtBackend>(options);
}

}  // namespace vbb
