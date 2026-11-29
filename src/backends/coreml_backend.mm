// A Core ML model (an .mlpackage, as made by scripts/export_coreml.py) is run here by Core ML
// itself, through its Objective-C API, on the compute units named by the backend. When it's loaded,
// the model is compiled by Core ML into a temporary folder (removed with the backend) and loaded
// for those compute units; both are timed as part of the cold start. Where Core ML plans to run
// each of the model's operations is read from its compute plan and reported in the notes.
#include "coreml_backend.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "apple_support.hpp"

namespace vbb {
namespace {

using apple::in_autorelease_pool;
using apple::numbers;
using apple::text;

MLComputeUnits core_ml_units(ComputeUnits units) {
  switch (units) {
    case ComputeUnits::kCpuOnly:
      return MLComputeUnitsCPUOnly;
    case ComputeUnits::kCpuAndGpu:
      return MLComputeUnitsCPUAndGPU;
    case ComputeUnits::kCpuAndNeuralEngine:
      return MLComputeUnitsCPUAndNeuralEngine;
    case ComputeUnits::kAll:
      return MLComputeUnitsAll;
  }
  return MLComputeUnitsAll;
}

const char* units_name(ComputeUnits units) {
  switch (units) {
    case ComputeUnits::kCpuOnly:
      return "CPUOnly";
    case ComputeUnits::kCpuAndGpu:
      return "CPUAndGPU";
    case ComputeUnits::kCpuAndNeuralEngine:
      return "CPUAndNeuralEngine";
    case ComputeUnits::kAll:
      return "All";
  }
  return "All";
}

std::vector<std::int64_t> to_vector(NSArray<NSNumber*>* values) {
  std::vector<std::int64_t> v;
  for (NSNumber* n in values) v.push_back(n.longLongValue);
  return v;
}

// The elements of a multi-array, which may be laid out with gaps between its rows (`strides`), are
// copied into `dst`, packed and converted to float.
template <class T>
void copy_packed(const T* src, const std::vector<std::int64_t>& shape,
                 const std::vector<std::int64_t>& strides, float* dst) {
  const std::size_t outer = shape.size() - 1;
  const std::int64_t row = shape.back();
  const std::int64_t step = strides.back();
  std::int64_t rows = 1;
  for (std::size_t a = 0; a < outer; ++a) rows *= shape[a];
  std::vector<std::int64_t> index(outer, 0);
  for (std::int64_t r = 0; r < rows; ++r) {
    std::int64_t offset = 0;
    for (std::size_t a = 0; a < outer; ++a) offset += index[a] * strides[a];
    const T* s = src + offset;
    if constexpr (std::is_same_v<T, float>) {
      if (step == 1) {
        std::memcpy(dst, s, static_cast<std::size_t>(row) * sizeof(float));
        dst += row;
      } else {
        for (std::int64_t k = 0; k < row; ++k) *dst++ = s[k * step];
      }
    } else {
      for (std::int64_t k = 0; k < row; ++k) *dst++ = static_cast<float>(s[k * step]);
    }
    for (std::size_t a = outer; a-- > 0;) {
      if (++index[a] < shape[a]) break;
      index[a] = 0;
    }
  }
}

// How much of a model Core ML plans to run on each kind of compute device.
struct Tally {
  std::array<int, 3> operations{};  // the CPU, the GPU, the Neural Engine
  std::array<double, 3> cost{};     // Core ML's estimate of each one's share of the work
  bool has_cost = false;
};

std::size_t device_index(id<MLComputeDeviceProtocol> device) {
  if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]]) return 2;
  if ([device isKindOfClass:[MLGPUComputeDevice class]]) return 1;
  return 0;
}

void tally_block(MLComputePlan* plan, MLModelStructureProgramBlock* block, Tally& t) {
  for (MLModelStructureProgramOperation* op in block.operations) {
    // Operations that aren't run, such as constants, have no device.
    if (MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:op]) {
      const std::size_t d = device_index(usage.preferredComputeDevice);
      ++t.operations.at(d);
      if (MLComputePlanCost* cost = [plan estimatedCostOfMLProgramOperation:op]) {
        t.cost.at(d) += cost.weight;
        t.has_cost = true;
      }
    }
    for (MLModelStructureProgramBlock* inner in op.blocks) tally_block(plan, inner, t);
  }
}

// The compute plan, in one sentence: how many operations Core ML plans for each device.
std::string describe(MLComputePlan* plan) {
  Tally t;
  const char* kind = "operations";
  if (MLModelStructureProgram* program = plan.modelStructure.program) {
    for (NSString* name in program.functions) tally_block(plan, program.functions[name].block, t);
  } else if (MLModelStructureNeuralNetwork* network = plan.modelStructure.neuralNetwork) {
    kind = "layers";
    for (MLModelStructureNeuralNetworkLayer* layer in network.layers) {
      if (MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForNeuralNetworkLayer:layer]) {
        ++t.operations.at(device_index(usage.preferredComputeDevice));
      }
    }
  } else {
    return "Core ML's compute plan doesn't describe this kind of model";
  }
  constexpr std::array<const char*, 3> kDevices = {"the CPU", "the GPU", "the Neural Engine"};
  const int total = t.operations[0] + t.operations[1] + t.operations[2];
  std::string s = "Core ML plans its " + std::to_string(total) + " " + kind + " for ";
  bool first = true;
  for (std::size_t d = 3; d-- > 0;) {
    if (t.operations.at(d) == 0) continue;
    s += first ? "" : ", ";
    s += kDevices.at(d) + std::string(" (") + std::to_string(t.operations.at(d));
    if (t.has_cost) {
      std::array<char, 32> share{};
      std::snprintf(share.data(), share.size(), ", %.1f%% of the cost", 100.0 * t.cost.at(d));
      s += share.data();
    }
    s += ')';
    first = false;
  }
  return s;
}

class CoreMlBackend final : public Backend {
 public:
  CoreMlBackend(std::string_view name, ComputeUnits units) : name_(name), units_(units) {}
  ~CoreMlBackend() override {
    model_ = nil;
    remove_compiled();
  }
  CoreMlBackend(const CoreMlBackend&) = delete;
  CoreMlBackend& operator=(const CoreMlBackend&) = delete;
  CoreMlBackend(CoreMlBackend&&) = delete;
  CoreMlBackend& operator=(CoreMlBackend&&) = delete;

  [[nodiscard]] std::string_view name() const override { return name_; }
  [[nodiscard]] std::array<std::int64_t, 4> input_shape() const override { return input_shape_; }

  // The compute plan is worked out on the first call, not when the model is loaded, so that it
  // isn't counted in the load time: it's a diagnosis, which an application wouldn't make.
  [[nodiscard]] std::string notes() const override {
    if (model_ == nil) return {};
    if (!plan_) plan_ = compute_plan();
    return notes_ + "; " + *plan_;
  }

  void load(const std::filesystem::path& model) override {
    // What was loaded before is let go first, so that a model that's refused leaves the backend
    // with no model.
    model_ = nil;
    input_shape_ = {};
    notes_.clear();
    plan_.reset();
    remove_compiled();
    if (!std::filesystem::exists(model))
      throw std::runtime_error("no such model: " + model.string());
    in_autorelease_pool([&] {
      NSError* error = nil;
      NSURL* source = [NSURL fileURLWithPath:@(model.c_str())];
      NSURL* compiled = [MLModel compileModelAtURL:source error:&error];
      if (compiled == nil) {
        throw std::runtime_error(name_ +
                                 ": the model couldn't be compiled by Core ML: " + text(error));
      }
      compiled_ = compiled.path.UTF8String;
      MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
      config.computeUnits = core_ml_units(units_);
      MLModel* loaded = [MLModel modelWithContentsOfURL:compiled configuration:config error:&error];
      if (loaded == nil) {
        throw std::runtime_error(name_ +
                                 ": the model couldn't be loaded by Core ML: " + text(error));
      }

      // One input, a float32 multi-array of a fixed NCHW shape, and one multi-array output.
      MLModelDescription* description = loaded.modelDescription;
      MLFeatureDescription* in = description.inputDescriptionsByName.allValues.firstObject;
      MLMultiArrayConstraint* constraint = in.multiArrayConstraint;
      const std::vector<std::int64_t> shape = to_vector(constraint.shape);
      if (description.inputDescriptionsByName.count != 1 || in.type != MLFeatureTypeMultiArray ||
          constraint.dataType != MLMultiArrayDataTypeFloat32 || shape.size() != 4 ||
          std::ranges::any_of(shape, [](std::int64_t d) { return d <= 0; })) {
        throw std::runtime_error(name_ +
                                 ": a model whose one input is a float32 multi-array of a fixed "
                                 "NCHW shape is needed");
      }
      MLFeatureDescription* out = description.outputDescriptionsByName.allValues.firstObject;
      if (description.outputDescriptionsByName.count != 1 || out.type != MLFeatureTypeMultiArray) {
        throw std::runtime_error(name_ + ": a model with one multi-array output is needed");
      }

      // The model's format and precision, as recorded by scripts/export_coreml.py.
      NSDictionary* metadata = description.metadata[MLModelCreatorDefinedKey];
      NSString* format =
          [metadata isKindOfClass:[NSDictionary class]] ? metadata[@"vbb.format"] : nil;
      std::ranges::copy(shape, input_shape_.begin());
      input_name_ = in.name;
      output_name_ = out.name;
      in_shape_ = numbers(shape);
      in_strides_ = numbers(std::array<std::int64_t, 4>{shape[1] * shape[2] * shape[3],
                                                        shape[2] * shape[3], shape[3], 1});
      config_ = config;
      compiled_url_ = compiled;
      notes_ = std::string("the Core ML model") +
               (format != nil ? " (" + std::string(format.UTF8String) + ")" : "") +
               " is run by Core ML with the compute units " + units_name(units_);
      model_ = loaded;
    });
  }

  ModelOutput run(const ModelInput& in) override {
    if (model_ == nil) throw std::logic_error(name_ + ": run() was called before load()");
    if (in.shape != input_shape_) {
      throw std::invalid_argument(name_ + ": an input of the model's shape is needed");
    }
    ModelOutput result;
    in_autorelease_pool([&] {
      NSError* error = nil;
      // Core ML only reads its inputs, so the frame's buffer is lent to it as it is, without a
      // copy (the cast only drops the const that Core ML's interface doesn't have).
      MLMultiArray* x = [[MLMultiArray alloc] initWithDataPointer:const_cast<float*>(in.data)
                                                            shape:in_shape_
                                                         dataType:MLMultiArrayDataTypeFloat32
                                                          strides:in_strides_
                                                      deallocator:nil
                                                            error:&error];
      if (x == nil)
        throw std::runtime_error(name_ + ": the input couldn't be made: " + text(error));
      MLDictionaryFeatureProvider* features =
          [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{input_name_ : x} error:&error];
      if (features == nil) throw std::runtime_error(name_ + ": " + text(error));
      id<MLFeatureProvider> prediction = [model_ predictionFromFeatures:features error:&error];
      if (prediction == nil) {
        throw std::runtime_error(name_ + ": Core ML's prediction failed: " + text(error));
      }
      MLMultiArray* y = [prediction featureValueForName:output_name_].multiArrayValue;
      if (y == nil) throw std::runtime_error(name_ + ": the model's output is missing");
      copy_out(y, result);
    });
    return result;
  }

 private:
  // The output, which Core ML may give as 16-bit floats and with gaps between its rows, is copied
  // out packed, in 32-bit floats.
  void copy_out(MLMultiArray* y, ModelOutput& result) const {
    const std::vector<std::int64_t> shape = to_vector(y.shape);
    const std::vector<std::int64_t> strides = to_vector(y.strides);
    if (shape.empty() || strides.size() != shape.size()) {
      throw std::runtime_error(name_ + ": the model's output has no shape");
    }
    result.shape = shape;
    result.data.resize(static_cast<std::size_t>(y.count));
    float* dst = result.data.data();
    const MLMultiArrayDataType type = y.dataType;
    __block bool copied = false;
    [y getBytesWithHandler:^(const void* bytes, NSInteger /*size*/) {
      if (type == MLMultiArrayDataTypeFloat32) {
        copy_packed(static_cast<const float*>(bytes), shape, strides, dst);
        copied = true;
      } else if (type == MLMultiArrayDataTypeFloat16) {
        copy_packed(static_cast<const _Float16*>(bytes), shape, strides, dst);
        copied = true;
      }
    }];
    if (!copied) throw std::runtime_error(name_ + ": an output of 16- or 32-bit floats is needed");
  }

  [[nodiscard]] std::string compute_plan() const {
    // The plan is made by Core ML in the background; it's waited for here.
    __block std::string summary = "Core ML's compute plan couldn't be made";
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [MLComputePlan loadContentsOfURL:compiled_url_
                       configuration:config_
                   completionHandler:^(MLComputePlan* plan, NSError* /*error*/) {
                     if (plan != nil) summary = describe(plan);
                     dispatch_semaphore_signal(done);
                   }];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC)) != 0) {
      return "Core ML's compute plan wasn't ready within a minute";
    }
    return summary;
  }

  void remove_compiled() {
    if (compiled_.empty()) return;
    std::error_code ignored;
    std::filesystem::remove_all(compiled_, ignored);
    compiled_.clear();
  }

  std::string name_;
  ComputeUnits units_;
  MLModel* model_ = nil;
  MLModelConfiguration* config_ = nil;
  NSURL* compiled_url_ = nil;
  NSString* input_name_ = nil;
  NSString* output_name_ = nil;
  NSArray<NSNumber*>* in_shape_ = nil;
  NSArray<NSNumber*>* in_strides_ = nil;
  std::filesystem::path compiled_;  // the folder of the compiled model, removed with the backend
  std::array<std::int64_t, 4> input_shape_{};
  std::string notes_;
  mutable std::optional<std::string> plan_;
};

}  // namespace

std::unique_ptr<Backend> make_coreml_backend(std::string_view name, ComputeUnits units) {
  return std::make_unique<CoreMlBackend>(name, units);
}

}  // namespace vbb
