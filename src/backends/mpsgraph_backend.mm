// The ONNX graph is built here as an MPSGraph, Apple's graph engine for the GPU, and compiled into
// one executable when the model is loaded. The graph is read with vbb's own ONNX reader, each node
// is turned into the matching MPSGraph operation, and what each node asks for is read by
// vbb/onnx_ops.hpp, as for MLX. MPSGraph works in ONNX's own NCHW layout, so, unlike for MLX, no
// layout has to be tracked. At MPSGraph's default optimisation level, parts of the executable may
// be placed by MPSGraph itself on the Neural Engine or the CPU instead of the GPU.
//
// Objective-C objects are held under ARC (-fobjc-arc), also as members of the C++ classes, so they
// are released when their owners are destroyed.
#include "mpsgraph_backend.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "apple_support.hpp"
#include "vbb/onnx_model.hpp"
#include "vbb/onnx_ops.hpp"

namespace vbb {
namespace {

using apple::in_autorelease_pool;
using apple::numbers;

[[noreturn]] void unsupported(const onnx::Node& node, const std::string& what) {
  throw std::runtime_error("in the " + node.op_type + " node '" + node.name + "', " + what +
                           " isn't supported");
}

std::vector<std::int64_t> shape_of(MPSGraphTensor* t) {
  std::vector<std::int64_t> shape;
  for (NSNumber* d in t.shape) shape.push_back(d.longLongValue);
  return shape;
}

// The MPSGraph for an ONNX graph, built node by node.
class GraphBuilder {
 public:
  GraphBuilder(MPSGraph* graph, const onnx::Graph& onnx, const onnx::Weights& weights)
      : graph_(graph), onnx_(onnx), weights_(weights) {}

  // The graph's output tensor, for the input placeholder `input`.
  MPSGraphTensor* build(MPSGraphTensor* input, const std::string& input_name,
                        const std::string& output_name) {
    values_[input_name] = input;
    for (const onnx::Node& n : onnx_.nodes) values_[n.outputs.front()] = apply(n);
    const auto it = values_.find(output_name);
    if (it == values_.end()) throw std::runtime_error("the model's output isn't computed");
    return it->second;
  }

 private:
  MPSGraphTensor* apply(const onnx::Node& n) {
    const std::string& op = n.op_type;
    if (op == "Conv") return conv(n);
    if (op == "Sigmoid") return [graph_ sigmoidWithTensor:input(n, 0) name:nil];
    if (op == "Mul") {
      return [graph_ multiplicationWithPrimaryTensor:input(n, 0)
                                     secondaryTensor:input(n, 1)
                                                name:nil];
    }
    if (op == "Add") {
      return [graph_ additionWithPrimaryTensor:input(n, 0) secondaryTensor:input(n, 1) name:nil];
    }
    if (op == "Concat") return concat(n);
    if (op == "MaxPool") return max_pool(n);
    if (op == "Resize") return resize(n);
    if (op == "Slice") return slice(n);
    if (op == "Reshape") return reshape(n);
    return transpose(n);  // the only one left, as checked in load()
  }

  // Input `i` of node `n`: a value computed before, or a float weight, made a constant once.
  MPSGraphTensor* input(const onnx::Node& n, std::size_t i) {
    const std::string& name = n.inputs.at(i);
    if (const auto it = values_.find(name); it != values_.end()) return it->second;
    const auto w = weights_.find(name);
    if (w == weights_.end() || w->second->data_type != onnx::kFloat) {
      unsupported(n, "an input that's neither computed nor a float weight ('" + name + "')");
    }
    const onnx::Tensor& t = *w->second;
    // A weight without axes (a single number) is given one axis, which broadcasts the same way.
    const std::vector<std::int64_t> dims = t.dims.empty() ? std::vector<std::int64_t>{1} : t.dims;
    MPSGraphTensor* c = constant(t.floats, dims);
    values_[name] = c;
    return c;
  }

  MPSGraphTensor* constant(const std::vector<float>& values,
                           const std::vector<std::int64_t>& dims) {
    NSData* data = [NSData dataWithBytes:values.data() length:values.size() * sizeof(float)];
    return [graph_ constantWithData:data shape:numbers(dims) dataType:MPSDataTypeFloat32];
  }

  MPSGraphTensor* conv(const onnx::Node& n) {
    const onnx::ConvParams p = onnx::conv_params(n);
    MPSGraphConvolution2DOpDescriptor* d = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:static_cast<NSUInteger>(p.strides[1])
                      strideInY:static_cast<NSUInteger>(p.strides[0])
                dilationRateInX:static_cast<NSUInteger>(p.dilations[1])
                dilationRateInY:static_cast<NSUInteger>(p.dilations[0])
                         groups:static_cast<NSUInteger>(p.groups)
                    paddingLeft:static_cast<NSUInteger>(p.pads[1])
                   paddingRight:static_cast<NSUInteger>(p.pads[3])
                     paddingTop:static_cast<NSUInteger>(p.pads[0])
                  paddingBottom:static_cast<NSUInteger>(p.pads[2])
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                  weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    if (d == nil) unsupported(n, "this convolution");
    const auto w = weights_.find(n.inputs[1]);
    if (w == weights_.end() || w->second->data_type != onnx::kFloat ||
        w->second->dims.size() != 4) {
      unsupported(n, "weights that aren't constant");
    }
    MPSGraphTensor* y =
        [graph_ convolution2DWithSourceTensor:input(n, 0)
                                weightsTensor:constant(w->second->floats, w->second->dims)
                                   descriptor:d
                                         name:nil];
    if (n.inputs.size() > 2 && !n.inputs[2].empty()) {
      // The bias, one per output channel, shaped to be added along the channel axis.
      const auto b = weights_.find(n.inputs[2]);
      if (b == weights_.end() || b->second->data_type != onnx::kFloat) {
        unsupported(n, "a bias that isn't constant");
      }
      const auto channels = static_cast<std::int64_t>(b->second->floats.size());
      y = [graph_ additionWithPrimaryTensor:y
                            secondaryTensor:constant(b->second->floats, {1, channels, 1, 1})
                                       name:nil];
    }
    return y;
  }

  MPSGraphTensor* concat(const onnx::Node& n) {
    NSMutableArray<MPSGraphTensor*>* tensors = [NSMutableArray arrayWithCapacity:n.inputs.size()];
    for (std::size_t i = 0; i < n.inputs.size(); ++i) [tensors addObject:input(n, i)];
    const std::size_t axis = onnx::concat_axis(n, shape_of(tensors.firstObject).size());
    return [graph_ concatTensors:tensors dimension:static_cast<NSInteger>(axis) name:nil];
  }

  // The padding is added first, filled with minus infinity, so that it's never the maximum, as in
  // ONNX; the pooling itself is then given no padding of its own.
  MPSGraphTensor* max_pool(const onnx::Node& n) {
    const onnx::PoolParams p = onnx::max_pool_params(n);
    MPSGraphTensor* x = input(n, 0);
    if (shape_of(x).size() != 4) unsupported(n, "a pool of a tensor that isn't 4-dimensional");
    MPSGraphTensor* padded =
        [graph_ padTensor:x
            withPaddingMode:MPSGraphPaddingModeConstant
                leftPadding:numbers(std::array<int, 4>{0, 0, p.pads[0], p.pads[1]})
               rightPadding:numbers(std::array<int, 4>{0, 0, p.pads[2], p.pads[3]})
              constantValue:-std::numeric_limits<double>::infinity()
                       name:nil];
    MPSGraphPooling2DOpDescriptor* d = [MPSGraphPooling2DOpDescriptor
        descriptorWithKernelWidth:static_cast<NSUInteger>(p.kernel[1])
                     kernelHeight:static_cast<NSUInteger>(p.kernel[0])
                        strideInX:static_cast<NSUInteger>(p.strides[1])
                        strideInY:static_cast<NSUInteger>(p.strides[0])
                     paddingStyle:MPSGraphPaddingStyleExplicit
                       dataLayout:MPSGraphTensorNamedDataLayoutNCHW];
    if (d == nil) unsupported(n, "this pool");
    return [graph_ maxPooling2DWithSourceTensor:padded descriptor:d name:nil];
  }

  // Nearest-neighbour resizing by whole factors, with ONNX's "asymmetric" coordinates (the result
  // isn't centred) and "floor" rounding, so that each value is repeated.
  MPSGraphTensor* resize(const onnx::Node& n) {
    const std::array<int, 2> factors = onnx::resize_factors(n, weights_);
    MPSGraphTensor* x = input(n, 0);
    const std::vector<std::int64_t> shape = shape_of(x);
    if (shape.size() != 4) unsupported(n, "resizing a tensor that isn't 4-dimensional");
    const std::array<std::int32_t, 2> size = {static_cast<std::int32_t>(shape[2] * factors[0]),
                                              static_cast<std::int32_t>(shape[3] * factors[1])};
    MPSGraphTensor* size_tensor = [graph_ constantWithData:[NSData dataWithBytes:size.data()
                                                                          length:sizeof(size)]
                                                     shape:@[ @2 ]
                                                  dataType:MPSDataTypeInt32];
    return [graph_ resizeNearestWithTensor:x
                                sizeTensor:size_tensor
                       nearestRoundingMode:MPSGraphResizeNearestRoundingModeFloor
                              centerResult:NO
                              alignCorners:NO
                                    layout:MPSGraphTensorNamedDataLayoutNCHW
                                      name:nil];
  }

  MPSGraphTensor* slice(const onnx::Node& n) {
    MPSGraphTensor* x = input(n, 0);
    const std::vector<std::int64_t> shape = shape_of(x);
    std::vector<std::int64_t> starts(shape.size(), 0);
    std::vector<std::int64_t> ends = shape;
    std::vector<std::int64_t> strides(shape.size(), 1);
    for (const onnx::SliceAxis& s : onnx::slice_params(n, weights_, shape)) {
      starts[s.axis] = s.start;
      ends[s.axis] = s.stop;
      strides[s.axis] = s.step;
    }
    return [graph_ sliceTensor:x
                        starts:numbers(starts)
                          ends:numbers(ends)
                       strides:numbers(strides)
                          name:nil];
  }

  MPSGraphTensor* reshape(const onnx::Node& n) {
    MPSGraphTensor* x = input(n, 0);
    const std::vector<std::int64_t> to = onnx::reshape_params(n, weights_, shape_of(x));
    return [graph_ reshapeTensor:x withShape:numbers(to) name:nil];
  }

  MPSGraphTensor* transpose(const onnx::Node& n) {
    MPSGraphTensor* x = input(n, 0);
    const std::vector<std::size_t> perm = onnx::transpose_perm(n, shape_of(x).size());
    return [graph_ transposeTensor:x permutation:numbers(perm) name:nil];
  }

  MPSGraph* graph_;
  const onnx::Graph& onnx_;
  const onnx::Weights& weights_;
  std::unordered_map<std::string, MPSGraphTensor*> values_;
};

class MpsGraphBackend final : public Backend {
 public:
  explicit MpsGraphBackend(std::string_view name) : name_(name) {}

  [[nodiscard]] std::string_view name() const override { return name_; }
  [[nodiscard]] std::string notes() const override { return notes_; }
  [[nodiscard]] std::array<std::int64_t, 4> input_shape() const override { return input_shape_; }

  void load(const std::filesystem::path& model) override {
    // What was loaded before is let go first, so that a model that's refused leaves the backend
    // with no model.
    executable_ = nil;
    input_shape_ = {};
    notes_.clear();
    if (!std::filesystem::exists(model))
      throw std::runtime_error("no such model: " + model.string());
    in_autorelease_pool([&] {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (device == nil) throw std::runtime_error(name_ + ": no Metal GPU is available");
      const onnx::Model m = onnx::read_model(model);
      const onnx::Weights weights = onnx::weights_of(m.graph);
      const onnx::ValueInfo* input = nullptr;
      try {
        input = &onnx::check_graph(m.graph, weights);
      } catch (const std::runtime_error& e) {
        throw std::runtime_error(name_ + ": " + e.what());
      }
      std::array<std::int64_t, 4> shape{};
      std::ranges::copy(input->shape, shape.begin());

      MPSGraph* graph = [[MPSGraph alloc] init];
      MPSGraphTensor* placeholder = [graph placeholderWithShape:numbers(shape)
                                                       dataType:MPSDataTypeFloat32
                                                           name:nil];
      GraphBuilder builder(graph, m.graph, weights);
      MPSGraphTensor* output =
          builder.build(placeholder, input->name, m.graph.outputs.front().name);
      const std::vector<std::int64_t> out_shape = shape_of(output);
      if (out_shape.empty() ||
          std::ranges::any_of(out_shape, [](std::int64_t d) { return d < 1; })) {
        throw std::runtime_error(name_ + ": the shape of the model's output isn't fixed");
      }

      // The graph is compiled once for this input shape. MPSGraph's default optimisation level
      // (MPSGraphOptimizationLevel1) is kept.
      MPSGraphCompilationDescriptor* options = [[MPSGraphCompilationDescriptor alloc] init];
      MPSGraphShapedType* type = [[MPSGraphShapedType alloc] initWithShape:numbers(shape)
                                                                  dataType:MPSDataTypeFloat32];
      MPSGraphExecutable* executable =
          [graph compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                              feeds:@{placeholder : type}
                      targetTensors:@[ output ]
                   targetOperations:nil
              compilationDescriptor:options];
      if (executable == nil) throw std::runtime_error(name_ + ": the graph couldn't be compiled");

      // The input and the output are kept in buffers of memory shared by the CPU and the GPU,
      // made once: each frame is copied into the one, and each result out of the other.
      std::size_t in_count = 1;
      for (const std::int64_t d : shape) in_count *= static_cast<std::size_t>(d);
      std::size_t out_count = 1;
      for (const std::int64_t d : out_shape) out_count *= static_cast<std::size_t>(d);
      id<MTLBuffer> in_buffer = [device newBufferWithLength:in_count * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
      id<MTLBuffer> out_buffer = [device newBufferWithLength:out_count * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
      id<MTLCommandQueue> queue = [device newCommandQueue];
      if (in_buffer == nil || out_buffer == nil || queue == nil) {
        throw std::runtime_error(name_ + ": the GPU's buffers couldn't be made");
      }

      queue_ = queue;
      in_buffer_ = in_buffer;
      out_buffer_ = out_buffer;
      in_data_ = [[MPSGraphTensorData alloc] initWithMTLBuffer:in_buffer
                                                         shape:numbers(shape)
                                                      dataType:MPSDataTypeFloat32];
      out_data_ = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_buffer
                                                          shape:numbers(out_shape)
                                                       dataType:MPSDataTypeFloat32];
      in_count_ = in_count;
      out_count_ = out_count;
      out_shape_ = out_shape;
      input_shape_ = shape;
      executable_ = executable;
      notes_ = "the ONNX graph's " + std::to_string(m.graph.nodes.size()) +
               " nodes are run by MPSGraph on the " + std::string(device.name.UTF8String) +
               " GPU, as one compiled executable";
    });
  }

  ModelOutput run(const ModelInput& in) override {
    if (executable_ == nil) throw std::logic_error(name_ + ": run() was called before load()");
    if (in.shape != input_shape_) {
      throw std::invalid_argument(name_ + ": an input of the model's shape is needed");
    }
    ModelOutput out;
    in_autorelease_pool([&] {
      std::memcpy(in_buffer_.contents, in.data, in_count_ * sizeof(float));
      // The run is synchronous: it returns once the GPU has written the result.
      [executable_ runWithMTLCommandQueue:queue_
                              inputsArray:@[ in_data_ ]
                             resultsArray:@[ out_data_ ]
                      executionDescriptor:nil];
      const auto* result = static_cast<const float*>(out_buffer_.contents);
      out.data.assign(result, result + out_count_);
      out.shape = out_shape_;
    });
    return out;
  }

 private:
  std::string name_;
  MPSGraphExecutable* executable_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLBuffer> in_buffer_ = nil;
  id<MTLBuffer> out_buffer_ = nil;
  MPSGraphTensorData* in_data_ = nil;
  MPSGraphTensorData* out_data_ = nil;
  std::size_t in_count_ = 0;
  std::size_t out_count_ = 0;
  std::vector<std::int64_t> out_shape_;
  std::array<std::int64_t, 4> input_shape_{};
  std::string notes_;
};

}  // namespace

std::unique_ptr<Backend> make_mpsgraph_backend(std::string_view name) {
  return std::make_unique<MpsGraphBackend>(name);
}

}  // namespace vbb
