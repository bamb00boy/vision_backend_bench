// The ONNX graph is run here by Apple's MLX: the nodes are taken in order, and each is carried out
// with MLX's operations, of which a lazy graph is built; the whole of it is traced once by
// mx::compile, which fuses what it can into fewer GPU kernels. What each node asks for is read by
// vbb/onnx_ops.hpp, which is shared with the MPSGraph backend. Only the operations found in models
// like YOLOX's are supported, and a model with any other is refused when it's loaded.
//
// MLX's convolutions work in the channels-last layout (NHWC), and ONNX's graphs in NCHW. So each
// value is marked with its layout: values are turned into NHWC where a convolution, pooling or
// resizing needs them, and back into NCHW only where their shape is changed (Reshape, Transpose).
#include "mlx_backend.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "vbb/onnx_model.hpp"
#include "vbb/onnx_ops.hpp"

namespace vbb {
namespace {

namespace mx = mlx::core;

// A value of the graph while it's run: an MLX array, and whether it's held in the channels-last
// layout (NHWC) instead of ONNX's NCHW.
struct Value {
  mx::array a;
  bool nhwc = false;
};

using Values = std::unordered_map<std::string, Value>;

[[noreturn]] void unsupported(const onnx::Node& node, const std::string& what) {
  throw std::runtime_error("in the " + node.op_type + " node '" + node.name + "', " + what +
                           " isn't supported");
}

// Axis `axis` of a 4-dimensional NCHW tensor, as an axis of the same tensor in NHWC.
int nhwc_axis(std::size_t axis) {
  constexpr std::array<int, 4> kAxes = {0, 3, 1, 2};
  return kAxes.at(axis);
}

// The shape of `v` as ONNX sees it, in NCHW.
std::vector<std::int64_t> onnx_shape(const Value& v) {
  const mx::Shape& s = v.a.shape();
  if (v.nhwc) return {s[0], s[3], s[1], s[2]};
  return {s.begin(), s.end()};
}

template <class T>
std::vector<int> to_ints(const T& v) {
  return {v.begin(), v.end()};
}

class MlxBackend final : public Backend {
 public:
  MlxBackend(std::string_view name, bool gpu)
      : name_(name), gpu_(gpu), device_(gpu ? mx::Device::gpu : mx::Device::cpu) {}

  [[nodiscard]] std::string_view name() const override { return name_; }
  [[nodiscard]] std::string notes() const override { return notes_; }
  [[nodiscard]] std::array<std::int64_t, 4> input_shape() const override { return input_shape_; }

  void load(const std::filesystem::path& model) override {
    // What was loaded before is let go first, so that a model that's refused leaves the backend
    // with no model, as before its first load, and not half-loaded with parts of both.
    compiled_ = nullptr;
    weights_.clear();
    input_shape_ = {};
    notes_.clear();
    if (!std::filesystem::exists(model))
      throw std::runtime_error("no such model: " + model.string());
    if (gpu_ && !mx::metal::is_available()) {
      throw std::runtime_error(name_ + ": no Metal GPU is available on this machine");
    }
    model_ = onnx::read_model(model);
    const onnx::Graph& graph = model_.graph;
    tensors_ = onnx::weights_of(graph);
    const onnx::ValueInfo* input = nullptr;
    try {
      input = &onnx::check_graph(graph, tensors_);
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(name_ + ": " + e.what());
    }

    // Every float weight that's read by a node is made into an MLX array here, once. A
    // convolution's weights are also rearranged from ONNX's OIHW into MLX's OHWI.
    std::vector<mx::array> made;
    for (const onnx::Node& n : graph.nodes) {
      for (std::size_t i = 0; i < n.inputs.size(); ++i) {
        const auto it = tensors_.find(n.inputs[i]);
        if (it == tensors_.end() || it->second->data_type != onnx::kFloat ||
            weights_.contains(it->first)) {
          continue;
        }
        const onnx::Tensor& t = *it->second;
        mx::array a(t.floats.begin(), mx::Shape(t.dims.begin(), t.dims.end()), mx::float32);
        if (n.op_type == "Conv" && i == 1 && a.ndim() == 4) {
          a = mx::contiguous(mx::transpose(a, {0, 2, 3, 1}, device_), false, device_);
        }
        weights_.emplace(t.name, a);
        made.push_back(a);
      }
    }
    mx::eval(made);

    input_name_ = input->name;
    output_name_ = graph.outputs.front().name;
    std::ranges::copy(input->shape, input_shape_.begin());
    compiled_ = mx::compile([this](const std::vector<mx::array>& in) {
      return std::vector<mx::array>{forward(in.front())};
    });
    notes_ = "the ONNX graph's " + std::to_string(graph.nodes.size()) + " nodes are run by MLX " +
             mx::version() + " on the " + (gpu_ ? "GPU" : "CPU") + ", as one compiled function";
  }

  ModelOutput run(const ModelInput& in) override {
    if (!compiled_) throw std::logic_error(name_ + ": run() was called before load()");
    if (in.shape != input_shape_) {
      throw std::invalid_argument(name_ + ": an input of the model's shape is needed");
    }
    const mx::array x(in.data, mx::Shape(in.shape.begin(), in.shape.end()), mx::float32);
    mx::array y = mx::contiguous(compiled_({x}).front(), false, device_);
    mx::eval(y);
    ModelOutput out;
    out.shape.assign(y.shape().begin(), y.shape().end());
    const float* p = y.data<float>();
    out.data.assign(p, p + y.size());
    return out;
  }

 private:
  // The output of the graph for `input` (NCHW), as a lazy MLX array.
  [[nodiscard]] mx::array forward(const mx::array& input) const {
    Values values;
    values.emplace(input_name_, Value{.a = input, .nhwc = false});
    for (const onnx::Node& n : model_.graph.nodes) {
      values.insert_or_assign(n.outputs.front(), apply(n, values));
    }
    return plain(values.at(output_name_)).a;
  }

  [[nodiscard]] Value apply(const onnx::Node& n, const Values& v) const {
    const std::string& op = n.op_type;
    if (op == "Conv") return conv(n, v);
    if (op == "Sigmoid") {
      const Value x = input(n, 0, v);
      return {.a = mx::sigmoid(x.a, device_), .nhwc = x.nhwc};
    }
    if (op == "Mul" || op == "Add") return binary(n, v);
    if (op == "Concat") return concat(n, v);
    if (op == "MaxPool") return max_pool(n, v);
    if (op == "Resize") return resize(n, v);
    if (op == "Slice") return slice(n, v);
    if (op == "Reshape") return reshape(n, v);
    return transpose(n, v);  // the only one left, as checked in load()
  }

  // Input `i` of node `n`: a value of the graph, or a weight.
  [[nodiscard]] Value input(const onnx::Node& n, std::size_t i, const Values& v) const {
    const std::string& name = n.inputs.at(i);
    if (const auto it = v.find(name); it != v.end()) return it->second;
    if (const auto it = weights_.find(name); it != weights_.end()) {
      return {.a = it->second, .nhwc = false};
    }
    unsupported(n, "an input that's neither computed nor a float weight ('" + name + "')");
  }

  [[nodiscard]] Value nhwc(const Value& v) const {
    if (v.nhwc) return v;
    if (v.a.ndim() != 4) throw std::runtime_error("mlx: a 4-dimensional value was expected");
    return {.a = mx::transpose(v.a, {0, 2, 3, 1}, device_), .nhwc = true};
  }

  [[nodiscard]] Value plain(const Value& v) const {
    if (!v.nhwc) return v;
    return {.a = mx::transpose(v.a, {0, 3, 1, 2}, device_), .nhwc = false};
  }

  [[nodiscard]] Value conv(const onnx::Node& n, const Values& v) const {
    const onnx::ConvParams p = onnx::conv_params(n);
    const mx::array x = nhwc(input(n, 0, v)).a;
    const auto w = weights_.find(n.inputs.at(1));
    if (w == weights_.end()) unsupported(n, "weights that aren't constant");
    mx::array y = mx::conv_general(x, w->second, to_ints(p.strides), {p.pads[0], p.pads[1]},
                                   {p.pads[2], p.pads[3]}, to_ints(p.dilations), {1, 1}, p.groups,
                                   false, device_);
    if (n.inputs.size() > 2 && !n.inputs[2].empty()) {
      y = mx::add(y, input(n, 2, v).a, device_);  // the bias, one per output channel (last axis)
    }
    return {.a = y, .nhwc = true};
  }

  [[nodiscard]] Value binary(const onnx::Node& n, const Values& v) const {
    Value a = input(n, 0, v);
    Value b = input(n, 1, v);
    if (a.nhwc != b.nhwc) {
      // A plain 4-dimensional operand is turned into NHWC; a single number needs nothing.
      Value& other = a.nhwc ? b : a;
      if (other.a.ndim() == 4) {
        other = nhwc(other);
      } else if (other.a.size() != 1) {
        unsupported(n, "broadcasting a tensor against a channels-last value");
      }
    }
    const bool layout = a.nhwc || b.nhwc;
    return {.a = n.op_type == "Mul" ? mx::multiply(a.a, b.a, device_) : mx::add(a.a, b.a, device_),
            .nhwc = layout};
  }

  [[nodiscard]] Value concat(const onnx::Node& n, const Values& v) const {
    std::vector<Value> in;
    in.reserve(n.inputs.size());
    for (std::size_t i = 0; i < n.inputs.size(); ++i) in.push_back(input(n, i, v));
    const bool all_nhwc = std::ranges::all_of(in, [](const Value& x) { return x.nhwc; });
    const std::size_t axis = onnx::concat_axis(n, in.front().a.ndim());
    std::vector<mx::array> arrays;
    arrays.reserve(in.size());
    for (const Value& x : in) arrays.push_back(all_nhwc ? x.a : plain(x).a);
    const int along = all_nhwc ? nhwc_axis(axis) : static_cast<int>(axis);
    return {.a = mx::concatenate(arrays, along, device_), .nhwc = all_nhwc};
  }

  // The maximum of `k` (at least 1) slices of `a` along `axis`, each `stride` apart, so that each
  // of the `out` results is the maximum of a window of `k` neighbours.
  [[nodiscard]] mx::array window_max(const mx::array& a, int axis, int k, int stride,
                                     int out) const {
    const auto rank = static_cast<std::size_t>(a.ndim());
    const auto ax = static_cast<std::size_t>(axis);
    // The slice that starts `i` places along: one element of each window.
    const auto shifted = [&](int i) {
      mx::Shape start(rank, 0);
      mx::Shape stop = a.shape();
      mx::Shape steps(rank, 1);
      start[ax] = i;
      stop[ax] = i + (out - 1) * stride + 1;
      steps[ax] = stride;
      return mx::slice(a, start, stop, steps, device_);
    };
    mx::array m = shifted(0);
    for (int i = 1; i < k; ++i) m = mx::maximum(m, shifted(i), device_);
    return m;
  }

  // As MLX's C++ core has no pooling operation, the window's maximum is built from strided slices,
  // first along the rows and then along the columns (the maximum of a rectangle is the maximum of
  // the maxima of its rows).
  [[nodiscard]] Value max_pool(const onnx::Node& n, const Values& v) const {
    const onnx::PoolParams p = onnx::max_pool_params(n);
    const mx::array x = nhwc(input(n, 0, v)).a;
    // The padding is filled with minus infinity, so that it's never the maximum.
    const mx::array padded =
        mx::pad(x, {1, 2}, mx::Shape{p.pads[0], p.pads[1]}, mx::Shape{p.pads[2], p.pads[3]},
                mx::array(-std::numeric_limits<float>::infinity()), "constant", device_);
    if (padded.shape(1) < p.kernel[0] || padded.shape(2) < p.kernel[1]) {
      unsupported(n, "a window larger than the padded input");
    }
    const int out_h = (padded.shape(1) - p.kernel[0]) / p.strides[0] + 1;
    const int out_w = (padded.shape(2) - p.kernel[1]) / p.strides[1] + 1;
    const mx::array rows = window_max(padded, 1, p.kernel[0], p.strides[0], out_h);
    return {.a = window_max(rows, 2, p.kernel[1], p.strides[1], out_w), .nhwc = true};
  }

  // Nearest-neighbour resizing by whole factors, as in YOLOX's upsampling: each value is repeated.
  [[nodiscard]] Value resize(const onnx::Node& n, const Values& v) const {
    const std::array<int, 2> factors = onnx::resize_factors(n, tensors_);
    const mx::array x = nhwc(input(n, 0, v)).a;
    const mx::array taller = mx::repeat(x, factors[0], 1, device_);
    return {.a = mx::repeat(taller, factors[1], 2, device_), .nhwc = true};
  }

  [[nodiscard]] Value slice(const onnx::Node& n, const Values& v) const {
    const Value x = input(n, 0, v);
    const auto rank = static_cast<std::size_t>(x.a.ndim());
    mx::Shape start(rank, 0);
    mx::Shape stop = x.a.shape();
    mx::Shape stride(rank, 1);
    for (const onnx::SliceAxis& s : onnx::slice_params(n, tensors_, onnx_shape(x))) {
      const auto axis = x.nhwc ? static_cast<std::size_t>(nhwc_axis(s.axis)) : s.axis;
      start[axis] = static_cast<int>(s.start);
      stop[axis] = static_cast<int>(s.stop);
      stride[axis] = static_cast<int>(s.step);
    }
    return {.a = mx::slice(x.a, start, stop, stride, device_), .nhwc = x.nhwc};
  }

  [[nodiscard]] Value reshape(const onnx::Node& n, const Values& v) const {
    const Value x = plain(input(n, 0, v));
    const std::vector<std::int64_t> to = onnx::reshape_params(n, tensors_, onnx_shape(x));
    return {.a = mx::reshape(x.a, mx::Shape(to.begin(), to.end()), device_), .nhwc = false};
  }

  [[nodiscard]] Value transpose(const onnx::Node& n, const Values& v) const {
    const Value x = plain(input(n, 0, v));
    const std::vector<std::size_t> perm = onnx::transpose_perm(n, x.a.ndim());
    return {.a = mx::transpose(x.a, to_ints(perm), device_), .nhwc = false};
  }

  std::string name_;
  bool gpu_;
  mx::Device device_;
  onnx::Model model_;
  onnx::Weights tensors_;                               // the weights, by name
  std::unordered_map<std::string, mx::array> weights_;  // the float ones, in MLX
  std::string input_name_;
  std::string output_name_;
  std::array<std::int64_t, 4> input_shape_{};
  std::string notes_;
  std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_;
};

}  // namespace

std::unique_ptr<Backend> make_mlx_backend(std::string_view name, bool gpu) {
  return std::make_unique<MlxBackend>(name, gpu);
}

}  // namespace vbb
