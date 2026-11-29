#include "vbb/onnx_ops.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vbb::onnx {
namespace {

// The supported operations, each with the number of inputs it needs at least.
struct Operation {
  std::string_view name;
  std::size_t inputs;
};
constexpr std::array kOperations = {
    Operation{.name = "Add", .inputs = 2},    Operation{.name = "Concat", .inputs = 1},
    Operation{.name = "Conv", .inputs = 2},   Operation{.name = "MaxPool", .inputs = 1},
    Operation{.name = "Mul", .inputs = 2},    Operation{.name = "Reshape", .inputs = 2},
    Operation{.name = "Resize", .inputs = 3}, Operation{.name = "Sigmoid", .inputs = 1},
    Operation{.name = "Slice", .inputs = 3},  Operation{.name = "Transpose", .inputs = 1},
};

[[noreturn]] void unsupported(const Node& n, const std::string& what) {
  throw std::runtime_error("in the " + n.op_type + " node '" + n.name + "', " + what +
                           " isn't supported");
}

// The attribute `name` as a list of whole numbers, or `fallback` when the node hasn't got it.
std::vector<std::int64_t> ints_or(const Node& n, const char* name,
                                  std::vector<std::int64_t> fallback) {
  if (const Attribute* a = n.attribute(name)) return a->ints;
  return fallback;
}

std::int64_t int_or(const Node& n, const char* name, std::int64_t fallback) {
  const Attribute* a = n.attribute(name);
  return a != nullptr ? a->i : fallback;
}

std::string text_or(const Node& n, const char* name, const char* fallback) {
  const Attribute* a = n.attribute(name);
  return a != nullptr ? a->s : std::string(fallback);
}

// `v` as an int, for an engine's interface, which must be at least `least`.
int small(const Node& n, std::int64_t v, std::int64_t least, const char* what) {
  if (v < least || v > std::numeric_limits<int>::max()) {
    unsupported(n, std::string(what) + " of " + std::to_string(v));
  }
  return static_cast<int>(v);
}

void check_no_auto_pad(const Node& n) {
  const std::string pad = text_or(n, "auto_pad", "NOTSET");
  if (pad != "NOTSET") unsupported(n, "auto_pad " + pad);
}

// The constant whole numbers given to `n` as its input `i`, such as a Slice's starts.
const std::vector<std::int64_t>& constant_ints(const Node& n, const Weights& w, std::size_t i) {
  const auto it = i < n.inputs.size() ? w.find(n.inputs[i]) : w.end();
  if (it == w.end() || (it->second->data_type != kInt64 && it->second->data_type != kInt32)) {
    unsupported(n, "input " + std::to_string(i) + " other than a constant list of whole numbers");
  }
  return it->second->ints;
}

bool has_input(const Node& n, std::size_t i) { return i < n.inputs.size() && !n.inputs[i].empty(); }

}  // namespace

Weights weights_of(const Graph& graph) {
  Weights w;
  for (const Tensor& t : graph.initializers) w.emplace(t.name, &t);
  return w;
}

const ValueInfo& check_graph(const Graph& graph, const Weights& weights) {
  const ValueInfo* input = nullptr;
  for (const ValueInfo& v : graph.inputs) {
    if (weights.contains(v.name)) continue;
    if (input != nullptr) throw std::runtime_error("a model with one input is needed");
    input = &v;
  }
  if (input == nullptr || input->elem_type != kFloat || input->shape.size() != 4 ||
      std::ranges::any_of(input->shape, [](std::int64_t d) { return d <= 0; })) {
    throw std::runtime_error(
        "a model whose input is a float tensor of a fixed NCHW shape is needed");
  }
  if (graph.outputs.empty()) throw std::runtime_error("the model has no output");

  std::set<std::string> missing;
  for (const Node& n : graph.nodes) {
    const auto op = std::ranges::find(kOperations, n.op_type, &Operation::name);
    if (!n.domain.empty() || op == kOperations.end()) {
      missing.insert(n.op_type);
    } else if (n.inputs.size() < op->inputs || n.outputs.empty()) {
      throw std::runtime_error("the " + n.op_type + " node '" + n.name +
                               "' hasn't got the inputs and output it needs");
    }
  }
  if (!missing.empty()) {
    std::string list;
    for (const std::string& op : missing) list += (list.empty() ? "" : ", ") + op;
    throw std::runtime_error("these operations of the model aren't supported: " + list);
  }
  return *input;
}

ConvParams conv_params(const Node& node) {
  check_no_auto_pad(node);
  const std::vector<std::int64_t> strides = ints_or(node, "strides", {1, 1});
  const std::vector<std::int64_t> dilations = ints_or(node, "dilations", {1, 1});
  const std::vector<std::int64_t> pads = ints_or(node, "pads", {0, 0, 0, 0});
  if (strides.size() != 2 || dilations.size() != 2 || pads.size() != 4) {
    unsupported(node, "a convolution that isn't 2-dimensional");
  }
  ConvParams p;
  for (std::size_t i = 0; i < 2; ++i) {
    p.strides.at(i) = small(node, strides[i], 1, "a stride");
    p.dilations.at(i) = small(node, dilations[i], 1, "a dilation");
  }
  for (std::size_t i = 0; i < 4; ++i) p.pads.at(i) = small(node, pads[i], 0, "a padding");
  p.groups = small(node, int_or(node, "group", 1), 1, "a group count");
  return p;
}

PoolParams max_pool_params(const Node& node) {
  const std::vector<std::int64_t> kernel = ints_or(node, "kernel_shape", {});
  if (kernel.size() != 2) unsupported(node, "a pool that isn't 2-dimensional");
  if (int_or(node, "ceil_mode", 0) != 0) unsupported(node, "ceil_mode");
  if (std::ranges::any_of(ints_or(node, "dilations", {1, 1}),
                          [](std::int64_t d) { return d != 1; })) {
    unsupported(node, "dilation");
  }
  check_no_auto_pad(node);
  if (node.outputs.size() > 1) unsupported(node, "the output of the indices");
  const std::vector<std::int64_t> strides = ints_or(node, "strides", {1, 1});
  const std::vector<std::int64_t> pads = ints_or(node, "pads", {0, 0, 0, 0});
  if (strides.size() != 2 || pads.size() != 4) unsupported(node, "a pool that isn't 2-dimensional");
  PoolParams p;
  for (std::size_t i = 0; i < 2; ++i) {
    p.kernel.at(i) = small(node, kernel[i], 1, "a window size");
    p.strides.at(i) = small(node, strides[i], 1, "a stride");
  }
  for (std::size_t i = 0; i < 4; ++i) p.pads.at(i) = small(node, pads[i], 0, "a padding");
  return p;
}

std::array<int, 2> resize_factors(const Node& node, const Weights& weights) {
  if (text_or(node, "mode", "nearest") != "nearest" ||
      text_or(node, "coordinate_transformation_mode", "half_pixel") != "asymmetric" ||
      text_or(node, "nearest_mode", "round_prefer_floor") != "floor") {
    unsupported(node, "resizing other than nearest-neighbour with asymmetric coordinates");
  }
  const auto it = has_input(node, 2) ? weights.find(node.inputs[2]) : weights.end();
  if (it == weights.end() || it->second->floats.size() != 4) {
    unsupported(node, "resizing without four constant scales");
  }
  const std::vector<float>& scales = it->second->floats;
  const auto whole = [](float s) {
    return s >= 1.0f && s <= 1024.0f && s == static_cast<float>(static_cast<int>(s));
  };
  if (scales[0] != 1.0f || scales[1] != 1.0f || !whole(scales[2]) || !whole(scales[3])) {
    unsupported(node, "scales other than whole factors of the height and width");
  }
  return {static_cast<int>(scales[2]), static_cast<int>(scales[3])};
}

std::vector<SliceAxis> slice_params(const Node& node, const Weights& weights,
                                    std::span<const std::int64_t> shape) {
  const std::vector<std::int64_t>& starts = constant_ints(node, weights, 1);
  const std::vector<std::int64_t>& ends = constant_ints(node, weights, 2);
  std::vector<std::int64_t> axes(starts.size());
  std::iota(axes.begin(), axes.end(), std::int64_t{0});
  if (has_input(node, 3)) axes = constant_ints(node, weights, 3);
  std::vector<std::int64_t> steps(starts.size(), 1);
  if (has_input(node, 4)) steps = constant_ints(node, weights, 4);
  if (ends.size() != starts.size() || axes.size() != starts.size() ||
      steps.size() != starts.size()) {
    unsupported(node, "lists of starts, ends, axes and steps of different lengths");
  }

  const auto rank = static_cast<std::int64_t>(shape.size());
  std::vector<SliceAxis> out;
  for (std::size_t j = 0; j < starts.size(); ++j) {
    const std::int64_t axis = axes[j] < 0 ? axes[j] + rank : axes[j];
    if (axis < 0 || axis >= rank) unsupported(node, "an axis out of range");
    if (steps[j] < 1) unsupported(node, "a step that isn't positive");
    const std::int64_t dim = shape[static_cast<std::size_t>(axis)];
    // Negative positions are counted from the end, and both are clamped to the axis: an end of
    // the largest int64, which is written by PyTorch's export for "to the end", becomes the
    // axis's size.
    const std::int64_t start =
        std::clamp(starts[j] < 0 ? starts[j] + dim : starts[j], std::int64_t{0}, dim);
    const std::int64_t stop =
        std::clamp(ends[j] < 0 ? ends[j] + dim : ends[j], std::int64_t{0}, dim);
    // A step longer than the axis takes the same single element as a step of the axis's length.
    out.push_back({.axis = static_cast<std::size_t>(axis),
                   .start = start,
                   .stop = std::max(start, stop),
                   .step = std::min(steps[j], std::max(dim, std::int64_t{1}))});
  }
  return out;
}

std::vector<std::int64_t> reshape_params(const Node& node, const Weights& weights,
                                         std::span<const std::int64_t> shape) {
  if (int_or(node, "allowzero", 0) != 0) unsupported(node, "allowzero");
  std::vector<std::int64_t> to = constant_ints(node, weights, 1);
  const std::int64_t count =
      std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
  std::int64_t known = 1;
  std::size_t worked_out = to.size();  // the position of the -1, if any
  for (std::size_t i = 0; i < to.size(); ++i) {
    if (to[i] == 0) {
      if (i >= shape.size()) unsupported(node, "a 0 beyond the input's axes");
      to[i] = shape[i];
    }
    if (to[i] == -1) {
      if (worked_out != to.size()) unsupported(node, "more than one -1");
      worked_out = i;
    } else if (to[i] < 1) {
      unsupported(node, "a size of " + std::to_string(to[i]));
    } else {
      known *= to[i];
    }
  }
  if (worked_out != to.size()) {
    if (count % known != 0) unsupported(node, "a -1 that can't be worked out");
    to[worked_out] = count / known;
  } else if (known != count) {
    unsupported(node, "a shape with another number of elements");
  }
  return to;
}

std::size_t concat_axis(const Node& node, std::size_t rank) {
  const Attribute* a = node.attribute("axis");
  if (a == nullptr) unsupported(node, "a concatenation without an axis");
  const auto r = static_cast<std::int64_t>(rank);
  const std::int64_t axis = a->i < 0 ? a->i + r : a->i;
  if (axis < 0 || axis >= r) unsupported(node, "an axis out of range");
  return static_cast<std::size_t>(axis);
}

std::vector<std::size_t> transpose_perm(const Node& node, std::size_t rank) {
  std::vector<std::size_t> perm(rank);
  const Attribute* a = node.attribute("perm");
  if (a == nullptr) {
    for (std::size_t i = 0; i < rank; ++i) perm[i] = rank - 1 - i;
    return perm;
  }
  if (a->ints.size() != rank) unsupported(node, "a permutation of another number of axes");
  std::vector<bool> seen(rank, false);
  for (std::size_t i = 0; i < rank; ++i) {
    const std::int64_t p = a->ints[i];
    if (p < 0 || std::cmp_greater_equal(p, rank) || seen[static_cast<std::size_t>(p)]) {
      unsupported(node, "a permutation that isn't one");
    }
    seen[static_cast<std::size_t>(p)] = true;
    perm[i] = static_cast<std::size_t>(p);
  }
  return perm;
}

}  // namespace vbb::onnx
