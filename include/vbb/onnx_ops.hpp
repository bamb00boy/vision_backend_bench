#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "vbb/onnx_model.hpp"

// What each ONNX operation run by vbb's own engines (the MLX and MPSGraph backends) asks for, read
// from a node's attributes and constant inputs with ONNX's defaults and rules applied, so that an
// engine only has to carry it out. The operations are those found in YOLOX's models. For a setting
// that isn't supported, std::runtime_error is thrown, with the node named.
namespace vbb::onnx {

// The weights (initializers) of a graph, by name. The pointers point into the graph.
using Weights = std::unordered_map<std::string, const Tensor*>;
[[nodiscard]] Weights weights_of(const Graph& graph);

// The graph is checked to be one that can be run: a single input that isn't a weight, which must
// be a float tensor of a fixed 4-dimensional shape; at least one output; and nodes of the
// supported operations only, with enough inputs each. Every unsupported operation is named in the
// message. The input is returned.
const ValueInfo& check_graph(const Graph& graph, const Weights& weights);

// A 2-dimensional convolution (Conv). The kernel's size is given by its weights.
struct ConvParams {
  std::array<int, 2> strides{1, 1};     // along the height, then the width
  std::array<int, 2> dilations{1, 1};   // along the height, then the width
  std::array<int, 4> pads{0, 0, 0, 0};  // in ONNX's order: top, left, bottom, right
  int groups = 1;
};
[[nodiscard]] ConvParams conv_params(const Node& node);

// A 2-dimensional max-pooling (MaxPool). The padding never counts as a maximum.
struct PoolParams {
  std::array<int, 2> kernel{};          // height, width
  std::array<int, 2> strides{1, 1};     // along the height, then the width
  std::array<int, 4> pads{0, 0, 0, 0};  // top, left, bottom, right
};
[[nodiscard]] PoolParams max_pool_params(const Node& node);

// The whole factors by which the height and the width are enlarged by a Resize, which must be
// nearest-neighbour, with "asymmetric" coordinates and "floor" rounding: each value is repeated.
[[nodiscard]] std::array<int, 2> resize_factors(const Node& node, const Weights& weights);

// One axis of a Slice of a tensor, with ONNX's rules applied: negative positions are counted from
// the end, and the start and stop are clamped to the axis. The step is at least 1, and no longer
// than the axis (a longer one would take the same single element).
struct SliceAxis {
  std::size_t axis = 0;
  std::int64_t start = 0;
  std::int64_t stop = 0;
  std::int64_t step = 1;
};
[[nodiscard]] std::vector<SliceAxis> slice_params(const Node& node, const Weights& weights,
                                                  std::span<const std::int64_t> shape);

// The shape into which a tensor of `shape` is turned by a Reshape: a 0 keeps the size of that
// axis, and a -1 is worked out from the number of elements.
[[nodiscard]] std::vector<std::int64_t> reshape_params(const Node& node, const Weights& weights,
                                                       std::span<const std::int64_t> shape);

// The axis along which tensors with `rank` axes are joined by a Concat, counted from 0.
[[nodiscard]] std::size_t concat_axis(const Node& node, std::size_t rank);

// The order of the axes after a Transpose of a tensor with `rank` axes; reversed when not given.
[[nodiscard]] std::vector<std::size_t> transpose_perm(const Node& node, std::size_t rank);

}  // namespace vbb::onnx
