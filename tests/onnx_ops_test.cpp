#include "vbb/onnx_ops.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "vbb/onnx_model.hpp"

namespace {

using vbb::onnx::Attribute;
using vbb::onnx::Graph;
using vbb::onnx::Node;
using vbb::onnx::Tensor;
using vbb::onnx::ValueInfo;
using vbb::onnx::Weights;

Attribute ints(const char* name, std::vector<std::int64_t> v) {
  Attribute a;
  a.name = name;
  a.type = 7;
  a.ints = std::move(v);
  return a;
}

Attribute whole(const char* name, std::int64_t v) {
  Attribute a;
  a.name = name;
  a.type = 2;
  a.i = v;
  return a;
}

Attribute text(const char* name, const char* s) {
  Attribute a;
  a.name = name;
  a.type = 3;
  a.s = s;
  return a;
}

Node node(const char* op, std::vector<std::string> inputs, std::vector<Attribute> attributes = {}) {
  Node n;
  n.name = std::string(op) + "_0";
  n.op_type = op;
  n.inputs = std::move(inputs);
  n.outputs = {"y"};
  n.attributes = std::move(attributes);
  return n;
}

Tensor whole_numbers(const char* name, std::vector<std::int64_t> v) {
  Tensor t;
  t.name = name;
  t.data_type = vbb::onnx::kInt64;
  t.dims = {static_cast<std::int64_t>(v.size())};
  t.ints = std::move(v);
  return t;
}

Tensor floats(const char* name, std::vector<float> v) {
  Tensor t;
  t.name = name;
  t.data_type = vbb::onnx::kFloat;
  t.dims = {static_cast<std::int64_t>(v.size())};
  t.floats = std::move(v);
  return t;
}

Weights weights(const std::vector<Tensor>& tensors) {
  Weights w;
  for (const Tensor& t : tensors) w.emplace(t.name, &t);
  return w;
}

// The message of the std::runtime_error thrown by `f`, or "nothing was thrown".
template <class F>
std::string error_of(F&& f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "nothing was thrown";
}

bool contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

constexpr std::int64_t kLargest = std::numeric_limits<std::int64_t>::max();
constexpr std::array<std::int64_t, 4> kImage = {1, 3, 416, 416};

}  // namespace

TEST(OnnxOps, ReadsAConvolutionWithItsDefaults) {
  const vbb::onnx::ConvParams p = vbb::onnx::conv_params(node("Conv", {"x", "w"}));
  EXPECT_EQ(p.strides, (std::array<int, 2>{1, 1}));
  EXPECT_EQ(p.dilations, (std::array<int, 2>{1, 1}));
  EXPECT_EQ(p.pads, (std::array<int, 4>{0, 0, 0, 0}));
  EXPECT_EQ(p.groups, 1);
}

TEST(OnnxOps, ReadsAConvolutionsSettings) {
  const vbb::onnx::ConvParams p = vbb::onnx::conv_params(
      node("Conv", {"x", "w", "b"},
           {ints("strides", {2, 1}), ints("pads", {1, 0, 2, 3}), ints("dilations", {1, 2}),
            whole("group", 16), text("auto_pad", "NOTSET")}));
  EXPECT_EQ(p.strides, (std::array<int, 2>{2, 1}));
  EXPECT_EQ(p.dilations, (std::array<int, 2>{1, 2}));
  EXPECT_EQ(p.pads, (std::array<int, 4>{1, 0, 2, 3}));
  EXPECT_EQ(p.groups, 16);
}

TEST(OnnxOps, RefusesConvolutionSettingsThatArentSupported) {
  EXPECT_TRUE(contains(error_of([] {
                         (void)vbb::onnx::conv_params(
                             node("Conv", {"x", "w"}, {text("auto_pad", "SAME_UPPER")}));
                       }),
                       "auto_pad SAME_UPPER isn't supported"));
  EXPECT_TRUE(contains(error_of([] {
                         (void)vbb::onnx::conv_params(
                             node("Conv", {"x", "w"}, {ints("strides", {1, 1, 1})}));
                       }),
                       "isn't 2-dimensional"));
  EXPECT_TRUE(contains(error_of([] {
                         (void)vbb::onnx::conv_params(
                             node("Conv", {"x", "w"}, {ints("strides", {0, 1})}));
                       }),
                       "a stride of 0"));
}

TEST(OnnxOps, ReadsYoloxsMaxPool) {
  const vbb::onnx::PoolParams p = vbb::onnx::max_pool_params(
      node("MaxPool", {"x"},
           {ints("kernel_shape", {5, 5}), ints("pads", {2, 2, 2, 2}), ints("strides", {1, 1})}));
  EXPECT_EQ(p.kernel, (std::array<int, 2>{5, 5}));
  EXPECT_EQ(p.strides, (std::array<int, 2>{1, 1}));
  EXPECT_EQ(p.pads, (std::array<int, 4>{2, 2, 2, 2}));
}

TEST(OnnxOps, RefusesMaxPoolSettingsThatArentSupported) {
  const auto refused = [](std::vector<Attribute> attributes, const char* part) {
    attributes.push_back(ints("kernel_shape", {3, 3}));
    const std::string message =
        error_of([&] { (void)vbb::onnx::max_pool_params(node("MaxPool", {"x"}, attributes)); });
    EXPECT_TRUE(contains(message, part)) << message;
  };
  refused({whole("ceil_mode", 1)}, "ceil_mode");
  refused({ints("dilations", {2, 2})}, "dilation");
  refused({ints("strides", {0, 1})}, "a stride of 0");
  EXPECT_TRUE(contains(error_of([] { (void)vbb::onnx::max_pool_params(node("MaxPool", {"x"})); }),
                       "isn't 2-dimensional"));
}

TEST(OnnxOps, ReadsWholeResizeFactors) {
  const std::vector<Tensor> t = {floats("scales", {1.0f, 1.0f, 2.0f, 3.0f})};
  const Node n =
      node("Resize", {"x", "", "scales"},
           {text("mode", "nearest"), text("coordinate_transformation_mode", "asymmetric"),
            text("nearest_mode", "floor")});
  EXPECT_EQ(vbb::onnx::resize_factors(n, weights(t)), (std::array<int, 2>{2, 3}));
}

TEST(OnnxOps, RefusesOtherResizing) {
  const auto message = [](std::vector<float> scales, const char* coordinates) {
    const std::vector<Tensor> t = {floats("scales", std::move(scales))};
    const Node n =
        node("Resize", {"x", "", "scales"},
             {text("mode", "nearest"), text("coordinate_transformation_mode", coordinates),
              text("nearest_mode", "floor")});
    return error_of([&] { (void)vbb::onnx::resize_factors(n, weights(t)); });
  };
  // ONNX's default coordinates are "half_pixel", by which other pixels would be taken.
  EXPECT_TRUE(contains(message({1, 1, 2, 2}, "half_pixel"), "asymmetric"));
  EXPECT_TRUE(contains(message({1, 1, 1.5f, 2}, "asymmetric"), "whole factors"));
  EXPECT_TRUE(contains(message({1, 2, 2, 2}, "asymmetric"), "whole factors"));
}

TEST(OnnxOps, ClampsASliceAsOnnxDoes) {
  // YOLOX's first layer: every second column from column 1, to an end given as the largest int64.
  const std::vector<Tensor> focus = {whole_numbers("s", {1}), whole_numbers("e", {kLargest}),
                                     whole_numbers("a", {3}), whole_numbers("k", {2})};
  const std::vector<vbb::onnx::SliceAxis> f =
      vbb::onnx::slice_params(node("Slice", {"x", "s", "e", "a", "k"}), weights(focus), kImage);
  ASSERT_EQ(f.size(), 1u);
  EXPECT_EQ(f[0].axis, 3u);
  EXPECT_EQ(f[0].start, 1);
  EXPECT_EQ(f[0].stop, 416);
  EXPECT_EQ(f[0].step, 2);

  // Negative positions and a negative axis count from the end, and positions beyond either end
  // are clamped to the axis.
  const std::vector<Tensor> t = {whole_numbers("s", {-3}),        whole_numbers("e", {-1}),
                                 whole_numbers("a", {-2}),        whole_numbers("far", {-1000}),
                                 whole_numbers("beyond", {1000}), whole_numbers("s2", {0, 2}),
                                 whole_numbers("e2", {1, 1})};
  const std::vector<vbb::onnx::SliceAxis> n =
      vbb::onnx::slice_params(node("Slice", {"x", "s", "e", "a"}), weights(t), kImage);
  ASSERT_EQ(n.size(), 1u);
  EXPECT_EQ(n[0].axis, 2u);
  EXPECT_EQ(n[0].start, 413);
  EXPECT_EQ(n[0].stop, 415);
  const std::vector<vbb::onnx::SliceAxis> c =
      vbb::onnx::slice_params(node("Slice", {"x", "far", "beyond", "a"}), weights(t), kImage);
  ASSERT_EQ(c.size(), 1u);
  EXPECT_EQ(c[0].start, 0);
  EXPECT_EQ(c[0].stop, 416);

  // Without axes, the first axes are meant; and an end before the start gives an empty range.
  const std::vector<vbb::onnx::SliceAxis> d =
      vbb::onnx::slice_params(node("Slice", {"x", "s2", "e2"}), weights(t), kImage);
  ASSERT_EQ(d.size(), 2u);
  EXPECT_EQ(d[0].axis, 0u);
  EXPECT_EQ(d[0].start, 0);
  EXPECT_EQ(d[0].stop, 1);
  EXPECT_EQ(d[1].axis, 1u);
  EXPECT_EQ(d[1].start, 2);
  EXPECT_EQ(d[1].stop, 2);
}

TEST(OnnxOps, RefusesASliceItCantTake) {
  for (const std::int64_t step : {0, -1}) {
    const std::vector<Tensor> t = {whole_numbers("s", {0}), whole_numbers("e", {4}),
                                   whole_numbers("a", {2}), whole_numbers("k", {step})};
    EXPECT_TRUE(contains(error_of([&] {
                           (void)vbb::onnx::slice_params(node("Slice", {"x", "s", "e", "a", "k"}),
                                                         weights(t), kImage);
                         }),
                         "a step that isn't positive"));
  }
  const std::vector<Tensor> t = {whole_numbers("s", {0}), whole_numbers("e", {4})};
  EXPECT_TRUE(contains(error_of([&] {
                         (void)vbb::onnx::slice_params(node("Slice", {"x", "s", "computed"}),
                                                       weights(t), kImage);
                       }),
                       "input 2 other than a constant list"));
}

TEST(OnnxOps, WorksOutAReshape) {
  // YOLOX's flattening of each output scale, and a 0 that keeps an axis.
  const std::vector<Tensor> t = {whole_numbers("yolox", {1, 85, -1}),
                                 whole_numbers("keep", {0, -1})};
  const std::array<std::int64_t, 4> scale = {1, 85, 52, 52};
  EXPECT_EQ(vbb::onnx::reshape_params(node("Reshape", {"x", "yolox"}), weights(t), scale),
            (std::vector<std::int64_t>{1, 85, 2704}));
  const std::array<std::int64_t, 3> small = {2, 3, 4};
  EXPECT_EQ(vbb::onnx::reshape_params(node("Reshape", {"x", "keep"}), weights(t), small),
            (std::vector<std::int64_t>{2, 12}));
}

TEST(OnnxOps, RefusesAReshapeThatCantBeDone) {
  const std::vector<Tensor> t = {whole_numbers("two", {-1, -1}),
                                 whole_numbers("wrong", {1, 85, 100}),
                                 whole_numbers("uneven", {7, -1})};
  const std::array<std::int64_t, 4> scale = {1, 85, 52, 52};
  const auto message = [&](const char* shape) {
    return error_of(
        [&] { (void)vbb::onnx::reshape_params(node("Reshape", {"x", shape}), weights(t), scale); });
  };
  EXPECT_TRUE(contains(message("two"), "more than one -1"));
  EXPECT_TRUE(contains(message("wrong"), "another number of elements"));
  EXPECT_TRUE(contains(message("uneven"), "can't be worked out"));
}

TEST(OnnxOps, ReadsConcatAndTransposeAxes) {
  EXPECT_EQ(vbb::onnx::concat_axis(node("Concat", {"a", "b"}, {whole("axis", -1)}), 4), 3u);
  EXPECT_EQ(vbb::onnx::concat_axis(node("Concat", {"a", "b"}, {whole("axis", 1)}), 4), 1u);
  EXPECT_TRUE(contains(error_of([] { (void)vbb::onnx::concat_axis(node("Concat", {"a"}), 4); }),
                       "without an axis"));
  EXPECT_EQ(vbb::onnx::transpose_perm(node("Transpose", {"x"}), 3),
            (std::vector<std::size_t>{2, 1, 0}));
  EXPECT_EQ(vbb::onnx::transpose_perm(node("Transpose", {"x"}, {ints("perm", {0, 2, 1})}), 3),
            (std::vector<std::size_t>{0, 2, 1}));
  EXPECT_TRUE(contains(error_of([] {
                         (void)vbb::onnx::transpose_perm(
                             node("Transpose", {"x"}, {ints("perm", {0, 0, 1})}), 3);
                       }),
                       "isn't one"));
}

TEST(OnnxOps, ChecksTheGraph) {
  // x [1, 3, 4, 4] -> Relu -> y, then the same graph with each of its faults.
  Graph g;
  ValueInfo x;
  x.name = "x";
  x.elem_type = vbb::onnx::kFloat;
  x.shape = {1, 3, 4, 4};
  g.inputs = {x};
  g.outputs = {ValueInfo{.name = "y", .elem_type = vbb::onnx::kFloat, .shape = {1, 3, 4, 4}}};
  g.nodes = {node("Relu", {"x"}), node("Erf", {"x"})};
  const std::string message = error_of([&] { (void)vbb::onnx::check_graph(g, Weights{}); });
  EXPECT_TRUE(contains(message, "aren't supported: Erf, Relu")) << message;

  g.nodes = {node("Sigmoid", {"x"})};
  EXPECT_EQ(&vbb::onnx::check_graph(g, Weights{}), g.inputs.data());

  // A graph input that's also a weight doesn't count as an input.
  const std::vector<Tensor> t = {floats("w", {1.0f})};
  g.inputs.push_back(ValueInfo{.name = "w", .elem_type = vbb::onnx::kFloat, .shape = {1}});
  EXPECT_EQ(vbb::onnx::check_graph(g, weights(t)).name, "x");
  EXPECT_TRUE(contains(error_of([&] { (void)vbb::onnx::check_graph(g, Weights{}); }), "one input"));
  g.inputs.pop_back();

  g.inputs[0].shape = {-1, 3, 4, 4};  // a batch of any size
  EXPECT_TRUE(
      contains(error_of([&] { (void)vbb::onnx::check_graph(g, Weights{}); }), "fixed NCHW shape"));
  g.inputs[0].shape = {1, 3, 4, 4};

  g.nodes = {node("Conv", {"x"})};  // without its weights
  EXPECT_TRUE(contains(error_of([&] { (void)vbb::onnx::check_graph(g, Weights{}); }),
                       "hasn't got the inputs"));
}

TEST(OnnxOps, ReadsEveryConvPoolAndResizeOfYoloxNano) {
  const std::filesystem::path path = std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  const vbb::onnx::Model m = vbb::onnx::read_model(path);
  const Weights w = vbb::onnx::weights_of(m.graph);
  EXPECT_EQ(vbb::onnx::check_graph(m.graph, w).name, "images");
  int depthwise = 0;
  std::vector<int> windows;
  for (const Node& n : m.graph.nodes) {
    if (n.op_type == "Conv") depthwise += vbb::onnx::conv_params(n).groups > 1;
    if (n.op_type == "MaxPool") windows.push_back(vbb::onnx::max_pool_params(n).kernel[0]);
    if (n.op_type == "Resize") {
      EXPECT_EQ(vbb::onnx::resize_factors(n, w), (std::array<int, 2>{2, 2}));
    }
  }
  EXPECT_EQ(depthwise, 30);
  EXPECT_EQ(windows, (std::vector<int>{5, 9, 13}));
}
