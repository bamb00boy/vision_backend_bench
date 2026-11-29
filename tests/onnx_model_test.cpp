#include "vbb/onnx_model.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "onnx_bytes.hpp"

namespace {

using onnx_bytes::Bytes;

// A small model, written field by field, in which each way of storing numbers is used: packed and
// unpacked lists, a negative whole number, floats as raw bytes and as a list, and a dimension
// without a fixed size.
Bytes hand_made_model() {
  Bytes strides;  // an attribute with a packed list of whole numbers
  onnx_bytes::text(strides, 1, "strides");
  onnx_bytes::whole(strides, 20, 7);
  onnx_bytes::packed_wholes(strides, 8, {2, 2});
  Bytes pads;  // the same, one number per field, one of them negative
  onnx_bytes::text(pads, 1, "pads");
  onnx_bytes::whole(pads, 20, 7);
  onnx_bytes::whole(pads, 8, 1);
  onnx_bytes::whole(pads, 8, -1);
  Bytes alpha;  // a single float
  onnx_bytes::text(alpha, 1, "alpha");
  onnx_bytes::whole(alpha, 20, 1);
  onnx_bytes::float32(alpha, 2, 0.5f);
  Bytes node;
  onnx_bytes::text(node, 1, "x");
  onnx_bytes::text(node, 1, "w");
  onnx_bytes::text(node, 2, "y");
  onnx_bytes::text(node, 3, "conv0");
  onnx_bytes::text(node, 4, "Conv");
  onnx_bytes::bytes(node, 5, strides);
  onnx_bytes::bytes(node, 5, pads);
  onnx_bytes::bytes(node, 5, alpha);

  Bytes raw_floats;  // a weight of shape [2, 3], stored as raw little-endian bytes
  for (int i = 0; i < 6; ++i) onnx_bytes::le32(raw_floats, 0.25f * static_cast<float>(i));
  Bytes w;
  onnx_bytes::packed_wholes(w, 1, {2, 3});
  onnx_bytes::whole(w, 2, 1);
  onnx_bytes::text(w, 8, "w");
  onnx_bytes::bytes(w, 9, raw_floats);
  Bytes shape;  // whole numbers in int64_data, with dims sent one per field
  onnx_bytes::whole(shape, 1, 3);
  onnx_bytes::whole(shape, 2, 7);
  onnx_bytes::text(shape, 8, "shape");
  onnx_bytes::packed_wholes(shape, 7, {1, -1, 85});
  Bytes listed;  // floats in float_data
  onnx_bytes::whole(listed, 1, 2);
  onnx_bytes::whole(listed, 2, 1);
  onnx_bytes::text(listed, 8, "f");
  onnx_bytes::packed_floats(listed, 4, {1.5f, -2.25f});

  Bytes batch_dim;
  onnx_bytes::text(batch_dim, 2, "batch");  // dim_param: no fixed size
  Bytes three_dim;
  onnx_bytes::whole(three_dim, 1, 3);  // dim_value
  Bytes dims;
  onnx_bytes::bytes(dims, 1, batch_dim);
  onnx_bytes::bytes(dims, 1, three_dim);
  Bytes tensor_type;
  onnx_bytes::whole(tensor_type, 1, 1);
  onnx_bytes::bytes(tensor_type, 2, dims);
  Bytes type;
  onnx_bytes::bytes(type, 1, tensor_type);
  Bytes x;
  onnx_bytes::text(x, 1, "x");
  onnx_bytes::bytes(x, 2, type);
  Bytes y;
  onnx_bytes::text(y, 1, "y");

  Bytes graph;
  onnx_bytes::bytes(graph, 1, node);
  onnx_bytes::text(graph, 2, "test-graph");
  onnx_bytes::bytes(graph, 5, w);
  onnx_bytes::bytes(graph, 5, shape);
  onnx_bytes::bytes(graph, 5, listed);
  onnx_bytes::bytes(graph, 11, x);
  onnx_bytes::bytes(graph, 12, y);
  Bytes opset;
  onnx_bytes::whole(opset, 2, 13);
  Bytes model;
  onnx_bytes::whole(model, 1, 7);
  onnx_bytes::text(model, 2, "hand");
  onnx_bytes::text(model, 3, "1.0");
  onnx_bytes::bytes(model, 8, opset);
  onnx_bytes::bytes(model, 7, graph);
  return model;
}

std::filesystem::path model_path() {
  return std::filesystem::path(VBB_MODELS_DIR) / "yolox_nano.onnx";
}

}  // namespace

TEST(OnnxModel, ReadsEveryWayOfStoringNumbers) {
  const Bytes bytes = hand_made_model();
  const vbb::onnx::Model m = vbb::onnx::parse_model(bytes);
  EXPECT_EQ(m.ir_version, 7);
  EXPECT_EQ(m.opset, 13);
  EXPECT_EQ(m.producer_name, "hand");
  EXPECT_EQ(m.producer_version, "1.0");
  EXPECT_EQ(m.graph.name, "test-graph");

  ASSERT_EQ(m.graph.nodes.size(), 1u);
  const vbb::onnx::Node& n = m.graph.nodes[0];
  EXPECT_EQ(n.op_type, "Conv");
  EXPECT_EQ(n.name, "conv0");
  EXPECT_EQ(n.inputs, (std::vector<std::string>{"x", "w"}));
  EXPECT_EQ(n.outputs, (std::vector<std::string>{"y"}));
  ASSERT_NE(n.attribute("strides"), nullptr);
  EXPECT_EQ(n.attribute("strides")->ints, (std::vector<std::int64_t>{2, 2}));
  ASSERT_NE(n.attribute("pads"), nullptr);
  EXPECT_EQ(n.attribute("pads")->ints, (std::vector<std::int64_t>{1, -1}));
  ASSERT_NE(n.attribute("alpha"), nullptr);
  EXPECT_EQ(n.attribute("alpha")->f, 0.5f);
  EXPECT_EQ(n.attribute("beta"), nullptr);

  ASSERT_EQ(m.graph.initializers.size(), 3u);
  const vbb::onnx::Tensor& w = m.graph.initializers[0];
  EXPECT_EQ(w.dims, (std::vector<std::int64_t>{2, 3}));
  EXPECT_EQ(w.count(), 6);
  EXPECT_EQ(w.floats, (std::vector<float>{0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f}));
  EXPECT_EQ(m.graph.initializers[1].ints, (std::vector<std::int64_t>{1, -1, 85}));
  EXPECT_EQ(m.graph.initializers[2].floats, (std::vector<float>{1.5f, -2.25f}));

  ASSERT_EQ(m.graph.inputs.size(), 1u);
  EXPECT_EQ(m.graph.inputs[0].elem_type, vbb::onnx::kFloat);
  EXPECT_EQ(m.graph.inputs[0].shape, (std::vector<std::int64_t>{-1, 3}));  // "batch" has no size
  ASSERT_EQ(m.graph.outputs.size(), 1u);
  EXPECT_EQ(m.graph.outputs[0].name, "y");
}

TEST(OnnxModel, RejectsDataThatIsCutShort) {
  const Bytes bytes = hand_made_model();
  for (const std::size_t keep : {bytes.size() - 1, bytes.size() / 2, std::size_t{3}}) {
    EXPECT_THROW((void)vbb::onnx::parse_model(std::span(bytes).first(keep)), std::runtime_error)
        << keep << " bytes";
  }
}

TEST(OnnxModel, RejectsDataThatIsntAModel) {
  const std::string text = "this isn't an ONNX model";
  const Bytes bytes(text.begin(), text.end());
  EXPECT_THROW((void)vbb::onnx::parse_model(bytes), std::runtime_error);
  EXPECT_THROW((void)vbb::onnx::read_model("no/such/model.onnx"), std::runtime_error);
}

TEST(OnnxModel, RejectsATensorWhoseSizeDoesntMatchItsShape) {
  Bytes tensor;
  onnx_bytes::packed_wholes(tensor, 1, {2, 2});  // four values are expected
  onnx_bytes::whole(tensor, 2, 1);
  onnx_bytes::packed_floats(tensor, 4, {1.0f, 2.0f, 3.0f});
  Bytes graph;
  onnx_bytes::bytes(graph, 5, tensor);
  Bytes model;
  onnx_bytes::bytes(model, 7, graph);
  EXPECT_THROW((void)vbb::onnx::parse_model(model), std::runtime_error);
}

TEST(OnnxModel, RejectsWeightsKeptInASeparateFile) {
  Bytes tensor;
  onnx_bytes::text(tensor, 8, "w");
  onnx_bytes::whole(tensor, 14, 1);  // data_location: EXTERNAL
  Bytes graph;
  onnx_bytes::bytes(graph, 5, tensor);
  Bytes model;
  onnx_bytes::bytes(model, 7, graph);
  EXPECT_THROW((void)vbb::onnx::parse_model(model), std::runtime_error);
}

TEST(OnnxModel, ReadsYoloxNano) {
  if (!std::filesystem::exists(model_path())) GTEST_SKIP() << "./scripts/get_models.sh is needed";
  const vbb::onnx::Model m = vbb::onnx::read_model(model_path());
  EXPECT_EQ(m.ir_version, 6);
  EXPECT_EQ(m.opset, 11);
  EXPECT_EQ(m.producer_name, "pytorch");

  ASSERT_EQ(m.graph.inputs.size(), 1u);
  EXPECT_EQ(m.graph.inputs[0].name, "images");
  EXPECT_EQ(m.graph.inputs[0].shape, (std::vector<std::int64_t>{1, 3, 416, 416}));
  ASSERT_EQ(m.graph.outputs.size(), 1u);
  EXPECT_EQ(m.graph.outputs[0].name, "output");
  EXPECT_EQ(m.graph.outputs[0].shape, (std::vector<std::int64_t>{1, 3549, 85}));

  // 0.91 million weights, as given for YOLOX-Nano in YOLOX's own table.
  std::int64_t weights = 0;
  for (const vbb::onnx::Tensor& t : m.graph.initializers) {
    if (t.data_type == vbb::onnx::kFloat) weights += t.count();
  }
  EXPECT_EQ(weights, 904467);
  EXPECT_EQ(m.graph.initializers.size(), 236u);

  std::map<std::string, int> ops;
  for (const vbb::onnx::Node& n : m.graph.nodes) ++ops[n.op_type];
  EXPECT_EQ(m.graph.nodes.size(), 369u);
  EXPECT_EQ(ops, (std::map<std::string, int>{{"Add", 7},
                                             {"Concat", 18},
                                             {"Conv", 113},
                                             {"MaxPool", 3},
                                             {"Mul", 104},
                                             {"Reshape", 3},
                                             {"Resize", 2},
                                             {"Sigmoid", 110},
                                             {"Slice", 8},
                                             {"Transpose", 1}}));
}
