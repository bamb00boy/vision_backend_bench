#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// An ONNX model is read here without the ONNX or protobuf libraries: only the parts of the format
// that are needed to run a network are kept, namely its nodes, its weights, and the shapes of its
// inputs and outputs.
namespace vbb::onnx {

// The element types of ONNX tensors that are kept as numbers (TensorProto.DataType).
enum DataType : std::uint8_t {
  kFloat = 1,
  kInt32 = 6,
  kInt64 = 7,
};

// A tensor, such as a weight. Floats are kept in `floats`, and whole numbers of any width in
// `ints`; for any other element type, only the raw bytes are kept.
struct Tensor {
  std::string name;
  std::int32_t data_type = 0;
  std::vector<std::int64_t> dims;
  std::vector<float> floats;
  std::vector<std::int64_t> ints;
  std::string raw;                           // for the element types that aren't converted
  [[nodiscard]] std::int64_t count() const;  // the number of elements, from `dims`
};

// An attribute of a node, such as a convolution's strides. Only the field that matches `type`
// (AttributeProto.AttributeType: 1 float, 2 int, 3 string, 4 tensor, 6 floats, 7 ints) is set.
struct Attribute {
  std::string name;
  std::int32_t type = 0;
  float f = 0.0f;
  std::int64_t i = 0;
  std::string s;
  std::optional<Tensor> t;
  std::vector<float> floats;
  std::vector<std::int64_t> ints;
};

// One operation of the graph, such as a Conv.
struct Node {
  std::string name;
  std::string op_type;
  std::string domain;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<Attribute> attributes;
  // The attribute called `name`, or nullptr.
  [[nodiscard]] const Attribute* attribute(std::string_view name) const;
};

// A graph input or output: its name, element type and shape (-1 for a dimension without a fixed
// size).
struct ValueInfo {
  std::string name;
  std::int32_t elem_type = 0;
  std::vector<std::int64_t> shape;
};

struct Graph {
  std::string name;
  std::vector<Node> nodes;  // in the order in which they can be run
  std::vector<Tensor> initializers;
  std::vector<ValueInfo> inputs;
  std::vector<ValueInfo> outputs;
};

struct Model {
  std::int64_t ir_version = 0;
  std::string producer_name;
  std::string producer_version;
  std::int64_t opset = 0;  // the version of the default ("ai.onnx") operator set
  Graph graph;
};

// The model in `bytes`, which is decoded from protobuf's wire format. std::runtime_error is thrown
// for bytes that aren't a well-formed model, and for weights stored in separate files, which
// aren't supported.
Model parse_model(std::span<const std::uint8_t> bytes);

// The model in the file at `path`.
Model read_model(const std::filesystem::path& path);

}  // namespace vbb::onnx
