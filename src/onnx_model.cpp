// The protobuf wire format is decoded by hand. A message is a sequence of fields, each a key (the
// field's number and its wire type, as a variable-length integer) followed by its value: a
// variable-length integer, 4 or 8 bytes, or a length followed by that many bytes (a string, a
// nested message, or a packed list of numbers). Only the fields that are listed in onnx.proto as
// needed here are read; all others are skipped.
#include "vbb/onnx_model.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vbb::onnx {
namespace {

static_assert(std::endian::native == std::endian::little,
              "the raw tensor data of ONNX is little-endian, as this machine is assumed to be");

using Bytes = std::span<const std::uint8_t>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("onnx: " + what); }

// The wire types of protobuf.
enum Wire : std::uint8_t { kVarint = 0, kFixed64 = 1, kLength = 2, kFixed32 = 5 };

// One field of a message: its number and wire type, and either its value (for numbers) or its
// bytes (for strings, nested messages and packed lists).
struct Field {
  std::uint32_t number = 0;
  std::uint32_t wire = 0;
  std::uint64_t value = 0;
  Bytes bytes;
};

// A position in a message's bytes, from which numbers and fields are read.
class Cursor {
 public:
  explicit Cursor(Bytes bytes) : rest_(bytes) {}
  [[nodiscard]] bool done() const { return rest_.empty(); }

  std::uint64_t varint() {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64U; shift += 7U) {
      if (rest_.empty()) fail("the data ends inside a number");
      const std::uint64_t byte = rest_.front();
      rest_ = rest_.subspan(1);
      value |= (byte & 0x7FU) << shift;
      if ((byte & 0x80U) == 0) return value;
    }
    fail("a number is longer than 64 bits");
  }

  Bytes take(std::uint64_t n) {
    if (n > rest_.size()) fail("the data ends inside a field");
    const Bytes taken = rest_.first(static_cast<std::size_t>(n));
    rest_ = rest_.subspan(static_cast<std::size_t>(n));
    return taken;
  }

  // A little-endian number of `n` bytes.
  std::uint64_t fixed(std::size_t n) {
    const Bytes b = take(n);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < n; ++i) value |= std::uint64_t{b[i]} << (8 * i);
    return value;
  }

  Field field() {
    const std::uint64_t key = varint();
    Field f;
    f.number = static_cast<std::uint32_t>(key >> 3U);
    f.wire = static_cast<std::uint32_t>(key & 7U);
    switch (f.wire) {
      case kVarint:
        f.value = varint();
        break;
      case kFixed64:
        f.value = fixed(8);
        break;
      case kLength:
        f.bytes = take(varint());
        break;
      case kFixed32:
        f.value = fixed(4);
        break;
      default:
        fail("a field of unsupported wire type " + std::to_string(f.wire) + " was found");
    }
    return f;
  }

 private:
  Bytes rest_;
};

// `f` is called with each field of `message`, in order.
template <class F>
void for_each_field(Bytes message, F&& f) {
  Cursor cursor(message);
  while (!cursor.done()) f(cursor.field());
}

std::string text(const Field& f) {
  if (f.wire != kLength) fail("a string was expected in field " + std::to_string(f.number));
  return {reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size()};
}

std::int64_t whole(const Field& f) {
  if (f.wire != kVarint) fail("a whole number was expected in field " + std::to_string(f.number));
  return static_cast<std::int64_t>(f.value);  // negative numbers are sent in two's complement
}

// A list of whole numbers, sent either packed (all in one field) or as one field per number.
void append_wholes(const Field& f, std::vector<std::int64_t>& out) {
  if (f.wire == kLength) {
    Cursor cursor(f.bytes);
    while (!cursor.done()) out.push_back(static_cast<std::int64_t>(cursor.varint()));
  } else {
    out.push_back(whole(f));
  }
}

// A list of floats, sent either packed or as one field per number.
void append_floats(const Field& f, std::vector<float>& out) {
  if (f.wire == kLength) {
    Cursor cursor(f.bytes);
    while (!cursor.done()) {
      out.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(cursor.fixed(4))));
    }
  } else if (f.wire == kFixed32) {
    out.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(f.value)));
  } else {
    fail("a float was expected in field " + std::to_string(f.number));
  }
}

// TensorProto.
Tensor parse_tensor(Bytes message) {
  Tensor t;
  Bytes raw;
  bool has_raw = false;
  for_each_field(message, [&](const Field& f) {
    switch (f.number) {
      case 1:
        append_wholes(f, t.dims);
        break;
      case 2:
        t.data_type = static_cast<std::int32_t>(whole(f));
        break;
      case 4:
        append_floats(f, t.floats);
        break;
      case 5:  // int32_data, also used for the narrower integer types
      case 7:  // int64_data
        append_wholes(f, t.ints);
        break;
      case 8:
        t.name = text(f);
        break;
      case 9:
        raw = f.bytes;
        has_raw = true;
        break;
      case 14:  // data_location: 1 is EXTERNAL
        if (whole(f) == 1) fail("the weights of " + t.name + " are in a separate file");
        break;
      default:
        break;
    }
  });
  if (has_raw) {
    if (t.data_type == kFloat && raw.size() % 4 == 0) {
      t.floats.resize(raw.size() / 4);
      std::memcpy(t.floats.data(), raw.data(), raw.size());
    } else if (t.data_type == kInt64 && raw.size() % 8 == 0) {
      t.ints.resize(raw.size() / 8);
      std::memcpy(t.ints.data(), raw.data(), raw.size());
    } else if (t.data_type == kInt32 && raw.size() % 4 == 0) {
      std::vector<std::int32_t> narrow(raw.size() / 4);
      std::memcpy(narrow.data(), raw.data(), raw.size());
      t.ints.assign(narrow.begin(), narrow.end());
    } else {
      t.raw.assign(reinterpret_cast<const char*>(raw.data()), raw.size());
    }
  }
  const auto values =
      static_cast<std::int64_t>(t.data_type == kFloat ? t.floats.size() : t.ints.size());
  const bool converted = t.data_type == kFloat || t.data_type == kInt32 || t.data_type == kInt64;
  if (converted && values != t.count()) {
    fail("the tensor " + t.name + " holds " + std::to_string(values) + " values instead of " +
         std::to_string(t.count()));
  }
  return t;
}

// AttributeProto.
Attribute parse_attribute(Bytes message) {
  Attribute a;
  for_each_field(message, [&](const Field& f) {
    switch (f.number) {
      case 1:
        a.name = text(f);
        break;
      case 2: {
        std::vector<float> one;
        append_floats(f, one);
        a.f = one.front();
        break;
      }
      case 3:
        a.i = whole(f);
        break;
      case 4:
        a.s = text(f);
        break;
      case 5:
        if (f.wire != kLength) fail("a tensor was expected in an attribute");
        a.t = parse_tensor(f.bytes);
        break;
      case 7:
        append_floats(f, a.floats);
        break;
      case 8:
        append_wholes(f, a.ints);
        break;
      case 20:
        a.type = static_cast<std::int32_t>(whole(f));
        break;
      default:
        break;
    }
  });
  return a;
}

// NodeProto.
Node parse_node(Bytes message) {
  Node n;
  for_each_field(message, [&](const Field& f) {
    switch (f.number) {
      case 1:
        n.inputs.push_back(text(f));
        break;
      case 2:
        n.outputs.push_back(text(f));
        break;
      case 3:
        n.name = text(f);
        break;
      case 4:
        n.op_type = text(f);
        break;
      case 5:
        if (f.wire != kLength) fail("an attribute was expected in a node");
        n.attributes.push_back(parse_attribute(f.bytes));
        break;
      case 7:
        n.domain = text(f);
        break;
      default:
        break;
    }
  });
  return n;
}

// ValueInfoProto, of which only a tensor's element type and shape are read.
ValueInfo parse_value_info(Bytes message) {
  ValueInfo v;
  for_each_field(message, [&](const Field& f) {
    if (f.number == 1) v.name = text(f);
    if (f.number != 2 || f.wire != kLength) return;
    for_each_field(f.bytes, [&](const Field& type) {  // TypeProto
      if (type.number != 1 || type.wire != kLength) return;
      for_each_field(type.bytes, [&](const Field& tensor) {  // TypeProto.Tensor
        if (tensor.number == 1) v.elem_type = static_cast<std::int32_t>(whole(tensor));
        if (tensor.number != 2 || tensor.wire != kLength) return;
        for_each_field(tensor.bytes, [&](const Field& dim) {  // TensorShapeProto
          if (dim.number != 1 || dim.wire != kLength) return;
          std::int64_t size = -1;  // a named dimension (dim_param) has no fixed size
          for_each_field(dim.bytes, [&](const Field& d) {
            if (d.number == 1) size = whole(d);
          });
          v.shape.push_back(size);
        });
      });
    });
  });
  return v;
}

// GraphProto.
Graph parse_graph(Bytes message) {
  Graph g;
  for_each_field(message, [&](const Field& f) {
    if (f.wire != kLength) return;
    switch (f.number) {
      case 1:
        g.nodes.push_back(parse_node(f.bytes));
        break;
      case 2:
        g.name = text(f);
        break;
      case 5:
        g.initializers.push_back(parse_tensor(f.bytes));
        break;
      case 11:
        g.inputs.push_back(parse_value_info(f.bytes));
        break;
      case 12:
        g.outputs.push_back(parse_value_info(f.bytes));
        break;
      case 15:
        fail("sparse weights aren't supported");
      default:
        break;
    }
  });
  return g;
}

}  // namespace

std::int64_t Tensor::count() const {
  std::int64_t n = 1;
  for (const std::int64_t d : dims) n *= d;
  return n;
}

const Attribute* Node::attribute(std::string_view name) const {
  for (const Attribute& a : attributes) {
    if (a.name == name) return &a;
  }
  return nullptr;
}

Model parse_model(std::span<const std::uint8_t> bytes) {
  Model m;
  bool has_graph = false;
  for_each_field(bytes, [&](const Field& f) {
    switch (f.number) {
      case 1:
        m.ir_version = whole(f);
        break;
      case 2:
        m.producer_name = text(f);
        break;
      case 3:
        m.producer_version = text(f);
        break;
      case 7:
        if (f.wire != kLength) fail("a graph was expected");
        m.graph = parse_graph(f.bytes);
        has_graph = true;
        break;
      case 8: {  // an OperatorSetIdProto
        std::string domain;
        std::int64_t version = 0;
        for_each_field(f.bytes, [&](const Field& o) {
          if (o.number == 1) domain = text(o);
          if (o.number == 2) version = whole(o);
        });
        if (domain.empty() || domain == "ai.onnx") m.opset = version;
        break;
      }
      default:
        break;
    }
  });
  if (!has_graph) fail("no graph was found, so this isn't an ONNX model");
  return m;
}

Model read_model(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("onnx: the model couldn't be opened: " + path.string());
  const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                        std::istreambuf_iterator<char>());
  return parse_model(bytes);
}

}  // namespace vbb::onnx
