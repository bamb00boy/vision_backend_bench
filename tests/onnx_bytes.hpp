// Protobuf messages are written here by hand, for the tests of the ONNX reader: each function
// appends one field to a message, in protobuf's wire format.
#pragma once
#include <bit>
#include <cstdint>
#include <string_view>
#include <vector>

namespace onnx_bytes {

using Bytes = std::vector<std::uint8_t>;

inline void varint(Bytes& out, std::uint64_t v) {
  while (v >= 0x80) {
    out.push_back(static_cast<std::uint8_t>(v | 0x80U));
    v >>= 7U;
  }
  out.push_back(static_cast<std::uint8_t>(v));
}

inline void key(Bytes& out, std::uint32_t field, std::uint32_t wire) {
  varint(out, (std::uint64_t{field} << 3U) | wire);
}

// A whole number (wire type 0); a negative one is sent in two's complement, in ten bytes.
inline void whole(Bytes& out, std::uint32_t field, std::int64_t v) {
  key(out, field, 0);
  varint(out, static_cast<std::uint64_t>(v));
}

// A string, a nested message or a packed list (wire type 2).
inline void bytes(Bytes& out, std::uint32_t field, const Bytes& b) {
  key(out, field, 2);
  varint(out, b.size());
  out.insert(out.end(), b.begin(), b.end());
}

inline void text(Bytes& out, std::uint32_t field, std::string_view s) {
  bytes(out, field, Bytes(s.begin(), s.end()));
}

inline void le32(Bytes& out, float f) {
  const auto bits = std::bit_cast<std::uint32_t>(f);
  for (unsigned i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(bits >> (8U * i)));
}

// A single float (wire type 5).
inline void float32(Bytes& out, std::uint32_t field, float f) {
  key(out, field, 5);
  le32(out, f);
}

inline void packed_wholes(Bytes& out, std::uint32_t field, const std::vector<std::int64_t>& v) {
  Bytes b;
  for (const std::int64_t x : v) varint(b, static_cast<std::uint64_t>(x));
  bytes(out, field, b);
}

inline void packed_floats(Bytes& out, std::uint32_t field, const std::vector<float>& v) {
  Bytes b;
  for (const float x : v) le32(b, x);
  bytes(out, field, b);
}

}  // namespace onnx_bytes
