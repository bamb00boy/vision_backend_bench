#pragma once
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

// A small reader of JSON (RFC 8259), by which the reports written by vbb are read back, as they are
// by vbb-results. Numbers are read as doubles, strings as UTF-8, and the keys of an object are kept
// in their order.
namespace vbb::json {

struct Value {
  enum class Kind : std::uint8_t { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<Value> items;       // the values of an array, or of an object
  std::vector<std::string> keys;  // for an object, the key of each of `items`

  // The value of `key` in an object; nullptr if this isn't an object or the key isn't in it.
  [[nodiscard]] const Value* find(std::string_view key) const;
  // The value found by following `path`, one key after another, such as {"energy", "chip"};
  // std::runtime_error, naming the path, is thrown if any of it isn't found.
  [[nodiscard]] const Value& at(std::initializer_list<std::string_view> path) const;
  // The value as a number, a string or a boolean; std::runtime_error is thrown if it's of another
  // kind. vbb writes null for a number that isn't finite, so null is read as a NaN by as_number().
  [[nodiscard]] double as_number() const;
  [[nodiscard]] const std::string& as_string() const;
  [[nodiscard]] bool as_bool() const;
};

// The value of a JSON text; std::runtime_error, with the offset at which the text was found to be
// wrong, is thrown for anything else, such as text left after the value or values nested more than
// 256 deep.
[[nodiscard]] Value parse(std::string_view text);
[[nodiscard]] Value read_file(const std::filesystem::path& path);

}  // namespace vbb::json
