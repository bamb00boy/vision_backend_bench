#include "vbb/json.hpp"

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace vbb::json {
namespace {

constexpr int kMaxDepth = 256;

void append_utf8(std::string& out, char32_t c) {
  const auto byte = [&out](char32_t b) { out += static_cast<char>(b); };
  if (c < 0x80U) {
    byte(c);
  } else if (c < 0x800U) {
    byte(0xC0U | (c >> 6U));
    byte(0x80U | (c & 0x3FU));
  } else if (c < 0x10000U) {
    byte(0xE0U | (c >> 12U));
    byte(0x80U | ((c >> 6U) & 0x3FU));
    byte(0x80U | (c & 0x3FU));
  } else {
    byte(0xF0U | (c >> 18U));
    byte(0x80U | ((c >> 12U) & 0x3FU));
    byte(0x80U | ((c >> 6U) & 0x3FU));
    byte(0x80U | (c & 0x3FU));
  }
}

// A recursive-descent reader of the grammar of RFC 8259, section 2 onwards.
class Reader {
 public:
  explicit Reader(std::string_view text) : text_(text) {}

  Value document() {
    Value v = value(0);
    skip_space();
    if (pos_ != text_.size()) fail("text was found after the value");
    return v;
  }

 private:
  std::string_view text_;
  std::size_t pos_ = 0;

  [[noreturn]] void fail(const std::string& what) const {
    throw std::runtime_error("the JSON is wrong at offset " + std::to_string(pos_) + ": " + what);
  }

  [[nodiscard]] bool at_end() const { return pos_ >= text_.size(); }
  [[nodiscard]] char next() const { return at_end() ? '\0' : text_[pos_]; }

  void skip_space() {
    while (next() == ' ' || next() == '\t' || next() == '\n' || next() == '\r') ++pos_;
  }

  // true, and the character skipped, if it's `c`.
  bool take(char c) {
    if (at_end() || text_[pos_] != c) return false;
    ++pos_;
    return true;
  }

  void expect(char c) {
    if (!take(c)) fail(std::string("'") + c + "' was expected");
  }

  void word(std::string_view w) {
    if (text_.substr(pos_, w.size()) != w) fail("a value was expected");
    pos_ += w.size();
  }

  // A value inside `depth` arrays and objects.
  Value value(int depth) {
    skip_space();
    if (at_end()) fail("a value was expected, but the text ended");
    Value v;
    switch (next()) {
      case '{':
      case '[':
        if (depth >= kMaxDepth) fail("values are nested more than 256 deep");
        if (next() == '{') {
          object(v, depth);
        } else {
          array(v, depth);
        }
        break;
      case '"':
        v.kind = Value::Kind::kString;
        v.string = string();
        break;
      case 't':
        word("true");
        v.kind = Value::Kind::kBool;
        v.boolean = true;
        break;
      case 'f':
        word("false");
        v.kind = Value::Kind::kBool;
        break;
      case 'n':
        word("null");
        break;
      default:
        v.kind = Value::Kind::kNumber;
        v.number = number();
    }
    return v;
  }

  void object(Value& v, int depth) {
    v.kind = Value::Kind::kObject;
    ++pos_;  // the {
    skip_space();
    if (take('}')) return;
    do {
      skip_space();
      if (next() != '"') fail("a key in quotes was expected");
      v.keys.push_back(string());
      skip_space();
      expect(':');
      v.items.push_back(value(depth + 1));
      skip_space();
    } while (take(','));
    expect('}');
  }

  void array(Value& v, int depth) {
    v.kind = Value::Kind::kArray;
    ++pos_;  // the [
    skip_space();
    if (take(']')) return;
    do {
      v.items.push_back(value(depth + 1));
      skip_space();
    } while (take(','));
    expect(']');
  }

  std::string string() {
    ++pos_;  // the opening quote
    std::string out;
    while (true) {
      if (at_end()) fail("a string wasn't closed");
      const char c = text_[pos_];
      if (static_cast<unsigned char>(c) < 0x20) fail("a control character was found in a string");
      ++pos_;
      if (c == '"') return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (at_end()) fail("a string wasn't closed");
      const char e = text_[pos_++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out += e;
          break;
        case 'b':
          out += '\b';
          break;
        case 'f':
          out += '\f';
          break;
        case 'n':
          out += '\n';
          break;
        case 'r':
          out += '\r';
          break;
        case 't':
          out += '\t';
          break;
        case 'u':
          append_utf8(out, code_point());
          break;
        default:
          --pos_;
          fail("an unknown escape was found in a string");
      }
    }
  }

  // The four hex digits of a \u escape.
  char32_t hex4() {
    char32_t v = 0;
    for (int i = 0; i < 4; ++i, ++pos_) {
      const char c = next();
      char32_t d = 0;
      if (c >= '0' && c <= '9') {
        d = static_cast<char32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        d = static_cast<char32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        d = static_cast<char32_t>(c - 'A' + 10);
      } else {
        fail("four hex digits were expected after \\u");
      }
      v = v * 16 + d;
    }
    return v;
  }

  // The character of a \u escape, whose \u has been read; a pair of UTF-16 surrogates is joined
  // into one character, and a surrogate on its own is refused, as it can't be written in UTF-8.
  char32_t code_point() {
    const char32_t first = hex4();
    if (first >= 0xDC00 && first <= 0xDFFF) fail("a low surrogate was found on its own");
    if (first < 0xD800 || first > 0xDBFF) return first;
    if (text_.substr(pos_, 2) != "\\u") fail("a high surrogate wasn't followed by a low one");
    pos_ += 2;
    const char32_t second = hex4();
    if (second < 0xDC00 || second > 0xDFFF) fail("a high surrogate wasn't followed by a low one");
    return 0x10000U + ((first - 0xD800U) << 10U) + (second - 0xDC00U);
  }

  std::size_t digits() {
    const std::size_t from = pos_;
    while (next() >= '0' && next() <= '9') ++pos_;
    return pos_ - from;
  }

  double number() {
    const std::size_t start = pos_;
    take('-');
    if (take('0')) {
      if (next() >= '0' && next() <= '9') fail("a number can't be started with 0");
    } else if (digits() == 0) {
      pos_ = start;
      fail("a value was expected");
    }
    if (take('.') && digits() == 0) fail("a digit was expected after the decimal point");
    if (take('e') || take('E')) {
      if (!take('+')) take('-');
      if (digits() == 0) fail("a digit was expected in the exponent");
    }
    // The number's text has been checked against JSON's grammar, so it's read in full by strtod,
    // which reads it in the C locale's notation, the one in use (vbb doesn't change the locale).
    const std::string text(text_.substr(start, pos_ - start));
    // NOLINTNEXTLINE(bugprone-unchecked-string-to-number-conversion): the text is a valid number
    return std::strtod(text.c_str(), nullptr);
  }
};

}  // namespace

const Value* Value::find(std::string_view key) const {
  if (kind != Kind::kObject) return nullptr;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i] == key) return &items[i];
  }
  return nullptr;
}

const Value& Value::at(std::initializer_list<std::string_view> path) const {
  const Value* v = this;
  std::string walked;
  for (const std::string_view key : path) {
    if (!walked.empty()) walked += '.';
    walked += key;
    v = v->find(key);
    if (v == nullptr) throw std::runtime_error("\"" + walked + "\" wasn't found in the JSON");
  }
  return *v;
}

double Value::as_number() const {
  if (kind == Kind::kNull) return std::numeric_limits<double>::quiet_NaN();
  if (kind != Kind::kNumber) throw std::runtime_error("a number was expected in the JSON");
  return number;
}

const std::string& Value::as_string() const {
  if (kind != Kind::kString) throw std::runtime_error("a string was expected in the JSON");
  return string;
}

bool Value::as_bool() const {
  if (kind != Kind::kBool) throw std::runtime_error("true or false was expected in the JSON");
  return boolean;
}

Value parse(std::string_view text) { return Reader(text).document(); }

Value read_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("the file couldn't be opened: " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  try {
    return parse(text.str());
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(path.string() + ": " + e.what());
  }
}

}  // namespace vbb::json
