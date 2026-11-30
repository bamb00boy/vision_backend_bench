#include "vbb/json.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "vbb/report.hpp"

namespace {

using vbb::json::Value;

std::string error_for(std::string_view text) {
  try {
    (void)vbb::json::parse(text);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST(Json, ReadsEveryKindOfValue) {
  const Value v = vbb::json::parse(
      R"( {"a": [1, -2.5e3, 0.125, 1E-2, true, false, null, "x"], "b": {}, "c": [ ]} )");
  ASSERT_EQ(v.kind, Value::Kind::kObject);
  const Value& a = v.at({"a"});
  ASSERT_EQ(a.kind, Value::Kind::kArray);
  ASSERT_EQ(a.items.size(), 8U);
  EXPECT_EQ(a.items[0].as_number(), 1.0);
  EXPECT_EQ(a.items[1].as_number(), -2500.0);
  EXPECT_EQ(a.items[2].as_number(), 0.125);
  EXPECT_EQ(a.items[3].as_number(), 0.01);
  EXPECT_TRUE(a.items[4].as_bool());
  EXPECT_FALSE(a.items[5].as_bool());
  EXPECT_TRUE(std::isnan(a.items[6].as_number()));  // null, written by vbb for NaN or infinity
  EXPECT_EQ(a.items[7].as_string(), "x");
  EXPECT_EQ(v.at({"b"}).kind, Value::Kind::kObject);
  EXPECT_TRUE(v.at({"b"}).items.empty());
  EXPECT_EQ(v.at({"c"}).kind, Value::Kind::kArray);
  EXPECT_TRUE(v.at({"c"}).items.empty());
}

TEST(Json, KeepsTheKeysInOrderAndFindsThemByPath) {
  const Value v = vbb::json::parse(R"({"z": 1, "a": {"m": {"x": "deep"}}})");
  EXPECT_EQ(v.keys, (std::vector<std::string>{"z", "a"}));
  EXPECT_EQ(v.at({"a", "m", "x"}).as_string(), "deep");
  EXPECT_EQ(v.find("missing"), nullptr);
  EXPECT_EQ(v.at({"z"}).find("x"), nullptr);  // a number has no keys
  try {
    (void)v.at({"a", "q", "x"});
    ADD_FAILURE() << "a missing key wasn't reported";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), R"("a.q" wasn't found in the JSON)");
  }
  EXPECT_THROW((void)v.at({"z"}).as_string(), std::runtime_error);
  EXPECT_THROW((void)v.at({"a"}).as_number(), std::runtime_error);
  EXPECT_THROW((void)v.at({"z"}).as_bool(), std::runtime_error);
}

TEST(Json, ReadsEscapesAsUtf8) {
  EXPECT_EQ(vbb::json::parse(R"("q\" b\\ s\/ \b\f\n\r\t")").as_string(), "q\" b\\ s/ \b\f\n\r\t");
  // A, é, € and 😀, the last as a pair of UTF-16 surrogates.
  EXPECT_EQ(vbb::json::parse(R"("\u0041\u00e9\u20AC\ud83d\ude00")").as_string(),
            "A\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80");
  // What vbb writes is read back unchanged, UTF-8 included.
  const std::string text = "a\"b\\c\nd\te\x01 \xC3\xBC";
  EXPECT_EQ(vbb::json::parse(vbb::json_string(text)).as_string(), text);
}

TEST(Json, RefusesTextThatIsntJson) {
  const auto expect_error = [](std::string_view text, std::string_view expected) {
    const std::string message = error_for(text);
    EXPECT_NE(message.find(expected), std::string::npos)
        << "for " << text << ", an error mentioning '" << expected << "' was expected, but '"
        << message << "' was received";
  };
  expect_error("", "a value was expected, but the text ended");
  expect_error("{} x", "at offset 3: text was found after the value");
  expect_error("[1, 2,]", "a value was expected");
  expect_error(R"({"a" 1})", "':' was expected");
  expect_error(R"({a: 1})", "a key in quotes was expected");
  expect_error(R"({"a": 1,})", "a key in quotes was expected");
  expect_error("[1 2]", "']' was expected");
  expect_error(R"("abc)", "a string wasn't closed");
  expect_error(R"("abc\)", "a string wasn't closed");
  expect_error("\"a\nb\"", "a control character was found in a string");
  expect_error(R"("\x")", "an unknown escape was found in a string");
  expect_error(R"("\u12g4")", "four hex digits were expected after \\u");
  expect_error(R"("\ude00")", "a low surrogate was found on its own");
  expect_error(R"("\ud83d")", "a high surrogate wasn't followed by a low one");
  expect_error(R"("\ud83d\u0041")", "a high surrogate wasn't followed by a low one");
  expect_error("01", "a number can't be started with 0");
  expect_error("1.", "a digit was expected after the decimal point");
  expect_error("1e+", "a digit was expected in the exponent");
  expect_error("-", "a value was expected");
  expect_error(".5", "a value was expected");
  expect_error("+1", "a value was expected");
  expect_error("tru", "a value was expected");
  expect_error("NaN", "a value was expected");
}

TEST(Json, RefusesValuesNestedTooDeep) {
  EXPECT_NO_THROW((void)vbb::json::parse(std::string(256, '[') + std::string(256, ']')));
  EXPECT_NE(error_for(std::string(257, '[') + std::string(257, ']')).find("nested more than 256"),
            std::string::npos);
}

TEST(Json, ReadsAFileAndNamesItWhenItCant) {
  const std::filesystem::path dir = std::filesystem::path(VBB_TEST_OUTPUT_DIR) / "json_test";
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "good.json") << R"({"n": 42})";
  std::ofstream(dir / "bad.json") << R"({"n": })";
  EXPECT_EQ(vbb::json::read_file(dir / "good.json").at({"n"}).as_number(), 42.0);
  for (const char* name : {"bad.json", "missing.json"}) {
    try {
      (void)vbb::json::read_file(dir / name);
      ADD_FAILURE() << name << " was read";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find(name), std::string::npos) << e.what();
    }
  }
}
