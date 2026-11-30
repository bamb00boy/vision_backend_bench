#include "vbb/options.hpp"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

namespace {

vbb::Options parse(std::initializer_list<std::string_view> args) {
  const std::vector<std::string_view> list(args);
  return vbb::parse_options(list);
}

// The message thrown by parse_options for these arguments, or "" if nothing is thrown.
std::string error_for(std::initializer_list<std::string_view> args) {
  try {
    parse(args);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST(Options, HasDefaults) {
  const vbb::Options o = parse({"--video", "clip.mp4", "--dry-run"});
  EXPECT_EQ(o.video, "clip.mp4");
  EXPECT_TRUE(o.dry_run);
  EXPECT_EQ(o.frames, 600);
  EXPECT_EQ(o.warmup, 30);
  EXPECT_EQ(o.backend, "ort-cpu");
  EXPECT_EQ(o.threads, 2);
  EXPECT_EQ(o.queue, 4);
  EXPECT_FALSE(o.sequential);
  EXPECT_FALSE(o.gpu_prepare);
  EXPECT_TRUE(o.model.empty());
  EXPECT_FALSE(o.loop);
}

TEST(Options, ReadsLoop) { EXPECT_TRUE(parse({"--video", "v.mp4", "--dry-run", "--loop"}).loop); }

TEST(Options, ReadsEveryOption) {
  const vbb::Options o =
      parse({"--video",      "v.mp4",     "--model",  "m.onnx",      "--backend", "coreml-ane",
             "--threads",    "4",         "--frames", "100",         "--warmup",  "0",
             "--json",       "r.json",    "--draw",   "out.mp4",     "--queue",   "2",
             "--sequential", "--prepare", "gpu",      "--power-log", "pm.txt"});
  EXPECT_EQ(o.video, "v.mp4");
  EXPECT_EQ(o.power_log, "pm.txt");
  EXPECT_EQ(o.model, "m.onnx");
  EXPECT_EQ(o.backend, "coreml-ane");
  EXPECT_EQ(o.threads, 4);
  EXPECT_EQ(o.queue, 2);
  EXPECT_TRUE(o.sequential);
  EXPECT_TRUE(o.gpu_prepare);
  EXPECT_FALSE(parse({"--video", "v.mp4", "--model", "m.onnx", "--prepare=cpu"}).gpu_prepare);
  EXPECT_EQ(o.frames, 100);
  EXPECT_EQ(o.warmup, 0);
  EXPECT_EQ(o.json, "r.json");
  EXPECT_EQ(o.draw, "out.mp4");
  EXPECT_FALSE(o.dry_run);
}

TEST(Options, AcceptsNameEqualsValue) {
  const vbb::Options o = parse({"--video=v.mp4", "--frames=42", "--dry-run"});
  EXPECT_EQ(o.video, "v.mp4");
  EXPECT_EQ(o.frames, 42);
}

TEST(Options, NeedNothingElseForHelpOrVersion) {
  EXPECT_TRUE(parse({"--help"}).help);
  EXPECT_TRUE(parse({"--version"}).version);
}

TEST(Options, RejectBadArgumentsByName) {
  const auto expect_error = [](std::initializer_list<std::string_view> args,
                               std::string_view expected) {
    const std::string message = error_for(args);
    EXPECT_NE(message.find(expected), std::string::npos)
        << "an error mentioning '" << expected << "' was expected, but '" << message
        << "' was received";
  };
  expect_error({"--video", "v.mp4", "--dry-run", "--fast"}, "unknown option '--fast'");
  expect_error({"--video"}, "no value was given for --video");
  expect_error({"--video", "--dry-run"}, "no value was given for --video");
  expect_error({"--video=", "--dry-run"}, "no value was given for --video");
  expect_error({"--video", "v.mp4", "--dry-run", "--frames", "0"},
               "a whole number of at least 1 is required for --frames");
  expect_error({"--video", "v.mp4", "--dry-run", "--frames", "12x"}, "not '12x'");
  expect_error({"--video", "v.mp4", "--dry-run", "--warmup", "-1"},
               "a whole number of at least 0 is required for --warmup");
  expect_error({"--video", "v.mp4", "--dry-run=yes"}, "a value isn't accepted by --dry-run");
  expect_error({"--video", "v.mp4", "--dry-run", "--loop=1"}, "a value isn't accepted by --loop");
  expect_error({"--video", "v.mp4", "--dry-run", "extra"}, "unexpected argument 'extra'");
  expect_error({"--video", "v.mp4", "--model", "m.onnx", "--threads", "0"},
               "a whole number of at least 1 is required for --threads");
  expect_error({"--video", "v.mp4", "--model", "m.onnx", "--queue", "0"},
               "a whole number of at least 1 is required for --queue");
  expect_error({"--video", "v.mp4", "--model", "m.onnx", "--sequential=1"},
               "a value isn't accepted by --sequential");
  expect_error({"--video", "v.mp4", "--model", "m.onnx", "--prepare", "tpu"},
               "--prepare is either cpu or gpu, not 'tpu'");
  expect_error({"--video", "v.mp4", "--dry-run", "--prepare", "gpu"},
               "--prepare gpu is only used when a model is run");
  expect_error({"--video", "v.mp4", "--dry-run", "--power-log", "pm.txt"},
               "--power-log is only used when a model is run, not with --dry-run");
  expect_error({"--video", "v.mp4", "--model", "m.onnx", "--power-log"},
               "no value was given for --power-log");
  expect_error({"--dry-run"}, "--video is required");
  expect_error({"--video", "v.mp4"}, "--model is required");
  expect_error({"--video", "v.mp4", "--dry-run", "--json", "r.json"},
               "--json and --draw are only used when a model is run");
  expect_error({"--video", "v.mp4", "--dry-run", "--draw", "out.mp4"},
               "--json and --draw are only used when a model is run");
}
