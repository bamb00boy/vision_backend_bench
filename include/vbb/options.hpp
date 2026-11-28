#pragma once
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace vbb {

// What `vbb` was asked to do, from its command line.
struct Options {
  std::filesystem::path video;      // --video
  std::filesystem::path model;      // --model
  std::string backend = "ort-cpu";  // --backend
  int frames = 600;                 // --frames: frames to measure
  int warmup = 30;                  // --warmup: frames to run first, without measuring
  std::filesystem::path json;       // --json: where to write the measurements
  std::filesystem::path draw;       // --draw: where to write the video with the boxes drawn on
  bool dry_run = false;             // --dry-run: only read the video, timing each frame
  bool loop = false;                // --loop: start the video again when it ends
  bool help = false;                // --help
  bool version = false;             // --version
};

// Parses the arguments that follow the program name, as "--name value" or "--name=value".
// Throws std::invalid_argument, with a message naming the option, for unknown options, missing
// values, bad numbers and missing required options.
Options parse_options(std::span<const std::string_view> args);

// The text --help prints.
std::string_view usage();

}  // namespace vbb
