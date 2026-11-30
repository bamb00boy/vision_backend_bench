#pragma once
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace vbb {

// What was asked of `vbb` on its command line.
struct Options {
  std::filesystem::path video;      // --video
  std::filesystem::path model;      // --model
  std::string backend = "ort-cpu";  // --backend
  int threads = 2;                  // --threads: CPU threads given to the backend
  int frames = 600;                 // --frames: number of frames to be measured
  int warmup = 30;                  // --warmup: number of frames run first, unmeasured
  std::filesystem::path json;       // --json: file the measurements are written to
  std::filesystem::path draw;       // --draw: file the video with boxes drawn on is written to
  std::filesystem::path power_log;  // --power-log: the log of the chip's power by powermetrics
  int queue = 4;                    // --queue: frames held by each queue of the threaded pipeline
  bool gpu_prepare = false;         // --prepare gpu: the frames are prepared on the GPU
  bool sequential = false;          // --sequential: the stages are run one after another
  bool dry_run = false;             // --dry-run: the video is only read, with each frame timed
  bool loop = false;                // --loop: the video is restarted when it ends
  bool help = false;                // --help
  bool version = false;             // --version
};

// The arguments that follow the program name are parsed, as "--name value" or "--name=value".
// std::invalid_argument is thrown, with a message in which the option is named, for unknown
// options, missing values, bad numbers and missing required options.
Options parse_options(std::span<const std::string_view> args);

// The text printed by --help.
std::string_view usage();

}  // namespace vbb
