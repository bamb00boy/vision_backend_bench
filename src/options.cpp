#include "vbb/options.hpp"

#include <charconv>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <system_error>

namespace vbb {
namespace {

// The parts are joined into the message of an std::invalid_argument.
std::invalid_argument error(std::initializer_list<std::string_view> parts) {
  std::string message;
  for (const std::string_view part : parts) message.append(part);
  return std::invalid_argument(message);
}

// A whole decimal number of at least `min`, or an error in which the option is named.
int parse_int(std::string_view option, std::string_view text, int min) {
  int value = 0;
  const char* first = text.data();
  const char* last = first + text.size();
  const auto [stop, ec] = std::from_chars(first, last, value);
  if (ec != std::errc{} || stop != last || value < min) {
    throw error({"a whole number of at least ", std::to_string(min), " is required for ", option,
                 ", not '", text, "'"});
  }
  return value;
}

}  // namespace

Options parse_options(std::span<const std::string_view> args) {
  Options o;
  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string_view name = args[i];
    if (!name.starts_with("--")) throw error({"unexpected argument '", name, "'"});

    // With "--name=value", the value is carried inline; otherwise it is taken from the next
    // argument.
    std::string_view inline_value;
    const std::size_t eq = name.find('=');
    const bool has_inline_value = eq != std::string_view::npos;
    if (has_inline_value) {
      inline_value = name.substr(eq + 1);
      name = name.substr(0, eq);
    }
    const auto value = [&]() -> std::string_view {
      if (has_inline_value && !inline_value.empty()) return inline_value;
      if (!has_inline_value && i + 1 < args.size() && !args[i + 1].starts_with("--")) {
        return args[++i];
      }
      throw error({"no value was given for ", name});
    };
    const auto flag = [&](bool& field) {
      if (has_inline_value) throw error({"a value isn't accepted by ", name});
      field = true;
    };

    if (name == "--video") {
      o.video = value();
    } else if (name == "--model") {
      o.model = value();
    } else if (name == "--backend") {
      o.backend = value();
    } else if (name == "--threads") {
      o.threads = parse_int(name, value(), 1);
    } else if (name == "--frames") {
      o.frames = parse_int(name, value(), 1);
    } else if (name == "--warmup") {
      o.warmup = parse_int(name, value(), 0);
    } else if (name == "--json") {
      o.json = value();
    } else if (name == "--draw") {
      o.draw = value();
    } else if (name == "--power-log") {
      o.power_log = value();
    } else if (name == "--queue") {
      o.queue = parse_int(name, value(), 1);
    } else if (name == "--prepare") {
      const std::string_view where = value();
      if (where != "cpu" && where != "gpu") {
        throw error({"--prepare is either cpu or gpu, not '", where, "'"});
      }
      o.gpu_prepare = where == "gpu";
    } else if (name == "--sequential") {
      flag(o.sequential);
    } else if (name == "--dry-run") {
      flag(o.dry_run);
    } else if (name == "--loop") {
      flag(o.loop);
    } else if (name == "--help") {
      flag(o.help);
    } else if (name == "--version") {
      flag(o.version);
    } else {
      throw error({"unknown option '", name, "'"});
    }
  }

  if (o.help || o.version) return o;
  if (o.video.empty()) throw error({"--video is required"});
  if (!o.dry_run && o.model.empty()) throw error({"--model is required unless --dry-run is given"});
  if (o.dry_run && (!o.json.empty() || !o.draw.empty())) {
    throw error({"--json and --draw are only used when a model is run, not with --dry-run"});
  }
  if (o.dry_run && o.gpu_prepare) {
    throw error({"--prepare gpu is only used when a model is run, not with --dry-run"});
  }
  if (o.dry_run && !o.power_log.empty()) {
    throw error({"--power-log is only used when a model is run, not with --dry-run"});
  }
  return o;
}

std::string_view usage() {
  return "usage: vbb --video FILE --model FILE [--backend NAME] [--threads N] [--frames N]\n"
         "           [--warmup N] [--loop] [--queue N | --sequential] [--prepare cpu|gpu]\n"
         "           [--json FILE] [--draw FILE] [--power-log FILE]\n"
         "       vbb --video FILE --dry-run [--frames N] [--warmup N] [--loop]\n"
         "       vbb --version | --help\n"
         "\n"
         "  --video FILE    the video to be read\n"
         "  --model FILE    the model to be run on every frame: an .onnx file, or for the\n"
         "                  coreml-* backends a Core ML model (from scripts/export_coreml.py)\n"
         "  --backend NAME  the engine by which the model is run: ort-cpu (the default), or, in\n"
         "                  builds with the Apple layer, ort-coreml-cpu, ort-coreml-gpu,\n"
         "                  ort-coreml-ane or ort-coreml-all, for Core ML reached through ONNX\n"
         "                  Runtime on those compute units; coreml-cpu, coreml-gpu, coreml-ane or\n"
         "                  coreml-all, for Core ML itself; mpsgraph, for Apple's MPSGraph on the\n"
         "                  GPU; and mlx-gpu or mlx-cpu, for Apple's MLX\n"
         "  --threads N     number of CPU threads given to ONNX Runtime (default 2)\n"
         "  --frames N      number of frames to be timed (default 600)\n"
         "  --warmup N      number of frames run first, untimed (default 30)\n"
         "  --loop          the video is restarted from its first frame when it ends\n"
         "  --queue N       number of frames held between two stages (default 4)\n"
         "  --sequential    the stages are run one after another, on one thread, instead of each\n"
         "                  on a thread of its own\n"
         "  --prepare WHERE where the frames are prepared for the model: cpu (the default), or\n"
         "                  gpu, by vbb's Metal kernel, in builds with the Apple layer\n"
         "  --json FILE     the measurements are written to FILE as JSON\n"
         "  --draw FILE     a copy of the video is written to FILE, with the boxes drawn on\n"
         "  --power-log FILE  the chip's power is read from FILE, a log being written by\n"
         "                  'sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100\n"
         "                  -b 1 -o FILE'; an idle baseline of 5 s is measured before the model\n"
         "                  is loaded, and the energy per frame above it is reported\n"
         "  --dry-run       the video is only read, with each frame timed; no model is needed\n";
}

}  // namespace vbb
