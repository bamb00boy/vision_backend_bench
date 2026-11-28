#include "vbb/options.hpp"

#include <charconv>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <system_error>

namespace vbb {
namespace {

// Joins the parts into the message of an std::invalid_argument.
std::invalid_argument error(std::initializer_list<std::string_view> parts) {
  std::string message;
  for (const std::string_view part : parts) message.append(part);
  return std::invalid_argument(message);
}

// A whole decimal number of at least `min`, or an error that names the option.
int parse_int(std::string_view option, std::string_view text, int min) {
  int value = 0;
  const char* first = text.data();
  const char* last = first + text.size();
  const auto [stop, ec] = std::from_chars(first, last, value);
  if (ec != std::errc{} || stop != last || value < min) {
    throw error(
        {option, " needs a whole number of at least ", std::to_string(min), ", not '", text, "'"});
  }
  return value;
}

}  // namespace

Options parse_options(std::span<const std::string_view> args) {
  Options o;
  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string_view name = args[i];
    if (!name.starts_with("--")) throw error({"unexpected argument '", name, "'"});

    // "--name=value" carries its value; otherwise the value is the next argument.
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
      throw error({name, " needs a value"});
    };
    const auto flag = [&](bool& field) {
      if (has_inline_value) throw error({name, " doesn't take a value"});
      field = true;
    };

    if (name == "--video") {
      o.video = value();
    } else if (name == "--model") {
      o.model = value();
    } else if (name == "--backend") {
      o.backend = value();
    } else if (name == "--frames") {
      o.frames = parse_int(name, value(), 1);
    } else if (name == "--warmup") {
      o.warmup = parse_int(name, value(), 0);
    } else if (name == "--json") {
      o.json = value();
    } else if (name == "--draw") {
      o.draw = value();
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
  if (!o.dry_run && o.model.empty()) throw error({"--model is required, unless you use --dry-run"});
  return o;
}

std::string_view usage() {
  return "usage: vbb --video FILE --dry-run [--frames N] [--warmup N] [--loop]\n"
         "       vbb --version | --help\n"
         "\n"
         "  --video FILE   the video to read\n"
         "  --dry-run      only read the video, timing each frame (the only mode so far)\n"
         "  --frames N     frames to time (default 600)\n"
         "  --warmup N     frames to read first, untimed (default 30)\n"
         "  --loop         when the video ends, start again from the first frame\n"
         "\n"
         "Coming with the model backends: --model, --backend, --json and --draw.\n";
}

}  // namespace vbb
