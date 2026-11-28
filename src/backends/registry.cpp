// The backends are chosen by name here. The Apple ones are added to the list with the Apple layer.
#include <array>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ort_backend.hpp"
#include "vbb/backend.hpp"

namespace vbb {
namespace {

constexpr std::array<std::string_view, 1> kNames = {"ort-cpu"};

}  // namespace

std::span<const std::string_view> backend_names() { return kNames; }

std::unique_ptr<Backend> make_backend(std::string_view name, const BackendOptions& options) {
  if (options.threads < 1) throw std::invalid_argument("at least 1 thread is needed by a backend");
  if (name == "ort-cpu") return make_ort_backend(options);

  std::string known;
  for (const std::string_view n : kNames) {
    if (!known.empty()) known += ", ";
    known += n;
  }
  throw std::invalid_argument("unknown backend '" + std::string(name) +
                              "'; the backends in this build are: " + known);
}

}  // namespace vbb
