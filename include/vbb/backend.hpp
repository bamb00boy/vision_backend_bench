#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "vbb/types.hpp"

namespace vbb {

// The settings with which a backend is made.
struct BackendOptions {
  int threads = 2;  // CPU threads given to the engine (ONNX Runtime's intra-op threads)
};

// An engine by which the model is run. A backend is used by one thread at a time.
class Backend {
 public:
  Backend() = default;
  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;
  virtual ~Backend() = default;

  // The name by which the backend is chosen, such as "ort-cpu".
  [[nodiscard]] virtual std::string_view name() const = 0;

  // The model is loaded and made ready to run; this is timed as part of the cold start. An
  // exception is thrown if the file is missing or can't be loaded, or if its input isn't one float
  // tensor of a fixed NCHW shape.
  virtual void load(const std::filesystem::path& model) = 0;

  // The NCHW shape of the model's input, known once the model is loaded.
  [[nodiscard]] virtual std::array<std::int64_t, 4> input_shape() const = 0;

  // The model is run once on `in`, which must have the shape given by input_shape().
  virtual ModelOutput run(const ModelInput& in) = 0;

  // Remarks on how the model is run, known once it's loaded, such as how much of it is taken by
  // Core ML; empty when there are none.
  [[nodiscard]] virtual std::string notes() const { return {}; }

  // The number of CPU threads given to the engine, or 0 for an engine to which no thread count is
  // given (as for MLX, in which its threads are chosen by itself).
  [[nodiscard]] virtual int cpu_threads() const { return 0; }
};

// The backend called `name`, with no model loaded yet. std::invalid_argument is thrown for an
// unknown name, with the known names listed in its message.
std::unique_ptr<Backend> make_backend(std::string_view name, const BackendOptions& options = {});

// The names accepted by make_backend() in this build.
[[nodiscard]] std::span<const std::string_view> backend_names();

}  // namespace vbb
