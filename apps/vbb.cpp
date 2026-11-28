// vbb: the command-line tool and benchmark harness. So far it can time how fast a video is read
// (--dry-run); running the models comes next.
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "vbb/options.hpp"
#include "vbb/timing.hpp"
#include "vbb/version.hpp"
#include "vbb/video_reader.hpp"

namespace {

void print(std::FILE* out, std::string_view text) { std::fwrite(text.data(), 1, text.size(), out); }

// Reads the video, timing each frame after the warm-up, and prints the median and p95 read times.
int dry_run(const vbb::Options& opt) {
  vbb::VideoReader reader(opt.video);
  std::printf("video:  %s (%dx%d, %.2f fps, decoded by %s)\n", opt.video.c_str(), reader.width(),
              reader.height(), reader.fps(), reader.backend().c_str());
  const vbb::ReadTimes t = vbb::time_reads(reader, opt.warmup, opt.frames, opt.loop);
  if (t.ms.empty()) {
    std::fprintf(stderr, "vbb: the video ended during the %d warm-up frames\n", t.warmup);
    return 1;
  }
  std::printf("frames: %zu timed, after %d warm-up", t.ms.size(), t.warmup);
  if (t.loops > 0) std::printf(", starting the video again %d time(s)", t.loops);
  if (std::cmp_less(t.ms.size(), opt.frames)) {
    if (opt.loop) {
      std::printf(" (the video ended before %d and couldn't be restarted)", opt.frames);
    } else {
      std::printf(" (the video ended before %d; --loop starts it again)", opt.frames);
    }
  }
  std::printf("\nread:   p50 %.3f ms, p95 %.3f ms per frame\n", vbb::percentile(t.ms, 50),
              vbb::percentile(t.ms, 95));
  return 0;
}

int run(int argc, char** argv) {
  const std::vector<std::string_view> args(argv + 1, argv + argc);
  vbb::Options opt;
  try {
    opt = vbb::parse_options(args);
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "vbb: %s\n\n", e.what());
    print(stderr, vbb::usage());
    return 2;
  }

  if (opt.help) {
    print(stdout, vbb::usage());
    return 0;
  }
  if (opt.version) {
    std::printf("vbb %s\nOpenCV %s\nONNX Runtime %s\n", VBB_VERSION, vbb::opencv_version().c_str(),
                vbb::onnxruntime_version().c_str());
    return 0;
  }
  if (!opt.dry_run) {
    std::fprintf(stderr, "vbb: running a model isn't implemented yet; use --dry-run\n");
    return 2;
  }
  if (!opt.json.empty() || !opt.draw.empty()) {
    std::fprintf(stderr, "vbb: --json and --draw aren't implemented yet\n");
    return 2;
  }

  return dry_run(opt);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vbb: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "vbb: unknown error\n");
  }
  return 1;
}
