// vbb: the command-line tool and benchmark harness. With a model, every frame of the video is
// taken through the whole pipeline and each stage is timed; with --dry-run, only the reading is.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/videoio.hpp>

#include "vbb/backend.hpp"
#include "vbb/draw.hpp"
#include "vbb/options.hpp"
#include "vbb/pipeline.hpp"
#include "vbb/powermetrics.hpp"
#include "vbb/report.hpp"
#include "vbb/timing.hpp"
#include "vbb/version.hpp"
#include "vbb/video_reader.hpp"

namespace {

// How long the chip's idle power is measured for, with --power-log, before the model is loaded:
// the wait is vbb::kIdleSettleSeconds longer, as its start isn't used.
constexpr double kIdleSeconds = 5.0;

void print(std::FILE* out, std::string_view text) { std::fwrite(text.data(), 1, text.size(), out); }

double unix_seconds() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// The chip's power from powermetrics' log, while idle and during the timed frames. It isn't used
// if the log doesn't cover nine tenths of both times, as when powermetrics wasn't running; the
// idle time is still kept, for the report.
vbb::ChipPower chip_power(const std::filesystem::path& log_path, double idle_from, double idle_to,
                          const vbb::RunResult& r) {
  vbb::ChipPower chip;
  chip.idle_from_unix_s = idle_from;
  chip.idle_to_unix_s = idle_to;
  try {
    chip = vbb::chip_power(vbb::read_powermetrics(log_path), idle_from, idle_to, r.start_unix_s,
                           r.end_unix_s);
    chip.log = log_path.string();
    if (!chip.known) {
      std::fprintf(stderr, "vbb: %s doesn't cover the run; was powermetrics writing it?\n",
                   log_path.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vbb: the chip's power couldn't be read: %s\n", e.what());
  }
  return chip;
}

// The energy per frame: vbb's own, as accounted by macOS, and the chip's above its idle power.
void print_energy(const vbb::RunResult& r, const vbb::ChipPower& chip) {
  const auto frames = static_cast<double>(r.ms.latency.size());
  if (r.energy_known) {
    std::printf(
        "energy: vbb's own threads: %.2f mJ of CPU energy per frame, as accounted by macOS\n",
        1000.0 * r.cpu_energy_j / frames);
  }
  if (chip.known) {
    const vbb::ChipEnergy e = vbb::energy_per_frame(chip, r);
    std::printf(
        "        the chip, above its idle power: CPU %.2f, GPU %.2f, Neural Engine %.2f mJ\n",
        e.cpu_mj, e.gpu_mj, e.ane_mj);
    std::printf("        per frame, %.2f mJ in all (%.2f W idle, %.2f W during the timed frames,\n",
                e.total_mj(), chip.idle.cpu_w + chip.idle.gpu_w + chip.idle.ane_w,
                chip.run.cpu_w + chip.run.gpu_w + chip.run.ane_w);
    std::printf("        from powermetrics, its times matched to within %.1f ms)\n",
                1000.0 * chip.uncertainty_s);
  }
}

void print_video(const vbb::Options& opt, const vbb::VideoReader& reader) {
  std::printf("video:  %s (%dx%d, %.2f fps, decoded by %s)\n", opt.video.c_str(), reader.width(),
              reader.height(), reader.fps(), reader.backend().c_str());
}

// The line about how many frames were timed, with a note when fewer than --frames were.
void print_frames(const vbb::Options& opt, std::size_t timed, int warmup, int loops) {
  std::printf("frames: %zu timed, after %d warm-up", timed, warmup);
  if (loops > 0) std::printf(", with the video restarted %d time(s)", loops);
  if (std::cmp_less(timed, opt.frames)) {
    if (opt.loop) {
      std::printf(" (fewer than %d were available, and the video couldn't be restarted)",
                  opt.frames);
    } else {
      std::printf(" (fewer than %d were available; the video is restarted with --loop)",
                  opt.frames);
    }
  }
  std::printf("\n");
}

// The video is read, each frame after the warm-up is timed, and the median and p95 read times
// are printed.
int dry_run(const vbb::Options& opt) {
  vbb::VideoReader reader(opt.video);
  print_video(opt, reader);
  const vbb::ReadTimes t = vbb::time_reads(reader, opt.warmup, opt.frames, opt.loop);
  if (t.ms.empty()) {
    std::fprintf(stderr, "vbb: no frames were left to be timed after %d warm-up frames\n",
                 t.warmup);
    return 1;
  }
  print_frames(opt, t.ms.size(), t.warmup, t.loops);
  std::printf("read:   p50 %.3f ms, p95 %.3f ms per frame\n", vbb::percentile(t.ms, 50),
              vbb::percentile(t.ms, 95));
  return 0;
}

// `writer` is opened for `path`: H.264, or else MPEG-4, for .mp4 and .mov files, and Motion JPEG
// for .avi files, with whichever codec is available on this system.
void open_writer(cv::VideoWriter& writer, const std::filesystem::path& path, double fps,
                 cv::Size size) {
  using cv::VideoWriter;
  const std::vector<int> codecs = path.extension() == ".avi"
                                      ? std::vector<int>{VideoWriter::fourcc('M', 'J', 'P', 'G')}
                                      : std::vector<int>{VideoWriter::fourcc('a', 'v', 'c', '1'),
                                                         VideoWriter::fourcc('m', 'p', '4', 'v')};
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  for (const int codec : codecs) {
    if (writer.open(path.string(), codec, fps > 0.0 ? fps : 30.0, size)) return;
  }
  throw std::runtime_error("the video couldn't be opened for writing: " + path.string());
}

void print_stage(const char* name, std::span<const double> ms) {
  const vbb::Summary s = vbb::summarize(ms);
  std::printf("%-12s %8.3f %8.3f %8.3f\n", name, s.p50, s.p95, s.mean);
}

// The model is loaded, every frame is taken through the pipeline, and the time of each stage is
// printed, and written as JSON with --json. With --draw, the boxes are drawn onto a copy of the
// video.
int model_run(const vbb::Options& opt) {
  // With --power-log, the chip's idle power is measured first, while vbb only waits.
  double idle_from = 0.0;
  double idle_to = 0.0;
  if (!opt.power_log.empty()) {
    const double wait_s = vbb::kIdleSettleSeconds + kIdleSeconds;
    std::printf(
        "power:  the chip's idle power is measured first, over the last %.0f s of a wait of"
        " %.0f s, from %s\n",
        kIdleSeconds, wait_s, opt.power_log.c_str());
    std::fflush(stdout);
    idle_from = unix_seconds();
    std::this_thread::sleep_for(std::chrono::duration<double>(wait_s));
    idle_to = unix_seconds();
  }

  vbb::VideoReader reader(opt.video);
  const std::unique_ptr<vbb::Backend> backend =
      vbb::make_backend(opt.backend, {.threads = opt.threads});
  vbb::Timer timer;
  timer.start();
  backend->load(opt.model);
  const double load_ms = timer.ms();
  const std::array<std::int64_t, 4> shape = backend->input_shape();

  print_video(opt, reader);
  std::printf("model:  %s (input %lldx%lldx%lldx%lld), run by %s", opt.model.c_str(),
              static_cast<long long>(shape[0]), static_cast<long long>(shape[1]),
              static_cast<long long>(shape[2]), static_cast<long long>(shape[3]),
              std::string(backend->name()).c_str());
  if (backend->cpu_threads() > 0) std::printf(" with %d thread(s)", backend->cpu_threads());
  std::printf("\n");
  const std::string notes = backend->notes();
  if (!notes.empty()) std::printf("        %s\n", notes.c_str());

  cv::VideoWriter writer;
  vbb::FrameCallback draw;
  if (!opt.draw.empty()) {
    open_writer(writer, opt.draw, reader.fps(), {reader.width(), reader.height()});
    draw = [&writer](cv::Mat& frame, std::span<const vbb::Detection> boxes) {
      vbb::draw_detections(frame, boxes);
      writer.write(frame);
    };
  }

  const vbb::RunOptions run_options{
      .warmup = opt.warmup,
      .frames = opt.frames,
      .loop = opt.loop,
      .queue = opt.queue,
      .prepare = opt.gpu_prepare ? vbb::Prepare::kGpu : vbb::Prepare::kCpu};
  if (opt.sequential) {
    std::printf("run:    sequential: each frame is taken through every stage before the next\n");
  } else {
    std::printf("run:    threaded: each stage on a thread of its own, %d frame(s) per queue\n",
                opt.queue);
  }
  if (opt.gpu_prepare) {
    std::printf("        the frames are prepared on the GPU, by vbb's Metal kernel\n");
  }
  const vbb::RunResult r = opt.sequential ? vbb::run_sequential(reader, *backend, run_options, draw)
                                          : vbb::run_threaded(reader, *backend, run_options, draw);
  writer.release();
  if (r.ms.latency.empty()) {
    std::fprintf(stderr, "vbb: no frames were left to be timed after %d warm-up frames\n",
                 r.warmup);
    return 1;
  }

  std::printf("load:   %.1f ms for the model, %.1f ms for its first run\n", load_ms,
              r.first_run_ms);
  print_frames(opt, r.ms.latency.size(), r.warmup, r.loops);
  std::printf("\n%-12s %8s %8s %8s\n", "stage", "p50 ms", "p95 ms", "mean ms");
  print_stage("read", r.ms.read);
  if (opt.gpu_prepare) {
    print_stage("gpu prepare", r.ms.letterbox);  // the letterbox and the conversion at once
  } else {
    print_stage("letterbox", r.ms.letterbox);
    print_stage("convert", r.ms.convert);
  }
  print_stage("inference", r.ms.inference);
  print_stage("postprocess", r.ms.postprocess);
  print_stage("latency", r.ms.latency);
  if (!opt.sequential) {
    std::printf(
        "(the latency is counted from the start of a frame's read to its boxes, so the\n"
        " time spent waiting in the queues is included)\n");
  }

  const double boxes = std::accumulate(r.detections.begin(), r.detections.end(), 0.0,
                                       [](double sum, const std::vector<vbb::Detection>& d) {
                                         return sum + static_cast<double>(d.size());
                                       }) /
                       static_cast<double>(r.detections.size());
  std::printf("\nspeed:  %.1f frames per second, by the wall clock; %.1f boxes per frame\n",
              r.fps(), boxes);
  vbb::ChipPower chip;
  if (!opt.power_log.empty()) {
    // The sample in which the timed frames ended is written by powermetrics a little later.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    chip = chip_power(opt.power_log, idle_from, idle_to, r);
  }
  print_energy(r, chip);

  if (!opt.json.empty()) {
    vbb::RunInfo info;
    info.vbb_version = VBB_VERSION;
    info.video = opt.video.string();
    info.width = reader.width();
    info.height = reader.height();
    info.fps = reader.fps();
    info.decoder = reader.backend();
    info.model = opt.model.string();
    info.backend = std::string(backend->name());
    info.backend_notes = notes;
    info.threads = backend->cpu_threads();
    info.input_shape = shape;
    info.load_ms = load_ms;
    info.pipeline = opt.sequential ? "sequential" : "threaded";
    info.queue = opt.sequential ? 0 : opt.queue;
    info.prepare = opt.gpu_prepare ? "gpu" : "cpu";
    info.chip = std::move(chip);
    vbb::write_json(opt.json, info, r);
    std::printf("json:   %s\n", opt.json.c_str());
  }
  if (!opt.draw.empty()) std::printf("drawn:  %s\n", opt.draw.c_str());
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
  return opt.dry_run ? dry_run(opt) : model_run(opt);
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
