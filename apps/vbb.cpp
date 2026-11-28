// vbb: the command-line tool and benchmark harness. For now it only reports the versions it was
// built with; the video and benchmark options come next.
#include <cstdio>
#include <string_view>

#include "vbb/version.hpp"

int main(int argc, char** argv) {
  const std::string_view arg = argc > 1 ? argv[1] : "";
  if (arg == "--version") {
    std::printf("vbb %s\nOpenCV %s\nONNX Runtime %s\n", VBB_VERSION, vbb::opencv_version().c_str(),
                vbb::onnxruntime_version().c_str());
    return 0;
  }
  std::fprintf(stderr, "usage: vbb --version\n");
  return arg == "--help" ? 0 : 2;
}
