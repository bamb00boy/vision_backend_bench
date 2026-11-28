#include <string_view>

#include <gtest/gtest.h>

#include "vbb/version.hpp"

TEST(Smoke, Builds) { SUCCEED(); }

// The libraries in use must be the copies put in deps/ by scripts/bootstrap.sh, not ones from
// Homebrew, conda or the system: what is reported by them has to match what was found there by
// CMake.
TEST(Deps, OpenCV) { EXPECT_EQ(vbb::opencv_version(), VBB_EXPECTED_OPENCV_VERSION); }

TEST(Deps, OnnxRuntime) {
  if (std::string_view{VBB_EXPECTED_ORT_VERSION}.empty()) {
    GTEST_SKIP() << "no VERSION_NUMBER file in ONNXRuntime_ROOT";
  }
  EXPECT_EQ(vbb::onnxruntime_version(), VBB_EXPECTED_ORT_VERSION);
}
