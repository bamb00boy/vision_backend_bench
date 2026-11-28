#include "vbb/video_reader.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace {

// A small clip of flat frames getting brighter (0, 20, 40, ...) is written into the build folder
// with OpenCV's built-in MJPEG encoder, which is available on every platform. A separate file is
// written for each test, so tests can be run in parallel.
std::filesystem::path write_clip(int frames, cv::Size size = {64, 48}) {
  const std::string test = ::testing::UnitTest::GetInstance()->current_test_info()->name();
  const std::filesystem::path path = std::filesystem::path(VBB_TEST_OUTPUT_DIR) / (test + ".avi");
  cv::VideoWriter writer(path.string(), cv::CAP_OPENCV_MJPEG,
                         cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, size);
  if (!writer.isOpened())
    throw std::runtime_error("the clip couldn't be written: " + path.string());
  for (int i = 0; i < frames; ++i) writer.write(cv::Mat(size, CV_8UC3, cv::Scalar::all(20.0 * i)));
  return path;
}

}  // namespace

TEST(VideoReader, ReadsEveryFrameInOrder) {
  vbb::VideoReader reader(write_clip(5));
  EXPECT_EQ(reader.width(), 64);
  EXPECT_EQ(reader.height(), 48);
  EXPECT_FALSE(reader.backend().empty());
  for (int i = 0; i < 5; ++i) {
    const std::optional<cv::Mat> frame = reader.next();
    if (!frame) FAIL() << "frame " << i << " is missing";
    EXPECT_EQ(frame->size(), cv::Size(64, 48));
    EXPECT_EQ(frame->type(), CV_8UC3);
    EXPECT_NEAR(cv::mean(*frame)[0], 20.0 * i, 3.0) << "frame " << i;  // JPEG is lossy
  }
  EXPECT_FALSE(reader.next().has_value());
}

TEST(VideoReader, DecodesIntoOneBuffer) {
  vbb::VideoReader reader(write_clip(3));
  const std::optional<cv::Mat> first = reader.next();
  const std::optional<cv::Mat> second = reader.next();
  if (!first || !second) FAIL() << "fewer than 2 frames were found in the clip";
  EXPECT_EQ(first->data, second->data);
}

TEST(VideoReader, ReadsIntoBuffersThatTheCallerKeeps) {
  vbb::VideoReader reader(write_clip(3));
  cv::Mat first;
  cv::Mat second;
  ASSERT_TRUE(reader.read(first));
  ASSERT_TRUE(reader.read(second));
  // Each frame is in a buffer of its own, so the first is intact after the second was read.
  EXPECT_NE(first.data, second.data);
  EXPECT_NEAR(cv::mean(first)[0], 0.0, 3.0);
  EXPECT_NEAR(cv::mean(second)[0], 20.0, 3.0);
  // A buffer that is read into again is reused.
  const std::uint8_t* memory = first.data;
  ASSERT_TRUE(reader.read(first));
  EXPECT_EQ(first.data, memory);
  EXPECT_NEAR(cv::mean(first)[0], 40.0, 3.0);
  EXPECT_FALSE(reader.read(first));  // the end of the clip
}

TEST(VideoReader, RewindsToTheFirstFrame) {
  vbb::VideoReader reader(write_clip(3));
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(reader.next().has_value());
  EXPECT_FALSE(reader.next().has_value());
  ASSERT_TRUE(reader.rewind());
  const std::optional<cv::Mat> first = reader.next();
  if (!first) FAIL() << "no frame after rewinding";
  EXPECT_NEAR(cv::mean(*first)[0], 0.0, 3.0);  // frame 0 is the black one
}

TEST(VideoReader, ThrowsForAMissingFile) {
  EXPECT_THROW({ vbb::VideoReader reader("no/such/clip.mp4"); }, std::runtime_error);
}

TEST(TimeReads, SkipsTheWarmupThenTimesEachFrame) {
  vbb::VideoReader reader(write_clip(10));
  const vbb::ReadTimes times = vbb::time_reads(reader, 3, 5);
  EXPECT_EQ(times.warmup, 3);
  ASSERT_EQ(times.ms.size(), 5u);
  for (const double ms : times.ms) EXPECT_GE(ms, 0.0);
}

TEST(TimeReads, StopsWhenTheVideoEnds) {
  vbb::VideoReader reader(write_clip(10));
  const vbb::ReadTimes times = vbb::time_reads(reader, 3, 100);
  EXPECT_EQ(times.warmup, 3);
  EXPECT_EQ(times.ms.size(), 7u);
  EXPECT_EQ(times.loops, 0);
}

TEST(TimeReads, LoopsUntilItHasEnoughFrames) {
  vbb::VideoReader reader(write_clip(10));
  const vbb::ReadTimes times = vbb::time_reads(reader, 3, 20, /*loop=*/true);
  EXPECT_EQ(times.warmup, 3);
  EXPECT_EQ(times.ms.size(), 20u);
  EXPECT_EQ(times.loops, 2);  // frames 3-9, then 0-9, then 0-2
}
