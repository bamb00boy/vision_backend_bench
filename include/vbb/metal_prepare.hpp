#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

#include <opencv2/core/mat.hpp>

#include "vbb/preprocess.hpp"

namespace vbb {

// The preparation of frames for the model on the GPU, by vbb's own Metal kernels
// (src/metal/kernels.metal). It's available in builds with the Apple layer; elsewhere, the
// constructor throws std::runtime_error. An object is used by one thread at a time.
class MetalPrepare {
 public:
  // The kernels are compiled for the Mac's GPU. std::runtime_error is thrown if there's no GPU, or
  // if they can't be compiled.
  MetalPrepare();
  ~MetalPrepare();
  MetalPrepare(const MetalPrepare&) = delete;
  MetalPrepare& operator=(const MetalPrepare&) = delete;
  MetalPrepare(MetalPrepare&&) = delete;
  MetalPrepare& operator=(MetalPrepare&&) = delete;

  // The conversion of hwc_u8_to_chw_f32(), on the GPU: `n` interleaved 8-bit pixels at `src` are
  // written into the three float planes at `chw`, each value multiplied by `scale`.
  void to_chw(const std::uint8_t* src, std::size_t n, float* chw, float scale = 1.0f);

  // letterbox() and to_chw() at once, on the GPU: `frame` (8-bit BGR) is resized into the top-left
  // corner of an `input`-sized image, the rest is filled with `pad`, and the result is written into
  // the three float planes at `chw`, each value multiplied by `scale`. The geometry is returned, as
  // by letterbox(). The resizing is that of OpenCV's own code, in the same fixed-point arithmetic,
  // so it's the same as on the CPU, bit for bit, wherever that code is used by OpenCV; for some
  // sizes OpenCV hands the resizing to other code (a "HAL"), from which values differ by at most 1.
  Letterbox letterbox_to_chw(const cv::Mat& frame, cv::Size input, float* chw,
                             std::uint8_t pad = 114, float scale = 1.0f);

  // The time the GPU spent on the last call, in milliseconds, from the start of its work on the GPU
  // to its end: without the copying of the data in and out, and the waiting around it.
  [[nodiscard]] double gpu_ms() const;

 private:
  struct Impl;  // the Objective-C objects, which only the .mm file sees
  std::unique_ptr<Impl> impl_;
};

}  // namespace vbb
