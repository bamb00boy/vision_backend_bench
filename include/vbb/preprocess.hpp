#pragma once
#include <cstddef>
#include <cstdint>

#include <opencv2/core/mat.hpp>

namespace vbb {

// Where a frame was placed inside the model's input by letterbox(). The frame is put in the
// top-left corner, as in YOLOX's own preprocessing, so x and y are 0; they are kept so that boxes
// can be mapped back the same way for any placement.
struct Letterbox {
  float scale = 1.0f;  // input pixels per frame pixel
  int x = 0;           // left edge of the scaled frame inside the input
  int y = 0;           // top edge of the scaled frame inside the input
  int width = 0;       // width of the scaled frame inside the input
  int height = 0;      // height of the scaled frame inside the input
};

// The geometry for fitting a frame of size `frame` into an input of size `input`, with the aspect
// ratio kept. std::invalid_argument is thrown for an empty size.
Letterbox letterbox_geometry(cv::Size frame, cv::Size input);

// `frame` (8-bit BGR) is resized into `out`, and the rest of `out` is filled with `pad`, the value
// YOLOX was trained with. `out` is allocated as an `input`-sized 8-bit BGR image on the first call
// and reused after that. The geometry is returned, so that boxes can be mapped back.
Letterbox letterbox(const cv::Mat& frame, cv::Mat& out, cv::Size input, std::uint8_t pad = 114);

// Interleaved 8-bit pixels (HWC) are converted into three float planes (CHW): channel 0 of every
// pixel into c0, channel 1 into c1 and channel 2 into c2, each value multiplied by `scale`. n is
// the number of pixels.
void hwc_u8_to_chw_f32_scalar(const std::uint8_t* src, float* c0, float* c1, float* c2,
                              std::size_t n, float scale);

#if defined(__ARM_NEON)
// The same conversion, with 16 pixels handled per step by Arm NEON instructions. The output is
// identical, bit for bit, to the scalar version's.
void hwc_u8_to_chw_f32_neon(const std::uint8_t* src, float* c0, float* c1, float* c2, std::size_t n,
                            float scale);
#endif

// The conversion used by the pipeline: the NEON version where it is available, otherwise the
// scalar one.
void hwc_u8_to_chw_f32(const std::uint8_t* src, float* c0, float* c1, float* c2, std::size_t n,
                       float scale);

// A continuous 8-bit BGR image, such as letterbox()'s output, is written into `chw` as the model's
// input tensor: three planes of image.total() floats each. std::invalid_argument is thrown for
// any other kind of image.
void to_chw(const cv::Mat& image, float* chw, float scale = 1.0f);

}  // namespace vbb
