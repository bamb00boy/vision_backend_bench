// vbb's own GPU kernels, in the Metal Shading Language. The file is embedded into the library when
// it's built (by src/CMakeLists.txt, as a string), and compiled by macOS when the kernels
// are first needed, so no Metal compiler has to be installed.
#include <metal_stdlib>
using namespace metal;

// Interleaved 8-bit pixels (HWC) into three float planes (CHW), each value multiplied by `scale`:
// the same conversion as vbb::hwc_u8_to_chw_f32(), with one GPU thread for each pixel.
kernel void hwc_u8_to_chw_f32(device const uchar* src [[buffer(0)]],
                              device float* dst [[buffer(1)]],
                              constant uint& n [[buffer(2)]],
                              constant float& scale [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  dst[i] = float(src[3 * i]) * scale;
  dst[n + i] = float(src[3 * i + 1]) * scale;
  dst[2 * n + i] = float(src[3 * i + 2]) * scale;
}

// The frame's resizing into the model's input, its padding, and the conversion into float planes,
// all in one pass: vbb::letterbox() followed by vbb::to_chw(), with one GPU thread for each pixel of
// the model's input.
struct LetterboxParams {
  uint src_width;       // the frame, in pixels
  uint src_height;
  uint src_stride;      // bytes from one row of the frame to the next
  uint dst_width;       // the model's input
  uint dst_height;
  uint content_width;   // the resized frame, in the input's top-left corner
  uint content_height;
  uint xmax;            // the first column of the resized frame made from one source column only
  float scale;          // each value is multiplied by it
  float pad;            // the value of the padding
};

// For each column of the resized frame: its left source column, and the weights of that column and
// the next, in fixed point with 11 fractional bits (2048 is 1), as computed by OpenCV.
struct Column {
  int sx;
  short a0;
  short a1;
};

// For each row of the resized frame: its two source rows, already clamped to the frame, and their
// weights.
struct Row {
  int sy0;
  int sy1;
  short b0;
  short b1;
};

// The bilinear interpolation is done in integers exactly as by OpenCV's cv::resize (INTER_LINEAR)
// for 8-bit images: the horizontal pass in full, and the vertical one rounded as by OpenCV's 128-bit
// SIMD code. So the result is the same as on the CPU, bit for bit, wherever OpenCV's own resizing
// code is used for the frame's size.
kernel void letterbox_to_chw(device const uchar* src [[buffer(0)]],
                             device float* dst [[buffer(1)]],
                             constant LetterboxParams& p [[buffer(2)]],
                             device const Column* columns [[buffer(3)]],
                             device const Row* rows [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint x = gid.x;
  const uint y = gid.y;
  if (x >= p.dst_width || y >= p.dst_height) return;
  const uint plane = p.dst_width * p.dst_height;
  const uint o = y * p.dst_width + x;
  if (x >= p.content_width || y >= p.content_height) {
    const float v = p.pad * p.scale;
    dst[o] = v;
    dst[plane + o] = v;
    dst[2 * plane + o] = v;
    return;
  }
  const Column c = columns[x];
  const Row r = rows[y];
  device const uchar* s0 = src + r.sy0 * p.src_stride;
  device const uchar* s1 = src + r.sy1 * p.src_stride;
  const int left = c.sx * 3;
  for (int k = 0; k < 3; ++k) {
    int h0;
    int h1;
    if (x >= p.xmax) {
      // At the right edge, as in OpenCV, the value is taken from one source column alone.
      h0 = int(s0[left + k]) * 2048;
      h1 = int(s1[left + k]) * 2048;
    } else {
      h0 = int(s0[left + k]) * int(c.a0) + int(s0[left + 3 + k]) * int(c.a1);
      h1 = int(s1[left + k]) * int(c.a0) + int(s1[left + 3 + k]) * int(c.a1);
    }
    // Each sum is brought down to 16 bits and multiplied by its row's weight, of which the high
    // half is kept; the two are added, and 2 more bits are rounded off.
    const int v = ((clamp(h0 >> 4, -32768, 32767) * int(r.b0)) >> 16) +
                  ((clamp(h1 >> 4, -32768, 32767) * int(r.b1)) >> 16);
    dst[k * plane + o] = float(clamp((v + 2) >> 2, 0, 255)) * p.scale;
  }
}
