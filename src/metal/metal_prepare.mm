// The GPU's side of the frame preparation. vbb's Metal kernels are compiled from their source (held
// in the generated metal_kernels_source.hpp) when a MetalPrepare is made, and run on the Mac's GPU
// through Metal's Objective-C API. The data is kept in buffers of memory shared by the CPU and the
// GPU, which are made once and made again only when more room is needed. In each call, the input is
// copied into them, one kernel is run and waited for, and the result is copied out.
#include "vbb/metal_prepare.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <opencv2/core.hpp>

#include "../backends/apple_support.hpp"
#include "metal_kernels_source.hpp"

namespace vbb {
namespace {

using apple::in_autorelease_pool;
using apple::text;

// The structs of kernels.metal, laid out the same way.
struct LetterboxParams {
  std::uint32_t src_width;
  std::uint32_t src_height;
  std::uint32_t src_stride;
  std::uint32_t dst_width;
  std::uint32_t dst_height;
  std::uint32_t content_width;
  std::uint32_t content_height;
  std::uint32_t xmax;
  float scale;
  float pad;
};
struct Column {
  std::int32_t sx;
  std::int16_t a0;
  std::int16_t a1;
};
struct Row {
  std::int32_t sy0;
  std::int32_t sy1;
  std::int16_t b0;
  std::int16_t b1;
};
static_assert(sizeof(LetterboxParams) == 40 && sizeof(Column) == 8 && sizeof(Row) == 12);

// A weight in OpenCV's fixed point, with 11 fractional bits, rounded as by OpenCV.
std::int16_t fixed_point(float w) { return cv::saturate_cast<short>(w * 2048.0f); }

// The tables of a bilinear resizing from `src` to `dst`, computed as by OpenCV's cv::resize for
// INTER_LINEAR: for each column of the result, its left source column and the two weights, and for
// each row, its two source rows and their weights. Positions are found in floats, as by OpenCV,
// from the centre of each pixel of the result.
struct Tables {
  std::vector<Column> columns;
  std::vector<Row> rows;
  std::uint32_t xmax = 0;  // the first column made from one source column only, at the right edge
};

Tables resize_tables(cv::Size src, cv::Size dst) {
  const double scale_x = 1.0 / (static_cast<double>(dst.width) / src.width);
  const double scale_y = 1.0 / (static_cast<double>(dst.height) / src.height);
  Tables t;
  t.columns.resize(static_cast<std::size_t>(dst.width));
  t.rows.resize(static_cast<std::size_t>(dst.height));
  t.xmax = static_cast<std::uint32_t>(dst.width);
  for (int dx = 0; dx < dst.width; ++dx) {
    auto fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
    int sx = cvFloor(fx);
    fx -= static_cast<float>(sx);
    if (sx < 0) {
      fx = 0.0f;
      sx = 0;
    }
    if (sx + 1 >= src.width) {
      t.xmax = std::min(t.xmax, static_cast<std::uint32_t>(dx));
      if (sx >= src.width - 1) {
        fx = 0.0f;
        sx = src.width - 1;
      }
    }
    t.columns[static_cast<std::size_t>(dx)] = {
        .sx = sx, .a0 = fixed_point(1.0f - fx), .a1 = fixed_point(fx)};
  }
  for (int dy = 0; dy < dst.height; ++dy) {
    auto fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
    const int sy = cvFloor(fy);
    fy -= static_cast<float>(sy);
    t.rows[static_cast<std::size_t>(dy)] = {.sy0 = std::clamp(sy, 0, src.height - 1),
                                            .sy1 = std::clamp(sy + 1, 0, src.height - 1),
                                            .b0 = fixed_point(1.0f - fy),
                                            .b1 = fixed_point(fy)};
  }
  return t;
}

}  // namespace

struct MetalPrepare::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> convert = nil;    // hwc_u8_to_chw_f32
  id<MTLComputePipelineState> letterbox = nil;  // letterbox_to_chw
  id<MTLBuffer> in = nil;                       // the frame, or the pixels to be converted
  id<MTLBuffer> out = nil;                      // the float planes
  id<MTLBuffer> columns = nil;
  id<MTLBuffer> rows = nil;
  std::uint32_t xmax = 0;
  cv::Size table_src;  // the sizes for which the tables in `columns` and `rows` were made
  cv::Size table_dst;
  double gpu_ms = 0.0;

  // `buffer` is made at least `bytes` long; it's kept as it is when it's long enough already.
  void ensure(id<MTLBuffer> __strong& buffer, std::size_t bytes) const {
    if (buffer != nil && buffer.length >= bytes) return;
    buffer = [device newBufferWithLength:std::max<std::size_t>(bytes, 1)
                                 options:MTLResourceStorageModeShared];
    if (buffer == nil) {
      throw std::runtime_error("metal: a buffer of " + std::to_string(bytes) +
                               " bytes couldn't be made");
    }
  }

  // The work given to the encoder by `encode` is run on the GPU and waited for, and its time on the
  // GPU is kept.
  template <class F>
  void run(F&& encode) {
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    encode(encoder);
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error("metal: the GPU's work failed: " + text(commands.error));
    }
    gpu_ms = (commands.GPUEndTime - commands.GPUStartTime) * 1000.0;
  }
};

MetalPrepare::MetalPrepare() : impl_(std::make_unique<Impl>()) {
  in_autorelease_pool([&] {
    Impl& m = *impl_;
    m.device = MTLCreateSystemDefaultDevice();
    if (m.device == nil) throw std::runtime_error("metal: no Metal GPU is available");
    // IEEE arithmetic, as on the CPU, so that the conversion's results are the same bit for bit.
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.mathMode = MTLMathModeSafe;
    NSError* error = nil;
    id<MTLLibrary> library = [m.device newLibraryWithSource:@(metal::kKernelsSource)
                                                    options:options
                                                      error:&error];
    if (library == nil) {
      throw std::runtime_error("metal: the kernels couldn't be compiled: " + text(error));
    }
    const auto pipeline = [&](NSString* name) {
      id<MTLFunction> function = [library newFunctionWithName:name];
      if (function == nil) {
        throw std::runtime_error("metal: the kernel " + std::string(name.UTF8String) +
                                 " wasn't found");
      }
      NSError* e = nil;
      id<MTLComputePipelineState> state = [m.device newComputePipelineStateWithFunction:function
                                                                                  error:&e];
      if (state == nil) throw std::runtime_error("metal: " + text(e));
      return state;
    };
    m.convert = pipeline(@"hwc_u8_to_chw_f32");
    m.letterbox = pipeline(@"letterbox_to_chw");
    m.queue = [m.device newCommandQueue];
    if (m.queue == nil) throw std::runtime_error("metal: a command queue couldn't be made");
  });
}

MetalPrepare::~MetalPrepare() = default;

void MetalPrepare::to_chw(const std::uint8_t* src, std::size_t n, float* chw, float scale) {
  if (n > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("MetalPrepare::to_chw: too many pixels");
  }
  if (n == 0) return;
  in_autorelease_pool([&] {
    Impl& m = *impl_;
    m.ensure(m.in, 3 * n);
    m.ensure(m.out, 3 * n * sizeof(float));
    std::memcpy(m.in.contents, src, 3 * n);
    const auto count = static_cast<std::uint32_t>(n);
    m.run([&](id<MTLComputeCommandEncoder> encoder) {
      [encoder setComputePipelineState:m.convert];
      [encoder setBuffer:m.in offset:0 atIndex:0];
      [encoder setBuffer:m.out offset:0 atIndex:1];
      [encoder setBytes:&count length:sizeof(count) atIndex:2];
      [encoder setBytes:&scale length:sizeof(scale) atIndex:3];
      const NSUInteger group = std::min<NSUInteger>(m.convert.maxTotalThreadsPerThreadgroup, 256);
      [encoder dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    });
    std::memcpy(chw, m.out.contents, 3 * n * sizeof(float));
  });
}

Letterbox MetalPrepare::letterbox_to_chw(const cv::Mat& frame, cv::Size input, float* chw,
                                         std::uint8_t pad, float scale) {
  if (frame.empty() || frame.type() != CV_8UC3) {
    throw std::invalid_argument("MetalPrepare::letterbox_to_chw: an 8-bit BGR frame is needed");
  }
  const Letterbox g = letterbox_geometry(frame.size(), input);
  in_autorelease_pool([&] {
    Impl& m = *impl_;
    const cv::Size content(g.width, g.height);
    if (frame.size() != m.table_src || content != m.table_dst) {
      const Tables t = resize_tables(frame.size(), content);
      m.ensure(m.columns, t.columns.size() * sizeof(Column));
      m.ensure(m.rows, t.rows.size() * sizeof(Row));
      std::memcpy(m.columns.contents, t.columns.data(), t.columns.size() * sizeof(Column));
      std::memcpy(m.rows.contents, t.rows.data(), t.rows.size() * sizeof(Row));
      m.xmax = t.xmax;
      m.table_src = frame.size();
      m.table_dst = content;
    }

    // The frame is copied in, its rows packed one after another.
    const std::size_t row_bytes = static_cast<std::size_t>(frame.cols) * 3;
    m.ensure(m.in, row_bytes * static_cast<std::size_t>(frame.rows));
    auto* in = static_cast<std::uint8_t*>(m.in.contents);
    if (frame.isContinuous()) {
      std::memcpy(in, frame.data, row_bytes * static_cast<std::size_t>(frame.rows));
    } else {
      for (int y = 0; y < frame.rows; ++y) {
        std::memcpy(in + static_cast<std::size_t>(y) * row_bytes, frame.ptr(y), row_bytes);
      }
    }
    const std::size_t floats = 3 * static_cast<std::size_t>(input.area());
    m.ensure(m.out, floats * sizeof(float));

    const LetterboxParams p{.src_width = static_cast<std::uint32_t>(frame.cols),
                            .src_height = static_cast<std::uint32_t>(frame.rows),
                            .src_stride = static_cast<std::uint32_t>(row_bytes),
                            .dst_width = static_cast<std::uint32_t>(input.width),
                            .dst_height = static_cast<std::uint32_t>(input.height),
                            .content_width = static_cast<std::uint32_t>(g.width),
                            .content_height = static_cast<std::uint32_t>(g.height),
                            .xmax = m.xmax,
                            .scale = scale,
                            .pad = static_cast<float>(pad)};
    m.run([&](id<MTLComputeCommandEncoder> encoder) {
      [encoder setComputePipelineState:m.letterbox];
      [encoder setBuffer:m.in offset:0 atIndex:0];
      [encoder setBuffer:m.out offset:0 atIndex:1];
      [encoder setBytes:&p length:sizeof(p) atIndex:2];
      [encoder setBuffer:m.columns offset:0 atIndex:3];
      [encoder setBuffer:m.rows offset:0 atIndex:4];
      // As wide as the GPU runs its threads together, and as tall as the kernel allows.
      const NSUInteger width = m.letterbox.threadExecutionWidth;
      const NSUInteger height =
          std::max<NSUInteger>(1, m.letterbox.maxTotalThreadsPerThreadgroup / width);
      [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(input.width),
                                           static_cast<NSUInteger>(input.height), 1)
          threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
    });
    std::memcpy(chw, m.out.contents, floats * sizeof(float));
  });
  return g;
}

double MetalPrepare::gpu_ms() const { return impl_->gpu_ms; }

}  // namespace vbb
