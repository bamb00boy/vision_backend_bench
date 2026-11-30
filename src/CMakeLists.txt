# Each source file is listed here once it exists, because a listed file that doesn't exist yet
# is rejected by CMake.
add_library(vbb
  backends/ort_backend.cpp
  backends/registry.cpp
  coco.cpp
  draw.cpp
  energy.cpp
  json.cpp
  onnx_model.cpp
  onnx_ops.cpp
  options.cpp
  pipeline.cpp
  postprocess.cpp
  powermetrics.cpp
  preprocess.cpp
  preprocess_neon.cpp
  preprocess_scalar.cpp
  report.cpp
  results.cpp
  version.cpp
  video_reader.cpp)
target_include_directories(vbb PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vbb PUBLIC ${OpenCV_LIBS} PRIVATE ONNXRuntime::ONNXRuntime)
target_compile_options(vbb PRIVATE -Wall -Wextra -Wpedantic)

if(VBB_APPLE)
  # The backends of Apple's own frameworks are written in Objective-C++, compiled with automatic
  # reference counting (ARC), and linked with the frameworks they call: Core ML is run directly by
  # coreml_backend.mm, and the ONNX graph is built as an MPSGraph by mpsgraph_backend.mm. vbb's own
  # Metal kernels are run by metal_prepare.mm.
  target_sources(vbb PRIVATE backends/coreml_backend.mm backends/mpsgraph_backend.mm
    metal/metal_prepare.mm)
  target_compile_options(vbb PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_link_libraries(vbb PRIVATE "-framework Foundation" "-framework CoreML"
    "-framework Metal" "-framework MetalPerformanceShadersGraph")
  target_compile_definitions(vbb PUBLIC VBB_HAS_APPLE=1)

  # The kernels' source is embedded into the library as a string, to be compiled by macOS when the
  # program is run. The header is made again whenever kernels.metal is changed, as CMake is then
  # run again.
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/metal/kernels.metal" VBB_METAL_KERNELS)
  configure_file(metal/kernels_source.hpp.in
    "${CMAKE_CURRENT_BINARY_DIR}/generated/metal_kernels_source.hpp" @ONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/metal/kernels.metal")
  target_include_directories(vbb PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  if(MLX_FOUND)
    target_sources(vbb PRIVATE backends/mlx_backend.cpp)
    target_link_libraries(vbb PRIVATE MLX::MLX)
    target_compile_definitions(vbb PUBLIC VBB_HAS_MLX=1)
  endif()
else()
  # Without the Apple layer, a MetalPrepare can't be made, and the GPU preparation is refused.
  target_sources(vbb PRIVATE metal/metal_prepare_unavailable.cpp)
endif()
