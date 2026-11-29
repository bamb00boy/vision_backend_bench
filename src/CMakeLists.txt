# Each source file is listed here once it exists, because a listed file that doesn't exist yet
# is rejected by CMake.
add_library(vbb
  backends/ort_backend.cpp
  backends/registry.cpp
  coco.cpp
  draw.cpp
  onnx_model.cpp
  options.cpp
  pipeline.cpp
  postprocess.cpp
  preprocess.cpp
  preprocess_neon.cpp
  preprocess_scalar.cpp
  report.cpp
  version.cpp
  video_reader.cpp)
target_include_directories(vbb PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vbb PUBLIC ${OpenCV_LIBS} PRIVATE ONNXRuntime::ONNXRuntime)
target_compile_options(vbb PRIVATE -Wall -Wextra -Wpedantic)

if(VBB_APPLE)
  target_compile_definitions(vbb PUBLIC VBB_HAS_APPLE=1)
  if(MLX_FOUND)
    target_sources(vbb PRIVATE backends/mlx_backend.cpp)
    target_link_libraries(vbb PRIVATE MLX::MLX)
    target_compile_definitions(vbb PUBLIC VBB_HAS_MLX=1)
  endif()
endif()
