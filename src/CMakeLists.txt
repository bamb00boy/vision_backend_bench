# List each source file here once it exists: CMake stops at a listed file that doesn't.
add_library(vbb
  options.cpp
  version.cpp
  video_reader.cpp)
target_include_directories(vbb PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vbb PUBLIC ${OpenCV_LIBS} PRIVATE ONNXRuntime::ONNXRuntime)
target_compile_options(vbb PRIVATE -Wall -Wextra -Wpedantic)

if(VBB_APPLE)
  target_compile_definitions(vbb PUBLIC VBB_HAS_APPLE=1)
  # The Apple backends (Core ML, MPSGraph, Metal kernels) and the .metallib build step go here.
endif()
