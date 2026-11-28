add_executable(vbb_tests
  backend_test.cpp
  golden_test.cpp
  options_test.cpp
  pipeline_test.cpp
  postprocess_test.cpp
  preprocess_test.cpp
  report_test.cpp
  smoke_test.cpp
  timing_test.cpp
  types_test.cpp
  video_reader_test.cpp)
target_link_libraries(vbb_tests PRIVATE vbb GTest::gtest_main)
target_compile_options(vbb_tests PRIVATE -Wall -Wextra -Wpedantic)
# The versions found in deps/ by CMake, for the Deps tests to be compared against; a folder in the
# build tree for the files written by tests; and models/, where the model and the golden files are
# looked for (the tests that need them are skipped when they're missing).
target_compile_definitions(vbb_tests PRIVATE
  VBB_EXPECTED_OPENCV_VERSION="${OpenCV_VERSION}"
  VBB_EXPECTED_ORT_VERSION="${ONNXRuntime_VERSION}"
  VBB_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}"
  VBB_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")
include(GoogleTest)
gtest_discover_tests(vbb_tests)
