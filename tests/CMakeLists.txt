add_executable(vbb_tests
  backend_test.cpp
  bounded_queue_test.cpp
  buffer_pool_test.cpp
  energy_test.cpp
  golden_test.cpp
  json_test.cpp
  metal_prepare_test.cpp
  onnx_model_test.cpp
  onnx_ops_test.cpp
  options_test.cpp
  pipeline_test.cpp
  postprocess_test.cpp
  powermetrics_test.cpp
  preprocess_test.cpp
  report_test.cpp
  results_test.cpp
  smoke_test.cpp
  timing_test.cpp
  types_test.cpp
  video_reader_test.cpp)
target_link_libraries(vbb_tests PRIVATE vbb GTest::gtest_main)
target_compile_options(vbb_tests PRIVATE -Wall -Wextra -Wpedantic)
# The versions found in deps/ by CMake, for the Deps tests to be compared against; a folder in the
# build tree for the files written by tests; and models/ and samples/, where the model, the golden
# files and the test video are looked for (the tests that need them are skipped without them).
target_compile_definitions(vbb_tests PRIVATE
  VBB_EXPECTED_OPENCV_VERSION="${OpenCV_VERSION}"
  VBB_EXPECTED_ORT_VERSION="${ONNXRuntime_VERSION}"
  VBB_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}"
  VBB_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
  VBB_SAMPLES_DIR="${PROJECT_SOURCE_DIR}/samples")
include(GoogleTest)
gtest_discover_tests(vbb_tests)
