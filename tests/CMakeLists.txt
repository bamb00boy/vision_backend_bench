add_executable(vbb_tests smoke_test.cpp)
target_link_libraries(vbb_tests PRIVATE vbb GTest::gtest_main)
# The versions CMake found in deps/, for the Deps tests to compare against.
target_compile_definitions(vbb_tests PRIVATE
  VBB_EXPECTED_OPENCV_VERSION="${OpenCV_VERSION}"
  VBB_EXPECTED_ORT_VERSION="${ONNXRuntime_VERSION}")
include(GoogleTest)
gtest_discover_tests(vbb_tests)
