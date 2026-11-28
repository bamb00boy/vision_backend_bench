cmake_minimum_required(VERSION 3.25)

# macOS: name the SDK, which CMake 4 otherwise leaves to the compiler driver, so that
# compile_commands.json carries -isysroot and the in-repo clang-tidy finds the system headers.
# And take Apple's install_name_tool, not one that Anaconda or Homebrew put earlier on PATH.
if(CMAKE_HOST_APPLE)
  set(CMAKE_OSX_SYSROOT macosx CACHE STRING "macOS SDK")
  set(CMAKE_INSTALL_NAME_TOOL /usr/bin/install_name_tool CACHE FILEPATH "Apple's install_name_tool")
endif()

project(vision_backend_bench VERSION 0.1 LANGUAGES CXX)

option(VBB_APPLE  "Build the Apple layer (Core ML, MPSGraph, Metal)" ${APPLE})
option(VBB_TESTS  "Build tests" ON)
option(VBB_BENCH  "Build microbenchmarks" ON)
option(VBB_PYTHON "Build Python bindings" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)

if(VBB_APPLE)
  if(NOT APPLE)
    message(FATAL_ERROR "VBB_APPLE=ON needs macOS")
  endif()
  enable_language(OBJCXX)
endif()

# OpenCV and ONNX Runtime come only from deps/, which scripts/bootstrap.sh fills, never from
# Homebrew, conda or the system. To use other copies, set OpenCV_DIR or ONNXRuntime_ROOT.
set(VBB_DEPS_DIR "${PROJECT_SOURCE_DIR}/deps" CACHE PATH "Where scripts/bootstrap.sh installs")
set(ONNXRuntime_ROOT "${VBB_DEPS_DIR}/onnxruntime" CACHE PATH "ONNX Runtime C/C++ SDK")
find_package(OpenCV QUIET COMPONENTS core imgproc videoio
  PATHS "${VBB_DEPS_DIR}/opencv" NO_DEFAULT_PATH)
find_package(ONNXRuntime QUIET)             # cmake/FindONNXRuntime.cmake
if(NOT OpenCV_FOUND OR NOT ONNXRuntime_FOUND)
  message(FATAL_ERROR "OpenCV or ONNX Runtime not found in ${VBB_DEPS_DIR}: run ./scripts/bootstrap.sh")
endif()
message(STATUS "OpenCV ${OpenCV_VERSION}: ${OpenCV_DIR}")
message(STATUS "ONNX Runtime ${ONNXRuntime_VERSION}: ${ONNXRuntime_LIBRARY}")

include(FetchContent)
add_subdirectory(src)
add_subdirectory(apps)

# FetchContent downloads into the build tree (build/<preset>/_deps), checked against the hash.
if(VBB_TESTS)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    SYSTEM)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_subdirectory(tests)
endif()

if(VBB_BENCH)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
    URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
    SYSTEM)
  FetchContent_MakeAvailable(benchmark)
  add_subdirectory(bench)
endif()

if(VBB_PYTHON)
  add_subdirectory(python)
endif()
