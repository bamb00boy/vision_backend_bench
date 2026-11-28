# The ONNX Runtime C/C++ SDK is found here. When ONNXRuntime_ROOT is set, only that folder is
# searched: headers in include/ (release archive, NuGet layout) or include/onnxruntime/ (Homebrew),
# library in lib/. The SDK is installed to deps/onnxruntime by scripts/bootstrap.sh, with the
# VERSION_NUMBER file that is included in Microsoft's release archives.
#
# ONNXRuntime::ONNXRuntime is defined, and ONNXRuntime_VERSION too when VERSION_NUMBER exists.

if(ONNXRuntime_ROOT)
  set(_vbb_ort_search PATHS "${ONNXRuntime_ROOT}" NO_DEFAULT_PATH)
endif()
find_path(ONNXRuntime_INCLUDE_DIR onnxruntime_cxx_api.h
  ${_vbb_ort_search} PATH_SUFFIXES include include/onnxruntime)
find_library(ONNXRuntime_LIBRARY onnxruntime ${_vbb_ort_search} PATH_SUFFIXES lib)
unset(_vbb_ort_search)

if(ONNXRuntime_ROOT AND EXISTS "${ONNXRuntime_ROOT}/VERSION_NUMBER")
  file(STRINGS "${ONNXRuntime_ROOT}/VERSION_NUMBER" ONNXRuntime_VERSION LIMIT_COUNT 1)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ONNXRuntime
  REQUIRED_VARS ONNXRuntime_LIBRARY ONNXRuntime_INCLUDE_DIR
  VERSION_VAR ONNXRuntime_VERSION)

if(ONNXRuntime_FOUND AND NOT TARGET ONNXRuntime::ONNXRuntime)
  add_library(ONNXRuntime::ONNXRuntime UNKNOWN IMPORTED)
  set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRuntime_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRuntime_INCLUDE_DIR}")
endif()
