# Apple's MLX is found here, and only in MLX_ROOT (deps/mlx, from scripts/bootstrap.sh): headers in
# include/, libmlx.dylib and its Metal kernels (mlx.metallib) in lib/.
#
# MLX::MLX is defined, with MLX_VERSION. MLX's own CMake files aren't used, because the frameworks
# linked by MLX are named in them by absolute paths into the Xcode of the machine on which MLX was
# built. They don't have to be named at all: they are already linked by libmlx.dylib itself.

find_path(MLX_INCLUDE_DIR mlx/mlx.h PATHS "${MLX_ROOT}/include" NO_DEFAULT_PATH)
find_library(MLX_LIBRARY mlx PATHS "${MLX_ROOT}/lib" NO_DEFAULT_PATH)

if(MLX_INCLUDE_DIR AND EXISTS "${MLX_INCLUDE_DIR}/mlx/version.h")
  file(STRINGS "${MLX_INCLUDE_DIR}/mlx/version.h" _vbb_mlx_version
    REGEX "^#define MLX_VERSION_(MAJOR|MINOR|PATCH) [0-9]+$")
  foreach(_vbb_part MAJOR MINOR PATCH)
    string(REGEX REPLACE ".*#define MLX_VERSION_${_vbb_part} ([0-9]+).*" "\\1"
      _vbb_mlx_${_vbb_part} "${_vbb_mlx_version}")
  endforeach()
  set(MLX_VERSION "${_vbb_mlx_MAJOR}.${_vbb_mlx_MINOR}.${_vbb_mlx_PATCH}")
  unset(_vbb_mlx_version)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(MLX
  REQUIRED_VARS MLX_LIBRARY MLX_INCLUDE_DIR
  VERSION_VAR MLX_VERSION)

if(MLX_FOUND AND NOT TARGET MLX::MLX)
  add_library(MLX::MLX UNKNOWN IMPORTED)
  set_target_properties(MLX::MLX PROPERTIES
    IMPORTED_LOCATION "${MLX_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${MLX_INCLUDE_DIR}"
    # As in MLX's own CMake files, for headers in which the Metal backend is described.
    INTERFACE_COMPILE_DEFINITIONS "ACCELERATE_NEW_LAPACK;_METAL_")
endif()
