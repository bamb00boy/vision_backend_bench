#!/usr/bin/env bash
# vbb's toolchain and C++ dependencies are installed into deps/ inside this repository.
#
#   ./scripts/bootstrap.sh
#
# Each component is put into deps/<name>/, with a .vbb-stamp file recording what is installed
# there, and the tools are linked from deps/bin/:
#   uv                         Python package manager, by which Python is provided for the tools
#                              below and for .venv
#   cmake, ctest, ninja        official release binaries
#   clang-format, clang-tidy   LLVM's wheels from PyPI, installed with uv
#   onnxruntime                ONNX Runtime C/C++ SDK, taken from Microsoft's NuGet package
#   opencv                     built from source: static, core/imgproc/imgcodecs/videoio only
#   mlx                        macOS only: Apple's MLX C++ library and its compiled Metal kernels,
#                              taken from the mlx-metal wheel on PyPI (about 180 MB unpacked);
#                              left out with VBB_APPLE=OFF, as for a build without the Apple layer
#
# Homebrew, apt, pip and conda aren't used, and nothing is written outside the repository.
# Every download is checked against the SHA-256 pinned below. On a re-run, only what is missing
# or out of date is installed. Everything is removed with: rm -rf deps build .venv
#
# A C/C++ compiler (Xcode or its Command Line Tools on macOS, build-essential on Linux), curl,
# tar and unzip are required. On Linux, FFmpeg's development packages are also needed for
# OpenCV's video reader: pkg-config libavcodec-dev libavformat-dev libswscale-dev.
# With VBB_KEEP_DOWNLOADS=1, the downloaded archives are kept in deps/cache/downloads.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=env.sh
. "$ROOT/scripts/env.sh"
DEPS="$VBB_DEPS"
DOWNLOADS="$DEPS/cache/downloads"

# --- Pinned versions ------------------------------------------------------------------------
# A component is upgraded by changing its version here, putting the new checksums in
# artifact() and re-running this script.
UV_VERSION=0.13.10
CMAKE_VERSION=4.5.1
NINJA_VERSION=1.13.2
ORT_VERSION=1.32.0
OPENCV_VERSION=4.14.0
MLX_VERSION=0.32.5
CLANG_FORMAT_VERSION=23.1.5
CLANG_TIDY_VERSION=23.1.4
PYTHON_VERSION="$(cat "$ROOT/.python-version")"

log() { printf '==> %s\n' "$*" >&2; }
warn() { printf 'bootstrap: warning: %s\n' "$*" >&2; }
die() {
  printf 'bootstrap: error: %s\n' "$*" >&2
  exit 1
}

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) PLATFORM=macos-arm64 ;;
  Linux-x86_64) PLATFORM=linux-x86_64 ;;
  Linux-aarch64 | Linux-arm64) PLATFORM=linux-aarch64 ;;
  *) die "unsupported platform $(uname -s)-$(uname -m)" ;;
esac

CURL=curl
if [ -x /usr/bin/curl ]; then CURL=/usr/bin/curl; fi

# artifact <component>: URL and SHA256 are set for this platform. The checksums are the digests
# published by GitHub for the release assets (uv, CMake, Ninja), the SHA-256 of the NuGet package
# after it was checked against the SHA-512 in the nuget.org catalog (ONNX Runtime), the SHA-256 of
# GitHub's source archive (OpenCV), and the SHA-256 published by PyPI for the wheel (MLX).
artifact() {
  local gh=https://github.com
  case "$1:$PLATFORM" in
    uv:macos-arm64)
      URL=$gh/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz
      SHA256=e419bf07533bdbf48795fc793601c834dd79db57a8c49ce8e25cfe3a8639958d ;;
    uv:linux-x86_64)
      URL=$gh/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz
      SHA256=bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c ;;
    uv:linux-aarch64)
      URL=$gh/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-unknown-linux-gnu.tar.gz
      SHA256=14590f644805a6234ffe071154340669e38137f38e60aa9629690119704107d2 ;;
    cmake:macos-arm64)
      URL=$gh/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-macos-universal.tar.gz
      SHA256=e1fb288543e4eb2a410e385ecebc64323bda51f0205782f2b094ccd5d572ca2d ;;
    cmake:linux-x86_64)
      URL=$gh/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-linux-x86_64.tar.gz
      SHA256=83b71181fb62b4fe8f26067a9321448572e7a43bd04ff6c7f54a24c33698f16d ;;
    cmake:linux-aarch64)
      URL=$gh/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-linux-aarch64.tar.gz
      SHA256=3bec208f11ed96c173032eeaf97937c54dd246acefee22acd7794a6b4e70d536 ;;
    ninja:macos-arm64)
      URL=$gh/ninja-build/ninja/releases/download/v$NINJA_VERSION/ninja-mac.zip
      SHA256=c99048673aa765960a99cf10c6ddb9f1fad506099ff0a0e137ad8960a88f321b ;;
    ninja:linux-x86_64)
      URL=$gh/ninja-build/ninja/releases/download/v$NINJA_VERSION/ninja-linux.zip
      SHA256=5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6 ;;
    ninja:linux-aarch64)
      URL=$gh/ninja-build/ninja/releases/download/v$NINJA_VERSION/ninja-linux-aarch64.zip
      SHA256=fd2cacc8050a7f12a16a2e48f9e06fca5c14fc4c2bee2babb67b58be17a607fc ;;
    onnxruntime:*)
      # A 404 was returned by github.com/microsoft/onnxruntime, and with it the release archives,
      # when this was written (November 2026). The same C/C++ SDK is published by Microsoft on
      # nuget.org: one package with the headers and the libraries for every platform.
      URL=https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg
      SHA256=a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db ;;
    opencv:*)
      URL=$gh/opencv/opencv/archive/refs/tags/$OPENCV_VERSION.tar.gz
      SHA256=ee8fb9b30eb60850431b4656447080e3737b56e45719c92b67f245950609f86e ;;
    mlx:macos-arm64)
      # The build for macOS 14 and later. Newer ones exist (for macOS 26 and 27), with kernels for
      # newer chips, at nearly twice the size.
      URL=https://files.pythonhosted.org/packages/py3/m/mlx-metal/mlx_metal-$MLX_VERSION-py3-none-macosx_14_0_arm64.whl
      SHA256=c662c3543b9c5da2cbe121269cdf099d14447a48dac2d4d3e96965df3629c787 ;;
    *) die "no pinned download for $1 on $PLATFORM" ;;
  esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi |
    cut -d' ' -f1
}

# fetch <component>: its pinned archive is downloaded into deps/cache/downloads/<component>/
# (unless a verified copy is already there), the checksum is checked, and ARCHIVE is set to its
# path.
fetch() {
  artifact "$1"
  local dir="$DOWNLOADS/$1"
  ARCHIVE="$dir/${URL##*/}"
  if [ -f "$ARCHIVE" ] && [ "$(sha256_of "$ARCHIVE")" = "$SHA256" ]; then return 0; fi
  log "downloading $URL"
  rm -rf "$dir"
  mkdir -p "$dir"
  "$CURL" --fail --location --retry 3 --silent --show-error --output "$ARCHIVE.part" "$URL"
  local actual
  actual="$(sha256_of "$ARCHIVE.part")"
  if [ "$actual" != "$SHA256" ]; then
    rm -f "$ARCHIVE.part"
    die "checksum mismatch for ${URL##*/}: $SHA256 was expected, $actual was found"
  fi
  mv "$ARCHIVE.part" "$ARCHIVE"
}

# drop_archive <component>: its download is deleted once installed (unless VBB_KEEP_DOWNLOADS=1).
drop_archive() {
  if [ "${VBB_KEEP_DOWNLOADS:-0}" != 1 ]; then rm -rf "$DOWNLOADS/$1"; fi
}

# current <dir> <stamp>: true if exactly what is described by <stamp> is already in <dir>.
current() { [ -f "$1/.vbb-stamp" ] && [ "$(cat "$1/.vbb-stamp")" = "$2" ]; }

# scratch <name>: a fresh, empty directory under deps/tmp is printed, to be unpacked or built in.
scratch() {
  local d="$DEPS/tmp/$1"
  rm -rf "$d"
  mkdir -p "$d"
  printf '%s\n' "$d"
}

# place <staged dir> <dest> <stamp>: a finished install is moved into deps/ and recorded.
place() {
  printf '%s\n' "$3" >"$1/.vbb-stamp"
  rm -rf "$2"
  mv "$1" "$2"
}

# link <path under deps> <name>: deps/bin/<name> is pointed at it.
link() {
  mkdir -p "$DEPS/bin"
  ln -sfn "../$1" "$DEPS/bin/$2"
}

install_uv() {
  local dest="$DEPS/uv" stamp="uv $UV_VERSION"
  if ! current "$dest" "$stamp"; then
    log "uv $UV_VERSION"
    fetch uv
    local t
    t="$(scratch uv)"
    tar -xzf "$ARCHIVE" -C "$t"
    mkdir -p "$t/out/bin"
    mv "$t"/uv-*/uv "$t"/uv-*/uvx "$t/out/bin/"
    place "$t/out" "$dest" "$stamp"
    drop_archive uv
  fi
  link uv/bin/uv uv
  link uv/bin/uvx uvx
}

install_cmake() {
  local dest="$DEPS/cmake" stamp="cmake $CMAKE_VERSION (command-line tools)"
  if ! current "$dest" "$stamp"; then
    log "CMake $CMAKE_VERSION"
    fetch cmake
    local t
    t="$(scratch cmake)"
    tar -xzf "$ARCHIVE" -C "$t"
    mv "$t/cmake-$CMAKE_VERSION"-* "$t/out"
    # The command-line tools and their modules are kept; cmake-gui (with its Qt) and the HTML
    # docs, about half the size, are dropped.
    if [ "$PLATFORM" = macos-arm64 ]; then
      (cd "$t/out/CMake.app/Contents" && rm -rf Frameworks PlugIns MacOS doc bin/cmake-gui)
    else
      rm -rf "$t/out/doc" "$t/out/bin/cmake-gui"
    fi
    place "$t/out" "$dest" "$stamp"
    drop_archive cmake
  fi
  local bin=cmake/bin
  if [ "$PLATFORM" = macos-arm64 ]; then bin=cmake/CMake.app/Contents/bin; fi
  link "$bin/cmake" cmake
  link "$bin/ctest" ctest
  link "$bin/cpack" cpack
}

install_ninja() {
  local dest="$DEPS/ninja" stamp="ninja $NINJA_VERSION"
  if ! current "$dest" "$stamp"; then
    log "Ninja $NINJA_VERSION"
    fetch ninja
    local t
    t="$(scratch ninja)"
    mkdir -p "$t/out/bin"
    unzip -q "$ARCHIVE" ninja -d "$t/out/bin"
    chmod +x "$t/out/bin/ninja"
    place "$t/out" "$dest" "$stamp"
    drop_archive ninja
  fi
  link ninja/bin/ninja ninja
}

# clang-format and clang-tidy are taken from LLVM's PyPI wheels (much smaller than a full LLVM).
# Their environments are put in deps/uv-tools by uv, the Python they run on in deps/python, and
# the commands in deps/bin (see scripts/env.sh).
install_clang_tools() {
  local dest="$DEPS/uv-tools"
  local stamp="clang-format $CLANG_FORMAT_VERSION, clang-tidy $CLANG_TIDY_VERSION, python $PYTHON_VERSION"
  if current "$dest" "$stamp" && "$DEPS/bin/clang-format" --version >/dev/null 2>&1 &&
    "$DEPS/bin/clang-tidy" --version >/dev/null 2>&1; then
    return 0
  fi
  log "clang-format $CLANG_FORMAT_VERSION, clang-tidy $CLANG_TIDY_VERSION (PyPI wheels, via uv)"
  rm -rf "$dest"
  uv tool install --force --python "$PYTHON_VERSION" "clang-format==$CLANG_FORMAT_VERSION"
  uv tool install --force --python "$PYTHON_VERSION" "clang-tidy==$CLANG_TIDY_VERSION"
  printf '%s\n' "$stamp" >"$dest/.vbb-stamp"
}

# cpython-3.12-<platform> is linked to cpython-3.12.16-<platform> by uv with an absolute path, so
# the link is broken when the repo is moved. Each one is pointed at its target's name instead,
# which survives moves.
relink_python() {
  local l
  for l in "$DEPS"/python/cpython-*; do
    if [ -L "$l" ]; then ln -sfn "$(basename "$(readlink "$l")")" "$l"; fi
  done
}

# The NuGet package is laid out like Microsoft's release archives: include/, lib/, VERSION_NUMBER.
install_onnxruntime() {
  local dest="$DEPS/onnxruntime" stamp="onnxruntime $ORT_VERSION (nuget)"
  if current "$dest" "$stamp"; then return 0; fi
  log "ONNX Runtime $ORT_VERSION (Microsoft.ML.OnnxRuntime from nuget.org)"
  fetch onnxruntime
  local t rid
  t="$(scratch onnxruntime)"
  case "$PLATFORM" in
    macos-arm64) rid=osx-arm64 ;;
    linux-x86_64) rid=linux-x64 ;;
    linux-aarch64) rid=linux-arm64 ;;
  esac
  unzip -q "$ARCHIVE" 'build/native/include/*' "runtimes/$rid/native/*" LICENSE ThirdPartyNotices.txt \
    -d "$t/pkg"
  mkdir -p "$t/out/lib"
  mv "$t/pkg/build/native/include" "$t/out/include"
  mv "$t/pkg/LICENSE" "$t/pkg/ThirdPartyNotices.txt" "$t/out/"
  printf '%s\n' "$ORT_VERSION" >"$t/out/VERSION_NUMBER"
  # The library's install name (macOS) or SONAME (Linux) is recorded in binaries, not the file
  # they were linked against, so a file with that name has to be put next to the real one.
  local native="$t/pkg/runtimes/$rid/native" lib="$t/out/lib" real soname
  case "$PLATFORM" in
    macos-*)
      real="libonnxruntime.$ORT_VERSION.dylib"
      mv "$native/libonnxruntime.dylib" "$lib/$real"
      soname="$(otool -D "$lib/$real" | tail -n 1)" # @rpath/libonnxruntime.1.dylib
      ln -s "$real" "$lib/libonnxruntime.dylib"
      ;;
    linux-*)
      real="libonnxruntime.so.$ORT_VERSION"
      mv "$native/libonnxruntime.so" "$lib/$real"
      mv "$native/libonnxruntime_providers_shared.so" "$lib/"
      soname="$(objdump -p "$lib/$real" 2>/dev/null | awk '$1 == "SONAME" { print $2 }')"
      soname="${soname:-libonnxruntime.so.1}"
      ln -s "$real" "$lib/libonnxruntime.so"
      ;;
  esac
  soname="${soname##*/}"
  if [ ! -e "$lib/$soname" ]; then ln -s "$real" "$lib/$soname"; fi
  place "$t/out" "$dest" "$stamp"
  drop_archive onnxruntime
}

install_opencv() {
  local dest="$DEPS/opencv"
  local flags=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_LIBDIR=lib
    -DBUILD_SHARED_LIBS=OFF                     # static: nothing is looked up at run time
    -DBUILD_LIST=core,imgproc,imgcodecs,videoio # only the modules used by vbb
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DOPENCV_PYTHON_SKIP_DETECTION=ON
    -DWITH_ADE=OFF                              # G-API's ADE: else exported but never built
    -DENABLE_CCACHE=OFF                         # ccache's cache would be kept in ~
    # Image codecs: PNG and JPEG, built from OpenCV's bundled sources.
    -DOPENCV_FORCE_3RDPARTY_BUILD=ON
    -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_AVIF=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF
    -DWITH_OPENJPEG=OFF
    # Optional libraries that would otherwise be picked up by OpenCV wherever they're installed.
    -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF
    -DWITH_PROTOBUF=OFF -DWITH_FLATBUFFERS=OFF -DWITH_VTK=OFF -DWITH_GTK=OFF
    -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF -DWITH_OBSENSOR=OFF -DWITH_VA=OFF -DWITH_VA_INTEL=OFF
    # Prefixes derived from PATH (Anaconda, Homebrew), $CMAKE_PREFIX_PATH and CMake's package
    # registry aren't searched. A compiler then can't be found by CMake itself, so one is named
    # for each platform below.
    -DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF
    -DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=OFF
    -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
  )
  case "$PLATFORM" in
    macos-*)
      flags+=(
        -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ # Apple clang
        -DWITH_AVFOUNDATION=ON -DWITH_FFMPEG=OFF # video I/O through Apple's AVFoundation
        "-DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local;/opt/local"
        -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON
      )
      ;;
    linux-*)
      local cc cxx # $CC and $CXX if set, else whatever cc and c++ are on PATH
      cc="$(command -v "${CC:-cc}" || true)"
      cxx="$(command -v "${CXX:-c++}" || true)"
      if [ -z "$cc" ] || [ -z "$cxx" ]; then die "no C/C++ compiler was found: build-essential is needed"; fi
      flags+=(
        "-DCMAKE_C_COMPILER=$cc" "-DCMAKE_CXX_COMPILER=$cxx"
        -DWITH_FFMPEG=ON # FFmpeg development packages from the system (see the top)
      )
      if ! pkg-config --exists libavcodec libavformat libswscale 2>/dev/null; then
        warn "FFmpeg's development packages weren't found, so .mp4 files can't be read by OpenCV."
        warn "Once they're installed (see the top of this script), deps/opencv is deleted and this script re-run."
      fi
      ;;
  esac
  local stamp
  stamp="opencv $OPENCV_VERSION (flags $(printf '%s\n' "${flags[@]}" | sha256_of | cut -c1-12))"
  if current "$dest" "$stamp"; then return 0; fi

  log "OpenCV $OPENCV_VERSION: building from source (a few minutes)"
  fetch opencv
  local t
  t="$(scratch opencv)"
  tar -xzf "$ARCHIVE" -C "$t"
  rm -rf "$dest"
  cmake -S "$t/opencv-$OPENCV_VERSION" -B "$t/build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$DEPS/bin/ninja" -DCMAKE_INSTALL_PREFIX="$dest" "${flags[@]}"
  cmake --build "$t/build"
  cmake --install "$t/build" >/dev/null
  check_opencv "$dest"
  if grep -rlE 'anaconda|miniconda|miniforge|/opt/homebrew|/opt/local/|/usr/local/' \
    "$dest/lib/cmake" >/dev/null 2>&1; then
    warn "a Homebrew, conda or local prefix is mentioned in OpenCV's CMake files, so it may not be self-contained:"
    grep -rnoE 'anaconda[^;" ]*|miniconda[^;" ]*|miniforge[^;" ]*|/opt/homebrew[^;" ]*|/opt/local/[^;" ]*|/usr/local/[^;" ]*' \
      "$dest/lib/cmake" >&2 || true
  fi
  printf '%s\n' "$stamp" >"$dest/.vbb-stamp"
  rm -rf "$t"
  drop_archive opencv
}

# MLX is taken from the mlx-metal wheel, in which the compiled library is published by Apple with
# its Metal kernels (mlx.metallib, compiled in advance, so that no Metal compiler is needed here)
# and the C++ headers. A wheel is a zip archive: only those files are unpacked, and the Python
# packaging around them isn't used. MLX looks for mlx.metallib next to libmlx.dylib.
install_mlx() {
  local dest="$DEPS/mlx" stamp="mlx $MLX_VERSION (pypi mlx-metal, macosx_14_0)"
  if current "$dest" "$stamp"; then return 0; fi
  log "MLX $MLX_VERSION (the mlx-metal wheel from PyPI)"
  fetch mlx
  local t
  t="$(scratch mlx)"
  unzip -q "$ARCHIVE" 'mlx/include/mlx/*' 'mlx/include/metal_cpp/*' mlx/lib/libmlx.dylib \
    mlx/lib/mlx.metallib "mlx_metal-$MLX_VERSION.dist-info/licenses/LICENSE" -d "$t/pkg"
  mkdir -p "$t/out"
  mv "$t/pkg/mlx/include" "$t/out/include"
  mv "$t/pkg/mlx/lib" "$t/out/lib"
  mv "$t/pkg/mlx_metal-$MLX_VERSION.dist-info/licenses/LICENSE" "$t/out/LICENSE"
  printf '%s\n' "$MLX_VERSION" >"$t/out/VERSION_NUMBER"
  place "$t/out" "$dest" "$stamp"
  drop_archive mlx
}

# check_opencv <prefix>: a three-line project is configured against the install, the way it is
# found by vbb's CMakeLists.txt. This fails if anything that wasn't installed is referred to by
# OpenCV's CMake files.
check_opencv() {
  local c
  c="$(scratch opencv-check)"
  cat >"$c/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.25)
project(check CXX)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio PATHS "$1" NO_DEFAULT_PATH)
EOF
  cmake -S "$c" -B "$c/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$DEPS/bin/ninja" >/dev/null ||
    die "the OpenCV installed in $1 can't be used with find_package (errors above)"
}

write_manifest() {
  local d py
  {
    echo "# Installed by scripts/bootstrap.sh ($PLATFORM). Everything is removed by deleting deps/."
    for d in "$DEPS"/*/; do
      if [ -f "$d.vbb-stamp" ]; then printf '%-12s %s\n' "$(basename "$d")" "$(cat "$d.vbb-stamp")"; fi
    done
    py="$(uv python find "$PYTHON_VERSION" 2>/dev/null || true)"
    if [ -n "$py" ]; then printf '%-12s %s (uv-managed, deps/python)\n' python "$("$py" --version 2>&1)"; fi
  } >"$DEPS/MANIFEST.txt"
}

main() {
  mkdir -p "$DEPS"
  rm -rf "$DEPS/tmp"
  install_uv
  install_cmake
  install_ninja
  install_clang_tools
  relink_python
  install_onnxruntime
  install_opencv
  if [ "$PLATFORM" = macos-arm64 ] && [ "${VBB_APPLE:-ON}" != OFF ]; then install_mlx; fi
  rm -rf "$DEPS/tmp"
  write_manifest
  log "done. Installed in deps/:"
  cat "$DEPS/MANIFEST.txt" >&2
  (cd "$DEPS" && du -sh -- */) >&2
  log "the project is then built and tested with: source scripts/env.sh && cmake --preset release && cmake --build --preset release && ctest --preset release"
}

main "$@"
