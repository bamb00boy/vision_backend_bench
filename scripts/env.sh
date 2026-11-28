# This file is sourced in every shell that vbb is built or run from:
#
#   source scripts/env.sh
#
# The in-repo toolchain (deps/bin: cmake, ctest, ninja, uv, clang-format, clang-tidy) is put
# first on PATH, and the caches of uv, pip and PyTorch are pointed into deps/, so nothing is
# written to ~/.cache, ~/Library/Caches or ~/.local by anything this project runs.
# It can be sourced from bash or zsh, and it is sourced by scripts/bootstrap.sh too.

if [ -n "${ZSH_VERSION:-}" ]; then
  VBB_ROOT="${(%):-%x}"
else
  VBB_ROOT="${BASH_SOURCE[0]:-$0}"
fi
VBB_ROOT="$(cd "$(dirname "$VBB_ROOT")/.." && pwd)"
export VBB_ROOT
export VBB_DEPS="$VBB_ROOT/deps"

case ":$PATH:" in
  *":$VBB_DEPS/bin:"*) ;;
  *) export PATH="$VBB_DEPS/bin:$PATH" ;;
esac

# uv: Python builds, tool environments and the download cache are all kept in deps/.
export UV_CACHE_DIR="$VBB_DEPS/cache/uv"
export UV_PYTHON_INSTALL_DIR="$VBB_DEPS/python"
export UV_PYTHON_BIN_DIR="$VBB_DEPS/python/bin"
export UV_TOOL_DIR="$VBB_DEPS/uv-tools"
export UV_TOOL_BIN_DIR="$VBB_DEPS/bin"
export UV_PYTHON_PREFERENCE=only-managed   # Anaconda, Homebrew and system Python are never used

# Caches that would otherwise be put in the home folder by the Python side (model export, bindings).
export PIP_CACHE_DIR="$VBB_DEPS/cache/pip"
export TORCH_HOME="$VBB_DEPS/cache/torch"
export TORCH_EXTENSIONS_DIR="$VBB_DEPS/cache/torch_extensions"
export MPLCONFIGDIR="$VBB_DEPS/cache/matplotlib"
