# Source this in every shell you build or run vbb from:
#
#   source scripts/env.sh
#
# It puts the in-repo toolchain (deps/bin: cmake, ctest, ninja, uv, clang-format,
# clang-tidy) first on PATH and points the caches of uv, pip and PyTorch into deps/, so
# nothing this project runs writes to ~/.cache, ~/Library/Caches or ~/.local.
# Works in bash and zsh. scripts/bootstrap.sh sources it too.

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

# uv: Python builds, tool environments and the download cache all stay in deps/.
export UV_CACHE_DIR="$VBB_DEPS/cache/uv"
export UV_PYTHON_INSTALL_DIR="$VBB_DEPS/python"
export UV_PYTHON_BIN_DIR="$VBB_DEPS/python/bin"
export UV_TOOL_DIR="$VBB_DEPS/uv-tools"
export UV_TOOL_BIN_DIR="$VBB_DEPS/bin"
export UV_PYTHON_PREFERENCE=only-managed   # never use Anaconda, Homebrew or system Python

# Caches the Python side (model export, bindings) would otherwise put in your home folder.
export PIP_CACHE_DIR="$VBB_DEPS/cache/pip"
export TORCH_HOME="$VBB_DEPS/cache/torch"
export TORCH_EXTENSIONS_DIR="$VBB_DEPS/cache/torch_extensions"
export MPLCONFIGDIR="$VBB_DEPS/cache/matplotlib"
