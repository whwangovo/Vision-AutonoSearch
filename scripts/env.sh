# Source in the shell that starts training (or each Ray node): the CUDA 13.0 toolchain that vLLM and
# FlashInfer use to compile kernels on first use. See docs/environment.md.
#
#   export CUDA_HOME=/usr/local/cuda-13.0     # required
#   export CURAND_INCLUDE=/path/to/curand-headers   # optional: a directory holding only curand*.h
#   source scripts/env.sh

if [ -z "${CUDA_HOME:-}" ] || [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
    echo "env.sh: set CUDA_HOME to a CUDA 13.0 toolkit (nvcc not found)" >&2
    return 1 2>/dev/null || exit 1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/include${CURAND_INCLUDE:+:$CURAND_INCLUDE}"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"

_vas_missing=""
command -v ninja >/dev/null || _vas_missing="$_vas_missing ninja (activate the virtual environment)"
_vas_curand=no
for _d in $(echo "$CPATH" | tr ':' ' '); do [ -r "$_d/curand.h" ] && _vas_curand=yes; done
[ "$_vas_curand" = yes ] || _vas_missing="$_vas_missing curand.h (set CURAND_INCLUDE)"
if [ -n "$_vas_missing" ]; then
    echo "env.sh: missing:$_vas_missing" >&2
    unset _vas_missing _vas_curand _d
    return 1 2>/dev/null || exit 1
fi
unset _vas_missing _vas_curand _d
