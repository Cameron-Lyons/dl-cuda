#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

# CUB's built-in float max op broke BlockReduce under CUDA 13 (commit 3ac89a9).
# Use dlcuda::detail::FloatMaxReduce from include/dl_cuda/detail/cub_functors.cuh.
matches="$(grep -RIn --include='*.cu' --include='*.cuh' --include='*.h' --include='*.hpp' \
  --exclude-dir=build --exclude-dir=build-host --exclude-dir=profiles \
  'cub::Max(' src include examples tests || true)"

if [ -n "$matches" ]; then
  echo "Banned pattern cub::Max() found. It is not usable as a CUB BlockReduce op on CUDA 13+." >&2
  echo "Use dlcuda::detail::FloatMaxReduce from include/dl_cuda/detail/cub_functors.cuh." >&2
  echo "$matches" >&2
  exit 1
fi

echo "check_no_cub_max: PASS"
