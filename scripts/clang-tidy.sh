#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

if command -v clang-tidy >/dev/null 2>&1; then
  CLANG_TIDY=clang-tidy
elif command -v clang-tidy-18 >/dev/null 2>&1; then
  CLANG_TIDY=clang-tidy-18
elif command -v clang-tidy-17 >/dev/null 2>&1; then
  CLANG_TIDY=clang-tidy-17
else
  echo "clang-tidy is required but was not found on PATH" >&2
  exit 1
fi

ALL_FILES=()
while IFS= read -r -d '' file; do
  ALL_FILES+=("$file")
done < <(find examples include tests src \
  \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.cc' \) \
  ! -path '*/build/*' ! -path '*/profiles/*' -print0 | sort -z)

if [ ${#ALL_FILES[@]} -eq 0 ]; then
  echo "clang-tidy: expected source files under examples/, include/, tests/, and src/, but found none." >&2
  echo "Fix the file discovery command in scripts/clang-tidy.sh." >&2
  exit 1
fi

if [ -f build/compile_commands.json ]; then
  echo "Using build/compile_commands.json"
  for f in "${ALL_FILES[@]}"; do
    "$CLANG_TIDY" "$f" -p build || true
  done
  echo "clang-tidy: done"
  exit 0
fi

SYSROOT=""
if [ "$(uname -s)" = "Darwin" ]; then
  SYSROOT="$(xcrun --show-sdk-path 2>/dev/null || true)"
fi
EXTRA=(-I "$ROOT/include" -I "$ROOT/src" -std=c++17)
[ -n "$SYSROOT" ] && EXTRA=(-isysroot "$SYSROOT" "${EXTRA[@]}")

CPP_ONLY=(include/dl_cuda/examples.hpp include/dl_cuda.hpp examples/cli_parse_utils.hpp)
for f in "${CPP_ONLY[@]}"; do
  [ -f "$f" ] && "$CLANG_TIDY" "$f" -- "${EXTRA[@]}" || true
done
echo "Note: Full clang-tidy (CUDA sources) requires a configured build: mkdir build && cd build && cmake .." >&2
echo "clang-tidy: done"
