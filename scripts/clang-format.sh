#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
case "$MODE" in
  check | fix)
    ;;
  *)
    echo "Usage: $0 check|fix" >&2
    exit 2
    ;;
esac

if command -v clang-format >/dev/null 2>&1; then
  CLANG_FORMAT=clang-format
elif command -v clang-format-18 >/dev/null 2>&1; then
  CLANG_FORMAT=clang-format-18
elif command -v clang-format-17 >/dev/null 2>&1; then
  CLANG_FORMAT=clang-format-17
else
  echo "clang-format is required but was not found on PATH" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

# Use find (always available). Do not use rg: CI runners often lack it, and a failed
# process substitution previously left FILES empty and silently passed lint.
FILES=()
while IFS= read -r -d '' file; do
  FILES+=("$file")
done < <(find examples include tests src \
  \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.cc' \) \
  ! -path '*/build/*' ! -path '*/profiles/*' -print0 | sort -z)

if [ ${#FILES[@]} -eq 0 ]; then
  echo "clang-format: expected source files under examples/, include/, tests/, and src/, but found none." >&2
  echo "Fix the file discovery command in scripts/clang-format.sh." >&2
  exit 1
fi

if [ "$MODE" = "check" ]; then
  "$CLANG_FORMAT" --dry-run --Werror "${FILES[@]}"
  echo "clang-format lint: PASS (${#FILES[@]} files)"
else
  "$CLANG_FORMAT" -i "${FILES[@]}"
  echo "clang-format apply: DONE (${#FILES[@]} files)"
fi
