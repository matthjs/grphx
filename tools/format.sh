#!/bin/sh
# Formats all sources (clang-format + layout fix-up, see AGENTS.md). Usage: tools/format.sh [preset]
set -e
cd "$(dirname "$0")/.."

case "$(uname)" in
    Darwin) default=macos-debug ;;
    *) default=linux-debug ;;
esac
preset="${1:-$default}"

cmake --preset "$preset"
cmake --build --preset "$preset" --target format
