#!/bin/sh
# Runs clang-tidy over all sources. Usage: tools/tidy.sh [--fix] [extra clang-tidy args]
cd "$(dirname "$0")/.."

case "$(uname)" in
    Darwin) build=build/macos-debug ;;
    *) build=build/linux-debug ;;
esac

# Homebrew's LLVM is keg-only, so look there before falling back to the PATH.
tidy=clang-tidy
for candidate in /opt/homebrew/opt/llvm/bin/clang-tidy /usr/local/opt/llvm/bin/clang-tidy; do
    if [ -x "$candidate" ]; then
        tidy="$candidate"
        break
    fi
done

# Apple's clang finds the SDK headers by itself; Homebrew's clang-tidy needs to be told where.
extra=""
if [ "$(uname)" = Darwin ]; then
    extra="--extra-arg=-isysroot$(xcrun --show-sdk-path)"
fi

status=0
for file in $(find src -name '*.cpp'); do
    # The macOS compile database contains the Objective-C++ implementation of this interface.
    if [ "$file" = src/gfx/metal_fx_stub.cpp ] && [ "$build" = build/macos-debug ]; then
        file=src/gfx/metal_fx.mm
    fi
    "$tidy" -p "$build" --quiet $extra "$@" "$file" || status=1
done
exit $status
