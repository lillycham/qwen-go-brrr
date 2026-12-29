#!/usr/bin/env bash
set -eu
mkdir -p build
clang++ -isysroot "$SDKROOT" -O3 -std=c++20 -fobjc-arc -Iengine/include engine/src/qgb_engine.mm -framework Metal -framework Foundation -o build/qgb_engine
